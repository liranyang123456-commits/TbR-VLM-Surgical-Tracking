#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ProcessedMono/SurgT 全量评测（新脚本，不修改仓库内既有评测代码）。

- 左眼 + 右眼
- validation + test（共 36 sample × 眼别）
- 首帧有效 GT init，连续跟踪，报告 IoU / SR(IoU>=0.5)

用法:
  python eval_surgt_processed_mono_full.py
  python eval_surgt_processed_mono_full.py --trackers ours_scheme_c_nano,nanotrack,csrt --profile surgt_continuous
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

import cv2
import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

DEFAULT_ROOT = Path(
    os.environ.get(
        "MIS_SURGT_PROCESSED_ROOT",
        r"F:\MIS_Pose_Track_Re3D\Datasets\ProcessedMono\SurgT",
    )
)
DEFAULT_OUT = Path(
    os.environ.get(
        "MIS_SURGT_PROCESSED_EVAL_OUT",
        r"F:\MIS_Pose_Track_Re3D\BenchmarkSuite\Results\SurgT_processed_mono_full",
    )
)


@dataclass(frozen=True)
class MonoTrial:
    trial_id: str
    split: str
    case_id: str
    sample_id: str
    eye: str
    kpt_index: int
    video_path: Path
    gt_yaml: Path


@dataclass
class FrameGT:
    frame_idx: int
    bbox: tuple[int, int, int, int]


def _load_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def _clip_bbox(bbox: tuple[int, int, int, int], shape_hw: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    x, y, bw, bh = [int(v) for v in bbox]
    x = max(0, min(x, max(0, w - 1)))
    y = max(0, min(y, max(0, h - 1)))
    bw = max(1, min(bw, max(1, w - x)))
    bh = max(1, min(bh, max(1, h - y)))
    return x, y, bw, bh


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    return float(inter / max(aw * ah + bw * bh - inter, 1e-6))


def _center_err(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return float(((ax + aw / 2 - bx - bw / 2) ** 2 + (ay + ah / 2 - by - bh / 2) ** 2) ** 0.5)


def _eye_bbox_index(eye: str) -> int:
    return 0 if eye.lower() in ("left", "l", "cam1") else 1


def _gt_frames_from_yaml(gt_data: Any, eye: str) -> list[FrameGT]:
    bi = _eye_bbox_index(eye)
    out: list[FrameGT] = []
    for fi in range(len(gt_data)):
        vis_both, difficult, bbxs = gt_data[fi]
        if difficult or not vis_both or bbxs is None:
            continue
        bb = bbxs[bi]
        if bb is None:
            continue
        w, h = int(bb[2]), int(bb[3])
        if w <= 0 or h <= 0:
            continue
        out.append(FrameGT(fi, tuple(int(v) for v in bb)))
    return out


def iter_trials(
    root: Path,
    *,
    splits: tuple[str, ...],
    eyes: tuple[str, ...],
) -> Iterator[MonoTrial]:
    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        for case_dir in sorted(split_dir.iterdir()):
            if not case_dir.is_dir() or not case_dir.name.startswith("case_"):
                continue
            for sample_dir in sorted(case_dir.iterdir()):
                if not sample_dir.is_dir():
                    continue
                for eye in eyes:
                    raw_mp4 = sample_dir / eye / "raw.mp4"
                    if not raw_mp4.is_file():
                        continue
                    gt_files = sorted(sample_dir.glob("gt_rectified_*.yaml"))
                    if not gt_files:
                        continue
                    for ki, gt_path in enumerate(gt_files):
                        tid = f"{split}_{case_dir.name}_{sample_dir.name}_k{ki}_{eye}"
                        yield MonoTrial(
                            trial_id=tid,
                            split=split,
                            case_id=case_dir.name,
                            sample_id=sample_dir.name,
                            eye=eye,
                            kpt_index=ki,
                            video_path=raw_mp4,
                            gt_yaml=gt_path,
                        )


def _default_tracker_args() -> argparse.Namespace:
    from trackves_eval_all_methods import _NANO_BACKBONE_DEFAULT, _NANO_NECKHEAD_DEFAULT

    return argparse.Namespace(
        nano_backbone=os.environ.get("MIS_NANO_BACKBONE", "") or _NANO_BACKBONE_DEFAULT,
        nano_neckhead=os.environ.get("MIS_NANO_NECKHEAD", "") or _NANO_NECKHEAD_DEFAULT,
        vit_model=os.environ.get("MIS_VIT_MODEL", ""),
        yolo_weights=os.environ.get("MIS_YOLO_WEIGHTS", "yolo11x-seg.pt"),
        yolo_conf=float(os.environ.get("MIS_YOLO_CONF", "0.05")),
        yolo_imgsz=int(os.environ.get("MIS_YOLO_IMGSZ", "1024")),
        sam_weights=os.environ.get("MIS_SAM_WEIGHTS", "sam_b.pt"),
        sam2_variant=os.environ.get("MIS_SAM2_VARIANT", "tiny"),
    )


def _make_tracker(name: str, init_im: np.ndarray, init_bbox: tuple[int, int, int, int], args: argparse.Namespace):
    from trackves_eval_all_methods import _make_tracker as _factory

    return _factory(name, init_im, init_bbox, None, args)


def _apply_profile(profile: str) -> str:
    key = (profile or "v3_chess").strip().lower()
    if key in ("none", "off", ""):
        return key
    try:
        import importlib

        frozen = importlib.import_module("2026-06-03-ours_scheme_c_nano方法")
        return str(frozen.apply_method_defaults(key))
    except Exception:
        pass
    try:
        from surgt_profiles import apply_profile

        return str(apply_profile(key))
    except Exception as e:
        print(f"[WARN] profile {key}: {e}")
        return key


def _eval_one(
    trial: MonoTrial,
    tracker_name: str,
    args: argparse.Namespace,
    *,
    success_iou: float,
) -> dict[str, Any]:
    gt_data = _load_yaml(trial.gt_yaml)
    gt_by_idx = {g.frame_idx: g.bbox for g in _gt_frames_from_yaml(gt_data, trial.eye)}
    if not gt_by_idx:
        raise RuntimeError("no valid GT frames")

    cap = cv2.VideoCapture(str(trial.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {trial.video_path}")

    init_idx = min(gt_by_idx.keys())
    cap.set(cv2.CAP_PROP_POS_FRAMES, init_idx)
    ret, im0 = cap.read()
    if not ret or im0 is None:
        cap.release()
        raise RuntimeError(f"cannot read frame {init_idx}")

    init_bbox = _clip_bbox(gt_by_idx[init_idx], im0.shape[:2])
    tracker = _make_tracker(tracker_name, im0, init_bbox, args)

    rows: list[dict[str, Any]] = []
    ious: list[float] = [1.0]
    t0 = time.perf_counter()
    fi = init_idx

    while True:
        if fi > init_idx:
            ret, im = cap.read()
            if not ret or im is None:
                break
        else:
            im = im0

        if fi not in gt_by_idx:
            fi += 1
            continue

        gt_bb = gt_by_idx[fi]
        if fi == init_idx:
            pb, elapsed = init_bbox, 0.0
        else:
            t_u = time.perf_counter()
            pred = tracker.update(im)
            elapsed = time.perf_counter() - t_u
            pb = _clip_bbox(tuple(map(int, pred.get("bbox", init_bbox))), im.shape[:2])

        biou = _bbox_iou(pb, gt_bb)
        rows.append({
            "frame_idx": fi,
            "bbox_iou": biou,
            "center_err_px": _center_err(pb, gt_bb),
            "success_hit": int(biou >= success_iou),
            "elapsed_ms": elapsed * 1000.0,
        })
        ious.append(biou)
        fi += 1

    cap.release()
    elapsed_s = time.perf_counter() - t0
    n = max(1, len(rows))
    return {
        "trial_id": trial.trial_id,
        "split": trial.split,
        "case_id": trial.case_id,
        "sample_id": str(trial.sample_id),
        "eye": trial.eye,
        "kpt_index": trial.kpt_index,
        "tracker": tracker_name,
        "init_frame": init_idx,
        "n_gt_frames": n,
        "bbox_iou_mean": float(np.mean(ious)),
        "bbox_iou_median": float(np.median(ious)),
        "success_rate": float(np.mean([r["success_hit"] for r in rows])),
        "center_err_mean": float(np.mean([r["center_err_px"] for r in rows])),
        "elapsed_s": elapsed_s,
        "rows": rows,
    }


def run_full_eval(
    root: Path,
    out_dir: Path,
    trackers: list[str],
    *,
    splits: tuple[str, ...],
    eyes: tuple[str, ...],
    profile: str,
    max_trials: int,
    success_iou: float,
    skip_existing: bool,
) -> dict[str, Any]:
    os.environ.setdefault("MIS_SILENT", "1")
    resolved_prof = _apply_profile(profile)
    args = _default_tracker_args()
    out_dir.mkdir(parents=True, exist_ok=True)

    trials = list(iter_trials(root, splits=splits, eyes=eyes))
    if max_trials > 0:
        trials = trials[:max_trials]

    print(f"[full] root={root}")
    print(f"[full] splits={splits} eyes={eyes} trials={len(trials)} profile={resolved_prof}")
    print(f"[full] trackers={trackers}")

    summaries: list[dict[str, Any]] = []
    for ti, trial in enumerate(trials, 1):
        print(f"\n[{ti}/{len(trials)}] {trial.trial_id}")
        tdir = out_dir / trial.split / trial.case_id / str(trial.sample_id) / trial.eye
        tdir.mkdir(parents=True, exist_ok=True)

        for tr in trackers:
            tag = f"{tr}_k{trial.kpt_index}"
            sum_path = tdir / f"{tag}_summary.json"
            if skip_existing and sum_path.is_file():
                with sum_path.open(encoding="utf-8") as f:
                    sm = json.load(f)
                summaries.append(sm)
                print(f"  [{tr}] skip IoU={sm.get('bbox_iou_mean', 0):.4f}")
                continue
            try:
                sm = _eval_one(trial, tr, args, success_iou=success_iou)
                summaries.append(sm)
                with sum_path.open("w", encoding="utf-8") as f:
                    json.dump({k: v for k, v in sm.items() if k != "rows"}, f, indent=2)
                with (tdir / f"{tag}_rows.csv").open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(
                        f,
                        fieldnames=["frame_idx", "bbox_iou", "center_err_px", "success_hit", "elapsed_ms"],
                    )
                    w.writeheader()
                    w.writerows(sm["rows"])
                print(f"  [{tr}] IoU={sm['bbox_iou_mean']:.4f} SR={sm['success_rate']:.3f} ({sm['n_gt_frames']} fr)")
            except Exception as e:
                print(f"  [{tr}] ERROR: {e}")
                summaries.append({"trial_id": trial.trial_id, "tracker": tr, "eye": trial.eye, "error": str(e)})

    def _agg(filter_fn) -> dict[str, dict[str, float]]:
        bucket: dict[str, dict[str, float]] = defaultdict(lambda: {"w": 0.0, "n": 0, "succ": 0.0, "cnt": 0})
        for s in summaries:
            if "error" in s or not filter_fn(s):
                continue
            tr = s["tracker"]
            n = int(s["n_gt_frames"])
            bucket[tr]["w"] += float(s["bbox_iou_mean"]) * n
            bucket[tr]["succ"] += float(s["success_rate"]) * n
            bucket[tr]["n"] += n
            bucket[tr]["cnt"] += 1
        return {
            tr: {
                "bbox_iou_mean": a["w"] / max(a["n"], 1),
                "success_rate": a["succ"] / max(a["n"], 1),
                "n_frames": int(a["n"]),
                "n_trials": int(a["cnt"]),
            }
            for tr, a in bucket.items()
        }

    overall = _agg(lambda s: True)
    by_eye = {eye: _agg(lambda s, e=eye: s.get("eye") == e) for eye in eyes}
    by_split = {sp: _agg(lambda s, sp=sp: s.get("split") == sp) for sp in splits}

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {
        "root": str(root),
        "profile": profile,
        "resolved_profile": resolved_prof,
        "eyes": list(eyes),
        "splits": list(splits),
        "overall": overall,
        "by_eye": by_eye,
        "by_split": by_split,
        "summaries": [{k: v for k, v in s.items() if k != "rows"} for s in summaries],
    }

    with (out_dir / f"full_summary_{stamp}.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    csv_path = out_dir / "full_overall.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "tracker", "bbox_iou_mean", "success_rate", "n_frames", "n_trials"])
        for tr, o in overall.items():
            w.writerow(["all", tr, f"{o['bbox_iou_mean']:.6f}", f"{o['success_rate']:.6f}", o["n_frames"], o["n_trials"]])
        for eye, d in by_eye.items():
            for tr, o in d.items():
                w.writerow([f"eye_{eye}", tr, f"{o['bbox_iou_mean']:.6f}", f"{o['success_rate']:.6f}", o["n_frames"], o["n_trials"]])
        for sp, d in by_split.items():
            for tr, o in d.items():
                w.writerow([f"split_{sp}", tr, f"{o['bbox_iou_mean']:.6f}", f"{o['success_rate']:.6f}", o["n_frames"], o["n_trials"]])

    per_trial_csv = out_dir / "per_trial_all.csv"
    with per_trial_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "trial_id", "split", "case_id", "sample_id", "eye", "tracker",
                "bbox_iou_mean", "success_rate", "n_gt_frames", "elapsed_s", "error",
            ],
        )
        w.writeheader()
        for s in summaries:
            w.writerow({
                "trial_id": s.get("trial_id", ""),
                "split": s.get("split", ""),
                "case_id": s.get("case_id", ""),
                "sample_id": s.get("sample_id", ""),
                "eye": s.get("eye", ""),
                "tracker": s.get("tracker", ""),
                "bbox_iou_mean": s.get("bbox_iou_mean", ""),
                "success_rate": s.get("success_rate", ""),
                "n_gt_frames": s.get("n_gt_frames", ""),
                "elapsed_s": s.get("elapsed_s", ""),
                "error": s.get("error", ""),
            })

    print(f"\n[OUT] {csv_path}")
    print(f"[OUT] {per_trial_csv}")
    for tr, o in overall.items():
        print(f"  ALL {tr}: IoU={o['bbox_iou_mean']:.4f} SR={o['success_rate']:.3f}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--splits", default="validation", help="默认仅 validation")
    ap.add_argument("--eyes", default="left,right")
    ap.add_argument("--trackers", default="ours_scheme_c_nano,nanotrack,csrt")
    ap.add_argument("--profile", default="v3_chess")
    ap.add_argument("--max-trials", type=int, default=0)
    ap.add_argument("--success-iou", type=float, default=0.5)
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--no-skip-existing", action="store_false", dest="skip_existing")
    args = ap.parse_args()

    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    eyes = tuple(s.strip() for s in args.eyes.split(",") if s.strip())
    trackers = [t.strip() for t in args.trackers.split(",") if t.strip()]

    run_full_eval(
        args.root,
        args.out_dir,
        trackers,
        splits=splits,
        eyes=eyes,
        profile=args.profile,
        max_trials=args.max_trials,
        success_iou=args.success_iou,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
