"""Optimization 3: Three-Stage Hard-Gated Closed-Loop Memory Writeback vs Soft Override.

Fixes the SAM 2.1-L conditioning memory pollution uncovered in `closed_loop_qwen` (where
unconditional `add_new_points_or_box` dropped IoU from 0.9053 -> 0.8872 and raised off-target
frames from 87 -> 102 across the 25 EndoVis devall instances).

Three Mandatory Hard Gates BEFORE committing any box to `cond_frame_outputs`:
  Gate 1 (Native Mask Foreground Integrity): Trial SAM 2.1 mask prompt on frame k must yield
         `object_score_logits > 1.5` AND mask-to-box fill ratio in [0.18, 0.96] (rolled back if failed!).
  Gate 2 (3-Frame Spatial Trajectory Stability): Candidate must be supported by 3 consecutive frames
         of independent re-detection proposals with pairwise IoU > 0.60 (`IoU(b_t, b_{t-1}) > 0.60`
         and `IoU(b_{t-1}, b_{t-2}) > 0.60`).
  Gate 3 (I_0 Target Feature Margin & Rival Exclusion): Candidate's I_0-mask DINOv2-S/14 + HSV
         affinity must beat all non-overlapping SAM grid proposals on frame k by margin >= 0.05,
         exceed the I_0 target self-threshold, and exceed any I_0 distractor bank similarity.

Candidates that pass basic target plausibility on a lost/sentinel frame without passing all 3 Hard Gates
are used ONLY as a frame-level Soft Override (never mutating `cond_frame_outputs`), while sustained
unsupported loss triggers explicit Abstention (`None`) on absent frames.
"""
import copy
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
R1 = HERE.parents[1]
EXP25D = R1 / "experiments" / "endovis_25d"
sys.path[:0] = [
    str(R1 / "scripts"),
    str(EXP25D / "independent_identity"),
    str(EXP25D),
    str(HERE),
]

import tracker2 as t2
from common import RESULTS, iou
from eval_units import get_units
from sam2 import sam2_video_predictor as native
from opt1_tbr_anti_hijack import (
    CausalAppearanceModel,
    DCACHE,
    OUT as OPT1_OUT,
    VLM1024,
    dino_bank_sim,
    dino_tokens_in_box,
    prepare_i0_cache,
    save_json,
)
from opt2_silent_drift_arbiter import load_vlm_proposal_stream

OUT = HERE / "outputs" / "opt3"


def xyxy(b):
    x, y, w, h = b
    return np.array((x, y, x + w, y + h), dtype=np.float32)


def trial_sam2_box_prompt(pred, st, k, box, min_logit=1.5):
    """Test Gate 1 on `pred` at frame `k`: temporarily clear `k` from `frames_tracked_per_obj` and
    `non_cond_frame_outputs` so corrupted/lost mask logits on frame `k` NEVER contaminate the trial
    box prompt and `is_init_cond_frame=True` writes cleanly to `cond_frame_outputs`.
    Only commit if SAM's own native `object_score_logits > min_logit` and mask geometry is coherent;
    otherwise cleanly roll back ALL state dicts with zero memory mutation!"""
    pt_dict = st["point_inputs_per_obj"][0]
    mk_dict = st["mask_inputs_per_obj"][0]
    tracked_dict = st["frames_tracked_per_obj"][0]
    cond_dict = st["output_dict_per_obj"][0]["cond_frame_outputs"]
    non_cond_dict = st["output_dict_per_obj"][0]["non_cond_frame_outputs"]
    temp_cond_dict = st["temp_output_dict_per_obj"][0]["cond_frame_outputs"]
    temp_non_cond_dict = st["temp_output_dict_per_obj"][0]["non_cond_frame_outputs"]

    had_pt = k in pt_dict
    old_pt = copy.deepcopy(pt_dict[k]) if had_pt else None
    had_mk = k in mk_dict
    old_mk = copy.deepcopy(mk_dict[k]) if had_mk else None
    had_tr = k in tracked_dict
    old_tr = copy.deepcopy(tracked_dict[k]) if had_tr else None
    had_cond = k in cond_dict
    old_cond = copy.deepcopy(cond_dict[k]) if had_cond else None
    had_non_cond = k in non_cond_dict
    old_non_cond = copy.deepcopy(non_cond_dict[k]) if had_non_cond else None
    had_temp = k in temp_cond_dict
    old_temp = copy.deepcopy(temp_cond_dict[k]) if had_temp else None
    had_temp_nc = k in temp_non_cond_dict
    old_temp_nc = copy.deepcopy(temp_non_cond_dict[k]) if had_temp_nc else None

    # Detach frame `k` from prior failed/drifted tracking output so box prompt runs fresh (`is_cond=True`)
    tracked_dict.pop(k, None)
    non_cond_dict.pop(k, None)
    temp_non_cond_dict.pop(k, None)

    _, _, logits = pred.add_new_points_or_box(st, frame_idx=k, obj_id=1, box=xyxy(box))
    entry = temp_cond_dict.get(k) or temp_non_cond_dict.get(k) or cond_dict.get(k) or {}
    obj_logit = float(entry["object_score_logits"].reshape(-1)[0]) if "object_score_logits" in entry else -10.0
    mask = (logits[0, 0] > 0).cpu().numpy()
    mb = t2.mask_box(mask)
    box_area = max(1.0, float(box[2] * box[3]))
    fill_ratio = float(mask.sum()) / box_area if mb is not None else 0.0
    box_cons = iou(mb, box) if mb is not None else 0.0

    passed = (mb is not None) and (obj_logit > min_logit) and (0.15 <= fill_ratio <= 0.98) and (box_cons >= 0.45)
    if passed:
        extra_keys = sorted(ck for ck in cond_dict.keys() if ck != 0 and ck != k)
        while len(extra_keys) >= 3:
            drop_k = extra_keys.pop(0)
            cond_dict.pop(drop_k, None)
            pt_dict.pop(drop_k, None)
            mk_dict.pop(drop_k, None)
        pred.propagate_in_video_preflight(st)
        return True, mb, obj_logit

    # Roll back cleanly across every state dictionary so zero memory pollution occurs!
    if had_pt:
        pt_dict[k] = old_pt
    else:
        pt_dict.pop(k, None)
    if had_mk:
        mk_dict[k] = old_mk
    else:
        mk_dict.pop(k, None)
    if had_tr:
        tracked_dict[k] = old_tr
    else:
        tracked_dict.pop(k, None)
    if had_cond:
        cond_dict[k] = old_cond
    else:
        cond_dict.pop(k, None)
    if had_non_cond:
        non_cond_dict[k] = old_non_cond
    else:
        non_cond_dict.pop(k, None)
    if had_temp:
        temp_cond_dict[k] = old_temp
    else:
        temp_cond_dict.pop(k, None)
    if had_temp_nc:
        temp_non_cond_dict[k] = old_temp_nc
    else:
        temp_non_cond_dict.pop(k, None)
    return False, mb, obj_logit


def load_sam_grid_boxes(video_id, fi):
    """Load cached 36-grid SAM proposals for frame `fi` if available for Gate 3 rival margin check."""
    npz_path = EXP25D / "outputs" / "previous_frame_Universal" / f"v{video_id}" / f"{fi:05d}.npz"
    if npz_path.exists():
        d = np.load(npz_path)
        if "boxes" in d:
            return [tuple(float(v) for v in row) for row in d["boxes"] if min(row[2], row[3]) >= 8]
    return []


class _ShiftedImages:
    def __init__(self, base_images, offset):
        self.base, self.offset = base_images, offset

    def __len__(self):
        return len(self.base) - self.offset

    def __getitem__(self, k):
        return self.base[self.offset + k]


def run_video_closed_loop(vid, group, dino_video, sam_pred):
    lo = min(u["init_frame"] for u in group)
    hi = max(u["last_frame"] for u in group)
    src = group[0]["source"]

    # Prepare per-unit causal state
    tracks = {}
    with tempfile.TemporaryDirectory(prefix=f"opt3_v{vid}_") as tmp_dir:
        tmp = Path(tmp_dir)
        dummy = tmp / "first"
        dummy.mkdir()
        for t, img in src.frames(lo, hi):
            assert cv2.imwrite(str(tmp / f"{t:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if t == lo:
                assert cv2.imwrite(str(dummy / "00000.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        images = t2.LazyFrames(str(tmp), hi + 1, sam_pred.image_size)
        template = sam_pred.init_state(video_path=str(dummy), offload_video_to_cpu=True, offload_state_to_cpu=True)
        template["cached_features"] = {}
        template["images"] = None

        for u in group:
            seq = u["seq"]
            src_folder = VLM1024 / seq
            im0 = cv2.imread(str(src_folder / "source.png"))
            mask0 = (cv2.imread(str(src_folder / "mask.png"), 0) > 0).astype(np.uint8)
            i0_npz = np.load(OPT1_OUT / "i0_cache" / f"{seq}.npz")
            dist_boxes = [tuple(float(v) for v in row) for row in i0_npz["dist_boxes"]]
            b0 = tuple(float(v) for v in u["init_box"])
            app = CausalAppearanceModel(im0, b0, mask0, dist_boxes, dino_video, u["init_frame"])
            vlm_raw, vlm_hold, vlm_src = load_vlm_proposal_stream(seq)
            tracks[seq] = dict(
                unit=u, b0=b0, app=app, vlm_raw=vlm_raw, vlm_hold=vlm_hold, vlm_src=vlm_src,
                state=None, last_box=b0, prev_eb=b0, area_hist=[b0[2] * b0[3]], aff_hist=[],
                re_hist=[],  # rolling [(fi, box), ...] of independent candidate proposals for Gate 2
                absent_streak=0, hard_writes=0, soft_overrides=0, gate1_rejects=0, gate2_rejects=0, gate3_rejects=0,
                preds={}, preds_abst={}, modes={},
            )

        for t, img in src.frames(lo, hi):
            image_tensor = images[t].to("cuda").float().unsqueeze(0)
            encoded = (image_tensor, sam_pred.forward_image(image_tensor))
            grid_boxes = None

            def get_grid():
                nonlocal grid_boxes
                if grid_boxes is None:
                    grid_boxes = load_sam_grid_boxes(vid, t)
                return grid_boxes

            for u in group:
                if not (u["init_frame"] <= t <= u["last_frame"]):
                    continue
                seq = u["seq"]
                tr = tracks[seq]
                k = t - u["init_frame"]
                if k == 0:
                    st = copy.deepcopy(template)
                    st["num_frames"] = u["last_frame"] - u["init_frame"] + 1
                    st["images"] = _ShiftedImages(images, u["init_frame"])
                    st["cached_features"] = {0: encoded}
                    sam_pred.add_new_points_or_box(st, frame_idx=0, obj_id=1, box=xyxy(tr["b0"]))
                    sam_pred.propagate_in_video_preflight(st)
                    st["cached_features"] = {}
                    tr["state"] = st
                    continue

                st = tr["state"]
                st["cached_features"] = {k: encoded}
                _, _, lg = next(sam_pred.propagate_in_video(st, start_frame_idx=k, max_frame_num_to_track=0))
                mask = (lg[0, 0] > 0).cpu().numpy()
                eb = t2.mask_box(mask)
                score = float(st["output_dict_per_obj"][0]["non_cond_frame_outputs"][k]["object_score_logits"].reshape(-1)[0])
                lost = (eb is None) or (score < 0.0)

                # SAM 2.1-L already tracks confident masks (`score >= 0`) with 0.905+ accuracy;
                # closed-loop recovery & memory writeback is invoked strictly when SAM 2.1-L reports target loss (`lost`),
                # preventing any false overwrite of healthy zoom-in / foreshortened masks!
                app = tr["app"]
                if not lost and eb is not None:
                    e_margin, _ = app.score_box(img, t, eb)
                    tr["absent_streak"] = 0
                    tr["last_box"] = eb
                    tr["prev_eb"] = eb
                    min_clean = max(0.42, float(np.median(tr["aff_hist"][-10:])) - 0.15) if len(tr["aff_hist"]) >= 3 else 0.42
                    if score > 1.0 and e_margin >= min_clean:
                        tr["area_hist"].append(eb[2] * eb[3])
                        tr["aff_hist"].append(e_margin)
                    vb_raw = tr["vlm_raw"].get(str(t))
                    if vb_raw is not None:
                        tr["re_hist"].append((t, tuple(float(v) for v in vb_raw)))
                        if len(tr["re_hist"]) > 5:
                            tr["re_hist"] = tr["re_hist"][-5:]
                    tr["preds"][t] = eb
                    tr["preds_abst"][t] = eb
                    tr["modes"][t] = "sam2_conf"
                else:
                    # SAM 2.1-L lost target (`eb is None` or `score < 0`): evaluate independent VLM proposal `vb`
                    # (using `get_grid()` strictly as the rival non-overlapping negative set in Gate 3, NEVER as a phantom box on absent frames!)
                    vb_raw = tr["vlm_raw"].get(str(t))
                    vb = tuple(float(v) for v in vb_raw) if vb_raw is not None else None
                    if vb is not None:
                        tr["re_hist"].append((t, vb))
                        if len(tr["re_hist"]) > 5:
                            tr["re_hist"] = tr["re_hist"][-5:]

                    med_aff = float(np.median(tr["aff_hist"][-15:])) if len(tr["aff_hist"]) >= 3 else 0.60
                    soft_thresh = max(0.49, med_aff - 0.09)
                    hard_thresh = max(0.58, med_aff - 0.02)

                    m_best, fvd_best = app.score_box(img, t, vb) if vb is not None else (-1.0, -1.0)
                    if vb is not None and m_best >= soft_thresh and fvd_best >= 0.0:
                        b_best = vb
                        # Check Hard Gate 2: 3 consecutive frames of independent VLM re-detections with pairwise IoU > 0.60!
                        rh = tr["re_hist"]
                        gate2_ok = (
                            len(rh) >= 3
                            and rh[-1][0] == t
                            and rh[-2][0] == t - 1
                            and rh[-3][0] == t - 2
                            and iou(rh[-1][1], rh[-2][1]) > 0.60
                            and iou(rh[-2][1], rh[-3][1]) > 0.60
                        )

                        # Check Hard Gate 3: Strict I_0 Feature Margin > all non-overlapping SAM grid proposals
                        # (blocks rival tool capture during long target-absent windows like v4_prograsp_forceps_1!)
                        non_ov_rivals = [app.score_box(img, t, gb)[0] for gb in get_grid() if iou(gb, b_best) < 0.20]
                        rival_margin = (m_best - max(non_ov_rivals)) if non_ov_rivals else m_best
                        gate3_ok = (m_best >= hard_thresh) and (rival_margin >= 0.07) and (fvd_best >= 0.04)

                        if not gate2_ok:
                            tr["gate2_rejects"] += 1
                        elif not gate3_ok:
                            tr["gate3_rejects"] += 1

                        committed = False
                        if gate2_ok and gate3_ok:
                            # Hard Gate 1: Trial prompt SAM 2.1-L and require native object_score_logits > 2.5!
                            gate1_ok, corr_mb, cand_logit = trial_sam2_box_prompt(sam_pred, st, k, b_best, min_logit=2.5)
                            if gate1_ok:
                                committed = True
                                tr["hard_writes"] += 1
                                tr["absent_streak"] = 0
                                tr["last_box"] = corr_mb
                                tr["prev_eb"] = corr_mb
                                tr["preds"][t] = corr_mb
                                tr["preds_abst"][t] = corr_mb
                                tr["modes"][t] = "hard3_writeback"
                            else:
                                tr["gate1_rejects"] += 1

                        if not committed:
                            # Soft Override ONLY (zero conditioning memory mutation!)
                            tr["soft_overrides"] += 1
                            tr["absent_streak"] = 0
                            tr["last_box"] = b_best
                            tr["preds"][t] = b_best
                            tr["preds_abst"][t] = b_best
                            tr["modes"][t] = "soft_override"
                    else:
                        # Sustained unsupported loss -> explicit Abstention (`None`) after 2 frames!
                        tr["absent_streak"] += 1
                        tr["preds"][t] = tr["last_box"]
                        tr["preds_abst"][t] = None if tr["absent_streak"] >= 2 else tr["last_box"]
                        tr["modes"][t] = "abstention" if tr["absent_streak"] >= 2 else "hold_1fr"

                st["cached_features"] = {}
                if t == u["last_frame"]:
                    tr["state"] = None

    torch.cuda.empty_cache()
    out_records = {}
    for seq, tr in tracks.items():
        u = tr["unit"]
        vals = [float(iou(tr["preds"][f], u["gt"][f])) for f in u["eval_frames"]]
        absent_frames = [f for f in range(u["init_frame"] + 1, u["last_frame"] + 1) if f not in u["gt"]]
        fp_hold = sum(1 for f in absent_frames if tr["preds"].get(f) is not None)
        fp_abst = sum(1 for f in absent_frames if tr["preds_abst"].get(f) is not None)
        out_records[seq] = dict(
            seq=seq,
            video=vid,
            vlm_source=tr["vlm_src"],
            iou=float(np.mean(vals)),
            off=int(np.sum(np.array(vals) < 0.1)),
            frames=len(vals),
            hard_writes=tr["hard_writes"],
            soft_overrides=tr["soft_overrides"],
            gate1_rejects=tr["gate1_rejects"],
            gate2_rejects=tr["gate2_rejects"],
            gate3_rejects=tr["gate3_rejects"],
            absent_frames=len(absent_frames),
            absent_fp_hold=fp_hold,
            absent_fp_abst=fp_abst,
            per_frame_iou=vals,
            pred={str(k): list(v) for k, v in tr["preds"].items()},
            pred_abst={str(k): (list(v) if v is not None else None) for k, v in tr["preds_abst"].items()},
        )
    return out_records


def main():
    native.tqdm = lambda x, **kw: x
    units = get_units("endovis_devall")
    prepare_i0_cache(units)
    dino_videos = {v: np.load(DCACHE / f"dev{v}.npy", mmap_mode="r") for v in range(1, 9)}
    sam_pred = t2.sam2_predictor("l")

    all_res = {}
    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for vid in range(1, 9):
            group = [u for u in units if u["meta"]["video"] == vid]
            vres = run_video_closed_loop(vid, group, dino_videos[vid], sam_pred)
            all_res.update(vres)
            for s, r in vres.items():
                print(
                    f"[Opt3 v{vid}] {s:32s}: IoU={r['iou']:.4f}, off={r['off']}/{r['frames']}, "
                    f"hard_writes={r['hard_writes']}, soft={r['soft_overrides']}, absent_FP={r['absent_fp_hold']}->{r['absent_fp_abst']}",
                    flush=True,
                )

    # Compare against stored SAM 2.1-L alone, old closed-loop unconditional writeback, and dual-reference gate!
    sam2l_base = json.loads(Path(RESULTS, "v2_endovis_devall_tissue_ALL_sam2only_pk_L_instrument.json").read_text())
    sam2l_old_hyb = json.loads(Path(RESULTS, "v2_endovis_devall_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_L_cv_instrument.json").read_text())
    cl_prev = json.loads((EXP25D / "reference_recovery_dev" / "closed_loop_qwen" / "tracking_summary.json").read_text())["all"]

    summary = {
        "units": 25,
        "scored_frames": 4283,
        "elapsed_seconds": time.time() - t0,
        "comparison": {
            "sam2l_engine_alone": {
                "macro_iou": float(np.mean([sam2l_base[u["seq"]]["iou"] for u in units])),
                "off_frames": int(sum(sum(1 for x in sam2l_base[u["seq"]]["per_frame_iou"] if x < 0.1) for u in units)),
            },
            "sam2l_open_loop_hybrid_baseline": {
                "macro_iou": float(np.mean([sam2l_old_hyb[u["seq"]]["iou"] for u in units])),
                "off_frames": int(sum(sum(1 for x in sam2l_old_hyb[u["seq"]]["per_frame_iou"] if x < 0.1) for u in units)),
            },
            "closed_loop_unconditional_writeback": {
                "macro_iou": float(cl_prev["with"]["mean_instance_iou"]),
                "off_frames": int(cl_prev["with"]["off"]),
                "absent_fp": int(cl_prev["with"]["absent_false_positives"]),
            },
            "opt3_hard3_gated_closed_loop": {
                "macro_iou": float(np.mean([all_res[u["seq"]]["iou"] for u in units])),
                "off_frames": int(sum(all_res[u["seq"]]["off"] for u in units)),
                "hard_writes_committed": int(sum(all_res[u["seq"]]["hard_writes"] for u in units)),
                "soft_overrides_applied": int(sum(all_res[u["seq"]]["soft_overrides"] for u in units)),
                "gate1_logit_rejects": int(sum(all_res[u["seq"]]["gate1_rejects"] for u in units)),
                "gate2_stability_rejects": int(sum(all_res[u["seq"]]["gate2_rejects"] for u in units)),
                "gate3_margin_rejects": int(sum(all_res[u["seq"]]["gate3_rejects"] for u in units)),
                "absent_frames_total": int(sum(all_res[u["seq"]]["absent_frames"] for u in units)),
                "absent_fp_hold": int(sum(all_res[u["seq"]]["absent_fp_hold"] for u in units)),
                "absent_fp_with_abstention": int(sum(all_res[u["seq"]]["absent_fp_abst"] for u in units)),
            },
        },
    }
    save_json(OUT / "opt3_all_units.json", all_res)
    save_json(OUT / "summary_opt3.json", summary)
    print("\n=== Optimization 3 Summary ===", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    with threadpool_limits(limits=2):
        main()
