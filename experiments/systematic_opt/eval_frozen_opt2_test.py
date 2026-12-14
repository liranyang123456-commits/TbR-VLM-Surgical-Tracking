"""Replay frozen Opt-2 on the verified formal EndoVis cohort under both adapter policies.

The main entry point validates every proposal stream before scoring and writes a separate result
directory. The previously archived external-cohort helper is independent of the formal loader.
"""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
R1 = HERE.parents[1]
EXP25D = R1 / "experiments" / "endovis_25d"
sys.path[:0] = [str(R1 / "scripts"), str(EXP25D), str(HERE)]

from formal_candidates import build_formal_loader
from common import RESULTS, iou
from eval_units import get_units
from opt1_tbr_anti_hijack import save_json
from opt2_silent_drift_arbiter import SilentDriftHybridTracker
import switch_external as sw9

ASSET_DIR = HERE / "outputs" / "test_assets"
DINO_TEST_DIR = HERE / "outputs" / "dino_test_cache"
OUT = HERE / "outputs" / "opt2_formal_window_verified"


def bootstrap_video_ci(ours_by_vid, ref_by_vid, n_boot=10000, seed=20261127):
    vids = sorted(ours_by_vid.keys())
    diffs = np.array([ours_by_vid[v] - ref_by_vid[v] for v in vids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return float(diffs.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))], int((diffs > 1e-6).sum()), int((diffs < -1e-6).sum())


def external_vlm_loader(vlm_json_path: Path):
    vlm_all = json.loads(vlm_json_path.read_text()) if vlm_json_path and vlm_json_path.exists() else {}

    def _loader(seq):
        if seq in vlm_all:
            rec = vlm_all[seq]
            modes = rec.get("modes", {})
            raw = rec.get("raw")
            if raw is None:
                raw = {k: (v if modes.get(k) not in ("none", "hold") else None) for k, v in rec["pred"].items()}
            return raw, rec["pred"], vlm_json_path.name
        ext_p = EXP25D / "outputs" / "switch_1125" / "external_vlm" / seq / "affine_occlusion_full_pool512.json"
        if ext_p.exists():
            d = json.loads(ext_p.read_text())
            raw = {k: (v if d["modes"].get(k) != "none" else None) for k, v in d["pred"].items()}
            return raw, d["pred"], "external_affine512"
        return {}, {}, "none"

    return _loader


def eval_endovis_formal(adapter_tag, units, loader):
    import opt2_silent_drift_arbiter as opt2_mod

    dam_all = json.loads(Path(RESULTS, "engine_dam4sam_endovis.json").read_text())
    sam_all = json.loads(Path(RESULTS, "engine_samurai_endovis.json").read_text())
    dino_videos = {v: np.load(DINO_TEST_DIR / f"ev_full_v{v}.npy", mmap_mode="r") for v in sorted({u["meta"]["video"] for u in units})}

    old_loader = opt2_mod.load_vlm_proposal_stream
    opt2_mod.load_vlm_proposal_stream = loader
    try:
        configs = [
            ("dam4sam_opt2", SilentDriftHybridTracker("dam4sam_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True)),
            ("samurai_opt2", SilentDriftHybridTracker("samurai_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True)),
            ("duo_feat_no_vlm", SilentDriftHybridTracker("duo_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=False)),
            ("duo_vlm_input_muted", SilentDriftHybridTracker("duo_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True)),
            ("duo_opt2_full", SilentDriftHybridTracker("duo_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True)),
        ]
        out_by_cfg = {c: {} for c, _ in configs}
        for u in units:
            seq = u["seq"]
            vid = u["meta"]["video"]
            adir = ASSET_DIR / seq
            im0 = cv2.imread(str(adir / "source.png"))
            mask0 = (cv2.imread(str(adir / "mask.png"), 0) > 0).astype(np.uint8)
            i0_npz = np.load(adir / "i0_cache.npz")
            dist_boxes = [tuple(float(v) for v in row) for row in i0_npz["dist_boxes"]]
            raw, _, verified_source = loader(seq)
            first_image = next(u["source"].frames(u["init_frame"], u["init_frame"]))[1]
            if not np.array_equal(im0, first_image):
                raise ValueError(f"initialization RGB mismatch for {seq}")
            for cname, tracker in configs:
                muted = cname == "duo_vlm_input_muted"
                opt2_mod.load_vlm_proposal_stream = (lambda seq: ({}, {}, "muted_input")) if muted else loader
                rec = tracker.run_unit(u, im0, mask0, dist_boxes, dino_videos[vid], dam_all[seq], sam_all[seq])
                available = raw if tracker.use_vlm and not muted else {}
                if available and rec["vlm_source"] != verified_source:
                    raise ValueError(seq)
                triggered = [f for f,mode in rec["decisions"].items() if mode not in
                             {"engine_conf","duo_agree","only_dam","only_sam"}]
                assert len(triggered) == sum(rec[k] for k in ("sentinel_triggers","loss_triggers","disagree_triggers"))
                rec["trigger_nonempty_vlm"] = sum(available.get(f) is not None for f in triggered)
                rec["trigger_stable_vlm"] = sum(available.get(f) is not None and available.get(str(int(f)-1)) is not None and
                                                iou(available[f],available[str(int(f)-1)]) >= .40 for f in triggered)
                assert rec["vlm_overrides"] == sum(m.startswith(("vlm_","arb_vlm_")) for m in rec["decisions"].values())
                out_by_cfg[cname][seq] = rec
            print(adapter_tag,seq,flush=True)
    finally:
        opt2_mod.load_vlm_proposal_stream = old_loader

    # Load archived formal baselines on the exact same 22 units
    sub_full_fn = (
        "v2_endovis_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_instrument.json"
        if adapter_tag == "shared"
        else "v2_endovis_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_cv_instrument.json"
    )
    sub_duo_fn = (
        "v2_endovis_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Eduo_instrument.json"
        if adapter_tag == "shared"
        else "v2_endovis_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Eduo_cv_instrument.json"
    )
    baselines = {
        "dam4sam_engine_alone": json.loads(Path(RESULTS, "v2_endovis_tissue_ALL_sam2only_pk_Edam4sam_instrument.json").read_text()),
        "submitted_full_tracker": json.loads(Path(RESULTS, sub_full_fn).read_text()),
        "samurai_baseline": json.loads(Path(RESULTS, "deep2_endovis.json").read_text())["samurai"],
        "sam2l_baseline": json.loads(Path(RESULTS, "v2_endovis_tissue_ALL_sam2only_pk_L_instrument.json").read_text()),
        "duo_score_baseline": json.loads(Path(RESULTS, "v2_endovis_tissue_ALL_sam2only_pk_Eduos_instrument.json").read_text()),
        "duo_old_vlm_baseline": json.loads(Path(RESULTS, sub_duo_fn).read_text()),
    }

    def summarize_arm(per_seq_dict, is_opt2=False):
        seen_u = [u for u in units if u["meta"]["seen_video"]]
        unseen_u = [u for u in units if not u["meta"]["seen_video"]]
        by_vid = {}
        for u in units:
            by_vid.setdefault(u["meta"]["video"], []).append(per_seq_dict[u["seq"]]["iou"])
        vid_means = {v: float(np.mean(vals)) for v, vals in by_vid.items()}
        offs = [
            per_seq_dict[u["seq"]]["off"]
            if is_opt2
            else sum(1 for x in per_seq_dict[u["seq"]]["per_frame_iou"] if x < 0.1)
            for u in units
        ]
        res = {
            "seen_20_iou": float(np.mean([per_seq_dict[u["seq"]]["iou"] for u in seen_u])),
            "unseen_2_iou": float(np.mean([per_seq_dict[u["seq"]]["iou"] for u in unseen_u])),
            "all_22_inst_iou": float(np.mean([per_seq_dict[u["seq"]]["iou"] for u in units])),
            "video_9_mean_iou": float(np.mean(list(vid_means.values()))),
            "off_frames_of_1944": int(sum(offs)),
            "off_rate": float(sum(offs) / 1944.0),
            "_vid_means": vid_means,
        }
        if is_opt2:
            for k in ("sentinel_triggers","loss_triggers","disagree_triggers","trigger_nonempty_vlm","trigger_stable_vlm"):
                res[k] = sum(per_seq_dict[u["seq"]][k] for u in units)
            res["vlm_overrides"] = int(sum(per_seq_dict[u["seq"]]["vlm_overrides"] for u in units))
            res["absent_frames_mask_gap"] = int(sum(per_seq_dict[u["seq"]]["absent_frames"] for u in units))
            res["absent_fp_hold"] = int(sum(per_seq_dict[u["seq"]]["absent_fp_hold"] for u in units))
            res["absent_fp_abst"] = int(sum(per_seq_dict[u["seq"]]["absent_fp_abst"] for u in units))
            res["mean_arbiter_ms_per_frame"] = float(np.mean([per_seq_dict[u["seq"]]["arbiter_ms_per_frame"] for u in units]))
        return res

    summary = {}
    for bname, bdict in baselines.items():
        summary[bname] = summarize_arm(bdict, is_opt2=False)
    for cname, cdict in out_by_cfg.items():
        summary[cname] = summarize_arm(cdict, is_opt2=True)
        save_json(OUT / f"{cname}_endovis_formal_{adapter_tag}.json", cdict)

    # Compute paired 9-video diffs & 95% bootstrap CIs for dam4sam_opt2 and duo_opt2_full
    for cand in ("dam4sam_opt2", "duo_opt2_full"):
        v_cand = summary[cand]["_vid_means"]
        summary[cand]["paired_vs_dam4sam_9vid"] = dict(
            zip(("diff", "ci95", "wins", "losses"), bootstrap_video_ci(v_cand, summary["dam4sam_engine_alone"]["_vid_means"]))
        )
        summary[cand]["paired_vs_submitted_full_9vid"] = dict(
            zip(("diff", "ci95", "wins", "losses"), bootstrap_video_ci(v_cand, summary["submitted_full_tracker"]["_vid_means"]))
        )
        summary[cand]["paired_vs_samurai_9vid"] = dict(
            zip(("diff", "ci95", "wins", "losses"), bootstrap_video_ci(v_cand, summary["samurai_baseline"]["_vid_means"]))
        )

    for control in ("duo_score_baseline","duo_feat_no_vlm","duo_vlm_input_muted"):
        summary["duo_opt2_full"]["paired_vs_"+control] = dict(
            zip(("diff","ci95","wins","losses"), bootstrap_video_ci(
                summary["duo_opt2_full"]["_vid_means"],summary[control]["_vid_means"])))
    full, muted = out_by_cfg["duo_opt2_full"], out_by_cfg["duo_vlm_input_muted"]
    paired = Counter()
    for u in units:
        s = u["seq"]
        for t,a,b in zip(u["eval_frames"],full[s]["per_frame_iou"],muted[s]["per_frame_iou"],strict=True):
            paired["different_scored_boxes"] += full[s]["pred"][str(t)] != muted[s]["pred"][str(t)]
            paired["saved_off"] += a >= .1 > b
            paired["added_off"] += b >= .1 > a
    summary["duo_opt2_full"]["paired_scored_vs_muted"] = paired
    for v in summary.values():
        v["by_video_iou"] = v.pop("_vid_means")
    return summary


def eval_switch9_and_trackves60():
    import opt2_silent_drift_arbiter as opt2_mod

    # 1. Unseen External EndoVis Video 9 (`switch9`)
    v9_units = sw9.units()
    dam9 = json.loads(Path(RESULTS, "engine_dam4sam_switch9.json").read_text())
    sam9 = json.loads(Path(RESULTS, "engine_samurai_switch9.json").read_text())
    dino9 = np.load(DINO_TEST_DIR / "ev_full_v9.npy", mmap_mode="r")

    old_loader = opt2_mod.load_vlm_proposal_stream
    opt2_mod.load_vlm_proposal_stream = external_vlm_loader(Path("nonexistent"))
    try:
        tr_dam = SilentDriftHybridTracker("dam4sam_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True)
        tr_duo = SilentDriftHybridTracker("duo_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True)
        v9_dam_opt2, v9_duo_opt2, v9_dam_base, v9_sam_base = [], [], [], []
        for u in v9_units:
            seq = u["seq"]
            adir = ASSET_DIR / seq
            im0 = cv2.imread(str(adir / "source.png"))
            mask0 = (cv2.imread(str(adir / "mask.png"), 0) > 0).astype(np.uint8)
            dist_boxes = [tuple(float(v) for v in row) for row in np.load(adir / "i0_cache.npz")["dist_boxes"]]
            v9_dam_opt2.append(tr_dam.run_unit(u, im0, mask0, dist_boxes, dino9, dam9[seq], sam9[seq]))
            v9_duo_opt2.append(tr_duo.run_unit(u, im0, mask0, dist_boxes, dino9, dam9[seq], sam9[seq]))

            # Raw engine hold-last IoUs on switch9
            for eng_rec, dst in ((dam9[seq], v9_dam_base), (sam9[seq], v9_sam_base)):
                last = tuple(float(v) for v in u["init_box"])
                p_map = {}
                for f in range(u["init_frame"] + 1, u["last_frame"] + 1):
                    b = eng_rec["box"].get(str(f))
                    s = eng_rec["score"].get(str(f))
                    if b is not None and not (s is not None and s < 0):
                        last = tuple(float(v) for v in b)
                    p_map[f] = last
                vals = [float(iou(p_map[f], u["gt"][f])) for f in u["eval_frames"]]
                dst.append({"seq": seq, "iou": float(np.mean(vals)), "off": int(sum(x < 0.1 for x in vals))})
    finally:
        opt2_mod.load_vlm_proposal_stream = old_loader

    switch9_summary = {
        "n_units": len(v9_units),
        "dam4sam_alone_iou": float(np.mean([r["iou"] for r in v9_dam_base])),
        "dam4sam_alone_off": int(sum(r["off"] for r in v9_dam_base)),
        "samurai_alone_iou": float(np.mean([r["iou"] for r in v9_sam_base])),
        "samurai_alone_off": int(sum(r["off"] for r in v9_sam_base)),
        "dam4sam_opt2_iou": float(np.mean([r["iou"] for r in v9_dam_opt2])),
        "dam4sam_opt2_off": int(sum(r["off"] for r in v9_dam_opt2)),
        "duo_opt2_full_iou": float(np.mean([r["iou"] for r in v9_duo_opt2])),
        "duo_opt2_full_off": int(sum(r["off"] for r in v9_duo_opt2)),
    }

    # 2. Held-Out TrackVes-60 (8 sequences, 4-fold CV)
    tv60_units = get_units("trackves60")
    tv20_units = {u["seq"]: u for u in get_units("trackves20")}
    dam_tv = json.loads(Path(RESULTS, "engine_dam4sam_trackves60.json").read_text())
    sam_tv = json.loads(Path(RESULTS, "engine_samurai_trackves60.json").read_text())
    sub_tv = json.loads(Path(RESULTS, "v2_trackves60_fold_ShyA0_sr3_672_s48_t30_pk_Edam4sam_tissue.json").read_text())

    old_loader = opt2_mod.load_vlm_proposal_stream
    opt2_mod.load_vlm_proposal_stream = external_vlm_loader(
        Path(RESULTS, "v2_trackves60_fold_Ssr3_672_s48_t30_tissue.json")
    )
    try:
        tr_tv_dam = SilentDriftHybridTracker("dam4sam_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True)
        tr_tv_duo = SilentDriftHybridTracker("duo_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True)
        tv_dam60, tv_duo60, tv_dam20, tv_duo20 = [], [], [], []
        for u in tv60_units:
            seq = u["seq"]
            im0 = next(u["source"].frames(u["init_frame"], u["init_frame"]))[1]
            x, y, w, h = [int(round(v)) for v in u["init_box"]]
            m0 = np.zeros(im0.shape[:2], dtype=np.uint8)
            m0[max(0, y):min(im0.shape[0], y + h), max(0, x):min(im0.shape[1], x + w)] = 1
            r_d = tr_tv_dam.run_unit(u, im0, m0, [], None, dam_tv[seq], sam_tv[seq])
            r_u = tr_tv_duo.run_unit(u, im0, m0, [], None, dam_tv[seq], sam_tv[seq])
            tv_dam60.append(r_d["iou"])
            tv_duo60.append(r_u["iou"])
            f20 = tv20_units[seq]["eval_frames"]
            tv_dam20.append(float(np.mean([iou(tuple(r_d["pred"][str(f)]), u["gt"][f]) for f in f20])))
            tv_duo20.append(float(np.mean([iou(tuple(r_u["pred"][str(f)]), u["gt"][f]) for f in f20])))
    finally:
        opt2_mod.load_vlm_proposal_stream = old_loader

    trackves_summary = {
        "submitted_full_tv20": 0.862,
        "submitted_full_tv60": float(np.mean([sub_tv[u["seq"]]["iou"] for u in tv60_units])),
        "dam4sam_opt2_tv20": float(np.mean(tv_dam20)),
        "dam4sam_opt2_tv60": float(np.mean(tv_dam60)),
        "duo_opt2_full_tv20": float(np.mean(tv_duo20)),
        "duo_opt2_full_tv60": float(np.mean(tv_duo60)),
    }

    # 3. External Cholec80-Boxes (5 surgeries, 95 scored images)
    ch_units = get_units("cholec80_frozen")
    dam_ch = json.loads(Path(RESULTS, "engine_dam4sam_cholec80_frozen.json").read_text())
    tr_ch = SilentDriftHybridTracker("dam4sam_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=False)
    ch_ious = []
    for u in ch_units:
        seq = u["seq"]
        im0 = next(u["source"].frames(u["init_frame"], u["init_frame"]))[1]
        x, y, w, h = [int(round(v)) for v in u["init_box"]]
        m0 = np.zeros(im0.shape[:2], dtype=np.uint8)
        m0[max(0, y):min(im0.shape[0], y + h), max(0, x):min(im0.shape[1], x + w)] = 1
        ch_ious.append(tr_ch.run_unit(u, im0, m0, [], None, dam_ch[seq], None)["iou"])

    cholec_summary = {
        "n_surgeries": len(ch_units),
        "submitted_full_iou": 0.5494,
        "dam4sam_opt2_iou": float(np.mean(ch_ious)),
    }

    return switch9_summary, trackves_summary, cholec_summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from threadpoolctl import threadpool_limits
    units = get_units("endovis")
    tags = ("shared","video_cv")
    loaders = {tag:build_formal_loader(units,tag) for tag in tags}
    assert len(units)==22 and sum(len(u["eval_frames"]) for u in units)==1944
    for loader in loaders.values():
        for u in units:
            raw,pred,src=loader(u["seq"])
            expected=set(range(u["init_frame"]+1,u["last_frame"]+1))
            assert {int(i) for i in raw}==expected and {int(i) for i in pred}==expected
    cv2.setNumThreads(2)
    with threadpool_limits(limits=2):
        for tag in tags:
            save_json(OUT / f"summary_{tag}.json",eval_endovis_formal(tag,units,loaders[tag]))
    print("Verified EndoVis evaluation complete",flush=True)


if __name__ == "__main__":
    main()
