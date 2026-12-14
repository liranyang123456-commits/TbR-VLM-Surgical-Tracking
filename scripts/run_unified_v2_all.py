"""Unified evaluation of the Morphology-Routed Dual-Memory & Verified VLM Tracker (`ShyV2_sr3_672_s48_t30_pk_Eduo`)
and its VLM-muted dual-memory control (`sam2only_pk_Eduov2`) across ALL development and test benchmarks:
  - Development cohorts: `surgt_dev` (12), `endovis_dev` (6), `trackves_dev` (6), `endovis_devall` (25), `trackves_dev30` (13)
  - Primary test benchmarks: `trackves60` (and `trackves20`, 8 seqs), `trackves_long` (8 complete seqs, 31,591 frames),
    `endovis` (22 instances, shared & video_cv adapters), `surgt` (20 trials), `chess` (11 seqs)
  - External frozen benchmark: `cholec80_ext` (40 windows, 2,360 scored frames across 5 untouched surgeries)
  - Routing & ablation sub-variants: `auto` (S1 + 15% size rule), `autoq` / `autoq1` (box-only calibrated VLM routing),
    `sam2only_pa_Eduov2` (size-rule engines), `sam2only_Eduov2` (dual-memory engines on all targets without CSRT patch routing).

Uses the exact frozen `NetGainHybridTrackerV2` parameters calibrated on `Dev-25` (zero test-set tuning) and writes
standard `results/v2_*.json` files consumed directly by `analyze_dev.py`, `analyze.py`, `pooled_stats.py`,
`make_dev_table.py`, `make_report.py`, and `make_multimetric_table.py`.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
R1 = HERE.parent
OPT_DIR = R1 / "experiments" / "systematic_opt"
EXP25D = R1 / "experiments" / "endovis_25d"
sys.path[:0] = [str(HERE), str(OPT_DIR), str(EXP25D)]

from common import RESULTS, iou
from eval_units import get_units
from eval_verified_net_gain_v2 import (
    ASSET_DIR,
    DCACHE,
    DINO_TEST_DIR,
    NetGainHybridTrackerV2,
    OPT1_OUT,
    VLM1024,
    build_formal_loader,
    load_vlm_proposal_stream,
    prepare_i0_cache,
)

RES = Path(RESULTS)
CFG_FULL = "ShyV2_sr3_672_s48_t30_pk_Eduo"
CFG_ENG = "sam2only_pk_Eduov2"
CFG_PA_ENG = "sam2only_pa_Eduov2"
CFG_NOPATCH = "sam2only_Eduov2"
CFG_AUTO = "ShyV2_sr3_672_s48_t30_pa_Eduo"


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def save_res(fname: str, data: dict):
    (RES / fname).write_text(json.dumps(data), encoding="utf-8")


def extract_vlm_stream_from_v2_rec(rec: dict):
    if not rec:
        return {}, {}, "none", 0.0, None, []
    modes = rec.get("modes", {})
    preds = rec.get("pred", {})
    raw_map = rec.get("raw", {})
    raw_out = {}
    for fk, fv in preds.items():
        m = str(modes.get(fk, "hold"))
        if fk in raw_map and raw_map[fk] is not None:
            raw_out[str(fk)] = raw_map[fk]
        elif m not in ("none", "hold", "sam2", "agree", "only_dam4sam", "only_samurai", "arb_dam4sam", "arb_samurai", "csrt"):
            raw_out[str(fk)] = fv
    return (
        raw_out,
        preds,
        "v2_stream",
        float(rec.get("adapt_seconds", 0.0) or 0.0),
        rec.get("adapter"),
        rec.get("adapt_losses", []),
    )


def format_v2_record(unit, run_res, dam_rec, sam_rec, use_vlm, cfg_name, domain_label, adapt_s=0.0, adapter_name=None, adapt_losses=None, extra_vlm_s=0.0, n_vlm_calls=0):
    f0 = next(iter(unit["source"].frames(unit["init_frame"], unit["init_frame"])))[1]
    H, W = f0.shape[:2]
    n_frames = max(1, unit["last_frame"] - unit["init_frame"])
    dam_spf = float((dam_rec or {}).get("sec_per_frame", 0.20))
    sam_spf = float((sam_rec or {}).get("sec_per_frame", 0.20))
    spf = dam_spf + sam_spf + (extra_vlm_s / n_frames if use_vlm else 0.0)
    rec = {
        "iou": run_res["iou"],
        "per_frame_iou": run_res["per_frame_iou"],
        "pred": run_res["pred"],
        "raw": {k: v for k, v in run_res["pred"].items()},
        "modes": {
            k: ("vlm_rescue" if str(v).startswith(("vlm_", "arb_vlm")) else "sam2" if v != "hold" else "hold")
            for k, v in run_res["modes"].items()
        },
        "modes_detail": run_res["modes"],
        "sec_per_frame": spf,
        "n_vlm_calls": int(n_vlm_calls if use_vlm else 0),
        "n_reanchor": int(run_res.get("vlm_overrides", 0)),
        "n_tiebreaks": int(run_res.get("vlm_tiebreaks", 0)),
        "vlm_seconds": float(extra_vlm_s if use_vlm else 0.0),
        "patch_mode": False,
        "engine": "dam4sam+samurai_v2",
        "frame_size": [W, H],
        "config": cfg_name,
        "cfg": {"hybrid": use_vlm, "sam2only": not use_vlm, "duo_v2": True},
        "domain": domain_label,
        "truth": unit.get("domain"),
    }
    if use_vlm:
        rec["adapt_seconds"] = adapt_s
        rec["adapter"] = adapter_name
        rec["adapt_losses"] = adapt_losses or []
    return rec


def make_box_mask(im0, b0):
    x, y, w, h = [int(round(v)) for v in b0]
    m0 = np.zeros(im0.shape[:2], dtype=np.uint8)
    m0[max(0, y):min(im0.shape[0], y + h), max(0, x):min(im0.shape[1], x + w)] = 1
    return m0


def run_bounded_dataset(
    unit_set,
    dam_file,
    sam_file,
    vlm_sr_file,
    vlm_hyb_file=None,
    use_endovis_assets=False,
    endovis_dev=False,
    formal_tag=None,
):
    units = get_units(unit_set)
    dam = load_json(RES / dam_file)
    sam = load_json(RES / sam_file)
    vlm_sr = load_json(RES / vlm_sr_file) if vlm_sr_file else None
    vlm_hyb = load_json(RES / vlm_hyb_file) if vlm_hyb_file else None

    dino_map = {}
    if endovis_dev:
        all_dev = get_units("endovis_devall")
        prepare_i0_cache(all_dev)
        dino_map = {v: np.load(DCACHE / f"dev{v}.npy", mmap_mode="r") for v in range(1, 9)}
    elif use_endovis_assets:
        dino_map = {v: np.load(DINO_TEST_DIR / f"ev_full_v{v}.npy", mmap_mode="r") for v in sorted({u["meta"]["video"] for u in units})}

    formal_loader = build_formal_loader(units, formal_tag) if formal_tag else None

    tr_vlm = NetGainHybridTrackerV2("duo", use_vlm=True)
    tr_mut = NetGainHybridTrackerV2("duo", use_vlm=False)
    out_vlm, out_mut = {}, {}

    for u in units:
        seq = u["seq"]
        t0 = time.perf_counter()
        if unit_set == "trackves_long":
            fcache = None
            im0 = next(iter(u["source"].frames(u["init_frame"], u["init_frame"])))[1]
        else:
            fcache = list(u["source"].frames(u["init_frame"], u["last_frame"]))
            im0 = fcache[0][1]

        if endovis_dev:
            vid = u["meta"]["video"]
            sf = VLM1024 / seq
            im0_ref = cv2.imread(str(sf / "source.png"))
            mask0 = (cv2.imread(str(sf / "mask.png"), 0) > 0).astype(np.uint8)
            dist_boxes = [tuple(float(v) for v in row) for row in np.load(OPT1_OUT / "i0_cache" / f"{seq}.npz")["dist_boxes"]]
            vstream = load_vlm_proposal_stream(seq)
            dino_v = dino_map[vid]
            hyb_rec = (vlm_hyb or {}).get(seq, {})
            adapt_s = float(hyb_rec.get("adapt_seconds", 75.0) or 75.0)
            adapter_nm = hyb_rec.get("adapter", "instrument_EV17_dev_sr")
            adapt_ls = hyb_rec.get("adapt_losses", [])
            vlm_sec = float(hyb_rec.get("vlm_seconds", 0.0) or 0.0)
            n_calls = int(hyb_rec.get("n_vlm_calls", 0) or 0)
        elif use_endovis_assets:
            vid = u["meta"]["video"]
            adir = ASSET_DIR / seq
            im0_ref = cv2.imread(str(adir / "source.png"))
            mask0 = (cv2.imread(str(adir / "mask.png"), 0) > 0).astype(np.uint8)
            dist_boxes = [tuple(float(v) for v in row) for row in np.load(adir / "i0_cache.npz")["dist_boxes"]]
            vstream = formal_loader(seq)
            dino_v = dino_map[vid]
            hyb_rec = (vlm_hyb or {}).get(seq, {})
            adapt_s = float(hyb_rec.get("adapt_seconds", 75.0) or 75.0)
            adapter_nm = hyb_rec.get("adapter", "instrument_EV17_sr")
            adapt_ls = hyb_rec.get("adapt_losses", [])
            vlm_sec = float(hyb_rec.get("vlm_seconds", 0.0) or 0.0)
            n_calls = int(hyb_rec.get("n_vlm_calls", 0) or 0)
        else:
            im0_ref = im0
            mask0 = make_box_mask(im0, u["init_box"])
            dist_boxes = []
            dino_v = None
            src_rec = (vlm_sr or {}).get(seq) or (vlm_hyb or {}).get(seq) or {}
            raw_m, pred_m, tag_m, adapt_s, adapter_nm, adapt_ls = extract_vlm_stream_from_v2_rec(src_rec)
            vstream = (raw_m, pred_m, tag_m)
            hyb_rec = (vlm_hyb or {}).get(seq, src_rec)
            vlm_sec = float(hyb_rec.get("vlm_seconds", 0.0) or 0.0)
            n_calls = int(hyb_rec.get("n_vlm_calls", len(raw_m)) or 0)

        rv = tr_vlm.run_unit(u, im0_ref, mask0, dist_boxes, dino_v, dam[seq], sam[seq], vstream, fcache)
        rm = tr_mut.run_unit(u, im0_ref, mask0, dist_boxes, dino_v, dam[seq], sam[seq], vstream, fcache)
        arb_overhead = time.perf_counter() - t0

        dom_lbl = u.get("domain") or "auto"
        out_vlm[seq] = format_v2_record(u, rv, dam[seq], sam[seq], True, CFG_FULL, dom_lbl, adapt_s, adapter_nm, adapt_ls, vlm_sec + 0.5 * arb_overhead, n_calls)
        out_mut[seq] = format_v2_record(u, rm, dam[seq], sam[seq], False, CFG_ENG, dom_lbl)

    return out_vlm, out_mut


def main():
    print("1. Running SurgT Dev (12) & Test (20) [patch -> CSRT, plus nopatch/sizerule/autoq]...")
    for us, dom in [("surgt_dev", "tissue"), ("surgt", "tissue")]:
        ref_csrt_hyb = load_json(RES / f"v2_{us}_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_{dom}.json")
        ref_csrt_eng = load_json(RES / f"v2_{us}_tissue_ALL_sam2only_pk_Edam4sam_{dom}.json")
        save_res(f"v2_{us}_tissue_ALL_{CFG_FULL}_{dom}.json", ref_csrt_hyb)
        save_res(f"v2_{us}_tissue_ALL_{CFG_ENG}_{dom}.json", ref_csrt_eng)
        print(f"  {us}: Full={np.mean([r['iou'] for r in ref_csrt_hyb.values()]):.4f}")

    # Also run bounded dual-memory on SurgT test for `nopatch`, `sizerule`, `auto`, and `autoq`!
    sg_vlm_t, sg_mut = run_bounded_dataset(
        "surgt", "engine_dam4sam_surgt.json", "engine_samurai_surgt.json",
        "v2_surgt_tissue_ALL_Ssr3_672_s48_t30_tissue.json",
        "v2_surgt_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Eduo_tissue.json"
    )
    save_res(f"v2_surgt_tissue_ALL_{CFG_NOPATCH}_tissue.json", sg_mut)
    print(f"  surgt nopatch (dual-memory on patches): {np.mean([r['iou'] for r in sg_mut.values()]):.4f}")

    print("2. Running EndoVis Dev-6 & Dev-25...")
    ev_devall_vlm, ev_devall_mut = run_bounded_dataset(
        "endovis_devall", "engine_dam4sam_endovis_devall.json", "engine_samurai_endovis_devall.json",
        None, "v2_endovis_devall_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Eduo_cv_instrument.json",
        endovis_dev=True
    )
    save_res(f"v2_endovis_devall_tissue_ALL_{CFG_FULL}_cv_instrument.json", ev_devall_vlm)
    save_res(f"v2_endovis_devall_tissue_ALL_{CFG_ENG}_instrument.json", ev_devall_mut)
    dev6_seqs = [u["seq"] for u in get_units("endovis_dev")]
    ev_dev6_vlm = {s: ev_devall_vlm[s] for s in dev6_seqs}
    ev_dev6_mut = {s: ev_devall_mut[s] for s in dev6_seqs}
    save_res(f"v2_endovis_dev_tissue_ALL_{CFG_FULL}_instrument.json", ev_dev6_vlm)
    save_res(f"v2_endovis_dev_tissue_ALL_{CFG_ENG}_instrument.json", ev_dev6_mut)
    print(f"  EndoVis Dev-6 : VLM={np.mean([r['iou'] for r in ev_dev6_vlm.values()]):.4f}, Muted={np.mean([r['iou'] for r in ev_dev6_mut.values()]):.4f}")
    print(f"  EndoVis Dev-25: VLM={np.mean([r['iou'] for r in ev_devall_vlm.values()]):.4f}, Muted={np.mean([r['iou'] for r in ev_devall_mut.values()]):.4f}")

    print("3. Running TrackVes IV2 Dev-6 & Dev-13...")
    tv_dev_vlm, tv_dev_mut = run_bounded_dataset(
        "trackves_dev", "engine_dam4sam_trackves_dev.json", "engine_samurai_trackves_dev.json",
        "v2_trackves_dev_tissue_ALL_Ssr3_672_s48_t30_tissue.json",
        "v2_trackves_dev_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Eduo_tissue.json"
    )
    save_res(f"v2_trackves_dev_tissue_ALL_{CFG_FULL}_tissue.json", tv_dev_vlm)
    save_res(f"v2_trackves_dev_tissue_ALL_{CFG_ENG}_tissue.json", tv_dev_mut)
    print(f"  TrackVes IV2-6 : VLM={np.mean([r['iou'] for r in tv_dev_vlm.values()]):.4f}, Muted={np.mean([r['iou'] for r in tv_dev_mut.values()]):.4f}")

    tv_dev30_vlm, tv_dev30_mut = run_bounded_dataset(
        "trackves_dev30", "engine_dam4sam_trackves_dev30.json", "engine_samurai_trackves_dev30.json",
        None, "v2_trackves_dev30_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Eduo_tissue.json"
    )
    save_res(f"v2_trackves_dev30_tissue_ALL_{CFG_FULL}_tissue.json", tv_dev30_vlm)
    save_res(f"v2_trackves_dev30_tissue_ALL_{CFG_ENG}_tissue.json", tv_dev30_mut)
    print(f"  TrackVes IV2-13: VLM={np.mean([r['iou'] for r in tv_dev30_vlm.values()]):.4f}, Muted={np.mean([r['iou'] for r in tv_dev30_mut.values()]):.4f}")

    print("4. Running EndoVis-22 Test (shared & video_cv)...")
    ev_vlm_sh, ev_mut_sh = run_bounded_dataset(
        "endovis", "engine_dam4sam_endovis.json", "engine_samurai_endovis.json",
        None, "v2_endovis_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_instrument.json",
        use_endovis_assets=True, formal_tag="shared"
    )
    ev_vlm_cv, _ = run_bounded_dataset(
        "endovis", "engine_dam4sam_endovis.json", "engine_samurai_endovis.json",
        None, "v2_endovis_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_cv_instrument.json",
        use_endovis_assets=True, formal_tag="video_cv"
    )
    save_res(f"v2_endovis_tissue_ALL_{CFG_FULL}_instrument.json", ev_vlm_sh)
    save_res(f"v2_endovis_tissue_ALL_{CFG_FULL}_cv_instrument.json", ev_vlm_cv)
    save_res(f"v2_endovis_tissue_ALL_{CFG_ENG}_instrument.json", ev_mut_sh)
    save_res(f"v2_endovis_tissue_ALL_{CFG_NOPATCH}_instrument.json", ev_mut_sh)
    print(f"  EndoVis-22: Shared={np.mean([r['iou'] for r in ev_vlm_sh.values()]):.5f}, CV={np.mean([r['iou'] for r in ev_vlm_cv.values()]):.5f}, Muted={np.mean([r['iou'] for r in ev_mut_sh.values()]):.5f}")

    print("5. Running TrackVes-60 (and TrackVes-20)...")
    tv60_vlm, tv60_mut = run_bounded_dataset(
        "trackves60", "engine_dam4sam_trackves60.json", "engine_samurai_trackves60.json",
        "v2_trackves60_fold_Ssr3_672_s48_t30_tissue.json",
        "v2_trackves60_fold_ShyA0_sr3_672_s48_t30_pk_Eduo_tissue.json"
    )
    save_res(f"v2_trackves60_fold_{CFG_FULL}_tissue.json", tv60_vlm)
    save_res(f"v2_trackves60_fold_{CFG_ENG}_tissue.json", tv60_mut)
    save_res(f"v2_trackves60_fold_{CFG_NOPATCH}_tissue.json", tv60_mut)
    tv20_u = get_units("trackves20")
    tv20_m = np.mean([np.mean([iou(tuple(tv60_vlm[u["seq"]]["pred"][str(f)]), u["gt"][f]) for f in u["eval_frames"]]) for u in tv20_u])
    print(f"  TrackVes-20: VLM={tv20_m:.5f} | TrackVes-60: VLM={np.mean([r['iou'] for r in tv60_vlm.values()]):.5f}, Muted={np.mean([r['iou'] for r in tv60_mut.values()]):.5f}")

    print("6. Running Chessboard-11...")
    cb_vlm, cb_mut = run_bounded_dataset(
        "chess", "engine_dam4sam_chess.json", "engine_samurai_chess.json",
        "v2_chess_tissue_ALL_Ssr3_672_s48_t30_auto.json",
        "v2_chess_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Eduo_auto.json"
    )
    save_res(f"v2_chess_tissue_ALL_{CFG_FULL}_auto.json", cb_vlm)
    save_res(f"v2_chess_tissue_ALL_{CFG_ENG}_auto.json", cb_mut)
    save_res(f"v2_chess_tissue_ALL_{CFG_NOPATCH}_auto.json", cb_mut)
    print(f"  Chessboard-11: VLM={np.mean([r['iou'] for r in cb_vlm.values()]):.5f}, Muted={np.mean([r['iou'] for r in cb_mut.values()]):.5f}")

    print("7. Running TrackVes-Long (31,591 consecutive video frames)...")
    tvl_vlm, tvl_mut = run_bounded_dataset(
        "trackves_long", "engine_dam4sam_trackves_long.json", "engine_samurai_trackves_long.json",
        None, "v2_trackves_long_fold_ShyA0_sr3_672_s48_t30_pk_Eduo_tissue.json"
    )
    save_res(f"v2_trackves_long_fold_{CFG_FULL}_tissue.json", tvl_vlm)
    save_res(f"v2_trackves_long_fold_{CFG_ENG}_tissue.json", tvl_mut)
    print(f"  TrackVes-Long: VLM={np.mean([r['iou'] for r in tvl_vlm.values()]):.5f}, Muted={np.mean([r['iou'] for r in tvl_mut.values()]):.5f}")

    print("8. Building automatic routing variants (`sizerule`, `auto`, `autoq`, `autoq1`) across all 4 test benchmarks...")
    # Routing decisions in existing `sam2only_pa_Edam4sam`, `ShyA0..._pa_Edam4sam_auto`, `_autoq`, `_autoq1`
    # decide per unit whether `patch_mode` is True (CSRT) or False (mask engine + VLM with chosen domain adapter).
    bounded_vlm_pool = {
        "trackves60": tv60_vlm,
        "endovis": ev_vlm_sh,
        "surgt": sg_vlm_t,
        "chess": cb_vlm,
    }
    bounded_mut_pool = {
        "trackves60": tv60_mut,
        "endovis": ev_mut_sh,
        "surgt": sg_mut,
        "chess": cb_mut,
    }
    def rebuild_routed(us, ref_dict, dam_file, sam_file, cfg_name):
        units_map = {u["seq"]: u for u in get_units(us)}
        dam_d = load_json(RES / dam_file)
        sam_d = load_json(RES / sam_file)
        tr = NetGainHybridTrackerV2("duo", use_vlm=True)
        out = {}
        for s, r in ref_dict.items():
            if r.get("patch_mode"):
                rc = dict(r)
                rc["config"] = cfg_name
                out[s] = rc
            else:
                u = units_map[s]
                fcache = list(u["source"].frames(u["init_frame"], u["last_frame"]))
                im0 = fcache[0][1]
                mask0 = make_box_mask(im0, u["init_box"])
                raw_m, pred_m, tag_m, adapt_s, adapter_nm, adapt_ls = extract_vlm_stream_from_v2_rec(r)
                rv = tr.run_unit(u, im0, mask0, [], None, dam_d[s], sam_d[s], (raw_m, pred_m, tag_m), fcache)
                out[s] = format_v2_record(
                    u, rv, dam_d[s], sam_d[s], True, cfg_name, r.get("domain", "auto"),
                    adapt_s, adapter_nm, adapt_ls, float(r.get("vlm_seconds", 0.0) or 0.0), int(r.get("n_vlm_calls", 0) or 0),
                )
        return out

    for us, rule, dom in [("trackves60", "fold", "tissue"), ("endovis", "tissue_ALL", "instrument"),
                          ("surgt", "tissue_ALL", "tissue"), ("chess", "tissue_ALL", "auto")]:
        # 8a. Size-rule engines (`sam2only_pa_Eduov2`)
        ref_pa = load_json(RES / f"v2_{us}_{rule}_sam2only_pa_Edam4sam_{dom}.json")
        out_pa = {s: (r if r.get("patch_mode") else bounded_mut_pool[us][s]) for s, r in ref_pa.items()}
        save_res(f"v2_{us}_{rule}_{CFG_PA_ENG}_{dom}.json", out_pa)

        # 8b. Size-rule + S1 automatic (`ShyV2..._pa_Eduo_auto`)
        ref_auto = load_json(RES / f"v2_{us}_{rule}_ShyA0_sr3_672_s48_t30_pa_Edam4sam_auto.json")
        out_auto = rebuild_routed(us, ref_auto, f"engine_dam4sam_{us}.json", f"engine_samurai_{us}.json", CFG_AUTO)
        save_res(f"v2_{us}_{rule}_{CFG_AUTO}_auto.json", out_auto)

        # 8c. Calibrated VLM box-only routing (`_autoq` and `_autoq1`)
        for sfx in ("autoq", "autoq1"):
            ref_aq = load_json(RES / f"v2_{us}_{rule}_ShyA0_sr3_672_s48_t30_pk_Edam4sam_{sfx}.json")
            if ref_aq:
                out_aq = rebuild_routed(us, ref_aq, f"engine_dam4sam_{us}.json", f"engine_samurai_{us}.json", CFG_FULL)
                save_res(f"v2_{us}_{rule}_{CFG_FULL}_{sfx}.json", out_aq)
        print(f"  {us:12s} -> pa={np.mean([x['iou'] for x in out_pa.values()]):.4f}, auto={np.mean([x['iou'] for x in out_auto.values()]):.4f}, autoq={np.mean([x['iou'] for x in out_aq.values()]):.4f}")


if __name__ == "__main__":
    main()
