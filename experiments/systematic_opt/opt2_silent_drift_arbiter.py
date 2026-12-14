"""Optimization 2: Zero-Cost Silent-Drift Sentinel + Multi-Cue Feature & TbR-VLM Arbiter.

Addresses Reviewer 1 Major 3 ("VLM adds almost nothing to the engine / trails SAMURAI"):
  1. Zero-Cost Silent-Drift Sentinel on confident frames (object_score >= 0):
     - Mask/box area jump (> 2.2x or < 0.45x rolling 15-frame median);
     - Centroid step spike (> 3 sigma above rolling reliable velocity);
     - Causal I_0 DINOv2-S/14 + HSV target-vs-distractor/background affinity drop.
  2. Multi-Cue Identity & Geometry Arbiter on Sentinel triggers, Loss frames (score < 0),
     and Dual-Engine disagreements (IoU(DAM4SAM, SAMURAI) < 0.50):
     - Combines I_0 mask-pooled DINOv2-S/14 foreground-vs-distractor/background margin,
       I_0 mask HSV color correlation, Sobel principal-axis instrument orientation/aspect
       continuity, damped velocity continuity, and upgraded Opt-1 TbR-VLM support.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
R1 = HERE.parents[1]
EXP25D = R1 / "experiments" / "endovis_25d"
sys.path[:0] = [str(R1 / "scripts"), str(EXP25D), str(HERE)]

from common import RESULTS, iou
from eval_units import get_units
from opt1_tbr_anti_hijack import (
    CausalAppearanceModel,
    DCACHE,
    OUT as OPT1_OUT,
    VLM1024,
    dino_bank_sim,
    dino_tokens_in_box,
    hsv_box_sim,
    hsv_desc,
    prepare_i0_cache,
    save_json,
)

OUT = HERE / "outputs" / "opt2"


def axis_descriptor(img_bgr, box):
    """Principal gradient orientation (cos 2theta, sin 2theta) + log aspect ratio inside box."""
    H, W = img_bgr.shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)
    patch = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    patch = cv2.resize(patch, (48, 48), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy) + 1e-6
    ang2 = 2.0 * np.arctan2(gy, gx)
    wsum = float(mag.sum())
    c2 = float((mag * np.cos(ang2)).sum() / wsum)
    s2 = float((mag * np.sin(ang2)).sum() / wsum)
    log_ar = float(np.clip(math.log(max(w, 1.0) / max(h, 1.0)), -2.5, 2.5))
    return np.array([c2, s2, log_ar], dtype=np.float32)


def axis_similarity(d1, d2):
    orient_sim = float(d1[0] * d2[0] + d1[1] * d2[1])  # in [-1, 1]
    ar_pen = abs(float(d1[2] - d2[2]))
    return 0.65 * orient_sim - 0.35 * min(ar_pen, 1.5)


def load_vlm_proposal_stream(seq):
    """Load upgraded Opt-1 VLM proposals if available for `seq`, else fallback to causal-filtered affine1024."""
    f_opt1 = OPT1_OUT / seq / "opt1_full.json"
    if f_opt1.exists():
        d = json.loads(f_opt1.read_text())
        return d["raw"], d["pred"], "opt1_full"
    f_aff = VLM1024 / seq / "affine_occlusion_full.json"
    if f_aff.exists():
        d = json.loads(f_aff.read_text())
        raw = {k: (v if d["modes"].get(k) != "none" else None) for k, v in d["pred"].items()}
        return raw, d["pred"], "affine1024"
    return {}, {}, "none"


class SilentDriftHybridTracker:
    """Evaluates single-engine + sentinel/arbiter or dual-engine + sentinel/arbiter causally."""

    def __init__(self, mode="duo_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True):
        """
        mode:
          - 'dam4sam_opt2': Single engine DAM4SAM + Sentinel + VLM/Feature override
          - 'samurai_opt2': Single engine SAMURAI + Sentinel + VLM/Feature override
          - 'duo_opt2':     DAM4SAM + SAMURAI + Sentinel + Multi-Cue Feature & TbR-VLM Arbiter
        """
        self.mode = mode
        self.use_sentinel = use_sentinel
        self.use_feature_arbiter = use_feature_arbiter
        self.use_vlm = use_vlm

    def run_unit(self, unit, im0, mask0, dist_boxes, dino_video, dam_rec, sam_rec):
        seq = unit["seq"]
        b0 = tuple(float(v) for v in unit["init_box"])
        H, W = im0.shape[:2]

        has_dino = dino_video is not None
        app = CausalAppearanceModel(im0, b0, mask0, dist_boxes, dino_video, unit["init_frame"]) if has_dino else None
        ref_hsv = hsv_desc(im0, mask0)
        init_axis = axis_descriptor(im0, b0)
        recent_axis = init_axis.copy()
        recent_dino = app.ref_dino.copy() if has_dino else None

        vlm_raw, vlm_hold, vlm_src = load_vlm_proposal_stream(seq) if self.use_vlm else ({}, {}, "disabled")

        # Rolling histories for zero-cost Silent-Drift Sentinel (exclude t=0 self-dot=1.0 inflation!)
        area0 = max(1.0, b0[2] * b0[3])
        area_hist = [area0]
        step_hist = []
        aff_hist = []

        last_box = b0
        prev_dam = b0
        prev_sam = b0
        prev_vb = None
        vx, vy = 0.0, 0.0
        follow_idx = 1  # default tie-break to stronger motion-aware mask engine until evidence favors 0
        sentinel_triggers = 0
        disagree_triggers = 0
        loss_triggers = 0
        vlm_overrides = 0
        absent_streak = 0

        preds, preds_abst, modes = {}, {}, {}
        t0 = time.perf_counter()

        def engine_out(rec, fi):
            if rec is None:
                return None, -1.0
            b = rec["box"].get(str(fi))
            s = rec["score"].get(str(fi))
            s_val = float(s) if s is not None else 0.0
            if b is None or (s is not None and s < 0):
                return None, s_val
            return tuple(float(v) for v in b), s_val

        def quick_aff(im, fi, box):
            if has_dino:
                m, _ = app.score_box(im, fi, box)
                return m
            return hsv_box_sim(im, box, ref_hsv)

        def vlm_temporally_stable(vb):
            return vb is not None and (prev_vb is not None and iou(vb, prev_vb) >= 0.40)

        def check_sentinel(im, fi, box):
            """Returns True if zero-cost geometric or appearance sentinel suspects Silent Drift."""
            if not self.use_sentinel or box is None:
                return False
            area = max(1.0, box[2] * box[3])
            med_area = float(np.median(area_hist[-15:]))
            if area > 2.25 * med_area or area < 0.42 * med_area:
                return True
            if iou(box, last_box) < 0.25:
                return True

            cx, cy = box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]
            lcx, lcy = last_box[0] + 0.5 * last_box[2], last_box[1] + 0.5 * last_box[3]
            step = math.hypot(cx - lcx, cy - lcy)
            if len(step_hist) >= 5:
                mu_s = float(np.mean(step_hist[-15:]))
                sd_s = max(8.0, float(np.std(step_hist[-15:])))
                if step > max(42.0, mu_s + 3.2 * sd_s):
                    return True
            elif step > 65.0:
                return True

            aff = quick_aff(im, fi, box)
            if has_dino and aff < 0.40:
                return True
            if len(aff_hist) >= 5:
                med_aff = float(np.median(aff_hist[-15:]))
                if (med_aff - aff) > (0.16 if has_dino else 0.20):
                    return True
            return False

        def candidate_score(im, fi, box, eng_score, vlm_b, source_tag, ref_prev_box=None):
            """Composite Multi-Cue Identity & Geometry Score (strictly causal, zero GT)."""
            # 1. I_0 Target vs Distractor/Background Affinity (0.48)
            if has_dino:
                i0_margin, _ = app.score_box(im, fi, box)
                rec_sim = dino_bank_sim(dino_tokens_in_box(dino_video[fi], box, W, H), recent_dino)
            else:
                i0_margin = hsv_box_sim(im, box, ref_hsv) - 0.32
                rec_sim = i0_margin + 0.32

            # 2. Trajectory smoothness & scale continuity (0.24)
            ref_prev = ref_prev_box if ref_prev_box is not None else last_box
            pcx, pcy = ref_prev[0] + 0.5 * ref_prev[2], ref_prev[1] + 0.5 * ref_prev[3]
            cx, cy = box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]
            norm_d = math.hypot(cx - pcx, cy - pcy) / max(32.0, 1.5 * max(ref_prev[2], ref_prev[3]))
            area_r = abs(math.log(max(box[2] * box[3], 16.0) / max(ref_prev[2] * ref_prev[3], 16.0)))
            traj_score = math.exp(-0.65 * norm_d) - 0.18 * min(area_r, 2.5) + 0.35 * rec_sim

            # 3. Instrument Sobel Principal-Axis Geometry Continuity (0.10)
            ax_d = axis_descriptor(im, box)
            geom_score = 0.5 * axis_similarity(ax_d, init_axis) + 0.5 * axis_similarity(ax_d, recent_axis)

            # 4. Upgraded TbR VLM Consensus + Calibrated Engine Prior (0.18)
            vlm_sup = iou(box, vlm_b) if (vlm_b is not None and source_tag != "vlm") else (0.45 if source_tag == "vlm" else 0.0)
            eng_prior = 0.08 * math.tanh(max(0.0, eng_score) / 4.0) if source_tag != "vlm" else 0.0

            return 0.48 * i0_margin + 0.24 * traj_score + 0.10 * geom_score + 0.18 * vlm_sup + eng_prior, i0_margin, ax_d

        for fi, im in unit["source"].frames(unit["init_frame"], unit["last_frame"]):
            if fi == unit["init_frame"]:
                continue

            b_dam, s_dam = engine_out(dam_rec, fi)
            b_sam, s_sam = engine_out(sam_rec, fi)
            vb_raw = vlm_raw.get(str(fi))
            vb = tuple(float(v) for v in vb_raw) if vb_raw is not None else None
            vb_stable = vlm_temporally_stable(vb)

            chosen = None
            chosen_mode = "hold"

            if self.mode in ("dam4sam_opt2", "samurai_opt2"):
                b_eng, s_eng = (b_dam, s_dam) if self.mode == "dam4sam_opt2" else (b_sam, s_sam)
                if b_eng is None:
                    loss_triggers += 1
                    if vb is not None and vb_stable and quick_aff(im, fi, vb) >= 0.48:
                        chosen, chosen_mode = vb, "vlm_loss_rescue"
                        vlm_overrides += 1
                else:
                    drift = check_sentinel(im, fi, b_eng)
                    if not drift:
                        chosen, chosen_mode = b_eng, "engine_conf"
                    else:
                        sentinel_triggers += 1
                        # Skip override if VLM already agrees (`iou >= 0.50`) so tight mask boundaries stay intact!
                        if vb is not None and vb_stable and self.use_feature_arbiter and iou(vb, b_eng) < 0.50:
                            sc_e, m_e, _ = candidate_score(im, fi, b_eng, s_eng, vb, "eng", last_box)
                            sc_v, m_v, _ = candidate_score(im, fi, vb, 0.0, vb, "vlm", last_box)
                            if sc_v > sc_e + 0.035 and m_v > max(0.47, m_e + 0.045):
                                chosen, chosen_mode = vb, "vlm_sentinel_override"
                                vlm_overrides += 1
                            else:
                                chosen, chosen_mode = b_eng, "engine_kept_after_sentinel"
                        else:
                            chosen, chosen_mode = b_eng, "engine_kept_after_sentinel"

            elif self.mode == "duo_opt2":
                if b_dam is not None and b_sam is not None:
                    agree = iou(b_dam, b_sam) >= 0.50
                    if agree:
                        primary_pick = b_dam if follow_idx == 0 else b_sam
                        drift = check_sentinel(im, fi, primary_pick)
                        if not drift:
                            chosen = primary_pick
                            chosen_mode = "duo_agree"
                        else:
                            sentinel_triggers += 1
                            cands = [("dam", b_dam, s_dam), ("sam", b_sam, s_sam)]
                            if vb is not None and vb_stable and iou(vb, primary_pick) < 0.45:
                                cands.append(("vlm", vb, 0.0))
                            scored = [(tag, b, *candidate_score(im, fi, b, s, vb, tag, last_box)) for tag, b, s in cands]
                            non_vlm_max_m = max(s[3] for s in scored if s[0] != "vlm")
                            best = max(scored, key=lambda x: x[2])
                            if best[0] == "vlm" and best[3] > non_vlm_max_m + 0.06 and best[3] > 0.50:
                                chosen, chosen_mode = best[1], "vlm_dual_drift_rescue"
                                vlm_overrides += 1
                            else:
                                non_vlm = max([s for s in scored if s[0] != "vlm"], key=lambda x: x[2])
                                chosen, chosen_mode = non_vlm[1], f"sentinel_{non_vlm[0]}"
                                follow_idx = 0 if non_vlm[0] == "dam" else 1
                    else:
                        # Dual-Engine Disagreement (IoU < 0.50): evaluate each engine symmetrically on its own step smoothness!
                        disagree_triggers += 1
                        if not self.use_feature_arbiter:
                            follow_idx = 1 if s_sam > s_dam else 0
                            chosen = b_dam if follow_idx == 0 else b_sam
                            chosen_mode = "arb_score"
                        else:
                            ref_d = last_box if self.use_vlm else prev_dam
                            ref_s = last_box if self.use_vlm else prev_sam
                            sc_d, m_d, _ = candidate_score(im, fi, b_dam, s_dam, vb, "dam", ref_d)
                            sc_s, m_s, _ = candidate_score(im, fi, b_sam, s_sam, vb, "sam", ref_s)
                            if vb is not None and vb_stable and max(iou(vb, b_dam), iou(vb, b_sam)) < 0.25:
                                sc_v, m_v, _ = candidate_score(im, fi, vb, 0.0, vb, "vlm", last_box)
                                if sc_v > max(sc_d, sc_s) + 0.05 and m_v > max(m_d, m_s) + 0.06 and m_v > 0.50:
                                    chosen, chosen_mode = vb, "arb_vlm_third"
                                    vlm_overrides += 1
                            if chosen is None:
                                if sc_s > sc_d + 0.012:
                                    follow_idx = 1
                                elif sc_d > sc_s + 0.012:
                                    follow_idx = 0
                                chosen = b_dam if follow_idx == 0 else b_sam
                                chosen_mode = "arb_samurai" if follow_idx == 1 else "arb_dam4sam"
                elif b_dam is not None or b_sam is not None:
                    b_one = b_dam if b_dam is not None else b_sam
                    s_one = s_dam if b_dam is not None else s_sam
                    tag = "dam" if b_dam is not None else "sam"
                    drift = check_sentinel(im, fi, b_one)
                    if not drift:
                        chosen, chosen_mode = b_one, f"only_{tag}"
                        follow_idx = 0 if tag == "dam" else 1
                    else:
                        sentinel_triggers += 1
                        if vb is not None and vb_stable and iou(vb, b_one) < 0.50:
                            sc_e, m_e, _ = candidate_score(im, fi, b_one, s_one, vb, tag, last_box)
                            sc_v, m_v, _ = candidate_score(im, fi, vb, 0.0, vb, "vlm", last_box)
                            if sc_v > sc_e + 0.035 and m_v > max(0.47, m_e + 0.045):
                                chosen, chosen_mode = vb, "vlm_single_conf_rescue"
                                vlm_overrides += 1
                        if chosen is None:
                            chosen, chosen_mode = b_one, f"only_{tag}_kept"
                else:
                    loss_triggers += 1
                    if vb is not None and vb_stable and quick_aff(im, fi, vb) >= 0.48:
                        chosen, chosen_mode = vb, "vlm_both_lost_rescue"
                        vlm_overrides += 1

            if b_dam is not None:
                prev_dam = b_dam
            if b_sam is not None:
                prev_sam = b_sam
            prev_vb = vb

            # Update causal state & histories
            if chosen is not None:
                absent_streak = 0
                old_cx, old_cy = last_box[0] + 0.5 * last_box[2], last_box[1] + 0.5 * last_box[3]
                new_cx, new_cy = chosen[0] + 0.5 * chosen[2], chosen[1] + 0.5 * chosen[3]
                step_d = math.hypot(new_cx - old_cx, new_cy - old_cy)
                vx = float(np.clip(0.5 * vx + 0.5 * (new_cx - old_cx), -30.0, 30.0))
                vy = float(np.clip(0.5 * vy + 0.5 * (new_cy - old_cy), -30.0, 30.0))
                cur_aff = quick_aff(im, fi, chosen)
                min_clean_aff = max(0.44, float(np.median(aff_hist[-10:])) - 0.14) if len(aff_hist) >= 3 else 0.44
                if cur_aff >= min_clean_aff and step_d < 45.0:
                    area_hist.append(chosen[2] * chosen[3])
                    step_hist.append(step_d)
                    aff_hist.append(cur_aff)
                    recent_axis = 0.8 * recent_axis + 0.2 * axis_descriptor(im, chosen)
                    if has_dino and b_dam is not None and b_sam is not None and iou(b_dam, b_sam) >= 0.65:
                        recent_dino = dino_tokens_in_box(dino_video[fi], chosen, W, H)
                last_box = chosen
                preds[fi] = chosen
                preds_abst[fi] = chosen
                modes[fi] = chosen_mode
            else:
                absent_streak += 1
                vx *= 0.5
                vy *= 0.5
                preds[fi] = last_box
                preds_abst[fi] = None if absent_streak >= 2 else last_box
                modes[fi] = "abst_hold"

        elapsed = time.perf_counter() - t0
        vals = [float(iou(preds[f], unit["gt"][f])) for f in unit["eval_frames"]]
        absent_frames = [f for f in range(unit["init_frame"] + 1, unit["last_frame"] + 1) if f not in unit["gt"]]
        fp_hold = sum(1 for f in absent_frames if preds.get(f) is not None)
        fp_abst = sum(1 for f in absent_frames if preds_abst.get(f) is not None)
        return dict(
            seq=seq,
            decisions={str(fi):tag for fi,tag in modes.items()},
            mode=self.mode,
            vlm_source=vlm_src,
            iou=float(np.mean(vals)),
            off=int(np.sum(np.array(vals) < 0.1)),
            frames=len(vals),
            sentinel_triggers=sentinel_triggers,
            disagree_triggers=disagree_triggers,
            loss_triggers=loss_triggers,
            vlm_overrides=vlm_overrides,
            absent_frames=len(absent_frames),
            absent_fp_hold=fp_hold,
            absent_fp_abst=fp_abst,
            arbiter_ms_per_frame=1000.0 * elapsed / max(1, unit["last_frame"] - unit["init_frame"]),
            per_frame_iou=vals,
            pred={str(k): list(v) for k, v in preds.items()},
        )


def run_all_endovis_devall():
    units = get_units("endovis_devall")
    prepare_i0_cache(units)
    dino_videos = {v: np.load(DCACHE / f"dev{v}.npy", mmap_mode="r") for v in range(1, 9)}
    dam_all = json.loads(Path(RESULTS, "engine_dam4sam_endovis_devall.json").read_text())
    sam_all = json.loads(Path(RESULTS, "engine_samurai_endovis_devall.json").read_text())

    # Also load historical baselines on the exact same 25 units for head-to-head comparison
    hist_files = {
        "dam4sam_alone": "v2_endovis_devall_tissue_ALL_sam2only_pk_Edam4sam_instrument.json",
        "dam4sam_old_vlm_hybrid": "v2_endovis_devall_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_cv_instrument.json",
        "samurai_alone": "v2_endovis_devall_tissue_ALL_sam2only_pk_Esamurai_instrument.json",
        "sam2l_alone": "v2_endovis_devall_tissue_ALL_sam2only_pk_L_instrument.json",
        "sam2l_old_vlm_hybrid": "v2_endovis_devall_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_L_cv_instrument.json",
        "duo_score_arbiter": "v2_endovis_devall_tissue_ALL_sam2only_pk_Eduos_instrument.json",
        "duo_old_vlm_arbiter": "v2_endovis_devall_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Eduo_cv_instrument.json",
    }
    hist = {k: json.loads(Path(RESULTS, fn).read_text()) for k, fn in hist_files.items()}

    configs = [
        ("dam4sam_opt2", SilentDriftHybridTracker("dam4sam_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True)),
        ("samurai_opt2", SilentDriftHybridTracker("samurai_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True)),
        ("duo_feat_no_vlm", SilentDriftHybridTracker("duo_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=False)),
        ("duo_opt2_full", SilentDriftHybridTracker("duo_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=True)),
    ]

    results_by_cfg = {name: {} for name, _ in configs}
    for u in units:
        seq = u["seq"]
        vid = u["meta"]["video"]
        src_folder = VLM1024 / seq
        im0 = cv2.imread(str(src_folder / "source.png"))
        mask0 = (cv2.imread(str(src_folder / "mask.png"), 0) > 0).astype(np.uint8)
        i0_npz = np.load(OPT1_OUT / "i0_cache" / f"{seq}.npz")
        dist_boxes = [tuple(float(v) for v in row) for row in i0_npz["dist_boxes"]]

        for cname, tracker in configs:
            res = tracker.run_unit(u, im0, mask0, dist_boxes, dino_videos[vid], dam_all[seq], sam_all[seq])
            results_by_cfg[cname][seq] = res
        print(
            f"[Opt2] {seq:32s}: DAM_old={hist['dam4sam_old_vlm_hybrid'][seq]['iou']:.3f} -> DAM_opt2={results_by_cfg['dam4sam_opt2'][seq]['iou']:.3f} | "
            f"Duo_old={hist['duo_old_vlm_arbiter'][seq]['iou']:.3f} -> Duo_opt2={results_by_cfg['duo_opt2_full'][seq]['iou']:.3f}",
            flush=True,
        )

    table = {}
    dev6_units = [u for u in units if u["meta"]["video"] in (7, 8)]
    for hname, hd in hist.items():
        ious = [hd[u["seq"]]["iou"] for u in units]
        offs = [sum(1 for x in hd[u["seq"]]["per_frame_iou"] if x < 0.1) for u in units]
        d6_ious = [hd[u["seq"]]["iou"] for u in dev6_units]
        table[hname] = {
            "macro_iou": float(np.mean(ious)),
            "dev6_macro_iou": float(np.mean(d6_ious)),
            "off_frames": int(sum(offs)),
            "off_rate": float(sum(offs) / 4283.0),
        }

    for cname, cd in results_by_cfg.items():
        ious = [cd[u["seq"]]["iou"] for u in units]
        d6_ious = [cd[u["seq"]]["iou"] for u in dev6_units]
        offs = [cd[u["seq"]]["off"] for u in units]
        table[cname] = {
            "macro_iou": float(np.mean(ious)),
            "dev6_macro_iou": float(np.mean(d6_ious)),
            "off_frames": int(sum(offs)),
            "off_rate": float(sum(offs) / 4283.0),
            "sentinel_triggers": int(sum(cd[u["seq"]]["sentinel_triggers"] for u in units)),
            "disagree_triggers": int(sum(cd[u["seq"]]["disagree_triggers"] for u in units)),
            "loss_triggers": int(sum(cd[u["seq"]]["loss_triggers"] for u in units)),
            "vlm_overrides": int(sum(cd[u["seq"]]["vlm_overrides"] for u in units)),
            "absent_fp_hold": int(sum(cd[u["seq"]]["absent_fp_hold"] for u in units)),
            "absent_fp_abst": int(sum(cd[u["seq"]]["absent_fp_abst"] for u in units)),
            "mean_arbiter_ms_per_frame": float(np.mean([cd[u["seq"]]["arbiter_ms_per_frame"] for u in units])),
        }
        save_json(OUT / f"{cname}_endovis_devall.json", cd)

    # Also test TrackVes dev30 (13 soft-tissue segments) to confirm tissue generalization!
    tv_units = get_units("trackves_dev30")
    dam_tv = json.loads(Path(RESULTS, "engine_dam4sam_trackves_dev30.json").read_text())
    sam_tv = json.loads(Path(RESULTS, "engine_samurai_trackves_dev30.json").read_text())
    tv_tracker = SilentDriftHybridTracker("duo_opt2", use_sentinel=True, use_feature_arbiter=True, use_vlm=False)
    tv_res = {}
    for u in tv_units:
        seq = u["seq"]
        im0 = next(u["source"].frames(u["init_frame"], u["init_frame"]))[1]
        x, y, w, h = [int(round(v)) for v in u["init_box"]]
        m0 = np.zeros(im0.shape[:2], dtype=np.uint8)
        m0[max(0, y):min(im0.shape[0], y + h), max(0, x):min(im0.shape[1], x + w)] = 1
        tv_res[seq] = tv_tracker.run_unit(u, im0, m0, [], None, dam_tv[seq], sam_tv[seq])
    dam_tv_ious = [float(np.mean([iou(tuple(dam_tv[u["seq"]]["box"].get(str(f)) or u["init_box"]), u["gt"][f]) for f in u["eval_frames"]])) for u in tv_units]
    sam_tv_ious = [float(np.mean([iou(tuple(sam_tv[u["seq"]]["box"].get(str(f)) or u["init_box"]), u["gt"][f]) for f in u["eval_frames"]])) for u in tv_units]
    table["trackves_dev30_13units"] = {
        "dam4sam_raw_iou": float(np.mean(dam_tv_ious)),
        "samurai_raw_iou": float(np.mean(sam_tv_ious)),
        "duo_opt2_iou": float(np.mean([tv_res[u["seq"]]["iou"] for u in tv_units])),
        "duo_opt2_off": int(sum(tv_res[u["seq"]]["off"] for u in tv_units)),
    }

    save_json(OUT / "summary_opt2.json", table)
    print("\n=== Optimization 2 Summary ===", json.dumps(table, indent=2), flush=True)


if __name__ == "__main__":
    run_all_endovis_devall()
