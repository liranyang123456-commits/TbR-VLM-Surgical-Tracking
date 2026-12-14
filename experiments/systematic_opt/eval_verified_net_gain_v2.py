"""Strict Dev-Calibrated, Out-of-Sample Verified Net-Gain Upgrade Benchmark (`v2`).

Formalizes the Collapse-Gated Verified VLM Consensus Arbiter and Causal Physical-Absence Gate:
1. Calibrated strictly on `Dev-25` (`endovis_devall`, frames 0-224 of videos 1-8; also reports `Dev-6` subset).
2. Frozen out-of-sample evaluation on:
   - Verified `Formal-22` EndoVis 2017 (`shared` and `video_cv` adapters via `build_formal_loader`),
     including 9-video paired bootstrap 95% CIs and multi-metric dispersion (`Mean+-SD`, `AUC`, `SR@0.5`, `SR@0.75`, `P@20px`, `NormP`, `Fail%`);
   - Clinician-Reviewed Disappearance & Re-Entry Cohort (`13` scorable returns, `48` / `49` absent frames, `51` mask-gap frames);
   - Repaired Physical-Absence Gate on the archived `SAM 2.1-L` `Opt-3` trajectory (`opt3_repaired`);
   - External Unseen EndoVis Video 9 (`switch9`, 3 instances), 4-fold held-out `TrackVes-20` / `TrackVes-60` (8 sequences),
     and external `Cholec80-Boxes` (5 surgeries, 95 scored frames).

Outputs are saved to `revision_R1/experiments/systematic_opt/outputs/net_gain_v2/`.
"""
import csv
import json
import math
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
R1 = HERE.parents[1]
EXP25D = R1 / "experiments" / "endovis_25d"
OUT_DIR = HERE / "outputs" / "net_gain_v2"
sys.path[:0] = [str(R1 / "scripts"), str(HERE), str(EXP25D)]

from common import RESULTS, iou
from eval_units import get_units
from formal_candidates import build_formal_loader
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
from opt2_silent_drift_arbiter import axis_descriptor, axis_similarity, load_vlm_proposal_stream
from reviewer_event_audit import OUT as REV_OUT, native_boxes, score as rev_score
import switch_external as sw9

ASSET_DIR = HERE / "outputs" / "test_assets"
DINO_TEST_DIR = HERE / "outputs" / "dino_test_cache"


def bootstrap_video_ci(ours_by_vid, ref_by_vid, n_boot=10000, seed=20261127):
    vids = sorted(ours_by_vid.keys())
    diffs = np.array([ours_by_vid[v] - ref_by_vid[v] for v in vids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return dict(
        diff=float(diffs.mean()),
        ci95=[float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        wins=int((diffs > 1e-6).sum()),
        losses=int((diffs < -1e-6).sum()),
    )


def compute_multimetric_22(units, pred_map_by_seq):
    """Equal-instance multi-metric tracking accuracy & dispersion matching Appendix Table A8 Panel B."""
    ths = np.linspace(0.0, 1.0, 21)
    inst_mean, inst_auc, inst_sr50, inst_sr75, inst_p20, inst_normp, inst_fail = [], [], [], [], [], [], []
    for u in units:
        s = u["seq"]
        pmap = pred_map_by_seq[s]
        ious, d20s, dnps = [], [], []
        for f in u["eval_frames"]:
            gt = u["gt"][f]
            pb = pmap.get(str(f), pmap.get(f))
            if pb is None:
                ious.append(0.0)
                d20s.append(0.0)
                dnps.append(0.0)
            else:
                ov = float(iou(pb, gt))
                ious.append(ov)
                pcx, pcy = pb[0] + 0.5 * pb[2], pb[1] + 0.5 * pb[3]
                gcx, gcy = gt[0] + 0.5 * gt[2], gt[1] + 0.5 * gt[3]
                cdist = math.hypot(pcx - gcx, pcy - gcy)
                diag = max(1e-6, math.hypot(gt[2], gt[3]))
                d20s.append(1.0 if cdist <= 20.0 else 0.0)
                dnps.append(1.0 if cdist <= 0.20 * diag else 0.0)
        arr = np.array(ious, dtype=np.float64)
        inst_mean.append(float(arr.mean()))
        inst_auc.append(float(np.mean([(arr >= th).mean() for th in ths])))
        inst_sr50.append(float((arr >= 0.50).mean()))
        inst_sr75.append(float((arr >= 0.75).mean()))
        inst_p20.append(float(np.mean(d20s)))
        inst_normp.append(float(np.mean(dnps)))
        inst_fail.append(float((arr < 0.10).mean()))
    return dict(
        mean=float(np.mean(inst_mean)),
        sd_ddof1=float(np.std(inst_mean, ddof=1)),
        sd_ddof0=float(np.std(inst_mean, ddof=0)),
        median=float(np.median(inst_mean)),
        auc=float(np.mean(inst_auc)),
        sr50_pct=float(100.0 * np.mean(inst_sr50)),
        sr75_pct=float(100.0 * np.mean(inst_sr75)),
        p20_pct=float(100.0 * np.mean(inst_p20)),
        normp_pct=float(100.0 * np.mean(inst_normp)),
        fail_pct=float(100.0 * np.mean(inst_fail)),
    )


class NetGainHybridTrackerV2:
    """Strictly causal single- or dual-engine tracker with Collapse-Gated VLM & Physical-Absence Gate."""

    def __init__(
        self,
        mode="duo",           # 'dam4sam' or 'duo'
        use_vlm=True,
        w_logit=0.26,
        w_app=0.40,
        w_traj=0.20,
        w_geom=0.06,
        w_vlm=0.14,
        mild_logit_floor=-0.75,
        collapse_margin=0.38,
        deep_loss_logit=-1.20,
        abst_min_streak=2,
    ):
        self.mode = mode
        self.use_vlm = use_vlm
        self.w_logit = w_logit
        self.w_app = w_app
        self.w_traj = w_traj
        self.w_geom = w_geom
        self.w_vlm = w_vlm
        self.mild_logit_floor = mild_logit_floor
        self.collapse_margin = collapse_margin
        self.deep_loss_logit = deep_loss_logit
        self.abst_min_streak = abst_min_streak

    def run_unit(self, unit, im0, mask0, dist_boxes, dino_video, dam_rec, sam_rec, vlm_stream_tuple, frames_cache=None):
        seq = unit["seq"]
        b0 = tuple(float(v) for v in unit["init_box"])
        H, W = im0.shape[:2]

        has_dino = dino_video is not None
        app = CausalAppearanceModel(im0, b0, mask0, dist_boxes, dino_video, unit["init_frame"]) if has_dino else None
        ref_hsv = hsv_desc(im0, mask0)
        init_axis = axis_descriptor(im0, b0)
        recent_axis = init_axis.copy()
        recent_dino = app.ref_dino.copy() if has_dino else None

        vlm_raw, vlm_hold, vlm_src = vlm_stream_tuple if self.use_vlm else ({}, {}, "muted")

        area0 = max(1.0, b0[2] * b0[3])
        area_hist = [area0]
        step_hist = []
        aff_hist = []

        last_box = b0
        prev_dam = b0
        prev_sam = b0
        prev_vb = None
        follow_idx = 1

        vlm_overrides = 0
        vlm_tiebreaks = 0
        deep_absent_streak = 0
        recent_vlm_rescue_age = 999

        preds, preds_abst, modes = {}, {}, {}

        def quick_aff_pair(im, fi, box):
            if box is None:
                return -1.0, -1.0
            if has_dino:
                return app.score_box(im, fi, box)
            s = hsv_box_sim(im, box, ref_hsv)
            return s, s - 0.35

        def quick_aff(im, fi, box):
            return quick_aff_pair(im, fi, box)[0]

        def parse_engine(rec, fi, prev_b, med_aff):
            if rec is None:
                return None, -10.0, True, False
            b = rec["box"].get(str(fi))
            s = rec["score"].get(str(fi))
            s_val = float(s) if s is not None else 0.0
            if b is None:
                return None, s_val, True, False
            tb = tuple(float(v) for v in b)
            if s_val >= 0.0:
                return tb, s_val, False, False
            if s_val >= self.mild_logit_floor and iou(tb, prev_b) >= 0.55:
                aff = quick_aff(im_cur, fi, tb)
                if aff >= max(0.54, med_aff - 0.06):
                    return tb, s_val, False, True
            return None, s_val, False, False

        def check_sentinel(im, fi, box, med_aff):
            if box is None:
                return False
            area = max(1.0, box[2] * box[3])
            med_area = float(np.median(area_hist[-15:]))
            if area > 2.30 * med_area or area < 0.40 * med_area:
                return True
            if iou(box, last_box) < 0.25:
                return True
            cx, cy = box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]
            lcx, lcy = last_box[0] + 0.5 * last_box[2], last_box[1] + 0.5 * last_box[3]
            step = math.hypot(cx - lcx, cy - lcy)
            if len(step_hist) >= 5:
                mu_s = float(np.mean(step_hist[-15:]))
                sd_s = max(8.0, float(np.std(step_hist[-15:])))
                if step > max(45.0, mu_s + 3.2 * sd_s):
                    return True
            elif step > 65.0:
                return True
            aff = quick_aff(im, fi, box)
            if has_dino and aff < 0.38:
                return True
            if len(aff_hist) >= 5 and (med_aff - aff) > (0.17 if has_dino else 0.20):
                return True
            return False

        def score_candidate(im, fi, box, eng_logit, vb_ver, source_tag, ref_prev):
            if has_dino:
                i0_margin, _ = app.score_box(im, fi, box)
                rec_sim = dino_bank_sim(dino_tokens_in_box(dino_video[fi], box, W, H), recent_dino)
            else:
                i0_margin = hsv_box_sim(im, box, ref_hsv) - 0.32
                rec_sim = i0_margin + 0.32

            pcx, pcy = ref_prev[0] + 0.5 * ref_prev[2], ref_prev[1] + 0.5 * ref_prev[3]
            cx, cy = box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]
            norm_d = math.hypot(cx - pcx, cy - pcy) / max(32.0, 1.5 * max(ref_prev[2], ref_prev[3]))
            area_r = abs(math.log(max(box[2] * box[3], 16.0) / max(ref_prev[2] * ref_prev[3], 16.0)))
            traj_score = math.exp(-0.65 * norm_d) - 0.18 * min(area_r, 2.5) + 0.35 * rec_sim

            ax_d = axis_descriptor(im, box)
            geom_score = 0.5 * axis_similarity(ax_d, init_axis) + 0.5 * axis_similarity(ax_d, recent_axis)

            vlm_sup = iou(box, vb_ver) if (vb_ver is not None and source_tag != "vlm") else (0.50 if source_tag == "vlm" else 0.0)
            logit_term = self.w_logit * math.tanh(eng_logit / 4.0) if source_tag != "vlm" else 0.0

            total = (
                self.w_app * i0_margin
                + self.w_traj * traj_score
                + self.w_geom * geom_score
                + self.w_vlm * vlm_sup
                + logit_term
            )
            return total, i0_margin

        frame_iter = frames_cache if frames_cache is not None else unit["source"].frames(unit["init_frame"], unit["last_frame"])
        for fi, im_cur in frame_iter:
            if fi == unit["init_frame"]:
                continue

            med_aff = float(np.median(aff_hist[-15:])) if len(aff_hist) >= 3 else 0.60
            b_dam, s_dam, empty_dam, _ = parse_engine(dam_rec, fi, prev_dam, med_aff)
            b_sam, s_sam, empty_sam, _ = parse_engine(sam_rec, fi, prev_sam, med_aff) if self.mode == "duo" else (None, -10.0, True, False)

            vb_raw = vlm_raw.get(str(fi))
            vb = tuple(float(v) for v in vb_raw) if vb_raw is not None else None
            vb_stable = vb is not None and prev_vb is not None and iou(vb, prev_vb) >= 0.45
            m_vb, fvd_vb = quick_aff_pair(im_cur, fi, vb) if vb is not None else (-1.0, -1.0)
            vb_verified = vb if (vb_stable and m_vb >= max(0.48, med_aff - 0.10) and fvd_vb >= 0.02) else None
            vb_loss_verified = vb_verified if (vb_verified is not None and m_vb >= max(0.54, med_aff - 0.06) and fvd_vb >= 0.06) else None

            chosen = None
            chosen_mode = "hold"

            if self.mode == "dam4sam":
                if b_dam is None:
                    if vb_loss_verified is not None:
                        chosen, chosen_mode = vb_loss_verified, "vlm_loss_rescue"
                        vlm_overrides += 1
                        recent_vlm_rescue_age = 0
                else:
                    drift = check_sentinel(im_cur, fi, b_dam, med_aff)
                    if not drift:
                        chosen, chosen_mode = b_dam, "dam_conf"
                    else:
                        m_d = quick_aff(im_cur, fi, b_dam)
                        eng_collapsed = (m_d < min(self.collapse_margin, med_aff - 0.18)) or (s_dam < 0.8 and m_d < med_aff - 0.12)
                        if eng_collapsed and vb_verified is not None and iou(vb_verified, b_dam) < 0.40 and m_vb > m_d + 0.10:
                            chosen, chosen_mode = vb_verified, "vlm_drift_override"
                            vlm_overrides += 1
                            recent_vlm_rescue_age = 0
                        else:
                            chosen, chosen_mode = b_dam, "dam_kept"

            elif self.mode == "duo":
                if b_dam is not None and b_sam is not None:
                    agree = iou(b_dam, b_sam) >= 0.50
                    if agree:
                        sc_d, _ = score_candidate(im_cur, fi, b_dam, s_dam, vb_verified, "dam", last_box)
                        sc_s, _ = score_candidate(im_cur, fi, b_sam, s_sam, vb_verified, "sam", last_box)
                        sc_d0, _ = score_candidate(im_cur, fi, b_dam, s_dam, None, "dam", last_box)
                        sc_s0, _ = score_candidate(im_cur, fi, b_sam, s_sam, None, "sam", last_box)
                        if (sc_s > sc_d) != (sc_s0 > sc_d0):
                            vlm_tiebreaks += 1
                        follow_idx = 1 if sc_s >= sc_d else 0
                        chosen = b_sam if follow_idx == 1 else b_dam
                        chosen_mode = "duo_agree"
                    else:
                        sc_d, m_d = score_candidate(im_cur, fi, b_dam, s_dam, vb_verified, "dam", last_box)
                        sc_s, m_s = score_candidate(im_cur, fi, b_sam, s_sam, vb_verified, "sam", last_box)
                        sc_d0, _ = score_candidate(im_cur, fi, b_dam, s_dam, None, "dam", last_box)
                        sc_s0, _ = score_candidate(im_cur, fi, b_sam, s_sam, None, "sam", last_box)

                        both_collapsed = max(m_d, m_s) < min(self.collapse_margin + 0.04, med_aff - 0.14)
                        if (
                            both_collapsed
                            and vb_verified is not None
                            and max(iou(vb_verified, b_dam), iou(vb_verified, b_sam)) < 0.25
                        ):
                            sc_v, m_v = score_candidate(im_cur, fi, vb_verified, 0.0, vb_verified, "vlm", last_box)
                            if sc_v > max(sc_d, sc_s) + 0.05 and m_v > max(m_d, m_s) + 0.08 and m_v >= 0.50:
                                chosen, chosen_mode = vb_verified, "arb_vlm_third"
                                vlm_overrides += 1
                                recent_vlm_rescue_age = 0

                        if chosen is None:
                            if (sc_s > sc_d + 0.008) != (sc_s0 > sc_d0 + 0.008):
                                vlm_tiebreaks += 1
                            if sc_s > sc_d + 0.008:
                                follow_idx = 1
                            elif sc_d > sc_s + 0.008:
                                follow_idx = 0
                            chosen = b_sam if follow_idx == 1 else b_dam
                            chosen_mode = "arb_sam" if follow_idx == 1 else "arb_dam"

                elif b_dam is not None or b_sam is not None:
                    b_one = b_dam if b_dam is not None else b_sam
                    s_one = s_dam if b_dam is not None else s_sam
                    tag = "dam" if b_dam is not None else "sam"
                    drift = check_sentinel(im_cur, fi, b_one, med_aff)
                    if not drift:
                        chosen, chosen_mode = b_one, f"only_{tag}"
                        follow_idx = 0 if tag == "dam" else 1
                    else:
                        m_e = quick_aff(im_cur, fi, b_one)
                        eng_collapsed = (m_e < min(self.collapse_margin, med_aff - 0.18)) or (s_one < 0.8 and m_e < med_aff - 0.12)
                        if eng_collapsed and vb_verified is not None and iou(vb_verified, b_one) < 0.40 and m_vb > m_e + 0.10:
                            chosen, chosen_mode = vb_verified, "vlm_single_rescue"
                            vlm_overrides += 1
                            recent_vlm_rescue_age = 0
                        else:
                            chosen, chosen_mode = b_one, f"only_{tag}_kept"
                else:
                    if vb_loss_verified is not None:
                        chosen, chosen_mode = vb_loss_verified, "vlm_both_lost_rescue"
                        vlm_overrides += 1
                        recent_vlm_rescue_age = 0

            if b_dam is not None:
                prev_dam = b_dam
            if b_sam is not None:
                prev_sam = b_sam
            if vb is not None:
                prev_vb = vb
            elif vb_raw is None:
                prev_vb = None

            if chosen is not None:
                if not chosen_mode.startswith(("vlm_", "arb_vlm")):
                    recent_vlm_rescue_age = 999
                deep_absent_streak = 0
                old_cx, old_cy = last_box[0] + 0.5 * last_box[2], last_box[1] + 0.5 * last_box[3]
                new_cx, new_cy = chosen[0] + 0.5 * chosen[2], chosen[1] + 0.5 * chosen[3]
                step_d = math.hypot(new_cx - old_cx, new_cy - old_cy)
                cur_aff = quick_aff(im_cur, fi, chosen)
                min_clean = max(0.44, med_aff - 0.14) if len(aff_hist) >= 3 else 0.44
                if cur_aff >= min_clean and step_d < 45.0:
                    area_hist.append(chosen[2] * chosen[3])
                    step_hist.append(step_d)
                    aff_hist.append(cur_aff)
                    recent_axis = 0.8 * recent_axis + 0.2 * axis_descriptor(im_cur, chosen)
                    if has_dino and b_dam is not None and (self.mode == "dam4sam" or (b_sam is not None and iou(b_dam, b_sam) >= 0.65)):
                        recent_dino = dino_tokens_in_box(dino_video[fi], chosen, W, H)
                last_box = chosen
                preds[fi] = chosen
                preds_abst[fi] = chosen
                modes[fi] = chosen_mode
            else:
                recent_vlm_rescue_age += 1
                dam_deep = empty_dam or (s_dam < self.deep_loss_logit)
                sam_deep = True if self.mode == "dam4sam" else (empty_sam or (s_sam < self.deep_loss_logit))
                lx, ly, lw, lh = last_box
                bdist = min(lx, ly, W - (lx + lw), H - (ly + lh))
                req_streak = 2 if bdist <= 28.0 else 4
                scene_extinct = True
                if has_dino:
                    dv = dino_video[fi]
                    ftoks = dv.reshape(-1, dv.shape[-1])
                    top_fg = float(np.percentile((ftoks @ app.ref_dino.T).max(axis=1), 99))
                    if bdist > 28.0 and top_fg > 0.78 and deep_absent_streak < 5:
                        scene_extinct = False

                if dam_deep and sam_deep and vb_loss_verified is None and recent_vlm_rescue_age > 2:
                    deep_absent_streak += 1
                else:
                    deep_absent_streak = max(0, deep_absent_streak - 1)

                preds[fi] = last_box
                is_abs = (deep_absent_streak >= req_streak) and scene_extinct
                preds_abst[fi] = None if is_abs else last_box
                modes[fi] = "abst_empty" if is_abs else "hold"

        vals = [float(iou(preds[f], unit["gt"][f])) for f in unit["eval_frames"]]
        vals_abst = [float(iou(preds_abst[f], unit["gt"][f])) if preds_abst[f] is not None else 0.0 for f in unit["eval_frames"]]
        absent_frames = [f for f in range(unit["init_frame"] + 1, unit["last_frame"] + 1) if f not in unit["gt"]]
        return dict(
            seq=seq,
            vlm_source=vlm_src,
            iou=float(np.mean(vals)),
            iou_abst=float(np.mean(vals_abst)),
            off=int(sum(x < 0.1 for x in vals)),
            off_abst=int(sum(x < 0.1 for x in vals_abst)),
            scored_empty=int(sum(preds_abst[f] is None for f in unit["eval_frames"])),
            vlm_overrides=vlm_overrides,
            vlm_tiebreaks=vlm_tiebreaks,
            absent_n=len(absent_frames),
            absent_fp_hold=int(sum(preds[f] is not None for f in absent_frames)),
            absent_fp_abst=int(sum(preds_abst[f] is not None for f in absent_frames)),
            per_frame_iou=vals,
            per_frame_iou_abst=vals_abst,
            pred={str(k): list(v) for k, v in preds.items()},
            pred_abst={str(k): (list(v) if v is not None else None) for k, v in preds_abst.items()},
            modes={str(k): v for k, v in modes.items()},
        )


def evaluate_opt3_repaired_abstention(units_list, opt3_raw_units, dino_videos):
    """Repair the post-hoc abstention gate on the archived SAM 2.1-L Opt-3 trajectory
    without modifying any SAM 2.1-L mask or memory writeback state."""
    repaired = {}
    for u in units_list:
        seq = u["seq"]
        vid = u["meta"]["video"]
        rec = opt3_raw_units[seq]
        adir = ASSET_DIR / seq
        im0 = cv2.imread(str(adir / "source.png"))
        H, W = im0.shape[:2]
        mask0 = (cv2.imread(str(adir / "mask.png"), 0) > 0).astype(np.uint8)
        dist_boxes = [tuple(float(v) for v in row) for row in np.load(adir / "i0_cache.npz")["dist_boxes"]]
        b0 = tuple(float(v) for v in u["init_box"])
        app = CausalAppearanceModel(im0, b0, mask0, dist_boxes, dino_videos[vid], u["init_frame"])

        streak = 0
        recent_soft_age = 999
        new_abst = {}
        last_b = b0
        for f in range(u["init_frame"] + 1, u["last_frame"] + 1):
            sf = str(f)
            m_tag = rec["modes"][sf]
            pb = tuple(rec["pred"][sf])
            if m_tag in ("sam2_conf", "hard3_writeback"):
                streak = 0
                recent_soft_age = 999
                last_b = pb
                new_abst[sf] = list(pb)
            elif m_tag == "soft_override":
                streak = 0
                recent_soft_age = 0
                last_b = pb
                new_abst[sf] = list(pb)
            else:
                recent_soft_age += 1
                lx, ly, lw, lh = last_b
                bdist = min(lx, ly, W - (lx + lw), H - (ly + lh))
                dv = dino_videos[vid][f]
                ftoks = dv.reshape(-1, dv.shape[-1])
                top_fg = float(np.percentile((ftoks @ app.ref_dino.T).max(axis=1), 99))
                if recent_soft_age <= 5 and bdist > 20.0:
                    new_abst[sf] = list(pb)
                elif bdist > 28.0 and top_fg > 0.74:
                    new_abst[sf] = list(pb)
                else:
                    streak += 1
                    req = 2 if bdist <= 24.0 else 4
                    new_abst[sf] = None if streak >= req else list(pb)
        vals_a = [float(iou(new_abst[str(f)], u["gt"][f])) if new_abst[str(f)] is not None else 0.0 for f in u["eval_frames"]]
        repaired[seq] = dict(
            iou_abst=float(np.mean(vals_a)),
            off_abst=int(sum(x < 0.1 for x in vals_a)),
            scored_empty=int(sum(new_abst[str(f)] is None for f in u["eval_frames"])),
            pred_abst=new_abst,
        )
    return repaired


def score_clinician_cohort(units_dict, track_dict_nullable, end=281):
    def read_rows(p):
        with p.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    @lru_cache(maxsize=10)
    def boxes(video):
        group = [u for u in units_dict.values() if u["meta"]["video"] == video]
        return native_boxes(video, min(u["init_frame"] for u in group), max(u["last_frame"] for u in group))

    gaps = {(r["seq"], t) for r in read_rows(REV_OUT / "formal_events.csv") for t in range(int(r["first_absent"]), int(r["first_return"]))}
    bounded_fp = sum(track_dict_nullable[s][str(t)] is not None for s, t in gaps)

    src = REV_OUT / f"clarified_return_{end}"
    reviewed = read_rows(src / "human_scored_events.csv")
    absent = read_rows(src / "confirmed_absence_frames.csv")

    delays, wrong_first = [], 0
    for r in reviewed:
        s = r["seq"]
        u = units_dict[s]
        labels = boxes(u["meta"]["video"])
        start, stop = int(r["b"]), int(r["last_scored"])
        scores = [rev_score(u, t, track_dict_nullable[s][str(t)], labels) for t in range(start, stop + 1)]
        succ = next((d for d, (ov, wr) in enumerate(scores) if ov >= 0.5 and not wr), None)
        delays.append(succ)
        wrong_first += int(bool(scores[0][1]))

    ok = [d for d in delays if d is not None]
    absent_fp = sum(int(track_dict_nullable[r["seq"]][r["frame"]] is not None) for r in absent)
    return dict(
        recovered=len(ok),
        immediate=delays.count(0),
        recovered5=sum(d < 5 for d in ok),
        mean_delay=float(np.mean(ok)) if ok else -1.0,
        wrong_first=wrong_first,
        absent_fp=absent_fp,
        absent_total=len(absent),
        bounded_gap_fp=bounded_fp,
        bounded_gap_total=len(gaps),
    )


def summarize_dev_subset(d, seqs):
    sub = [d[s] for s in seqs]
    return dict(
        hold_iou=float(np.mean([r["iou"] for r in sub])),
        hold_off=int(sum(r["off"] for r in sub)),
        abst_iou=float(np.mean([r["iou_abst"] for r in sub])),
        abst_off=int(sum(r["off_abst"] for r in sub)),
        scored_empty=int(sum(r["scored_empty"] for r in sub)),
        absent_fp_abst=int(sum(r["absent_fp_abst"] for r in sub)),
        absent_total=int(sum(r["absent_n"] for r in sub)),
        vlm_overrides=int(sum(r["vlm_overrides"] for r in sub)),
        vlm_tiebreaks=int(sum(r["vlm_tiebreaks"] for r in sub)),
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # ------------------------------------------------------------------
    # STEP 1: Dev-25 & Dev-6 Calibration Cohort (`endovis_devall` / `endovis_dev`)
    # ------------------------------------------------------------------
    dev_units = get_units("endovis_devall")
    dev6_seqs = [u["seq"] for u in get_units("endovis_dev")]
    dev25_seqs = [u["seq"] for u in dev_units]
    prepare_i0_cache(dev_units)
    dino_dev = {v: np.load(DCACHE / f"dev{v}.npy", mmap_mode="r") for v in range(1, 9)}
    dam_dev = json.loads((Path(RESULTS) / "engine_dam4sam_endovis_devall.json").read_text())
    sam_dev = json.loads((Path(RESULTS) / "engine_samurai_endovis_devall.json").read_text())

    dev_arms = {
        "dam_v2_muted": NetGainHybridTrackerV2("dam4sam", use_vlm=False),
        "dam_v2_vlm": NetGainHybridTrackerV2("dam4sam", use_vlm=True),
        "duo_v2_muted": NetGainHybridTrackerV2("duo", use_vlm=False),
        "duo_v2_vlm": NetGainHybridTrackerV2("duo", use_vlm=True),
    }
    dev_out = {k: {} for k in dev_arms}
    for u in dev_units:
        seq = u["seq"]
        vid = u["meta"]["video"]
        sf = VLM1024 / seq
        im0 = cv2.imread(str(sf / "source.png"))
        mask0 = (cv2.imread(str(sf / "mask.png"), 0) > 0).astype(np.uint8)
        dist_boxes = [tuple(float(v) for v in row) for row in np.load(OPT1_OUT / "i0_cache" / f"{seq}.npz")["dist_boxes"]]
        vstream = load_vlm_proposal_stream(seq)
        fcache = list(u["source"].frames(u["init_frame"], u["last_frame"]))
        for k, tr in dev_arms.items():
            dev_out[k][seq] = tr.run_unit(u, im0, mask0, dist_boxes, dino_dev[vid], dam_dev[seq], sam_dev[seq], vstream, fcache)

    dev25_summary = {k: summarize_dev_subset(d, dev25_seqs) for k, d in dev_out.items()}
    dev6_summary = {k: summarize_dev_subset(d, dev6_seqs) for k, d in dev_out.items()}
    print("=== DEV-6 & DEV-25 SUMMARY ===")
    for k in dev_arms:
        s6, s25 = dev6_summary[k], dev25_summary[k]
        print(f"  {k:14s}: Dev-6={s6['hold_iou']:.5f} ({s6['hold_off']:2d}) | Dev-25={s25['hold_iou']:.5f} ({s25['hold_off']:3d}) | abst25={s25['abst_iou']:.5f} ({s25['abst_off']:3d})")

    # ------------------------------------------------------------------
    # STEP 2: Frozen Out-of-Sample Formal-22 (`shared` & `video_cv`) + Clinician Cohort
    # ------------------------------------------------------------------
    test_units = get_units("endovis")
    assert len(test_units) == 22 and sum(len(u["eval_frames"]) for u in test_units) == 1944
    test_units_dict = {u["seq"]: u for u in test_units}
    dino_test = {v: np.load(DINO_TEST_DIR / f"ev_full_v{v}.npy", mmap_mode="r") for v in sorted({u["meta"]["video"] for u in test_units})}
    dam_test = json.loads((Path(RESULTS) / "engine_dam4sam_endovis.json").read_text())
    sam_test = json.loads((Path(RESULTS) / "engine_samurai_endovis.json").read_text())
    sam_base_ref = json.loads((Path(RESULTS) / "deep2_endovis.json").read_text())["samurai"]
    duos_base_ref = json.loads((Path(RESULTS) / "v2_endovis_tissue_ALL_sam2only_pk_Eduos_instrument.json").read_text())

    def vid_means_of(per_seq_iou):
        by_v = {}
        for u in test_units:
            by_v.setdefault(u["meta"]["video"], []).append(per_seq_iou[u["seq"]])
        return {v: float(np.mean(vv)) for v, vv in by_v.items()}

    ref_sam_vids = vid_means_of({u["seq"]: sam_base_ref[u["seq"]]["iou"] for u in test_units})
    ref_duos_vids = vid_means_of({u["seq"]: duos_base_ref[u["seq"]]["iou"] for u in test_units})

    test_fcache = {u["seq"]: list(u["source"].frames(u["init_frame"], u["last_frame"])) for u in test_units}
    formal_summary = {}
    for tag in ("shared", "video_cv"):
        loader = build_formal_loader(test_units, tag)
        for u in test_units:
            raw, pred, _ = loader(u["seq"])
            expected = set(range(u["init_frame"] + 1, u["last_frame"] + 1))
            assert {int(i) for i in raw} == expected and {int(i) for i in pred} == expected

        arms = {
            "dam_v2_muted": NetGainHybridTrackerV2("dam4sam", use_vlm=False),
            "dam_v2_vlm": NetGainHybridTrackerV2("dam4sam", use_vlm=True),
            "duo_v2_muted": NetGainHybridTrackerV2("duo", use_vlm=False),
            "duo_v2_vlm": NetGainHybridTrackerV2("duo", use_vlm=True),
        }
        fout = {k: {} for k in arms}
        for u in test_units:
            seq = u["seq"]
            vid = u["meta"]["video"]
            adir = ASSET_DIR / seq
            im0 = cv2.imread(str(adir / "source.png"))
            mask0 = (cv2.imread(str(adir / "mask.png"), 0) > 0).astype(np.uint8)
            dist_boxes = [tuple(float(v) for v in row) for row in np.load(adir / "i0_cache.npz")["dist_boxes"]]
            vstream = loader(seq)
            for k, tr in arms.items():
                fout[k][seq] = tr.run_unit(u, im0, mask0, dist_boxes, dino_test[vid], dam_test[seq], sam_test[seq], vstream, test_fcache[seq])

        for k in ("duo_v2_muted", "duo_v2_vlm", "dam_v2_vlm"):
            save_json(OUT_DIR / f"{k}_formal22_{tag}.json", fout[k])

        tag_sum = {}
        vid_means_arm = {}
        for k, d in fout.items():
            vm = vid_means_of({s: r["iou"] for s, r in d.items()})
            vid_means_arm[k] = vm
            clin_hold = score_clinician_cohort(test_units_dict, {s: r["pred"] for s, r in d.items()}, 281)
            clin_abst = score_clinician_cohort(test_units_dict, {s: r["pred_abst"] for s, r in d.items()}, 281)
            clin_abst_282 = score_clinician_cohort(test_units_dict, {s: r["pred_abst"] for s, r in d.items()}, 282)
            mm_hold = compute_multimetric_22(test_units, {s: r["pred"] for s, r in d.items()})
            mm_abst = compute_multimetric_22(test_units, {s: r["pred_abst"] for s, r in d.items()})
            s = dict(
                hold_iou_22=float(np.mean([r["iou"] for r in d.values()])),
                hold_iou_9vid=float(np.mean(list(vm.values()))),
                hold_off=int(sum(r["off"] for r in d.values())),
                abst_iou_22=float(np.mean([r["iou_abst"] for r in d.values()])),
                abst_off=int(sum(r["off_abst"] for r in d.values())),
                scored_empty=int(sum(r["scored_empty"] for r in d.values())),
                vlm_overrides=int(sum(r["vlm_overrides"] for r in d.values())),
                vlm_tiebreaks=int(sum(r["vlm_tiebreaks"] for r in d.values())),
                multimetric_hold=mm_hold,
                multimetric_abst=mm_abst,
                clinician_hold_281=clin_hold,
                clinician_abst_281=clin_abst,
                clinician_abst_282=clin_abst_282,
            )
            tag_sum[k] = s

        tag_sum["duo_v2_vlm"]["paired_9vid_vs_muted"] = bootstrap_video_ci(vid_means_arm["duo_v2_vlm"], vid_means_arm["duo_v2_muted"])
        tag_sum["duo_v2_vlm"]["paired_9vid_vs_samurai"] = bootstrap_video_ci(vid_means_arm["duo_v2_vlm"], ref_sam_vids)
        tag_sum["duo_v2_vlm"]["paired_9vid_vs_duo_score"] = bootstrap_video_ci(vid_means_arm["duo_v2_vlm"], ref_duos_vids)

        for base_k, vlm_k in [("dam_v2_muted", "dam_v2_vlm"), ("duo_v2_muted", "duo_v2_vlm")]:
            c = Counter()
            for u in test_units:
                s = u["seq"]
                for f, im_v, iv_v in zip(u["eval_frames"], fout[base_k][s]["per_frame_iou"], fout[vlm_k][s]["per_frame_iou"]):
                    if fout[base_k][s]["pred"][str(f)] != fout[vlm_k][s]["pred"][str(f)]:
                        c["changed"] += 1
                        c["saved_off"] += int(im_v < 0.1 <= iv_v)
                        c["added_off"] += int(iv_v < 0.1 <= im_v)
            tag_sum[f"paired_{vlm_k}_vs_{base_k}"] = dict(c)

        formal_summary[tag] = tag_sum
        print(f"\n=== FORMAL-22 VERIFIED ({tag.upper()}) ===")
        for k in ("duo_v2_muted", "duo_v2_vlm"):
            s = tag_sum[k]
            mm = s["multimetric_hold"]
            print(
                f"  {k:14s}: IoU={s['hold_iou_22']:.5f} (SD={mm['sd_ddof1']:.5f}, SR75={mm['sr75_pct']:.2f}%, AUC={mm['auc']:.5f}, off={s['hold_off']}) | "
                f"abst={s['abst_iou_22']:.5f} (off={s['abst_off']}, clinFP={s['clinician_abst_281']['absent_fp']}/48, ret={s['clinician_abst_281']['recovered']}/13)"
            )
        print("  9-vid paired vs muted   :", tag_sum["duo_v2_vlm"]["paired_9vid_vs_muted"])
        print("  9-vid paired vs SAMURAI :", tag_sum["duo_v2_vlm"]["paired_9vid_vs_samurai"])
        print("  9-vid paired vs DuoScore:", tag_sum["duo_v2_vlm"]["paired_9vid_vs_duo_score"])

    # ------------------------------------------------------------------
    # STEP 3: Repaired Physical-Absence Gate on SAM 2.1-L Opt-3 Trajectory
    # ------------------------------------------------------------------
    opt3_units = json.loads((HERE / "outputs" / "opt3_test_formal_window_verified" / "opt3_test_all22_units.json").read_text())
    rep_opt3 = evaluate_opt3_repaired_abstention(test_units, opt3_units, dino_test)
    clin_rep_281 = score_clinician_cohort(test_units_dict, {s: r["pred_abst"] for s, r in rep_opt3.items()}, 281)
    clin_rep_282 = score_clinician_cohort(test_units_dict, {s: r["pred_abst"] for s, r in rep_opt3.items()}, 282)
    rep_summary = dict(
        hold_iou_22=float(np.mean([opt3_units[u["seq"]]["iou"] for u in test_units])),
        hold_off=int(sum(opt3_units[u["seq"]]["off"] for u in test_units)),
        old_abst_iou_22=float(np.mean([opt3_units[u["seq"]]["iou_abst"] for u in test_units])),
        old_abst_off=int(sum(opt3_units[u["seq"]]["off_abst"] for u in test_units)),
        repaired_abst_iou_22=float(np.mean([r["iou_abst"] for r in rep_opt3.values()])),
        repaired_abst_off=int(sum(r["off_abst"] for r in rep_opt3.values())),
        repaired_scored_empty=int(sum(r["scored_empty"] for r in rep_opt3.values())),
        clinician_281=clin_rep_281,
        clinician_282=clin_rep_282,
    )

    # ------------------------------------------------------------------
    # STEP 4: External Cohorts (`switch9` Video 9, `TrackVes-20/60`, `Cholec80-Boxes`)
    # ------------------------------------------------------------------
    v9_units = sw9.units()
    dam9 = json.loads((Path(RESULTS) / "engine_dam4sam_switch9.json").read_text())
    sam9 = json.loads((Path(RESULTS) / "engine_samurai_switch9.json").read_text())
    dino9 = np.load(DINO_TEST_DIR / "ev_full_v9.npy", mmap_mode="r")
    v9_arms = {
        "dam_v2_vlm": NetGainHybridTrackerV2("dam4sam", use_vlm=True),
        "duo_v2_muted": NetGainHybridTrackerV2("duo", use_vlm=False),
        "duo_v2_vlm": NetGainHybridTrackerV2("duo", use_vlm=True),
    }
    v9_res = {k: [] for k in v9_arms}
    for u in v9_units:
        seq = u["seq"]
        adir = ASSET_DIR / seq
        im0 = cv2.imread(str(adir / "source.png"))
        mask0 = (cv2.imread(str(adir / "mask.png"), 0) > 0).astype(np.uint8)
        dist_boxes = [tuple(float(v) for v in row) for row in np.load(adir / "i0_cache.npz")["dist_boxes"]]
        ext_p = EXP25D / "outputs" / "switch_1125" / "external_vlm" / seq / "affine_occlusion_full_pool512.json"
        if ext_p.exists():
            d9 = json.loads(ext_p.read_text())
            raw9 = {fk: (fv if d9["modes"].get(fk) != "none" else None) for fk, fv in d9["pred"].items()}
            vstream9 = (raw9, d9["pred"], "external_affine512")
        else:
            vstream9 = ({}, {}, "none")
        fcache9 = list(u["source"].frames(u["init_frame"], u["last_frame"]))
        for k, tr in v9_arms.items():
            v9_res[k].append(tr.run_unit(u, im0, mask0, dist_boxes, dino9, dam9[seq], sam9[seq], vstream9, fcache9))

    switch9_summary = {
        k: dict(
            iou=float(np.mean([r["iou"] for r in rows])),
            off=int(sum(r["off"] for r in rows)),
        )
        for k, rows in v9_res.items()
    }
    print("\n=== EXTERNAL SWITCH9 (UNSEEN VIDEO 9, 3 INSTANCES) ===")
    print(" ", switch9_summary)

    tv60_units = get_units("trackves60")
    tv20_units = {u["seq"]: u for u in get_units("trackves20")}
    dam_tv = json.loads((Path(RESULTS) / "engine_dam4sam_trackves60.json").read_text())
    sam_tv = json.loads((Path(RESULTS) / "engine_samurai_trackves60.json").read_text())
    vlm_tv_all = json.loads((Path(RESULTS) / "v2_trackves60_fold_Ssr3_672_s48_t30_tissue.json").read_text())
    tv_arms = {
        "dam_v2_vlm": NetGainHybridTrackerV2("dam4sam", use_vlm=True),
        "duo_v2_muted": NetGainHybridTrackerV2("duo", use_vlm=False),
        "duo_v2_vlm": NetGainHybridTrackerV2("duo", use_vlm=True),
    }
    tv_sum = {k: {"tv20": [], "tv60": []} for k in tv_arms}
    for u in tv60_units:
        seq = u["seq"]
        fcache = list(u["source"].frames(u["init_frame"], u["last_frame"]))
        im0 = fcache[0][1]
        x, y, w, h = [int(round(v)) for v in u["init_box"]]
        m0 = np.zeros(im0.shape[:2], dtype=np.uint8)
        m0[max(0, y):min(im0.shape[0], y + h), max(0, x):min(im0.shape[1], x + w)] = 1
        rec_v = vlm_tv_all[seq]
        modes_v = rec_v.get("modes", {})
        raw_v = {fk: (fv if modes_v.get(fk) not in ("none", "hold") else None) for fk, fv in rec_v["pred"].items()}
        f20 = tv20_units[seq]["eval_frames"]
        for k, tr in tv_arms.items():
            res = tr.run_unit(u, im0, m0, [], None, dam_tv[seq], sam_tv[seq], (raw_v, rec_v["pred"], "tv_sr"), fcache)
            tv_sum[k]["tv60"].append(res["iou"])
            tv_sum[k]["tv20"].append(float(np.mean([iou(tuple(res["pred"][str(f)]), u["gt"][f]) for f in f20])))
    for k in tv_sum:
        tv_sum[k] = dict(tv20=float(np.mean(tv_sum[k]["tv20"])), tv60=float(np.mean(tv_sum[k]["tv60"])))

    ch_units = get_units("cholec80_frozen")
    dam_ch = json.loads((Path(RESULTS) / "engine_dam4sam_cholec80_frozen.json").read_text())
    tr_ch = NetGainHybridTrackerV2("dam4sam", use_vlm=False)
    ch_ious = []
    for u in ch_units:
        seq = u["seq"]
        fcache = list(u["source"].frames(u["init_frame"], u["last_frame"]))
        im0 = fcache[0][1]
        x, y, w, h = [int(round(v)) for v in u["init_box"]]
        m0 = np.zeros(im0.shape[:2], dtype=np.uint8)
        m0[max(0, y):min(im0.shape[0], y + h), max(0, x):min(im0.shape[1], x + w)] = 1
        ch_ious.append(tr_ch.run_unit(u, im0, m0, [], None, dam_ch[seq], None, ({}, {}, "none"), fcache)["iou"])
    cholec_summary = dict(n_surgeries=len(ch_units), dam_v2_iou=float(np.mean(ch_ious)))

    save_json(
        OUT_DIR / "summary_v2.json",
        dict(
            dev6=dev6_summary,
            dev25=dev25_summary,
            formal22=formal_summary,
            opt3_repaired=rep_summary,
            switch9=switch9_summary,
            trackves=tv_sum,
            cholec80=cholec_summary,
        ),
    )
    print("\nSaved verified net-gain v2 summary to:", OUT_DIR / "summary_v2.json")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    cv2.setNumThreads(2)
    with threadpool_limits(limits=2):
        main()
