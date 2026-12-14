"""Deterministic computation of multi-dimensional tracking metrics and sequence-level dispersion
(Mean +/- SD, Median, Success AUC, SR@0.5, SR@0.75, Precision@20px, Scale-Normalized Precision@0.2,
Severe Off-Target Failure Rate IoU < 0.1, and 48-Unit Pooled Worst-Decile P10) from the archived
primary and baseline per-frame prediction JSONs in `results/`.

Writes:
  - `results/multimetric_summary.json`
  - `manuscript/tab_multimetric_a8.tex`
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R1 = HERE.parent
sys.path[:0] = [str(HERE)]

from common import RESULTS
from eval_units import get_units


def box_metrics(pb, gb):
    if pb is None:
        return 0.0, 999.0, 9.9
    x0, y0 = max(pb[0], gb[0]), max(pb[1], gb[1])
    x1, y1 = min(pb[0] + pb[2], gb[0] + gb[2]), min(pb[1] + pb[3], gb[1] + gb[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = pb[2] * pb[3] + gb[2] * gb[3] - inter
    ov = inter / union if union > 0 else 0.0
    pcx, pcy = pb[0] + 0.5 * pb[2], pb[1] + 0.5 * pb[3]
    gcx, gcy = gb[0] + 0.5 * gb[2], gb[1] + 0.5 * gb[3]
    cle = math.hypot(pcx - gcx, pcy - gcy)
    diag = max(1.0, math.hypot(gb[2], gb[3]))
    return ov, cle, cle / diag


def auc_score(ious):
    ths = np.linspace(0.0, 1.0, 21)
    return float(np.mean([np.mean(ious >= t) for t in ths]))


def load_predictions(ds_name: str, method_key: str):
    res = Path(RESULTS)
    src = "tv60" if ds_name == "tv20" else ds_name
    if src == "tv60":
        mp = {
            "full": res / "v2_trackves60_fold_ShyV2_sr3_672_s48_t30_pk_Eduo_tissue.json",
            "duo_muted": res / "v2_trackves60_fold_sam2only_pk_Eduov2_tissue.json",
            "dam4sam_vlm": res / "v2_trackves60_fold_ShyA0_sr3_672_s48_t30_pk_Edam4sam_tissue.json",
            "vlm": res / "v2_trackves60_fold_Ssr3_672_s48_t30_tissue.json",
            "notta": res / "v2_trackves60_fold_Ssr3_672_notta_tissue.json",
            "sam2l": res / "v2_trackves60_fold_sam2only_L_tissue.json",
        }
        if method_key in mp:
            return json.loads(mp[method_key].read_text())
        if method_key in ("dam4sam", "samurai"):
            return json.loads((res / "deep2_trackves60.json").read_text())[method_key]
        if method_key in ("ostrack", "stark"):
            return json.loads((res / "deep_trackves60.json").read_text())[method_key]
        if method_key == "csrt":
            return json.loads((res / "baselines_trackves60.json").read_text())["csrt"]
    if src == "ev":
        mp = {
            "full": res / "v2_endovis_tissue_ALL_ShyV2_sr3_672_s48_t30_pk_Eduo_instrument.json",
            "duo_muted": res / "v2_endovis_tissue_ALL_sam2only_pk_Eduov2_instrument.json",
            "dam4sam_vlm": res / "v2_endovis_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_instrument.json",
            "vlm": res / "v2_endovis_tissue_ALL_Ssr3_672_s48_t30_instrument.json",
            "notta": res / "v2_endovis_tissue_ALL_Ssr3_672_notta_instrument.json",
            "sam2l": res / "v2_endovis_tissue_ALL_sam2only_L_instrument.json",
        }
        if method_key in mp:
            return json.loads(mp[method_key].read_text())
        if method_key in ("dam4sam", "samurai"):
            return json.loads((res / "deep2_endovis.json").read_text())[method_key]
        if method_key in ("ostrack", "stark"):
            return json.loads((res / "deep_endovis.json").read_text())[method_key]
        if method_key == "csrt":
            return json.loads((res / "baselines_endovis.json").read_text())["csrt"]
    if src == "sg":
        mp = {
            "full": res / "v2_surgt_tissue_ALL_ShyV2_sr3_672_s48_t30_pk_Eduo_tissue.json",
            "duo_muted": res / "v2_surgt_tissue_ALL_sam2only_pk_Eduov2_tissue.json",
            "dam4sam_vlm": res / "v2_surgt_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_tissue.json",
            "vlm": res / "v2_surgt_tissue_ALL_Ssr3_672_s48_t30_tissue.json",
            "notta": res / "v2_surgt_tissue_ALL_Ssr3_672_notta_tissue.json",
            "sam2l": res / "v2_surgt_tissue_ALL_sam2only_L_tissue.json",
        }
        if method_key in mp:
            return json.loads(mp[method_key].read_text())
        if method_key in ("dam4sam", "samurai"):
            return json.loads((res / "deep2_surgt.json").read_text())[method_key]
        if method_key in ("ostrack", "stark"):
            return json.loads((res / "deep_surgt.json").read_text())[method_key]
        if method_key == "csrt":
            return json.loads((res / "baselines_surgt.json").read_text())["csrt"]
    if src == "cb":
        mp = {
            "full": res / "v2_chess_tissue_ALL_ShyV2_sr3_672_s48_t30_pk_Eduo_auto.json",
            "duo_muted": res / "v2_chess_tissue_ALL_sam2only_pk_Eduov2_auto.json",
            "dam4sam_vlm": res / "v2_chess_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_auto.json",
            "vlm": res / "v2_chess_tissue_ALL_Ssr3_672_s48_t30_auto.json",
            "notta": res / "v2_chess_tissue_ALL_Ssr3_672_notta_auto.json",
            "sam2l": res / "v2_chess_tissue_ALL_sam2only_L_auto.json",
        }
        if method_key in mp:
            return json.loads(mp[method_key].read_text())
        if method_key in ("dam4sam", "samurai"):
            return json.loads((res / "deep2_chess.json").read_text())[method_key]
        if method_key in ("ostrack", "stark"):
            return json.loads((res / "deep_chess.json").read_text())[method_key]
        if method_key == "csrt":
            return json.loads((res / "baselines_chess.json").read_text())["csrt"]
    raise KeyError((ds_name, method_key))


def eval_units_metrics(units, ddict):
    u_ious, u_auc, u_sr50, u_sr75, u_p20, u_np20, u_fail = [], [], [], [], [], [], []
    for u in units:
        rec = ddict[u["seq"]]
        preds = rec.get("pred", {})
        rows = [box_metrics(preds.get(str(f)), u["gt"][f]) for f in u["eval_frames"]]
        ov = np.array([r[0] for r in rows])
        cle = np.array([r[1] for r in rows])
        ncle = np.array([r[2] for r in rows])
        u_ious.append(float(ov.mean()))
        u_auc.append(auc_score(ov))
        u_sr50.append(float((ov >= 0.50).mean()))
        u_sr75.append(float((ov >= 0.75).mean()))
        u_p20.append(float((cle <= 20.0).mean()))
        u_np20.append(float((ncle <= 0.20).mean()))
        u_fail.append(float((ov < 0.10).mean()))
    arr = np.array(u_ious)
    return dict(
        n_units=len(units),
        iou_mean=float(arr.mean()),
        iou_sd=float(arr.std(ddof=1)),
        iou_var=float(arr.var(ddof=1)),
        iou_median=float(np.median(arr)),
        auc=float(np.mean(u_auc)),
        sr50=100.0 * float(np.mean(u_sr50)),
        sr75=100.0 * float(np.mean(u_sr75)),
        prec20px=100.0 * float(np.mean(u_p20)),
        norm_prec=100.0 * float(np.mean(u_np20)),
        fail_rate=100.0 * float(np.mean(u_fail)),
        unit_ious=u_ious,
    )


def main():
    u_sets = {
        "tv20": get_units("trackves20"),
        "tv60": get_units("trackves60"),
        "ev": get_units("endovis"),
        "sg": get_units("surgt"),
        "cb": get_units("chess"),
    }

    per_ds = {}
    for ds_name, units in u_sets.items():
        per_ds[ds_name] = {}
        keys = ["full", "duo_muted", "dam4sam_vlm", "dam4sam", "samurai", "sam2l", "ostrack", "stark", "csrt", "vlm", "notta"]
        for k in keys:
            per_ds[ds_name][k] = eval_units_metrics(units, load_predictions(ds_name, k))

    pooled = {}
    for k in ["full", "duo_muted", "dam4sam_vlm", "dam4sam", "samurai", "sam2l", "ostrack", "stark", "csrt", "vlm"]:
        d_tv = per_ds["tv20"][k]
        d_ev = per_ds["ev"][k]
        d_sg = per_ds["sg"][k]
        d_cb = per_ds["cb"][k]
        by_v = {}
        for u, ov_u in zip(u_sets["ev"], d_ev["unit_ious"]):
            by_v.setdefault(u["meta"]["video"], []).append(ov_u)
        ev_9 = [float(np.mean(by_v[v])) for v in sorted(by_v)]
        u48 = np.array(d_tv["unit_ious"] + ev_9 + d_sg["unit_ious"] + d_cb["unit_ious"])
        ds4 = np.array([d_tv["iou_mean"], d_ev["iou_mean"], d_sg["iou_mean"], d_cb["iou_mean"]])
        pooled[k] = dict(
            pooled48_mean=float(u48.mean()),
            pooled48_sd=float(u48.std(ddof=1)),
            pooled48_median=float(np.median(u48)),
            pooled48_p10=float(np.percentile(u48, 10)),
            units_below_03=int((u48 < 0.30).sum()),
            macro4_mean=float(ds4.mean()),
            macro4_sd=float(ds4.std(ddof=1)),
            macro4_var=float(ds4.var(ddof=1)),
            macro4_auc=float(np.mean([d_tv["auc"], d_ev["auc"], d_sg["auc"], d_cb["auc"]])),
            macro4_sr50=float(np.mean([d_tv["sr50"], d_ev["sr50"], d_sg["sr50"], d_cb["sr50"]])),
            macro4_sr75=float(np.mean([d_tv["sr75"], d_ev["sr75"], d_sg["sr75"], d_cb["sr75"]])),
            macro4_norm_prec=float(np.mean([d_tv["norm_prec"], d_ev["norm_prec"], d_sg["norm_prec"], d_cb["norm_prec"]])),
            macro4_fail_rate=float(np.mean([d_tv["fail_rate"], d_ev["fail_rate"], d_sg["fail_rate"], d_cb["fail_rate"]])),
            unit48_ious=list(map(float, u48)),
        )

    # Strip per-unit arrays for compact JSON summary (keep unit48_ious in pooled for plotting Fig. 5!)
    clean_per_ds = {
        ds: {m: {kk: vv for kk, vv in rec.items() if kk != "unit_ious"} for m, rec in mdict.items()}
        for ds, mdict in per_ds.items()
    }
    out_json = {"per_dataset": clean_per_ds, "pooled_48_units_and_4_benchmarks": pooled}
    (Path(RESULTS) / "multimetric_summary.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Also build main-text Table XIII (`manuscript/tab_synthesis.tex`) combining 48-unit multi-metric dispersion,
    # Cholec80-Boxes 40-window external frozen test, and 48-unit Holm-Wilcoxon paired statistics!
    pstats_path = Path(RESULTS) / "pooled_stats.json"
    pstats = {r["method"]: r for r in (json.loads(pstats_path.read_text())["tv20"] if pstats_path.is_file() else [])}
    chx_v2 = json.loads((Path(RESULTS) / "cholec80_ext_v2.json").read_text()) if (Path(RESULTS) / "cholec80_ext_v2.json").is_file() else {}
    chx_u = json.loads((Path(RESULTS) / "cholec80_ext_units.json").read_text()) if (Path(RESULTS) / "cholec80_ext_units.json").is_file() else {}

    def chx_mean_of(key):
        res = Path(RESULTS)
        if key == "full":
            return float(np.mean([v["iou"] for v in chx_v2.get("duo_v2_vlm", {}).values()])) if "duo_v2_vlm" in chx_v2 else None
        if key == "duo_muted":
            return float(np.mean([v["iou"] for v in chx_v2.get("duo_v2_muted", {}).values()])) if "duo_v2_muted" in chx_v2 else None
        if key == "dam4sam_vlm":
            p = res / "v2_cholec80_ext_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_instrument.json"
            return float(np.mean([v["iou"] for v in json.loads(p.read_text()).values()])) if p.is_file() else None
        if key == "vlm":
            p = res / "v2_cholec80_ext_tissue_ALL_Ssr3_672_s48_t30_instrument.json"
            return float(np.mean([v["iou"] for v in json.loads(p.read_text()).values()])) if p.is_file() else None
        if key in ("dam4sam", "samurai") and chx_u:
            p = res / f"engine_{key}_cholec80_ext.json"
            if not p.is_file():
                return None
            ed = json.loads(p.read_text())
            u_ious = []
            for w in chx_u["windows"]:
                sk = f"c{w['video']}_{w['start']}_{w['label']}"
                rec = ed.get(sk)
                if not rec:
                    continue
                last = tuple(w["gt"][0])
                f_ov = []
                for fi in range(1, len(w["gt"])):
                    b = rec["box"].get(str(fi))
                    if b:
                        last = tuple(b)
                    f_ov.append(box_metrics(last, w["gt"][fi])[0])
                u_ious.append(float(np.mean(f_ov)))
            return float(np.mean(u_ious)) if u_ious else None
        return None

    def fmt_p(p):
        if p is None:
            return "--"
        return "$<$0.001" if p < 0.001 else f"{p:.3f}"

    syn_rows = [
        ("full", r"\textbf{Ours: Unified Full Tracker}", None),
        ("duo_muted", r"\quad Dual-Memory / CSRT (VLM muted)", "engines"),
        ("dam4sam_vlm", r"\quad Single-Engine Hybrid (DAM4SAM + VLM)", None),
        ("vlm", r"Ours: Standalone VLM Tracker (TbR, $S=48$)", None),
        ("dam4sam", "DAM4SAM (CVPR'25, Hiera-L)", "dam4sam"),
        ("samurai", "SAMURAI (Hiera-L, motion memory)", "samurai"),
        ("sam2l", "SAM~2.1-L (ICLR'25, Hiera-L)", "sam2l"),
        ("stark", "STARK-ST50 (ICCV'21, transformer)", "stark"),
        ("ostrack", "OSTrack (ECCV'22, ViT-B)", "ostrack"),
        ("csrt", "CSRT (IJCV'18, correlation filter)", "csrt"),
    ]
    syn_lines = []
    for idx, (k, lbl, pk) in enumerate(syn_rows):
        if idx == 4:
            syn_lines.append(r"\midrule")
        p = pooled[k]
        mds = f"{p['macro4_mean']:.3f}$\\pm${p['macro4_sd']:.3f}"
        m48 = f"{p['pooled48_mean']:.3f}$\\pm${p['pooled48_sd']:.3f}"
        p10 = f"{p['pooled48_p10']:.3f} ({p['units_below_03']}/48)"
        auc = f"{p['macro4_auc']:.3f}"
        sr50 = f"{p['macro4_sr50']:.1f}\\%"
        sr75 = f"{p['macro4_sr75']:.1f}\\%"
        fl = f"{p['macro4_fail_rate']:.1f}\\%"
        chv = chx_mean_of(k)
        chs = f"{chv:.3f}" if chv is not None else "--"
        if k == "full":
            mds, m48, p10, auc, sr50, sr75, fl = [f"\\textbf{{{x}}}" for x in (mds, m48, p10, auc, sr50, sr75, fl)]
            st_col = "Reference"
        elif k == "dam4sam_vlm" and chv is not None:
            chs = f"\\textbf{{{chs}}}"
            st_col = "--"
        elif pk and pk in pstats:
            r = pstats[pk]
            pv = r["p"] if pk == "engines" else r.get("p_holm")
            p_lbl = f"$p={pv:.3f}$" if (pk == "engines" and pv is not None) else fmt_p(pv)
            d_val = r["diff"]
            d_str = f"{d_val:+.3f}" if abs(d_val) >= 5e-4 else f"{d_val:+.4f}"
            lo_str = f"{r['ci'][0]:+.3f}" if abs(r["ci"][0]) >= 5e-4 else f"{r['ci'][0]:+.4f}"
            hi_str = f"{r['ci'][1]:+.3f}" if abs(r["ci"][1]) >= 5e-4 else f"{r['ci'][1]:+.4f}"
            st_col = f"{d_str} [{lo_str}, {hi_str}] ({p_lbl})"
        else:
            st_col = "--"
        syn_lines.append(f"{lbl} & {mds} & {m48} & {p10} & {auc} & {sr50} & {sr75} & {fl} & {chs} & {st_col} \\\\")
    (R1 / "manuscript" / "tab_synthesis.tex").write_text("\n".join(syn_lines) + "\n", encoding="utf-8")

    # Write LaTeX body `manuscript/tab_multimetric_a8.tex`
    lines = []
    lines.append(r"\multicolumn{9}{l}{\emph{Panel A: Tracking across 48 units and four benchmarks}} \\")
    lines.append(r"Method & 48-unit mean$\pm$SD & 4-set mean$\pm$SD & 48-unit median & $P_{10}$ (below 0.3) & SR$_{0.5}$ & SR$_{0.75}$ & NormP & Fail \\")
    label_p = [
        ("full", r"\textbf{Ours: Unified Full Tracker}"),
        ("duo_muted", "Dual-Memory / CSRT (VLM muted)"),
        ("dam4sam_vlm", "Single-Engine Hybrid (DAM4SAM + VLM)"),
        ("dam4sam", "DAM4SAM (standalone baseline)"),
        ("samurai", "SAMURAI (standalone baseline)"),
        ("sam2l", "SAM~2.1-L (standalone baseline)"),
        ("ostrack", "OSTrack (official ViT-B)"),
        ("csrt", "CSRT (OpenCV default)"),
        ("vlm", "Ours: VLM tracker alone (TbR)"),
    ]
    for k, name in label_p:
        p = pooled[k]
        m48 = f"{p['pooled48_mean']:.3f}$\\pm${p['pooled48_sd']:.3f}"
        mds = f"{p['macro4_mean']:.3f}$\\pm${p['macro4_sd']:.3f}"
        p10 = f"{p['pooled48_p10']:.3f} ({p['units_below_03']}/48)"
        sr50 = f"{p['macro4_sr50']:.1f}\\%"
        sr75 = f"{p['macro4_sr75']:.1f}\\%"
        np20 = f"{p['macro4_norm_prec']:.1f}\\%"
        fl = f"{p['macro4_fail_rate']:.1f}\\%"
        med = f"{p['pooled48_median']:.3f}"
        if k == "full":
            lines.append(f"{name} & {m48} & \\textbf{{{mds}}} & {med} & \\textbf{{{p10}}} & {sr50} & {sr75} & {np20} & {fl} \\\\")
        else:
            lines.append(f"{name} & {m48} & {mds} & {med} & {p10} & {sr50} & {sr75} & {np20} & {fl} \\\\")

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\emph{Panel B: EndoVis~2017 Instrument Instances ($n=22$ Instances, 1,944 Scored Frames; Dispersion Across Instances)}} \\")
    unit_header = r"Method & Mean$\pm$SD & Median & AUC & SR$_{0.5}$ & SR$_{0.75}$ & P@20px & NormP & Fail \\"
    lines.append(unit_header)
    ev_rows = [
        ("full", r"\textbf{Ours: Unified Full Tracker}"),
        ("duo_muted", "Dual-Memory / CSRT (VLM muted)"),
        ("samurai", "SAMURAI (standalone baseline)"),
        ("dam4sam_vlm", "Single-Engine Hybrid (DAM4SAM + VLM)"),
        ("dam4sam", "DAM4SAM (standalone baseline)"),
        ("sam2l", "SAM~2.1-L (standalone baseline)"),
        ("ostrack", "OSTrack (official ViT-B)"),
        ("csrt", "CSRT (OpenCV default)"),
        ("vlm", "Ours: VLM tracker alone (TbR)"),
        ("notta", "VLM tracker, no adaptation"),
    ]
    for k, name in ev_rows:
        r = clean_per_ds["ev"][k]
        msd = f"{r['iou_mean']:.3f}$\\pm${r['iou_sd']:.3f}"
        med = f"{r['iou_median']:.3f}"
        auc = f"{r['auc']:.3f}"
        sr50 = f"{r['sr50']:.1f}\\%"
        sr75 = f"{r['sr75']:.1f}\\%"
        p20 = f"{r['prec20px']:.1f}\\%"
        np20 = f"{r['norm_prec']:.1f}\\%"
        fl = f"{r['fail_rate']:.1f}\\%"
        lines.append(f"{name} & {msd} & {med} & {auc} & {sr50} & {sr75} & {p20} & {np20} & {fl} \\\\")

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\emph{Panel C: Standalone VLM One-Shot Adaptation Gains (No Adaptation vs.\ TbR Across TrackVes-20 and Chessboard-11)}} \\")
    lines.append(unit_header)
    for ds_key, ds_lbl in [("tv20", "TrackVes-20 ($n=8$)"), ("cb", "Chessboard ($n=11$)")]:
        for k, sub in [("notta", "no adaptation"), ("vlm", "with TbR ($S=48$)")]:
            r = clean_per_ds[ds_key][k]
            nm = f"{ds_lbl}: VLM {sub}"
            if k == "vlm":
                nm = f"\\textbf{{{nm}}}"
            lines.append(
                f"{nm} & {r['iou_mean']:.3f}$\\pm${r['iou_sd']:.3f} & {r['iou_median']:.3f} & {r['auc']:.3f} & "
                f"{r['sr50']:.1f}\\% & {r['sr75']:.1f}\\% & {r['prec20px']:.1f}\\% & {r['norm_prec']:.1f}\\% & {r['fail_rate']:.1f}\\% \\\\"
            )

    (R1 / "manuscript" / "tab_multimetric_a8.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved results/multimetric_summary.json and manuscript/tab_multimetric_a8.tex")


if __name__ == "__main__":
    main()
