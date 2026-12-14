"""Fig. 5 (manuscript/figs/fig_synthesis_r1.pdf, .png): 4-Panel Cross-Morphology Statistical Synthesis.
Nature BME / IEEE TMI multi-panel publication layout:
  (a) Paired Forest Plot of IoU differences (Ours - Competitor, with 95% Bootstrap CIs) across all 5 benchmarks;
  (b) 48-Unit Distribution & Worst-Decile Tail Floor (P10) box + jittered scatter plot color-coded by morphology;
  (c) One-Shot TbR Specialization Slope Chart (S = 0 -> S = 48 standalone VLM IoU across all 5 datasets);
  (d) Sequential Batch-Size-1 Accuracy-Speed-Safety Bubble Trade-Off against the 25 fps real-time boundary.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS, ROOT


def boot_diff_ci(a, b, rng):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mu = float(d.mean())
    bs = rng.choice(d, size=(5000, len(d)), replace=True).mean(axis=1)
    return mu, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
    })
    rng = np.random.default_rng(0)
    S = json.load(open(os.path.join(RESULTS, "summary.json"), encoding="utf-8"))
    MM = json.load(open(os.path.join(RESULTS, "multimetric_summary.json"), encoding="utf-8"))
    CHX = json.load(open(os.path.join(RESULTS, "cholec80_ext_v2.json"), encoding="utf-8"))
    CHU = json.load(open(os.path.join(RESULTS, "cholec80_ext_units.json"), encoding="utf-8"))

    fig, axes = plt.subplots(1, 4, figsize=(7.35, 2.42), gridspec_kw={"width_ratios": [1.14, 1.12, 1.04, 1.06], "wspace": 0.42})
    fig.subplots_adjust(left=0.095, right=0.992, bottom=0.20, top=0.87)

    # =========================================================================
    # PANEL (a): Paired Forest Plot of Delta IoU across 5 benchmarks
    # =========================================================================
    ax = axes[0]
    full_tag_ev = "v2:ShyV2_sr3_672_s48_t30_pk_Eduo_instrument"
    full_tag_tv = "v2:ShyV2_sr3_672_s48_t30_pk_Eduo_tissue"
    full_tag_sg = "v2:ShyV2_sr3_672_s48_t30_pk_Eduo_tissue"
    full_tag_cb = "v2:ShyV2_sr3_672_s48_t30_pk_Eduo_auto"

    ev_vids = sorted(S["tables"]["endovis_video"][full_tag_ev], key=int)
    tv_seqs = ["EV1", "EV2", "EV3", "IV1", "IV3", "IV4", "IV5", "IV6"]
    sg_seqs = S["cross"]["surgt"]["seqs"]
    cb_seqs = S["cross"]["chess"]["seqs"]

    # Cholec80-40 per-window IoUs
    from make_multimetric_table import box_metrics
    chx_ours = [CHX["duo_v2_vlm"][f"c{w['video']}_{w['start']}_{w['label']}"]["iou"] for w in CHU["windows"]]
    chx_comp = {}
    for ck in ("samurai", "dam4sam"):
        ed = json.load(open(os.path.join(RESULTS, f"engine_{ck}_cholec80_ext.json"), encoding="utf-8"))
        arr = []
        for w in CHU["windows"]:
            rec = ed[f"c{w['video']}_{w['start']}_{w['label']}"]
            last = tuple(w["gt"][0])
            fov = []
            for fi in range(1, len(w["gt"])):
                b = rec["box"].get(str(fi))
                if b:
                    last = tuple(b)
                fov.append(box_metrics(last, w["gt"][fi])[0])
            arr.append(float(np.mean(fov)))
        chx_comp[ck] = arr

    cohorts = [
        ("EndoVis-22\n(9 videos)", [S["tables"]["endovis_video"][full_tag_ev][v] for v in ev_vids],
         lambda m: [S["tables"]["endovis_video"][m][v] for v in ev_vids]),
        ("Cholec80-40\n(1 fps ext.)", chx_ours, lambda m: chx_comp.get(m)),
        ("TrackVes-Full\n(31.6k fr.)", [S["tables"]["trackves_long"][full_tag_tv][s] for s in tv_seqs],
         lambda m: [S["tables"]["trackves_long"][m][s] for s in tv_seqs]),
        ("SurgT-20\n(patches)", [S["cross"]["surgt"]["table"][full_tag_sg][s] for s in sg_seqs],
         lambda m: [S["cross"]["surgt"]["table"][m][s] for s in sg_seqs]),
        ("Chessboard-11\n(out-of-dom.)", [S["cross"]["chess"]["table"][full_tag_cb][s] for s in cb_seqs],
         lambda m: [S["cross"]["chess"]["table"][m][s] for s in cb_seqs]),
    ]

    y_base = np.arange(len(cohorts))[::-1]
    comps = [("samurai", "vs. SAMURAI", "#1D5B9B", 0.16), ("dam4sam", "vs. DAM4SAM", "#2A9D8F", -0.16)]
    ax.axvline(0.0, color="#64748B", lw=0.7, ls="--", zorder=1)
    for mkey, mlbl, col, dy in comps:
        ys, mus, los, his = [], [], [], []
        for yi, (_, a_vec, b_fn) in zip(y_base, cohorts):
            b_vec = b_fn(mkey)
            if b_vec is None:
                continue
            mu, lo, hi = boot_diff_ci(a_vec, b_vec, rng)
            ys.append(yi + dy); mus.append(mu); los.append(mu - lo); his.append(hi - mu)
        ax.errorbar(mus, ys, xerr=[los, his], fmt="o", color=col, markersize=3.6, elinewidth=0.9, capsize=1.8, capthick=0.8, label=mlbl, zorder=3)

    ax.set_yticks(y_base)
    ax.set_yticklabels([c[0] for c in cohorts], fontsize=5.6, color="#0F172A")
    ax.set_xlabel("$\\Delta$IoU (Ours $-$ Baseline)", fontsize=6.0, color="#0F172A")
    ax.set_title("a  Paired gain [95% CI]", loc="left", fontsize=7.0, fontweight="bold", color="#0F172A", pad=5)
    ax.tick_params(axis="x", labelsize=5.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls=":", lw=0.4, alpha=0.5)
    ax.legend(fontsize=5.2, loc="lower right", frameon=True, facecolor="white", edgecolor="none", handletextpad=0.3)

    # =========================================================================
    # PANEL (b): 48-Unit Distribution & Worst-Decile Tail Floor (P10)
    # =========================================================================
    ax = axes[1]
    P = MM["pooled_48_units_and_4_benchmarks"]
    m_order = [
        ("full", "Ours\n(Unified)", "#B8252B"),
        ("dam4sam", "DAM4SAM", "#2A9D8F"),
        ("samurai", "SAMURAI", "#1D5B9B"),
        ("sam2l", "SAM 2.1-L", "#577590"),
        ("ostrack", "OSTrack", "#8C5E3C"),
        ("csrt", "CSRT", "#9AA5B4"),
    ]
    ypos = np.arange(len(m_order))[::-1]
    for yi, (mk, mlbl, col) in zip(ypos, m_order):
        u48 = np.array(P[mk]["unit48_ious"])
        p10 = P[mk]["pooled48_p10"]
        bp = ax.boxplot([u48], positions=[yi], vert=False, widths=0.46, showfliers=False, patch_artist=True,
                        boxprops=dict(facecolor=col, alpha=0.22, edgecolor=col, lw=0.75),
                        medianprops=dict(color=col, lw=1.3),
                        whiskerprops=dict(color=col, lw=0.65),
                        capprops=dict(color=col, lw=0.65))
        jit = rng.uniform(-0.14, 0.14, size=len(u48))
        ax.scatter(u48, yi + jit, s=4.5, color=col, alpha=0.55, edgecolors="none", zorder=3)
        ax.plot([p10, p10], [yi - 0.27, yi + 0.27], color="#0F172A" if mk != "full" else "#B8252B", lw=1.1, ls="-", zorder=4)
        ax.text(max(0.02, p10 - 0.02), yi + 0.30, f"$P_{{10}}$={p10:.2f}", fontsize=4.8, ha="center",
                color="#B8252B" if mk == "full" else "#334155", fontweight="bold" if mk == "full" else "normal")

    ax.set_yticks(ypos)
    ax.set_yticklabels([m[1] for m in m_order], fontsize=5.6, color="#0F172A")
    ax.set_xlim(0.0, 1.03)
    ax.set_xlabel("Per-unit IoU ($N=48$ units)", fontsize=6.0, color="#0F172A")
    ax.set_title("b  48-unit tail reliability", loc="left", fontsize=7.0, fontweight="bold", color="#0F172A", pad=5)
    ax.tick_params(axis="x", labelsize=5.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls=":", lw=0.4, alpha=0.5)

    # =========================================================================
    # PANEL (c): One-Shot TbR Specialization Slope Chart (S=0 -> S=48)
    # =========================================================================
    ax = axes[2]
    D = MM["per_dataset"]
    chx_vlm0 = float(np.mean([v["iou"] for v in json.load(open(os.path.join(RESULTS, "v2_cholec80_ext_tissue_ALL_Ssr3_672_s48_t30_notta_instrument.json"))).values()]))
    chx_vlm1 = float(np.mean([v["iou"] for v in json.load(open(os.path.join(RESULTS, "v2_cholec80_ext_tissue_ALL_Ssr3_672_s48_t30_instrument.json"))).values()]))
    slopes = [
        ("Chessboard", D["cb"]["notta"]["iou_mean"], D["cb"]["vlm"]["iou_mean"], "#B8252B"),
        ("TrackVes-20", D["tv20"]["notta"]["iou_mean"], D["tv20"]["vlm"]["iou_mean"], "#1D5B9B"),
        ("EndoVis-22", D["ev"]["notta"]["iou_mean"], D["ev"]["vlm"]["iou_mean"], "#2A9D8F"),
        ("Cholec80-40", chx_vlm0, chx_vlm1, "#D97706"),
        ("SurgT-20", D["sg"]["notta"]["iou_mean"], D["sg"]["vlm"]["iou_mean"], "#64748B"),
    ]
    for lbl, v0, v1, col in slopes:
        ax.plot([0, 1], [v0, v1], marker="o", markersize=3.6, lw=1.2, color=col)
        ax.text(-0.06, v0, f"{v0:.2f}", fontsize=4.8, ha="right", va="center", color=col)
        ax.text(1.06, v1, f"{v1:.2f} {lbl}", fontsize=4.65, ha="left", va="center", color=col, fontweight="bold")

    ax.set_xlim(-0.34, 2.34)
    ax.set_ylim(-0.03, 0.92)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No TTA\n($S{=}0$)", "+TbR\n($S{=}48$)"], fontsize=5.5, color="#0F172A")
    ax.set_ylabel("Standalone VLM IoU", fontsize=5.9, color="#0F172A", labelpad=2)
    ax.set_title("c  One-shot TbR gain", loc="left", fontsize=6.9, fontweight="bold", color="#0F172A", pad=5)
    ax.tick_params(axis="y", labelsize=5.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.5)

    # =========================================================================
    # PANEL (d): Accuracy-Speed-Safety Bubble Trade-Off (Batch Size 1)
    # =========================================================================
    ax = axes[3]
    # (fps_bs1, macro4_mean, fail_pct, label, color, tx, ty, ha)
    pts = [
        (2.4, P["full"]["macro4_mean"], P["full"]["macro4_fail_rate"], "Ours (Unified)\n2.6% fail", "#B8252B", 0.40, 0.850, "left"),
        (3.8, P["dam4sam_vlm"]["macro4_mean"], P["dam4sam_vlm"]["macro4_fail_rate"], "Ours (1-Eng.)", "#E07A5F", 6.8, 0.812, "left"),
        (5.0, P["dam4sam"]["macro4_mean"], P["dam4sam"]["macro4_fail_rate"], "DAM4SAM", "#2A9D8F", 1.15, 0.722, "center"),
        (5.0, P["samurai"]["macro4_mean"], P["samurai"]["macro4_fail_rate"], "SAMURAI", "#1D5B9B", 8.6, 0.762, "left"),
        (0.53, P["vlm"]["macro4_mean"], P["vlm"]["macro4_fail_rate"], "TbR-VLM\nalone", "#D97706", 0.56, 0.568, "center"),
        (22.0, P["ostrack"]["macro4_mean"], P["ostrack"]["macro4_fail_rate"], "OSTrack", "#8C5E3C", 13.5, 0.698, "right"),
        (39.0, P["csrt"]["macro4_mean"], P["csrt"]["macro4_fail_rate"], "CSRT\n(39 fps)", "#64748B", 31.0, 0.618, "left"),
    ]
    ax.axvline(25.0, color="#DC2626", lw=0.75, ls="--", alpha=0.75)
    ax.text(21.5, 0.506, "25 fps\nreal-time", fontsize=4.65, color="#DC2626", ha="right",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.88))
    for fps_v, iou_v, fail_v, lbl, col, tx, ty, ha in pts:
        sz = max(24.0, 110.0 - 4.0 * fail_v)   # larger bubble = safer (lower failure rate)
        ax.scatter([fps_v], [iou_v], s=sz, color=col, alpha=0.82, edgecolors="#0F172A", linewidths=0.5, zorder=4)
        ax.text(tx, ty, lbl, fontsize=4.65, ha=ha, va="center", color=col,
                fontweight="bold" if "Ours (Unified)" in lbl else "normal",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.85), zorder=5)

    ax.set_xscale("log")
    ax.set_xlim(0.32, 92.0)
    ax.set_ylim(0.49, 0.885)
    ax.set_xlabel("Sequential speed (fps, log)", fontsize=5.9, color="#0F172A")
    ax.set_ylabel("4-benchmark mean IoU", fontsize=5.9, color="#0F172A", labelpad=2)
    ax.set_title("d  Speed\u2013accuracy\u2013safety", loc="left", fontsize=6.9, fontweight="bold", color="#0F172A", pad=5)
    ax.tick_params(labelsize=5.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, ls=":", lw=0.4, alpha=0.5)

    out = os.path.join(ROOT, "manuscript", "figs", "fig_synthesis_r1.pdf")
    plt.savefig(out, bbox_inches="tight")
    plt.savefig(out.replace(".pdf", ".png"), dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    main()
