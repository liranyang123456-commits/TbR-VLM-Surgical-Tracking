"""Fig. 3 (manuscript/figs/fig_motion_r1.pdf, .png): Motion-stratified tracking robustness.
Redesigned to top-journal Nature BME / IEEE TMI visual standard:
  - Top/right-despined publication subplots with muted Okabe-Ito academic palette;
  - Bootstrap 95% CI whiskers computed directly across evaluation frames per tertile;
  - Cleanly formatted speed intervals (bottom row normalized in x10^-2 target-widths/frame,
    eliminating raw unformatted floating-point strings like '0.00518-0.0165').
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import FULL, SAM2L_BASELINE, VLM2
from common import RESULTS, ROOT, iou
from eval_units import get_units


def load(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}


def methods_for(src, rule, dom):
    m = {
        "ours": (f"v2_{src}_{rule}_{FULL}_{dom}.json", None),
        "vlm": (f"v2_{src}_{rule}_{VLM2}_{dom}.json", None),
        "sam2l": (f"v2_{src}_{rule}_{SAM2L_BASELINE}_{dom}.json", None),
        "dam4sam": (f"deep2_{src}.json", "dam4sam"),
        "samurai": (f"deep2_{src}.json", "samurai"),
        "ostrack": (f"deep_{src}.json", "ostrack"),
        "csrt": (f"baselines_{src}.json", "csrt"),
    }
    out = {}
    for k, (fn, sub) in m.items():
        d = load(fn)
        out[k] = d.get(sub, {}) if sub else d
    return out


def boot_mean_ci(arr, rng):
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mu = float(arr.mean())
    b = rng.choice(arr, size=(2000, len(arr)), replace=True).mean(axis=1)
    return mu, mu - float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)) - mu


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
    })

    names = [
        ("ours", "Ours (Unified)"),
        ("vlm", "Ours (TbR-VLM)"),
        ("samurai", "SAMURAI"),
        ("dam4sam", "DAM4SAM"),
        ("sam2l", "SAM 2.1-L"),
        ("ostrack", "OSTrack"),
        ("csrt", "CSRT"),
    ]
    colors = ["#B8252B", "#E07A5F", "#1D5B9B", "#2A9D8F", "#577590", "#8C5E3C", "#9AA5B4"]
    sets = [
        ("trackves60", "trackves60", "fold", "tissue", "TrackVes-60 (Deformable Vessels)"),
        ("endovis", "endovis", "tissue_ALL", "instrument", "EndoVis 2017 (Robotic Instruments)"),
        ("surgt", "surgt", "tissue_ALL", "tissue", "SurgT (Surface Tissue Patches)"),
    ]

    rng = np.random.default_rng(42)
    recs_by_ds = {}
    for us, src, rule, dom, _ in sets:
        mdata = methods_for(src, rule, dom)
        rows = []
        for u in get_units(us):
            frames = [u["init_frame"]] + u["eval_frames"]
            for prev, f in zip(frames[:-1], frames[1:]):
                g0, g1 = u["gt"][prev], u["gt"][f]
                sp = math.hypot(g1[0] + g1[2] / 2 - g0[0] - g0[2] / 2, g1[1] + g1[3] / 2 - g0[1] - g0[3] / 2) / (f - prev)
                rec = {"px": sp, "rel": 100.0 * sp / max(1.0, math.sqrt(g1[2] * g1[3]))}
                for k, d in mdata.items():
                    r = d.get(u["seq"])
                    if r is not None:
                        rec[k] = iou(tuple(r["pred"].get(str(f)) or (0, 0, 0, 0)), g1)
                rows.append(rec)
        recs_by_ds[us] = rows

    fig, axes = plt.subplots(2, 3, figsize=(7.25, 2.75), sharey=True)
    for col, (us, _, _, _, title) in enumerate(sets):
        rows = recs_by_ds[us]
        for row_idx, (key, ylab, unit_sfx) in enumerate([
            ("px", "Mean IoU\n(raw speed, px/fr.)", "px/fr."),
            ("rel", "Mean IoU\n(norm. speed, $\\times10^{-2}$)", "$\\times10^{-2}$"),
        ]):
            ax = axes[row_idx, col]
            vals = np.array([r[key] for r in rows])
            q1, q2 = np.quantile(vals, [1 / 3, 2 / 3])
            edges = [(-np.inf, q1, "Slow"), (q1, q2, "Medium"), (q2, np.inf, "Fast")]

            x = np.arange(3)
            w = 0.80 / len(names)
            xtick_lbls = []
            for bi, (lo, hi, blab) in enumerate(edges):
                sub = [r for r in rows if lo < r[key] <= hi]
                r_lo = vals.min() if np.isinf(lo) else lo
                r_hi = vals.max() if np.isinf(hi) else hi
                xtick_lbls.append(f"{blab} ($n$={len(sub)})\n[{r_lo:.2f}, {r_hi:.2f}]")

            for mi, ((k, lab), c) in enumerate(zip(names, colors)):
                means, err_lo, err_hi = [], [], []
                for lo, hi, _ in edges:
                    arr = [r[k] for r in rows if lo < r[key] <= hi and k in r]
                    mu, elo, ehi = boot_mean_ci(arr, rng)
                    means.append(mu); err_lo.append(elo); err_hi.append(ehi)
                pos = x + (mi - (len(names) - 1) / 2.0) * w
                ax.bar(pos, means, w * 0.92, label=lab, color=c, edgecolor="none", zorder=3)
                ax.errorbar(pos, means, yerr=[err_lo, err_hi], fmt="none", ecolor="#222831", elinewidth=0.45, capsize=1.1, capthick=0.45, zorder=4)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_xticks(x)
            ax.set_xticklabels(xtick_lbls, fontsize=5.7, color="#1E293B")
            ax.tick_params(axis="y", labelsize=6.0, colors="#1E293B")
            ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.45, zorder=0)
            ax.set_ylim(0.0, 1.03)
            if row_idx == 0:
                ax.set_title(title, fontsize=7.2, fontweight="bold", color="#0F172A", pad=5)
            if col == 0:
                ax.set_ylabel(ylab, fontsize=6.2, color="#0F172A")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=6.0, frameon=False,
               bbox_to_anchor=(0.5, 1.005), handlelength=1.15, handletextpad=0.4, columnspacing=1.1)
    plt.tight_layout(pad=0.35, h_pad=0.65, w_pad=0.55, rect=(0, 0, 1, 0.92))
    out = os.path.join(ROOT, "manuscript", "figs", "fig_motion_r1.pdf")
    plt.savefig(out)
    plt.savefig(out.replace(".pdf", ".png"), dpi=220)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    main()
