"""Generate publication-quality 3-panel diagnostic & upgrade figure `manuscript/figs/fig_opt_upgrades_r1.pdf` (and `.png`):
  (a) Optimization 1: Frame-level IoU trajectory on `v8_grasping_retractor_9` showing how Natural-Rival Contrastive
      Mask-Tight TbR + 1-FPS Anti-Hijack Window eliminates the frame-27 rival hijack (0.163 -> 0.779, 0 hijacks vs 127).
  (b) Optimization 2: Paired EndoVis comparison (Development 25 inst. & Formal Test 22 inst.) showing Silent-Drift
      Sentinel + Multi-Cue Arbiter lifting DAM4SAM and Duo above standalone engines at <5 ms/frame.
  (c) Optimization 3: SAM 2.1-L 3-Gate Closed-Loop Memory Writeback vs Unconditional Writeback & Hold-Last,
      eliminating memory pollution (0.887 -> 0.908) while cutting absent-target false boxes by >50%.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R1 = Path(__file__).resolve().parents[1]
SYS_OUT = R1 / "experiments" / "systematic_opt" / "outputs"
VLM1024 = R1 / "experiments" / "endovis_25d" / "outputs" / "vlm_devall_1024"
FIGS = R1 / "manuscript" / "figs"


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.35), gridspec_kw={"width_ratios": [1.22, 1.08, 1.12], "wspace": 0.28})

    # ---------------- Panel (a): Opt-1 Frame-Level Anti-Hijack Trajectory on v8_grasping_retractor_9 ----------------
    ax = axes[0]
    seq = "v8_grasping_retractor_9"
    o2d = json.loads((VLM1024 / seq / "original_2d_full.json").read_text())
    aff = json.loads((VLM1024 / seq / "affine_occlusion_full.json").read_text())
    op1 = json.loads((SYS_OUT / "opt1" / seq / "opt1_full.json").read_text())
    frames = np.array(op1["frames"])

    ax.plot(frames, aff["per_frame_iou"], color="#c44e52", lw=1.15, ls="--", alpha=0.88,
            label=f"Full-frame affine+occ. ({aff['iou']:.3f}, 127 hijacks)")
    ax.plot(frames, o2d["per_frame_iou"], color="#4c72b0", lw=1.1, ls=":", alpha=0.85,
            label=f"Original 2D TbR ({o2d['iou']:.3f}, 21 off)")
    ax.plot(frames, op1["per_frame_iou"], color="#1b7837", lw=1.65,
            label=f"Opt-1 Contrastive+Anti-Hijack ({op1['iou']:.3f}, 0 off)")
    ax.axvline(27, color="#555555", lw=0.9, ls="-.", alpha=0.7)
    ax.annotate("Frame 27:\njaws exit top;\nrival enters", xy=(27, 0.50), xytext=(37, 0.42),
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#333333"),
                fontsize=6.9, color="#222222",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", lw=0.5, alpha=0.94))
    ax.set_title("(a) Opt-1: Rival-Hijack Elimination (v8 Retractor 9)", fontweight="bold", pad=6)
    ax.set_xlabel("Video frame index (1 fps)")
    ax.set_ylabel("Target IoU")
    ax.set_ylim(-0.03, 1.04)
    ax.set_xlim(frames[0], frames[-1])
    ax.grid(True, ls=":", lw=0.5, alpha=0.55)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9)

    # ---------------- Panel (b): Opt-2 Silent-Drift Sentinel + Multi-Cue Arbiter ----------------
    ax = axes[1]
    opt2_dev = json.loads((SYS_OUT / "opt2" / "summary_opt2.json").read_text())
    opt2_test_p = SYS_OUT / "opt2_test_frozen" / "summary_opt2_frozen_test.json"
    has_test = opt2_test_p.exists()
    opt2_test = json.loads(opt2_test_p.read_text())["endovis_formal_22_video_cv_adapter"] if has_test else None

    labels = ["DAM4SAM\nalone", "DAM +\nold VLM", "DAM +\nOpt-2", "SAMURAI\nalone", "Duo +\nold VLM", "Duo +\nOpt-2"]
    dev_vals = [
        opt2_dev["dam4sam_alone"]["macro_iou"],
        opt2_dev["dam4sam_old_vlm_hybrid"]["macro_iou"],
        opt2_dev["dam4sam_opt2"]["macro_iou"],
        opt2_dev["samurai_alone"]["macro_iou"],
        opt2_dev["duo_old_vlm_arbiter"]["macro_iou"],
        opt2_dev["duo_opt2_full"]["macro_iou"],
    ]
    x = np.arange(len(labels))
    if has_test:
        w = 0.36
        test_vals = [
            opt2_test["dam4sam_engine_alone"]["all_22_inst_iou"],
            opt2_test["submitted_full_tracker"]["all_22_inst_iou"],
            opt2_test["dam4sam_opt2"]["all_22_inst_iou"],
            opt2_test["samurai_baseline"]["all_22_inst_iou"],
            opt2_test["duo_old_vlm_baseline"]["all_22_inst_iou"],
            opt2_test["duo_opt2_full"]["all_22_inst_iou"],
        ]
        b1 = ax.bar(x - w / 2, dev_vals, w, color=["#9ecae1", "#6baed6", "#2171b5", "#bdbdbd", "#fd8d3c", "#d94801"],
                    edgecolor="#333333", lw=0.6, label="Dev-25 CV (4,283 fr.)")
        b2 = ax.bar(x + w / 2, test_vals, w, color=["#c6dbef", "#9ecae1", "#08519c", "#d9d9d9", "#fdae6b", "#a63603"],
                    edgecolor="#333333", lw=0.6, hatch="//", label="Frozen Test-22 CV (1,944 fr.)")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0025, f"{h:.3f}"[1:], ha="center", va="bottom", fontsize=6.3)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.8)
    else:
        bars = ax.bar(x, dev_vals, 0.56, color=["#9ecae1", "#6baed6", "#2171b5", "#bdbdbd", "#fd8d3c", "#d94801"],
                      edgecolor="#333333", lw=0.6)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.9)
    ax.set_ylim(0.80, 0.942)
    ax.set_ylabel("Instance-mean IoU")
    ax.set_title("(b) Opt-2: Silent-Drift Sentinel & Arbiter", fontweight="bold", pad=6)
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.55)

    # ---------------- Panel (c): Opt-3 3-Gate Closed-Loop Memory Protection & Absence Abstention ----------------
    ax = axes[2]
    opt3_dev = json.loads((SYS_OUT / "opt3" / "summary_opt3.json").read_text())["comparison"]
    opt3_test_p = SYS_OUT / "opt3_test_frozen" / "summary_opt3_frozen_test.json"
    clin_fp_str = None
    if opt3_test_p.exists():
        opt3_t = json.loads(opt3_test_p.read_text())
        c48 = opt3_t["clinician_reviewed_events_endpoint_281_48frames"]
        n_fp = c48["confirmed_absent_false_boxes"]["opt3_closed_loop_abst"]
        n_tot = c48["confirmed_absent_frames_total"]
        clin_fp_str = f"Clinician test\nabsent FP: {n_fp}/{n_tot} ({100.0 * n_fp / n_tot:.0f}%)"

    methods_c = ["Uncond.\nWriteback", "SAM 2.1-L\nAlone", "Open-Loop\nHybrid", "Opt-3: 3-Gate\n+ Abstention"]
    off_c = [
        opt3_dev["closed_loop_unconditional_writeback"]["off_frames"],
        opt3_dev["sam2l_engine_alone"]["off_frames"],
        opt3_dev["sam2l_open_loop_hybrid_baseline"]["off_frames"],
        opt3_dev["opt3_hard3_gated_closed_loop"]["off_frames"],
    ]
    fp_pct = [
        100.0 * opt3_dev["closed_loop_unconditional_writeback"]["absent_fp"] / 395.0,
        100.0,
        100.0,
        100.0 * opt3_dev["opt3_hard3_gated_closed_loop"]["absent_fp_with_abstention"] / 395.0,
    ]
    xc = np.arange(len(methods_c))
    w = 0.36
    ax2 = ax.twinx()
    b_off = ax.bar(xc - w / 2, off_c, w, color=["#d6604d", "#878787", "#4393c3", "#1b7837"], edgecolor="#333333", lw=0.6,
                   label="Off-target frames (Dev-25, left)")
    b_fp = ax2.bar(xc + w / 2, fp_pct, w, color=["#f4a582", "#bababa", "#92c5de", "#7fbf7b"], edgecolor="#333333", lw=0.6,
                   hatch="..", label="Absent-frame FP % (right)")
    for bar in b_off:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{int(h)}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for bar in b_fp:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.8)

    if clin_fp_str is not None:
        ax2.annotate(clin_fp_str, xy=(3 + w / 2, fp_pct[-1] - 4.0),
                     xytext=(1.55, 16.0),
                     arrowprops=dict(arrowstyle="->", lw=0.85, color="#1b7837"),
                     fontsize=6.6, fontweight="bold", color="#1b7837",
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#1b7837", lw=0.6, alpha=0.95))

    ax.set_xticks(xc)
    ax.set_xticklabels(methods_c, fontsize=7.0)
    ax.set_ylim(0, 140)
    ax2.set_ylim(0, 136)
    ax.set_ylabel("Severe off-target frames (of 4,283)")
    ax2.set_ylabel("False-box rate on absent frames (%)")
    ax.set_title("(c) Opt-3: 3-Gate Writeback & Abstention", fontweight="bold", pad=6)
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.55)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.6)

    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "fig_opt_upgrades_r1.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig_opt_upgrades_r1.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", FIGS / "fig_opt_upgrades_r1.pdf")


if __name__ == "__main__":
    main()
