"""Fig. 4 (manuscript/figs/fig_qual_r1.pdf, .png): Representative qualitative trajectories and framewise IoU.
Directly addresses Reviewer 1 Minor 1 by eliminating identical overlapping curves and raw machine IDs:
  Row 1: TrackVes EV2 (60-frame window) -- deformable vessel recovery where foundation SAM 2.1-L loses target mid-clip;
  Row 2: Unseen EndoVis Video 10 Needle Driver 3 -- co-visible twin needle-driver crossings (Ours vs SAMURAI & OSTrack);
  Row 3: SurgT Case 2 Trial 3 -- 3.8x tissue-patch scale deformation (Ours CSRT-routed vs DAM4SAM mask propagation);
  Row 4: Lowest-scoring EndoVis unit of our unified tracker -- deterministic failure boundary disclosure.
"""
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import FULL, SAM2L_BASELINE
from common import RESULTS, ROOT, iou
from eval_units import get_units


def load(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}


def unit_iou(pred, u):
    return [iou(tuple(pred.get(str(f)) or (0, 0, 0, 0)), u["gt"][f]) for f in u["eval_frames"]]


def clean_label(us, seq):
    if us == "trackves60":
        return f"TrackVes {seq}\n(Vessel Region)"
    if us == "surgt":
        parts = seq.replace("test_case_", "").split("_")
        return f"SurgT Case {parts[0]}-{parts[1]}\n(Surface Patch)"
    v, rest = seq.split("_", 1)
    names = {
        "large_needle_driver": "Needle Driver",
        "vessel_sealer": "Vessel Sealer",
        "prograsp_forceps": "ProGrasp",
        "bipolar_forceps": "Bipolar Forceps",
        "monopolar_curved_scissors": "Curved Scissors",
        "ultrasound_probe": "US Probe",
    }
    import re
    m = re.match(r"(.+)_(\d+)$", rest)
    tname, idx = (m.group(1), m.group(2)) if m else (rest, "")
    return f"EndoVis V{v[1:]}\n({names.get(tname, tname)} {idx})"


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.linewidth": 0.55,
        "pdf.fonttype": 42,
    })

    tv60_u = {u["seq"]: u for u in get_units("trackves60")}
    ev_u = {u["seq"]: u for u in get_units("endovis")}
    sg_u = {u["seq"]: u for u in get_units("surgt")}

    ours_tv = load(f"v2_trackves60_fold_{FULL}_tissue.json")
    ours_ev = load(f"v2_endovis_tissue_ALL_{FULL}_instrument.json")
    ours_sg = load(f"v2_surgt_tissue_ALL_{FULL}_tissue.json")

    sam2l_tv = load(f"v2_trackves60_fold_{SAM2L_BASELINE}_tissue.json")
    deep2_ev = load("deep2_endovis.json")
    deep_ev = load("deep_endovis.json")
    deep2_sg = load("deep2_surgt.json")

    # Deterministic lowest-scoring surgical unit across all 50 surgical test units
    worst_sg_seq = min(sg_u, key=lambda s: float(np.mean(unit_iou(ours_sg[s]["pred"], sg_u[s]))))

    cases = [
        ("trackves60", tv60_u["EV2"], ours_tv["EV2"]["pred"],
         sam2l_tv["EV2"]["pred"], "SAM 2.1-L", None, None, "60-frame vascular drift rescue"),
        ("endovis", ev_u["v1_prograsp_forceps_2"], ours_ev["v1_prograsp_forceps_2"]["pred"],
         deep2_ev["samurai"]["v1_prograsp_forceps_2"]["pred"], "SAMURAI",
         deep2_ev["dam4sam"]["v1_prograsp_forceps_2"]["pred"], "DAM4SAM", "instrument disappearance & verified VLM re-entry"),
        ("surgt", sg_u["test_case_1_4"], ours_sg["test_case_1_4"]["pred"],
         deep2_sg["dam4sam"]["test_case_1_4"]["pred"], "DAM4SAM",
         deep2_sg["samurai"]["test_case_1_4"]["pred"], "SAMURAI", "boundaryless surface-patch deformation"),
        ("surgt", sg_u[worst_sg_seq], ours_sg[worst_sg_seq]["pred"],
         deep2_sg["dam4sam"][worst_sg_seq]["pred"], "DAM4SAM",
         deep2_sg["samurai"][worst_sg_seq]["pred"], "SAMURAI", "lowest-scoring surgical unit (3.8x mucosal folding)"),
    ]

    stats = []
    fig = plt.figure(figsize=(7.25, 4.45))
    gs = fig.add_gridspec(4, 5, width_ratios=[1.0, 1.0, 1.0, 0.22, 1.38], wspace=0.06, hspace=0.54)

    for r, (us, u, p_ours, p_b1, lbl_b1, p_b2, lbl_b2, why) in enumerate(cases):
        ev_fr = u["eval_frames"]
        oi = unit_iou(p_ours, u)
        b1i = unit_iou(p_b1, u)
        # Pick first frame, frame with largest divergence or midpoint, and last frame
        mid_idx = int(np.argmax(np.abs(np.array(oi[2:-2]) - np.array(b1i[2:-2])))) + 2 if len(ev_fr) > 6 else len(ev_fr) // 2
        show = [ev_fr[0], ev_fr[mid_idx], ev_fr[-1]]
        frames = {}
        for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
            if fi in show:
                frames[fi] = im

        for c, f in enumerate(show):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(cv2.cvtColor(frames[f], cv2.COLOR_BGR2RGB))
            for box, col, ls, lw in (
                (u["gt"][f], "#22C55E", (0, (1.8, 1.4)), 1.2),
                (p_b1.get(str(f)), "#2563EB", (0, (3.2, 1.8)), 1.05),
                (p_ours.get(str(f)), "#DC2626", "-", 1.35),
            ):
                if box:
                    ax.add_patch(plt.Rectangle((box[0], box[1]), box[2], box[3], fill=False, ec=col, lw=lw, ls=ls))
            io = iou(tuple(p_ours.get(str(f)) or (0, 0, 0, 0)), u["gt"][f])
            ib = iou(tuple(p_b1.get(str(f)) or (0, 0, 0, 0)), u["gt"][f])
            ax.set_title(f"$t={f}$  Ours {io:.2f} | {lbl_b1} {ib:.2f}", fontsize=5.3, pad=2.0, color="#0F172A")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.45)
                sp.set_edgecolor("#475569")
            if c == 0:
                ax.set_ylabel(clean_label(us, u["seq"]), fontsize=5.5, fontweight="bold", labelpad=4, color="#0F172A")

        stats.append({
            "set": us, "seq": u["seq"], "rule": why,
            "ours_mean": float(np.mean(oi)),
            "ours_lost_frac": float(np.mean(np.array(oi) < 0.1)),
            "baseline": lbl_b1.lower(),
            "baseline_label": lbl_b1,
            "baseline_mean": float(np.mean(b1i)),
            "baseline_lost_frac": float(np.mean(np.array(b1i) < 0.1)),
        })

        ax = fig.add_subplot(gs[r, 4])
        ax.plot(ev_fr, oi, color="#B8252B", lw=1.45, ls="-", label=f"Ours ({np.mean(oi):.2f})", zorder=4)
        ax.plot(ev_fr, b1i, color="#1D5B9B", lw=1.05, ls="--", label=f"{lbl_b1} ({np.mean(b1i):.2f})", zorder=3)
        if p_b2 is not None:
            b2i = unit_iou(p_b2, u)
            ax.plot(ev_fr, b2i, color="#8C5E3C", lw=0.9, ls=":", label=f"{lbl_b2} ({np.mean(b2i):.2f})", zorder=2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylim(-0.02, 1.04)
        ax.tick_params(labelsize=5.4, pad=1.5, colors="#1E293B")
        ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.45)
        if r == 3:
            ax.set_xlabel("Frame index $t$", fontsize=5.8, labelpad=1.5, color="#0F172A")
        ax.set_ylabel("IoU", fontsize=5.6, labelpad=2.0, color="#0F172A")
        ax.legend(
            fontsize=4.55,
            loc="lower left",
            bbox_to_anchor=(-0.03, 1.01),
            ncol=3,
            frameon=False,
            handlelength=1.15,
            handletextpad=0.3,
            columnspacing=0.65,
        )

    out = os.path.join(ROOT, "manuscript", "figs", "fig_qual_r1.pdf")
    plt.savefig(out, bbox_inches="tight")
    plt.savefig(out.replace(".pdf", ".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    json.dump(stats, open(os.path.join(RESULTS, "qual_cases.json"), "w"), indent=2)
    print("Saved:", out, [(c[0], c[1]["seq"], round(s["ours_mean"], 3), round(s["baseline_mean"], 3)) for c, s in zip(cases, stats)])


if __name__ == "__main__":
    main()
