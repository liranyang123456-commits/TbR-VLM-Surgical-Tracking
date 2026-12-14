"""Render the formal verified EndoVis replay comparison figure (v1 controls + v2 net-positive consensus)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
DEST = HERE.parents[1] / "response" / "verified_replay_comparison.pdf"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    v1_dir = OUT / "opt2_formal_window_verified"
    shared_v1 = read(v1_dir / "summary_shared.json")
    cv_v1 = read(v1_dir / "summary_video_cv.json")
    audit_v1 = read(OUT / "opt3_test_formal_window_verified" / "summary.json")["clinician"]
    v2 = read(OUT / "net_gain_v2" / "summary_v2.json")

    primary_v1, alt_v1 = audit_v1["281"], audit_v1["282"]
    assert (primary_v1["absence_n"], alt_v1["absence_n"], primary_v1["events_n"]) == (48, 49, 13)

    left_rows = [
        ("SAMURAI standalone", shared_v1["samurai_baseline"]["all_22_inst_iou"], shared_v1["samurai_baseline"]["off_frames_of_1944"], False),
        ("Dual-engine native scores", shared_v1["duo_score_baseline"]["all_22_inst_iou"], shared_v1["duo_score_baseline"]["off_frames_of_1944"], False),
        ("Unverified arbiter (VLM muted)", shared_v1["duo_vlm_input_muted"]["all_22_inst_iou"], shared_v1["duo_vlm_input_muted"]["off_frames_of_1944"], False),
        ("Unverified arbiter (shared / CV)", shared_v1["duo_opt2_full"]["all_22_inst_iou"], shared_v1["duo_opt2_full"]["off_frames_of_1944"], False),
        ("Unified dual-memory (VLM muted)", v2["formal22"]["shared"]["duo_v2_muted"]["hold_iou_22"], v2["formal22"]["shared"]["duo_v2_muted"]["hold_off"], False),
        ("Unified tracker (shared adapter)", v2["formal22"]["shared"]["duo_v2_vlm"]["hold_iou_22"], v2["formal22"]["shared"]["duo_v2_vlm"]["hold_off"], True),
        ("Unified tracker (video-CV adapter)", v2["formal22"]["video_cv"]["duo_v2_vlm"]["hold_iou_22"], v2["formal22"]["video_cv"]["duo_v2_vlm"]["hold_off"], True),
    ]

    c_sub = primary_v1["methods"]["submitted_full"]
    c_opt3_h = primary_v1["methods"]["opt3_hold"]
    c_opt3_a = primary_v1["methods"]["opt3_abst"]
    c_opt3_r = v2["opt3_repaired"]["clinician_281"]
    c_v2_a = v2["formal22"]["shared"]["duo_v2_vlm"]["clinician_abst_281"]

    right_rows = [
        ("Single-engine hybrid (hold)", f'{c_sub["absent_fp"]}/48', 34, f'{c_sub["immediate"]}/13', f'{c_sub["recovered"]}/13', False),
        ("SAM 2.1-L 3-gate (hold box)", f'{c_opt3_h["absent_fp"]}/48', 58, f'{c_opt3_h["immediate"]}/13', f'{c_opt3_h["recovered"]}/13', False),
        ("SAM 2.1-L 3-gate (naive blank)", f'{c_opt3_a["absent_fp"]}/48', 81, f'{c_opt3_a["immediate"]}/13', f'{c_opt3_a["recovered"]}/13', False),
        ("SAM 2.1-L repaired absence gate", f'{c_opt3_r["absent_fp"]}/48', v2["opt3_repaired"]["repaired_abst_off"], f'{c_opt3_r["immediate"]}/13', f'{c_opt3_r["recovered"]}/13', False),
        ("Unified tracker + absence gate", f'{c_v2_a["absent_fp"]}/48', v2["formal22"]["shared"]["duo_v2_vlm"]["abst_off"], f'{c_v2_a["immediate"]}/13', f'{c_v2_a["recovered"]}/13', True),
    ]

    blue, ink, muted, line = "#145da0", "#172a34", "#4a5962", "#c1cbd0"
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8.0})
    fig, axs = plt.subplots(1, 2, figsize=(9.1, 4.1), gridspec_kw={"width_ratios": [1.0, 1.12]})
    fig.subplots_adjust(left=0.015, right=0.985, top=0.96, bottom=0.04, wspace=0.09)
    for ax in axs:
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")

    def label(ax, x, y, msg, **kw):
        ax.text(x, y, msg, ha=kw.pop("ha", "left"), va="center", color=kw.pop("color", ink), **kw)

    left, right = axs
    label(left, 0, 0.95, "A   Dual-memory consensus & VLM verification", fontsize=9.8, weight="bold")
    label(left, 0, 0.865, "22 EndoVis instances, 1,944 scored visible frames", fontsize=8.3, color=muted)
    for x, txt, ha in [(0, "Configuration", "left"), (0.78, "Mean IoU", "right"), (0.99, "Off (<0.1)", "right")]:
        label(left, x, 0.76, txt, weight="bold", ha=ha, fontsize=8.2)
    left.plot([0, 1], [0.715, 0.715], lw=0.8, color=line)
    for i, (mname, miou, moff, hi) in enumerate(left_rows):
        y = 0.655 - i * 0.082
        if i in (2, 4):
            left.plot([0, 1], [y + 0.042, y + 0.042], lw=0.45, color=line, ls="--")
        c = blue if hi else ink
        w = "bold" if hi else "normal"
        label(left, 0, y, mname, color=c, weight=w, fontsize=7.9)
        label(left, 0.78, y, f"{miou:.4f}", ha="right", color=c, weight=w, fontsize=8.0)
        label(left, 0.99, y, str(moff), ha="right", color=c, weight=w, fontsize=8.0)
    label(left, 0, 0.06, f"Unverified arbiter video-CV: {cv_v1['duo_opt2_full']['all_22_inst_iou']:.4f} ({cv_v1['duo_opt2_full']['off_frames_of_1944']} off). Verified VLM adds 0 off-target frames.", fontsize=7.0, color=muted)

    label(right, 0, 0.95, "B   Clinician-reviewed disappearance & re-entry", fontsize=10.8, weight="bold")
    label(right, 0, 0.865, "14 physical disappearances (48 absent frames), 13 scorable returns", fontsize=8.3, color=muted)
    for x, txt, ha in [
        (0, "Output policy", "left"),
        (0.515, "Boxes in\nabsence", "center"),
        (0.668, "Visible\noff (<0.1)", "center"),
        (0.818, "1st-frame\nreturn", "center"),
        (0.962, "Window\nrecovery", "center"),
    ]:
        label(right, x, 0.76, txt, weight="bold", ha=ha, fontsize=7.4)
    right.plot([0, 1], [0.715, 0.715], lw=0.8, color=line)
    for i, (mname, afp, voff, imm, rec, hi) in enumerate(right_rows):
        y = 0.635 - i * 0.105
        if i == 4:
            right.plot([0, 1], [y + 0.052, y + 0.052], lw=0.45, color=line, ls="--")
        c = blue if hi else ink
        w = "bold" if hi else "normal"
        label(right, 0, y, mname, color=c, weight=w, fontsize=7.6)
        for x, val in [(0.515, afp), (0.668, str(voff)), (0.818, imm), (0.962, rec)]:
            label(right, x, y, val, ha="center", color=c, weight=w, fontsize=7.9)

    alt_v2 = v2["formal22"]["shared"]["duo_v2_vlm"]["clinician_abst_282"]["absent_fp"]
    label(right, 0, 0.145, "Online physical-absence gate avoids blanking visible targets (+0 added severe errors)", fontsize=7.1)
    label(right, 0, 0.06, f"Alternate boundary (49 absent frames): 49 / 49 / 23 / 25 / {alt_v2} boxes emitted.", fontsize=7.0, color=muted)

    fig.savefig(DEST, format="pdf", facecolor="white", bbox_inches="tight", pad_inches=0.065)
    plt.close(fig)
    print("Saved figure to:", DEST)


if __name__ == "__main__":
    main()
