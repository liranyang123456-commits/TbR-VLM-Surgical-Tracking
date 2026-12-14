"""manuscript/tab_dev.tex and dev_macros.tex from results/dev_summary.json (written by analyze_dev.py).
Every configuration that was run on the development sets is listed, grouped by design cycle."""
import json
import os

from common import RESULTS, ROOT

S = json.load(open(os.path.join(RESULTS, "dev_summary.json")))
FULL2 = "ShyA0_sr3_672_s48_t30_w4_g_fr_pk"   # cycle-2 full tracker
FULL3 = "ShyA0_sr3_672_s48_t30_pk_L"        # cycle-3 full tracker
FULL4 = "ShyA0_sr3_672_s48_t30_pk_Edam4sam" # cycle-4 single-engine DAM4SAM tracker
FULL = "ShyV2_sr3_672_s48_t30_pk_Eduo"      # unified dual-memory + verified-VLM tracker
# (config, label); "--" rows are group headers
CYCLE1 = [
    ("--", "\\emph{Cycle 1 (SurgT and EndoVis development sets)}"),
    ("full_tbr", "VLM, full frame, full-frame adapters ($S$=24, 15\\%)"),
    ("Sfull_tbr", "VLM, full frame, region-trained adapters"),
    ("Ssr4_448_notta", "VLM, region $4\\times$/448, no adaptation"),
    ("Ssr4_448", "VLM, region $4\\times$/448 ($S$=24, 15\\%)"),
    ("Ssr4_448_s48_t30", "VLM, region $4\\times$/448"),
    ("Ssr3_448_s48_t30", "VLM, region $3\\times$/448"),
    ("Ssr5_448_s48_t30", "VLM, region $5\\times$/448"),
    ("Ssr4_672_s48_t30", "VLM, region $4\\times$/672"),
    ("Ssr3_672_s48_t30", "VLM, region $3\\times$/672 (VLM tracker) $\\star$"),
    ("Ssr3_672_notta", "\\quad the same without adaptation"),
    ("sam2only", "SAM~2.1"),
    ("sam2only_w3", "SAM~2.1, window $3\\times$"),
    ("sam2only_w4", "SAM~2.1, window $4\\times$"),
    ("ShybA0_sr4_448", "SAM~2.1 + re-init.\\ on every loss (VLM box)"),
    ("ShybA0f_sr4_448", "\\quad + CSRT bridge"),
    ("ShyA0_sr3_672_s48_t30", "SAM~2.1 + VLM re-detection"),
    ("ShyA0_sr3_672_s48_t30_r15", "\\quad + re-init.\\ after 15 lost frames"),
    ("ShyA25c_sr3_672_s48_t30", "\\quad + VLM verification every 25 frames"),
    ("ShyA0f_sr3_672_s48_t30", "SAM~2.1 + CSRT bridge + VLM re-detection"),
    ("ShyB0f_sr3_672_s48_t30", "\\quad area-stability confidence"),
    ("ShyB0f_sr3_672_s48_t30_r15", "\\quad area-stability, re-init.\\ after 15"),
    ("ShyA0f_sr3_672_s48_t30_w3", "\\quad window $3\\times$"),
    ("ShyA0f_sr3_672_s48_t30_w4", "\\quad window $4\\times$"),
    ("ShyA0f_sr3_672_s48_t30_w4_r15", "\\quad window $4\\times$, re-init.\\ after 15 (cycle-1 choice)"),
]
CYCLE2 = [
    ("--", "\\emph{Cycle 2 (IV2 development set added)}"),
    ("sam2only_w4_g", "SAM~2.1, window $4\\times$, growth on loss"),
    ("sam2only_c", "SAM~2.1 + CSRT bridge"),
    ("sam2only_w4_g_c", "SAM~2.1, window, growth + CSRT bridge"),
    ("sam2only_fs", "SAM~2.1, fixed box size"),
    ("sam2only_w4_g_fs", "SAM~2.1, window, growth, fixed box size"),
    ("sam2only_fsa", "SAM~2.1, fixed size if frame-0 mask IoU $<0.5$"),
    ("sam2only_w4_g_fsa", "SAM~2.1, window, growth, fixed size if mask IoU $<0.5$"),
    ("sam2only_w4_g_pa", "SAM~2.1 window+growth / CSRT by size rule"),
    ("sam2only_w4_g_c_pa", "\\quad + CSRT bridge"),
    ("ShyA0f_sr3_672_s48_t30_w4_g_pa", "\\quad + CSRT bridge first, VLM if CSRT fails"),
    ("sam2only_w4_g_fr_pk", "SAM~2.1 window+growth+restart / CSRT by kind (engines)"),
    ("ShyA0f_sr3_672_s48_t30_w4_g_fr_pk", "\\quad + CSRT bridge first, VLM if CSRT fails"),
    ("ShyA0f_sr3_672_s48_t30_w4_g_fr_v_pk", "\\quad + VLM first, CSRT bridge"),
    ("ShyA0f_sr3_672_s48_t30_w4_g_fr_v_r15_pk", "\\quad + VLM first, CSRT bridge, re-init.\\ after 15"),
    (FULL2, "\\quad + VLM re-detection (cycle-2 full tracker)"),
]
CYCLE3 = [
    ("--", "\\emph{Cycle 3 (engine capacity and window size; engines only)}"),
    ("sam2only_w4_g_fr_pk_m512", "Cycle-2 engines (Hiera-T), window side $\\ge 512$ px"),
    ("sam2only_w6_g_fr_pk", "Cycle-2 engines (Hiera-T), window $6\\times$"),
    ("sam2only_pk_B", "SAM~2.1 Hiera-B+, full frame / CSRT by kind"),
    ("sam2only_w4_g_fr_pk_B", "SAM~2.1 Hiera-B+, window+growth+restart / CSRT by kind"),
    ("sam2only_pk_L", "SAM~2.1 Hiera-L, full frame / CSRT by kind (engines) $\\star$"),
    ("sam2only_w4_g_fr_pk_L", "SAM~2.1 Hiera-L, window+growth+restart / CSRT by kind"),
    ("sam2only_w4_g_fr_pk_L_m512", "\\quad window side $\\ge 512$ px"),
    ("sam2only_w6_g_fr_pk_L", "\\quad window $6\\times$"),
    (FULL3, "\\quad + VLM re-detection (cycle-3 full tracker) $\\star$"),
]
CYCLE4 = [
    ("--", "\\emph{Cycle 4 (single- and dual-memory SAM~2.1-L engines)}"),
    ("sam2only_pk_Esamurai", "SAMURAI / CSRT by kind (single engine)"),
    ("ShyA0_sr3_672_s48_t30_pk_Esamurai", "\\quad + VLM re-detection"),
    ("sam2only_pk_Edam4sam", "DAM4SAM / CSRT by kind (single engine)"),
    (FULL4, "\\quad + VLM re-detection (single-engine hybrid)"),
    ("sam2only_pk_Eduov2", "Dual-memory (DAM4SAM + SAMURAI) / CSRT (engines)"),
    (FULL, "\\quad + verified VLM re-detection (unified full tracker) $\\star$"),
]
CYCLE3 += CYCLE4
REF = [("ref:" + n, l + " (reference)") for n, l in (("csrt", "CSRT"), ("kcf", "KCF"), ("mosse", "MOSSE"), ("mil", "MIL"),
                                                       ("nanotrack", "NanoTrack"), ("vittrack", "ViTTrack"))]


def f(v):
    return "--" if v is None else f"{v:.3f}"


def row(cfg, lab, complete=False):
    """complete: also list configurations run on only some of the development sets (the full table)."""
    if cfg == "--":
        return f"\\multicolumn{{{6 if complete else 5}}}{{l}}{{{lab}}} \\\\"
    r = S.get(cfg)
    if not r or (not complete and (r.get("surgt_dev|raw") is None or r.get("endovis_dev|raw") is None)):
        return None
    if complete and all(r.get(us + "|raw") is None for us in ("surgt_dev", "endovis_dev", "trackves_dev")):
        return None
    a, b, c = r.get("surgt_dev|raw"), r.get("endovis_dev|raw"), r.get("trackves_dev|raw")
    m = (a + b + c) / 3 if None not in (a, b, c) else None
    if not complete:
        return f"{lab} & {f(a)} & {f(b)} & {f(c)} & {f(m)} \\\\"
    # effect of the exponential smoothing of the original design, averaged over the sets the configuration ran on
    de = [r[us + "|ema"] - r[us + "|raw"] for us in ("surgt_dev", "endovis_dev", "trackves_dev")
          if r.get(us + "|ema") is not None and r.get(us + "|raw") is not None]
    ema = f"{sum(de) / len(de):+.3f}".replace("-", "$-$") if de and not cfg.startswith("ref:") else "--"
    return f"{lab} & {f(a)} & {f(b)} & {f(c)} & {f(m)} & {ema} \\\\"


lines = [x for x in (row(c, l, complete=True) for c, l in CYCLE1 + CYCLE2 + CYCLE3) if x]
lines.append("\\midrule")
lines += [x for x in (row(c, l, complete=True) for c, l in REF) if x]
open(os.path.join(ROOT, "manuscript", "tab_dev_full.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
# condensed table for the main text: the cycle headers, the selected configurations and the main alternatives
SHORT = {"full_tbr", "Ssr3_672_s48_t30", "Ssr3_672_notta", "sam2only",
         "ShybA0_sr4_448", "ShyA0_sr3_672_s48_t30", "ShyA25c_sr3_672_s48_t30",
         "sam2only_w4_g", "sam2only_w4_g_fs", "sam2only_w4_g_pa", "sam2only_w4_g_fr_pk", FULL2,
         "sam2only_pk_L", FULL3,
         "sam2only_pk_Esamurai", "sam2only_pk_Edam4sam", FULL4, "sam2only_pk_Eduov2", FULL, "ref:csrt"}
short = [x for x in (row(c, l) for c, l in CYCLE1 + CYCLE2 + CYCLE3 if c == "--" or c in SHORT) if x]
short.append("\\midrule")
short += [x for x in (row(c, l) for c, l in REF if c in SHORT) if x]
open(os.path.join(ROOT, "manuscript", "tab_dev.tex"), "w", encoding="utf-8").write("\n".join(short) + "\n")
known = {c for c, _ in CYCLE1 + CYCLE2 + CYCLE3 + REF}
print(len(lines), "rows; configurations without a label:", [c for c in S if c not in known])

# development numbers quoted in the text
DM = {}


def dm(k, v):
    DM[k] = "--" if v is None else f"{v:.3f}"


for key, cfg in (("Sam", "sam2only"), ("SamW", "sam2only_w4_g"), ("Csrt", "ref:csrt"), ("Vlm", "Ssr3_672_s48_t30"),
                 ("Eng", "sam2only_w4_g_fr_pk"), ("FullTwo", FULL2), ("Csrtfirst", "ShyA0f_sr3_672_s48_t30_w4_g_fr_pk"),
                 ("SamB", "sam2only_pk_B"), ("SamL", "sam2only_pk_L"), ("SamLW", "sam2only_w4_g_fr_pk_L"),
                 ("SamLM", "sam2only_w4_g_fr_pk_L_m512"), ("WinM", "sam2only_w4_g_fr_pk_m512"), ("WinSix", "sam2only_w6_g_fr_pk"),
                 ("FullThree", FULL3), ("FullFour", FULL4), ("DuoEng", "sam2only_pk_Eduov2"), ("Full", FULL), ("Samurai", "sam2only_pk_Esamurai"),
                 ("SamuraiVlm", "ShyA0_sr3_672_s48_t30_pk_Esamurai"), ("Dam", "sam2only_pk_Edam4sam"),
                 ("VlmNotta", "Ssr3_672_notta")):
    vals = []
    for sk, us in (("SG", "surgt_dev"), ("EV", "endovis_dev"), ("TV", "trackves_dev")):
        v = (S.get(cfg) or {}).get(f"{us}|raw")
        vals.append(v)
        dm(f"Rdev{key}{sk}", v)
    dm(f"Rdev{key}Mean", sum(vals) / 3 if all(v is not None for v in vals) else None)
r = S.get("Ssr3_672_notta") or {}
DM["RdevVlmNottaAvailable"] = "1" if all(r.get(f"{us}|raw") is not None for us in ("surgt_dev", "endovis_dev", "trackves_dev")) else "0"
with open(os.path.join(ROOT, "manuscript", "dev_macros.tex"), "w", encoding="utf-8") as fh:
    for k, v in sorted(DM.items()):
        fh.write(f"\\providecommand{{\\{k}}}{{{v}}}\n")
