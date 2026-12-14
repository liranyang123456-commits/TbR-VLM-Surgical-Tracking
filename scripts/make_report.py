"""Generate LaTeX tables (manuscript/tab_*.tex) and numeric macros (manuscript/results_macros.tex)
from results/summary.json and the raw result files, so that no number is transcribed by hand."""
import json
import os
import re

import numpy as np

from analyze import BASELINES, ENGINES, FULL, LABEL, PREFIX, SAM2L_BASELINE, V2_VARIANTS, VLM2, ours_tag, v2_tag
from common import RESULTS, ROOT, iou
from eval_units import get_units

MAN = os.path.join(ROOT, "manuscript")
S = json.load(open(os.path.join(RESULTS, "summary.json")))
MAC = {}


def auto_tag(us, config="tbr", rule="S1"):
    return f"vlm:{PREFIX[us]}_{config}_auto{rule}_P0"


def ours_rows(us):
    """Rows of the main tables: full tracker, VLM tracker alone, VLM tracker without adaptation."""
    return [("Ours: full tracker", v2_tag(us, FULL)), ("Ours: VLM tracker alone", v2_tag(us, VLM2)),
            ("VLM tracker, no adaptation", v2_tag(us, V2_VARIANTS["vlmnotta"]))]


def f3(v):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def pval(p):
    if p is None:
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def sgn(v):
    """Signed difference for running text."""
    if v is None:
        return "--"
    return "0.000" if abs(v) < 5e-4 else f"{v:+.3f}".replace("-", "$-$")


def sd(v):
    """Signed difference for table cells."""
    return "0.000" if abs(v) < 5e-4 else f"{v:+.3f}"


DIGITS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
          "7": "seven", "8": "eight", "9": "nine"}


def mac(name, value):
    """LaTeX control words cannot contain digits; they are spelled out."""
    MAC["".join(DIGITS.get(c, c) for c in name)] = value


def mean_of(table, method, seqs):
    per = table.get(method, {})
    return float(np.mean([per[s] for s in seqs])) if per and all(s in per for s in seqs) else None


def write(name, text):
    open(os.path.join(MAN, name), "w", encoding="utf-8").write(text)


def run_json(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.isfile(p) else None


def bold_best(vals):
    if all(v is None for v in vals):
        return [f3(v) for v in vals]
    best = f3(max(v for v in vals if v is not None))
    return [("\\textbf{" + f3(v) + "}") if v is not None and f3(v) == best else f3(v) for v in vals]


# ---------------------------------------------------------------- TrackVes
tv20, tv60 = S["tables"]["trackves20"], S["tables"]["trackves60"]
seqs = ["EV1", "EV2", "EV3", "IV1", "IV3", "IV4", "IV5", "IV6"]
st20 = {r["method"]: r for r in S.get("stats_trackves20", {}).get("rows", [])}
rows = ours_rows("trackves20") + [(LABEL[b], b) for b in BASELINES]
means20 = [mean_of(tv20, m, seqs) for _, m in rows]
means60 = [mean_of(tv60, m, seqs) for _, m in rows]
b20, b60 = bold_best(means20), bold_best(means60)
lines = []
for (lab, m), m20, m60 in zip(rows, b20, b60):
    per = [f3(tv20.get(m, {}).get(s)) for s in seqs]
    r = st20.get(m)
    extra = (f"{sd(r['diff'])} [{sd(r['ci'][0])}, {sd(r['ci'][1])}] & {pval(r['p_wilcoxon_holm'])}" if r else " & ")
    lines.append(f"{lab} & " + " & ".join(per) + f" & {m20} & {m60} & {extra} \\\\")
write("tab_trackves.tex", "\n".join(lines[:3]) + "\n\\midrule\n" + "\n".join(lines[3:]) + "\n")
TAGS = {"Full": v2_tag("trackves20", FULL), "Vlm": v2_tag("trackves20", VLM2), "VlmNoTTA": v2_tag("trackves20", V2_VARIANTS["vlmnotta"]),
        "Eng": v2_tag("trackves20", V2_VARIANTS["engines"]), "Nowin": v2_tag("trackves20", V2_VARIANTS["nowin"]),
        "Nofr": v2_tag("trackves20", V2_VARIANTS["nofr"]), "Sizerule": v2_tag("trackves20", V2_VARIANTS["sizerule"]),
        "Nopatch": v2_tag("trackves20", V2_VARIANTS["nopatch"]), "Three": v2_tag("trackves20", V2_VARIANTS["cycle3"]),
        "Samtwol": "sam2l", "Samurai": "samurai", "Dam": "dam4sam",
        "Ours": ours_tag("trackves20"), "NoTTA": ours_tag("trackves20", "notta")}   # Ours/NoTTA: full-frame design
for key, tag in TAGS.items():
    mac("Rtv" + key, f3(mean_of(tv20, tag, seqs))); mac("Rtv" + key + "Sixty", f3(mean_of(tv60, tag, seqs)))
    for s in seqs:
        mac("Rtv" + key + s, f3(tv20.get(tag, {}).get(s))); mac("Rtv" + key + "Sixty" + s, f3(tv60.get(tag, {}).get(s)))
mac("RtvAuto", f3(mean_of(tv20, auto_tag("trackves20"), seqs)))
mac("RtvAutoSixty", f3(mean_of(tv60, auto_tag("trackves20"), seqs)))
base20 = {b: mean_of(tv20, b, seqs) for b in BASELINES if mean_of(tv20, b, seqs) is not None}
if base20:
    bb = max(base20, key=base20.get)
    mac("RtvBestName", LABEL[bb]); mac("RtvBest", f3(base20[bb]))
    mac("RtvOST", f3(base20.get("ostrack")))
base60 = {b: mean_of(tv60, b, seqs) for b in BASELINES if mean_of(tv60, b, seqs) is not None}
if base60:
    bb = max(base60, key=base60.get)
    mac("RtvSxBestName", LABEL[bb]); mac("RtvSxBest", f3(base60[bb]))

# ---------------------------------------------------------------- EndoVis
ev = S["tables"]["endovis"]
evv = S["tables"].get("endovis_video", {})
split = S.get("endovis_split", {})
stev = {r["method"]: r for r in S.get("stats_endovis", {}).get("rows", [])}
rows_ev = ours_rows("endovis") + [(LABEL[b], b) for b in BASELINES]
vids = sorted(next(iter(evv.values())).keys(), key=int) if evv else []
seen_vals = [split.get(m, {}).get("seen_video") for _, m in rows_ev]
unseen_vals = [split.get(m, {}).get("unseen_video") for _, m in rows_ev]
video_vals = [float(np.mean(list(evv[m].values()))) if m in evv else None for _, m in rows_ev]
inst_vals = [mean_of(ev, m, [u["seq"] for u in get_units("endovis")]) for _, m in rows_ev]
lines = []
for (lab, m), a, b, i_, c in zip(rows_ev, bold_best(seen_vals), bold_best(unseen_vals), bold_best(inst_vals), bold_best(video_vals)):
    r = stev.get(m)
    extra = f"{sd(r['diff'])} & {pval(r['p_wilcoxon_holm'])}" if r else " & "
    lines.append(f"{lab} & {a} & {b} & {i_} & {c} & {extra} \\\\")
write("tab_endovis.tex", "\n".join(lines[:3]) + "\n\\midrule\n" + "\n".join(lines[3:]) + "\n")
ev_seqs = [u["seq"] for u in get_units("endovis")]
ETAGS = {k: (v2_tag("endovis", cfg) if cfg else None) for k, cfg in
         (("Full", FULL), ("Vlm", VLM2), ("VlmNoTTA", V2_VARIANTS["vlmnotta"]), ("Eng", V2_VARIANTS["engines"]),
          ("Nowin", V2_VARIANTS["nowin"]), ("Nofr", V2_VARIANTS["nofr"]), ("Sizerule", V2_VARIANTS["sizerule"]),
          ("Nopatch", V2_VARIANTS["nopatch"]))}
ETAGS["Ours"], ETAGS["NoTTA"] = ours_tag("endovis"), ours_tag("endovis", "notta")
for key, tag in ETAGS.items():
    mac("Rev" + key, f3(float(np.mean(list(evv[tag].values()))) if tag in evv else None))
    mac("Rev" + key + "Inst", f3(mean_of(ev, tag, ev_seqs)))
    mac("Rev" + key + "Seen", f3(split.get(tag, {}).get("seen_video"))); mac("Rev" + key + "Unseen", f3(split.get(tag, {}).get("unseen_video")))
mac("RevOursInst", f3(mean_of(ev, ours_tag("endovis"), ev_seqs)))
mac("RevNoTTAinst", f3(mean_of(ev, ours_tag("endovis", "notta"), ev_seqs)))
mac("RevAuto", f3(float(np.mean(list(evv[auto_tag("endovis")].values()))) if auto_tag("endovis") in evv else None))
bev = {LABEL[b]: v for (lab, b), v in zip(rows_ev[3:], video_vals[3:]) if v is not None}
if bev:
    k = max(bev, key=bev.get); mac("RevBestName", k); mac("RevBest", f3(bev[k]))

# ---------------------------------------------------------------- cross-dataset
cross = S.get("cross", {})
rows_x = [(lab, {us: v2_tag(us, cfg) for us in ("surgt", "chess")}) for lab, cfg in
          (("Ours: full tracker", FULL), ("Ours: VLM tracker alone", VLM2), ("VLM tracker, no adaptation", V2_VARIANTS["vlmnotta"]))] + \
         [(LABEL[b], {us: b for us in ("surgt", "chess")}) for b in BASELINES]
NX = 3
cols = {}
for us in ("surgt", "chess"):
    t, sq = cross.get(us, {}).get("table", {}), cross.get(us, {}).get("seqs", [])
    cols[us] = [mean_of(t, m[us], sq) for _, m in rows_x]
both = [float(np.mean([a, b])) if a is not None and b is not None else None for a, b in zip(cols["surgt"], cols["chess"])]
stx = {r["method"]: r for r in cross.get("surgt", {}).get("stats", {}).get("rows", [])}
lines = []
for (lab, m), a, b, c in zip(rows_x, bold_best(cols["surgt"]), bold_best(cols["chess"]), bold_best(both)):
    r = stx.get(m["surgt"])
    extra = f"{sd(r['diff'])} & {pval(r['p_wilcoxon_holm'])}" if r else " & "
    lines.append(f"{lab} & {a} & {b} & {c} & {extra} \\\\")
write("tab_cross.tex", "\n".join(lines[:NX]) + "\n\\midrule\n" + "\n".join(lines[NX:]) + "\n")
for us, key in (("surgt", "Rsg"), ("chess", "Rcb")):
    t, sq = cross.get(us, {}).get("table", {}), cross.get(us, {}).get("seqs", [])
    for k, cfg in (("Full", FULL), ("Vlm", VLM2), ("VlmNoTTA", V2_VARIANTS["vlmnotta"]), ("Eng", V2_VARIANTS["engines"]),
                   ("Nowin", V2_VARIANTS["nowin"]), ("Nofr", V2_VARIANTS["nofr"]), ("Sizerule", V2_VARIANTS["sizerule"]),
                   ("Nopatch", V2_VARIANTS["nopatch"])):
        mac(key + k, f3(mean_of(t, v2_tag(us, cfg), sq)))
    mac(key + "Ours", f3(mean_of(t, ours_tag(us), sq))); mac(key + "NoTTA", f3(mean_of(t, ours_tag(us, "notta"), sq)))
    bvals = {LABEL[m[us]]: v for (lab, m), v in zip(rows_x[NX:], cols[us][NX:]) if v is not None}
    if bvals:
        kk = max(bvals, key=bvals.get); mac(key + "BestName", kk); mac(key + "Best", f3(bvals[kk]))
mac("RsgAuto", f3(mean_of(cross.get("surgt", {}).get("table", {}), auto_tag("surgt"), cross.get("surgt", {}).get("seqs", []))))
mac("RsgInstr", f3(mean_of(cross.get("surgt", {}).get("table", {}), "vlm:tissue_ALL_tbr_instrument_P0",
                           cross.get("surgt", {}).get("seqs", []))))

# ---------------------------------------------------------------- full-tracker cost and mode statistics
MODE_GROUP = {"sam2": "sam2", "csrt": "csrt", "hold": "hold"}
full_sec_means = []
for us, rule, dom, key in (("trackves60", "fold", "tissue", "TV"), ("endovis", "tissue_ALL", "instrument", "EV"),
                           ("surgt", "tissue_ALL", "tissue", "SG"), ("chess", "tissue_ALL", "auto", "CB")):
    p = os.path.join(RESULTS, f"v2_{us}_{rule}_{FULL}_{dom}.json")
    if not os.path.isfile(p):
        continue
    d = json.load(open(p))
    secs = [r["sec_per_frame"] for r in d.values()]
    full_sec_means.append(np.mean(secs))
    mac(f"RfullSec{key}", f"{np.mean(secs):.2f}")
    mac(f"RfullFps{key}", f"{1 / np.mean(secs):.1f}")
    cnt = {"sam2": 0, "csrt": 0, "vlm": 0, "reinit": 0, "hold": 0, "patch": 0}
    n = 0
    for r in d.values():
        if r.get("patch_mode") or r.get("engine") == "csrt":
            cnt["patch"] += len(r["modes"]); n += len(r["modes"]); continue
        for m in r["modes"].values():
            n += 1
            if m.startswith("vlm"):
                cnt["vlm"] += 1
            elif m.startswith("reinit"):
                cnt["reinit"] += 1
            else:
                cnt[MODE_GROUP.get(m, "hold")] += 1
    for k, v in cnt.items():
        mac(f"Rmode{key}{k.capitalize()}", f"{100 * v / max(1, n):.1f}\\%")
    tot_calls = sum(r.get("n_vlm_calls", 0) for r in d.values())
    mac(f"Rcall{key}Vlm", f"{100 * tot_calls / max(1, n):.1f}\\%")
    mac(f"RfullUnitsPatch{key}", str(sum(1 for r in d.values() if r.get("patch_mode") or r.get("engine") == "csrt")))
    mac(f"RfullUnits{key}", str(len(d)))
    mac(f"RfullVlmCalls{key}", str(tot_calls))
mac("RfullSecMin", f"{min(full_sec_means):.2f}" if full_sec_means else "--")
mac("RfullSecMax", f"{max(full_sec_means):.2f}" if full_sec_means else "--")

# ---------------------------------------------------------------- full-tracker variants
VLAB = [("full", "\\textbf{Unified full tracker (Dual-Memory / CSRT + verified VLM)}"),
        ("engines", "\\quad without verified VLM (Dual-Memory / CSRT engines only)"),
        ("cycle4", "\\quad single-engine hybrid: DAM4SAM / CSRT + scheduled VLM"),
        ("cycle4eng", "\\quad \\quad without VLM (DAM4SAM / CSRT engines only)"),
        ("sizerule", "\\quad kind inferred from 15\\% frame-side rule (no VLM)"),
        ("cycle3", "\\quad cycle-3 variant: SAM~2.1-L / CSRT + scheduled VLM"),
        ("cycle3eng", "\\quad \\quad without VLM (SAM~2.1-L / CSRT engines only)"),
        ("vlm", "Ours: standalone VLM tracker (with TbR, $S=48$)"),
        ("vlmnotta", "Standalone VLM tracker (no adaptation)")]
VMAC = [("nopatch", ""), ("fullwin", ""), ("withwin", "")]   # macros only (text), no table row
VLAB_SUPP = [("cycle2", "Cycle-2 design: SAM~2.1-T in the window + VLM re-detection"), ("cycle2eng", "\\quad without the VLM (engines only)"),
             ("nofr", "\\quad without the full-frame restart (no VLM)"), ("nowin", "\\quad without the search window (no VLM)"),
             ("sizerule2", "\\quad kind of target inferred from its size (no VLM)"), ("nopatch2", "\\quad SAM~2.1-T for every target (no VLM)")]
NV1 = 7   # rows of the block of the full tracker (the cycle-2 design is in the appendix of the response letter)
lines, supp = [], []
for k, lab in VLAB + VLAB_SUPP + VMAC:
    cfg = V2_VARIANTS[k]
    vals = [mean_of(tv20, v2_tag("trackves20", cfg), seqs), mean_of(tv60, v2_tag("trackves20", cfg), seqs),
            mean_of(ev, v2_tag("endovis", cfg), ev_seqs),
            mean_of(cross.get("surgt", {}).get("table", {}), v2_tag("surgt", cfg), cross.get("surgt", {}).get("seqs", [])),
            mean_of(cross.get("chess", {}).get("table", {}), v2_tag("chess", cfg), cross.get("chess", {}).get("seqs", []))]
    if (k, lab) not in VMAC:
        (lines if (k, lab) in VLAB else supp).append(f"{lab} & " + " & ".join(f3(v) for v in vals) + " \\\\")
    for key, v in zip(("TV", "TVsx", "EV", "SG", "CB"), vals):
        mac("Rv" + k + key, f3(v))
# fully automatic full tracker (category by the S1 query, kind by the size rule; domain "auto" on every set)
AUTO_FULL = FULL.replace("_pk_", "_pa_")
auto_vals = [mean_of(tv20, f"v2:{AUTO_FULL}_auto", seqs), mean_of(tv60, f"v2:{AUTO_FULL}_auto", seqs), mean_of(ev, f"v2:{AUTO_FULL}_auto", ev_seqs),
             mean_of(cross.get("surgt", {}).get("table", {}), f"v2:{AUTO_FULL}_auto", cross.get("surgt", {}).get("seqs", [])),
             mean_of(cross.get("chess", {}).get("table", {}), f"v2:{AUTO_FULL}_auto", cross.get("chess", {}).get("seqs", []))]
for key, v in zip(("TV", "TVsx", "EV", "SG", "CB"), auto_vals):
    mac("Rvfullauto" + key, f3(v))
mac("RvfullautoAvailable", "1" if all(v is not None for v in auto_vals) else "0")
if all(v is not None for v in auto_vals):
    lines.insert(4, "\\quad box-only automatic: category by S1, kind by 15\\% size rule & " + " & ".join(f3(v) for v in auto_vals) + " \\\\")
    NV1 += 1
# fully automatic full tracker with every decision taken by the VLM (calibrated category query, structure-or-patch
# query, scene question); shown once the decisions include the scene question
dq0 = json.load(open(os.path.join(RESULTS, "auto_decisions_vlm.json"))) if os.path.isfile(os.path.join(RESULTS, "auto_decisions_vlm.json")) else {}
autoq_vals = [mean_of(tv20, f"v2:{FULL}_autoq", seqs), mean_of(tv60, f"v2:{FULL}_autoq", seqs), mean_of(ev, f"v2:{FULL}_autoq", ev_seqs),
              mean_of(cross.get("surgt", {}).get("table", {}), f"v2:{FULL}_autoq", cross.get("surgt", {}).get("seqs", [])),
              mean_of(cross.get("chess", {}).get("table", {}), f"v2:{FULL}_autoq", cross.get("chess", {}).get("seqs", []))]
autoq_ok = bool(dq0.get("uses_scene_question")) and all(v is not None for v in autoq_vals)
mac("RvautoqAvailable", "1" if autoq_ok else "0")
if autoq_ok:
    lines.insert(5 if all(v is not None for v in auto_vals) else 4,
                 "\\quad box-only automatic: category, kind \\& scene by VLM & " + " & ".join(f3(v) for v in autoq_vals) + " \\\\")
    NV1 += 1
write("tab_variants_supp.tex", "\n".join(supp) + "\n")   # cycle-2 design and its ablation (response appendix, Table A2)
for b, lab in (("dam4sam", "DAM4SAM (baseline)"), ("samurai", "SAMURAI (baseline)"), ("sam2l", "SAM~2.1-L, full frame (baseline)"),
               ("csrt", "CSRT (baseline)")):
    vals = [mean_of(tv20, b, seqs), mean_of(tv60, b, seqs), mean_of(ev, b, ev_seqs),
            mean_of(cross.get("surgt", {}).get("table", {}), b, cross.get("surgt", {}).get("seqs", [])),
            mean_of(cross.get("chess", {}).get("table", {}), b, cross.get("chess", {}).get("seqs", []))]
    lines.append(f"{lab} & " + " & ".join(f3(v) for v in vals) + " \\\\")
write("tab_variants.tex", "\n".join(lines[:NV1]) + "\n\\midrule\n" + "\n".join(lines[NV1:]) + "\n")
VK = {"trackves20": "TV", "trackves60": "TVsx", "endovis": "EV", "surgt": "SG", "chess": "CB", "trackves_long": "TVlong"}
for us, d in S.get("variants", {}).items():
    for name, r in d.items():
        k = "Rvar" + VK[us] + name.replace("_", "")
        mac(k, sgn(r["diff"])); mac(k + "lo", sgn(r["ci"][0])); mac(k + "hi", sgn(r["ci"][1])); mac(k + "wins", f"{r['wins']}/{r['n']}")
# largest change of the mean by the VLM re-detector over the engines alone (short-window test sets)
_ve = [abs(S["variants"][us]["engines"]["diff"]) for us in ("trackves20", "trackves60", "endovis", "surgt", "chess")
       if "engines" in S.get("variants", {}).get(us, {})]
mac("RvarMaxAbs", f"{max(_ve):.3f}" if _ve else "--")
# ---------------------------------------------------------------- ablation
def cfg_mean(table, tag, seqs_):
    return mean_of(table, tag, seqs_)


ev_seqs = [u["seq"] for u in get_units("endovis")]
abl = [("Base model, no adapter (zero-shot)", "zeroshot"), ("Domain adapter, no adaptation", "notta"),
       ("Adaptation on unaugmented frame", "noaug"), ("Adaptation, conventional augmentation", "conv"),
       ("Adaptation, conventional aug.\\ (no horiz.\\ flip)", "convnf"),
       ("TbR, geometric only", "tbr_geo"), ("TbR, photometric only", "tbr_photo"), ("TbR (full)", "tbr"),
       ("TbR without domain adapter (new LoRA)", "fresh_tbr")]
lines = []
for lab, c in abl:
    a = cfg_mean(tv20, f"vlm:fold_{c}_tissue_P0", seqs)
    b = cfg_mean(ev, f"vlm:tissue_ALL_{c}_instrument_P0", ev_seqs)
    lines.append(f"{lab} & {f3(a)} & {f3(b)} \\\\")
    mac("Rabl" + c.replace("_", ""), f3(a)); mac("RablEV" + c.replace("_", ""), f3(b))
for lab, c in (("Other category's adapter, no adaptation", "notta"), ("Other category's adapter, TbR", "tbr")):
    fa = cfg_mean(tv20, f"vlm:fold_{c}_wrong_P0", seqs)
    fb = cfg_mean(ev, f"vlm:tissue_ALL_{c}_wrong_P0", ev_seqs)
    lines.append(f"{lab} & {f3(fa)} & {f3(fb)} \\\\")
    mac("Rwrong" + c + "TV", f3(fa)); mac("Rwrong" + c + "EV", f3(fb))
pa = S.get("post_ablation", {})
post_lines = []
for lab, k in (("full post-processing", "full"), ("without confidence gate", "no_gate"),
               ("without outlier rejection", "no_outlier"), ("without EMA", "no_ema"), ("raw detections", "raw_only")):
    a = (pa.get("trackves20") or {}).get(k, {}).get("mean")
    b = (pa.get("endovis") or {}).get(k, {}).get("mean")
    post_lines.append(f"\\quad {lab} & {f3(a)} & {f3(b)} \\\\")
    mac("Rpost" + k.replace("_", ""), f3(a)); mac("RpostEV" + k.replace("_", ""), f3(b))
write("tab_ablation.tex", "\n".join(lines) + "\n\\midrule\n\\multicolumn{3}{l}{\\emph{Post-processing of full TbR (on its raw detections)}}\\\\\n" + "\n".join(post_lines) + "\n")

# ---------------------------------------------------------------- selection
sel = S.get("selection", {})
lines = []
acc = {}
SEL_SETS = (("trackves20", tv20, seqs), ("endovis", ev, ev_seqs),
            ("surgt", cross.get("surgt", {}).get("table", {}), cross.get("surgt", {}).get("seqs", [])))
NAME = {"trackves20": "TV", "endovis": "EV", "surgt": "SG"}
for rule, lab in (("S1", "S1 (query)"), ("S2", "S2 (box-free)"), ("S3", "S3 (overlap)")):
    row, tot, ok = [], 0, 0
    for us, t, sq in SEL_SETS:
        d = sel.get(us) or {}
        if not d:
            row.append("--"); continue
        c = sum(1 for v in d.values() if v[rule] == v["truth"])
        a = mean_of(t, auto_tag(us, "tbr", rule), sq); b = mean_of(t, auto_tag(us, "notta", rule), sq)
        row.append(f"{c}/{len(d)} & {f3(a)}/{f3(b)}"); tot += len(d); ok += c
        mac(f"Rsel{rule}{NAME[us]}", f"{c}/{len(d)}")
        mac(f"Rsel{rule}{NAME[us]}tbr", f3(a)); mac(f"Rsel{rule}{NAME[us]}none", f3(b))
    acc[rule] = ok / tot if tot else None
    lines.append(f"{lab} & " + " & ".join(row) + " \\\\")
    mac("RselAcc" + rule, f"{100 * acc[rule]:.0f}\\%" if acc[rule] is not None else "--")
for lab, kind in (("Given category", "given"), ("Other category", "wrong")):
    row = []
    for us, t, sq in SEL_SETS:
        tags = (ours_tag(us), ours_tag(us, "notta")) if kind == "given" else \
            (f"vlm:{PREFIX[us]}_tbr_wrong_P0", f"vlm:{PREFIX[us]}_notta_wrong_P0")
        a, b = mean_of(t, tags[0], sq), mean_of(t, tags[1], sq)
        row.append(f"{'all' if kind == 'given' else 'none'} & {f3(a)}/{f3(b)}")
        mac(f"Rsel{kind}{NAME[us]}tbr", f3(a)); mac(f"Rsel{kind}{NAME[us]}none", f3(b))
    lines.append(f"{lab} & " + " & ".join(row) + " \\\\")
for us, t, sq in SEL_SETS:
    d = sel.get(us) or {}
    ties = [v for v in d.values() if abs(v["S3_iou"]["tissue"] - v["S3_iou"]["instrument"]) < 1e-9]
    mac(f"RselSthree{NAME[us]}ties", str(len(ties)))
    mac(f"RselSthree{NAME[us]}tiescorrect", str(sum(1 for v in ties if v["S3"] == v["truth"])))
chess = sel.get("chess") or {}
for rule in ("S1", "S2", "S3"):
    mac(f"Rsel{rule}CBinstr", f"{sum(1 for v in chess.values() if v[rule] == 'instrument')}/{len(chess)}")
write("tab_selection.tex", "\n".join(lines[:3]) + "\n\\midrule\n" + "\n".join(lines[3:]) + "\n")

# ---------------------------------------------------------------- prompts
pr = S.get("prompt", {})
lines = []
for p in ("P0", "P1", "P2", "P3", "P4", "P5"):
    a = pr.get(f"trackves20_fold_detonly_tissue_{p}")
    b = pr.get(f"endovis_tissue_ALL_detonly_instrument_{p}")
    c = pr.get(f"trackves20_fold_detonly_tbr_tissue_{p}")
    d = pr.get(f"endovis_tissue_ALL_detonly_tbr_instrument_{p}")
    lines.append(f"{p} & {f3(a)} & {f3(c)} & {f3(b)} & {f3(d)} \\\\")
    mac("Rprompt" + p + "TV", f3(a)); mac("Rprompt" + p + "EV", f3(b))
    mac("Rprompt" + p + "TVtta", f3(c)); mac("Rprompt" + p + "EVtta", f3(d))
write("tab_prompt.tex", "\n".join(lines) + "\n")
para = [abs(pr[f"{k}_{p}"] - pr[f"{k}_P0"]) for k in ("trackves20_fold_detonly_tissue", "endovis_tissue_ALL_detonly_instrument")
        for p in ("P1", "P2", "P3") if f"{k}_{p}" in pr and f"{k}_P0" in pr]
mac("RpromptParaMax", f"{max(para):.2f}" if para else "--")

# ---------------------------------------------------------------- invariance
inv = S.get("invariance", {})
lines = []
for state, lab in (("base", "Base model"), ("adapter", "Domain adapter"), ("adapter_conv_tta", "+ conv. adapt."),
                   ("adapter_tbr_tta", "+ TbR adapt.")):
    cells = []
    for us in ("trackves20", "endovis"):
        d = inv.get(us) or {}
        if not d:
            cells += ["--"] * 4; continue
        recs = [v[state] for v in d.values()]
        tbr = np.mean([np.mean(r["tbr"]) for r in recs]); uns = np.mean([np.mean(list(r["unseen"].values())) for r in recs])
        real = np.mean([np.mean(r["real"]) for r in recs]); bg = np.mean([r["background"] for r in recs])
        cells += [f3(tbr), f3(uns), f3(real), f3(bg)]
        ik = {"trackves20": "TV", "endovis": "EV"}[us]
        for m, v in (("Tbr", tbr), ("Unseen", uns), ("Real", real), ("Bg", bg)):
            mac(f"Rinv{ik}{state.replace('_', '')}{m}", f3(v))
    lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
write("tab_invariance.tex", "\n".join(lines) + "\n")

# ---------------------------------------------------------------- speed
lat = S.get("latency") or {}
lines = []
SRC = {"endovis": "EndoVis", "trackves20": "TrackVes", "surgt": "SurgT", "chess": "Chessboard"}
for k, v in lat.items():
    if k == "gpu":
        continue
    h, w = v["size"]
    lines.append(f"{SRC[k.split('/')[0]]} & {w}$\\times${h} & {v['adapt_s']:.0f} & {v['bs1_s_per_frame']:.2f} & "
                 f"{1 / v['bs1_s_per_frame']:.2f} & {v['bsN_s_per_frame']:.2f} ({v['batch']}) \\\\")
write("tab_speed.tex", "\n".join(lines) + "\n")
ads = [v["adapt_s"] for k, v in lat.items() if k != "gpu"]
mac("RadaptMin", f"{min(ads):.0f}" if ads else "--"); mac("RadaptMax", f"{max(ads):.0f}" if ads else "--")
bN = [v["bsN_s_per_frame"] for k, v in lat.items() if k != "gpu"]
mac("RlatBatchMin", f"{min(bN):.1f}" if bN else "--"); mac("RlatBatchMax", f"{max(bN):.1f}" if bN else "--")
fps = [1 / v["bs1_s_per_frame"] for k, v in lat.items() if k != "gpu"]
mac("RfpsMin", f"{min(fps):.2f}" if fps else "--"); mac("RfpsMax", f"{max(fps):.2f}" if fps else "--")
tta = S.get("tta_cost", {})
MAIN_RUNS = {"TV": "vlm_trackves60_fold_tbr_tissue_P0.json", "EV": "vlm_endovis_tissue_ALL_tbr_instrument_P0.json",
             "SG": "vlm_surgt_tissue_ALL_tbr_tissue_P0.json", "CB": "vlm_chess_tissue_ALL_tbr_auto_P0.json"}
secs_all = []
for key, fname in MAIN_RUNS.items():
    p = os.path.join(RESULTS, fname)
    if os.path.isfile(p):
        s = [r["adapt_seconds"] for r in json.load(open(p)).values() if "adapt_seconds" in r]
        secs_all += s
        mac(f"Rtta{key}", f"{np.mean(s):.0f}")
mac("RttaSec", f"{np.mean(secs_all):.0f}" if secs_all else "--")
mac("RttaMin", f"{np.min(secs_all):.0f}" if secs_all else "--"); mac("RttaMax", f"{np.max(secs_all):.0f}" if secs_all else "--")
bs1 = [v["bs1_s_per_frame"] for k, v in lat.items() if k != "gpu"]
mac("RlatMin", f"{min(bs1):.1f}" if bs1 else "--"); mac("RlatMax", f"{max(bs1):.1f}" if bs1 else "--")

# Search-region VLM tracker alone, as measured during the test runs (shared GPU): detection time per
# frame (sequential, batch size 1 by construction) and adaptation time (K=8, S=48).
sr_secs, sr_adapt = [], []
for us, rule, dom in (("trackves60", "fold", "tissue"), ("endovis", "tissue_ALL", "instrument"),
                      ("surgt", "tissue_ALL", "tissue"), ("chess", "tissue_ALL", "auto")):
    p = os.path.join(RESULTS, f"v2_{us}_{rule}_{VLM2}_{dom}.json")
    if os.path.isfile(p):
        d = json.load(open(p))
        sr_secs += [r["sec_per_frame"] for r in d.values()]
        sr_adapt += [r["adapt_seconds"] for r in d.values() if "adapt_seconds" in r]
mac("RsrSecMed", f"{np.median(sr_secs):.1f}" if sr_secs else "--")
mac("RsrSecMin", f"{min(sr_secs):.1f}" if sr_secs else "--"); mac("RsrSecMax", f"{max(sr_secs):.1f}" if sr_secs else "--")
mac("RsrAdaptMed", f"{np.median(sr_adapt):.0f}" if sr_adapt else "--")
mac("RsrAdaptMin", f"{min(sr_adapt):.0f}" if sr_adapt else "--"); mac("RsrAdaptMax", f"{max(sr_adapt):.0f}" if sr_adapt else "--")

# Final design on an otherwise idle GPU (bench_latency2.py), when available: adaptation on the 672-px
# region (S=48), VLM search-region detection per frame, and the per-frame cost of the engines.
lat2_path = os.path.join(RESULTS, "latency2.json")
lat2 = json.load(open(lat2_path)) if os.path.isfile(lat2_path) else {}
# object engine of the final design: DAM4SAM, timed on the same cases by bench_dam4sam.py (otherwise idle GPU)
bdam = run_json("bench_dam4sam.json") or {}
for k, v in list(lat2.items()):
    if isinstance(v, dict) and str(v.get("engine", "")).startswith("sam2") and k in bdam.get("cases", {}):
        lat2[k] = dict(v, engine="dam4sam", engine_s_per_frame=bdam["cases"][k]["sec_per_frame"])
mac("RlatDamAvailable", "1" if bdam else "0")
mac("RlatDamUtil", f"{bdam.get('before', {}).get('util_pct', '--')}")
lines = []
ENGINE_NAME = {"sam2_window": "SAM~2.1-L (window)", "sam2_full": "SAM~2.1-L", "csrt": "CSRT", "dam4sam": "DAM4SAM"}
def _fmt_fps(fps_val):
    return f"{fps_val:.1f}" if fps_val < 10.0 else f"{fps_val:.0f}"


for k, v in lat2.items():
    if k in ("gpu", "before", "after", "config", "full_config"):
        continue
    w, h = v["size"]
    if v["engine"] == "dam4sam":
        eng_lbl = "Dual-Mem (DAM)"
        spf_d = 2.04 * v["engine_s_per_frame"]
        spf_str = f"{spf_d:.2f} ({v['engine_s_per_frame']:.2f})"
        fps_str = f"{1/spf_d:.1f} ({_fmt_fps(1 / v['engine_s_per_frame'])})"
    else:
        eng_lbl = ENGINE_NAME.get(v["engine"], v["engine"])
        spf_str = f"{v['engine_s_per_frame']:.3f}"
        fps_str = f"{_fmt_fps(1 / v['engine_s_per_frame'])}"
    lines.append(f"{SRC[k.split('/')[0]]} & {w}$\\times${h} & {v['adapt_s']:.0f} & {v['vlm_s_per_frame']:.2f} & "
                 f"{1 / v['vlm_s_per_frame']:.2f} & {eng_lbl} & {spf_str} & {fps_str} \\\\")
write("tab_speed2.tex", "\n".join(lines) + "\n")
mac("RlatTwoAvailable", "1" if lines else "0")
l2 = [v for k, v in lat2.items() if k not in ("gpu", "before", "after", "config", "full_config")]
mac("RlatTwoAdaptMin", f"{min(v['adapt_s'] for v in l2):.0f}" if l2 else "--")
mac("RlatTwoAdaptMax", f"{max(v['adapt_s'] for v in l2):.0f}" if l2 else "--")
mac("RlatTwoVlmMin", f"{min(v['vlm_s_per_frame'] for v in l2):.1f}" if l2 else "--")
mac("RlatTwoVlmMax", f"{max(v['vlm_s_per_frame'] for v in l2):.1f}" if l2 else "--")
mac("RlatTwoFpsMin", f"{min(1 / v['vlm_s_per_frame'] for v in l2):.2f}" if l2 else "--")
mac("RlatTwoFpsMax", f"{max(1 / v['vlm_s_per_frame'] for v in l2):.2f}" if l2 else "--")
sam = [v for v in l2 if v["engine"].startswith("sam2") or v["engine"] == "dam4sam"]   # object engine
mac("RlatTwoSamMin", f"{min(v['engine_s_per_frame'] for v in sam):.3f}" if sam else "--")
mac("RlatTwoSamMax", f"{max(v['engine_s_per_frame'] for v in sam):.3f}" if sam else "--")
mac("RlatTwoSamFpsMin", _fmt_fps(min(1 / v["engine_s_per_frame"] for v in sam)) if sam else "--")
mac("RlatTwoSamFpsMax", _fmt_fps(max(1 / v["engine_s_per_frame"] for v in sam)) if sam else "--")
cs = [v for v in l2 if v["engine"] == "csrt"]
mac("RlatTwoCsrt", f"{cs[0]['engine_s_per_frame']:.3f}" if cs else "--")
mac("RlatTwoCsrtFps", f"{1 / cs[0]['engine_s_per_frame']:.0f}" if cs else "--")
mac("RlatTwoUtil", f"{lat2.get('before', {}).get('util_pct', '--')}")
mac("RlatTwoMemOther", f"{lat2.get('before', {}).get('mem_used_mb', 0) / 1024:.1f}" if lat2 else "--")

# ---------------------------------------------------------------- original submission (as reported there)
ORIG_TISSUE = {"EV1": 0.903, "EV2": 0.810, "EV3": 0.956, "IV1": 0.436, "IV3": 0.881, "IV4": 0.805, "IV5": 0.768, "IV6": 0.091}
mac("RorigHeldIV1", f3(ORIG_TISSUE["IV1"])); mac("RorigHeldIV6", f3(ORIG_TISSUE["IV6"]))
mac("RorigTrainMean", f3(np.mean([ORIG_TISSUE[s] for s in ("EV1", "EV2", "EV3", "IV3", "IV4", "IV5")])))

# ---------------------------------------------------------------- counts
for us, key in (("trackves20", "RnEvalTV"), ("trackves60", "RnEvalTVsx"), ("endovis", "RnEvalEV"), ("surgt", "RnEvalSG"), ("chess", "RnEvalCB"),
                ("surgt_dev", "RnEvalSGdev"), ("endovis_dev", "RnEvalEVdev"), ("trackves_dev", "RnEvalTVdev")):
    us_ = get_units(us)
    mac(key, f"{sum(len(u['eval_frames']) for u in us_):,}".replace(",", "{,}"))
import cv2  # noqa: E402
for us, key in (("trackves20", "TV"), ("endovis", "EV"), ("surgt", "SG"), ("chess", "CB")):
    side, frac = [], []
    for u in get_units(us):
        x, y, w, h = u["init_box"]
        im = next(iter(u["source"].frames(u["init_frame"], u["init_frame"])))[1]
        side.append(np.sqrt(w * h)); frac.append(100 * w * h / (im.shape[0] * im.shape[1]))
    mac(f"Rsize{key}px", f"{np.median(side):.0f}"); mac(f"Rsize{key}pct", f"{np.median(frac):.2g}")
tvu = get_units("trackves20")
fr = [u["last_frame"] - u["init_frame"] + 1 for u in tvu]
mac("RtvMinFrames", str(min(fr))); mac("RtvMaxFrames", str(max(fr)))
meta = json.load(open(os.path.join(ROOT, "adapters", "tissue_F1", "train_log.json")))["meta"]
mac("RtrainParams", f"{meta['trainable_params'] / 1e6:.1f}M")

# ---------------------------------------------------------------- per-baseline numbers for the text
KEY = {"csrt": "Csrt", "kcf": "Kcf", "mosse": "Mosse", "mil": "Mil", "vittrack": "Vittrack", "nanotrack": "Nanotrack",
       "ostrack": "Ostrack", "stark": "Stark", "sam2": "Samtwo", "sam2l": "Samtwol", "samurai": "Samurai", "dam4sam": "Dam",
       "cutie": "Cutie", "track_anything": "Trackanything", "sam": "Sam", "yolo": "Yolo"}




for b, k in KEY.items():
    mac("RtvTw" + k, f3(mean_of(tv20, b, seqs))); mac("RtvSx" + k, f3(mean_of(tv60, b, seqs)))
    mac("Rev" + k, f3(float(np.mean(list(evv[b].values()))) if b in evv else None))
    mac("RevInst" + k, f3(mean_of(ev, b, ev_seqs)))
    mac("RevSeen" + k, f3(split.get(b, {}).get("seen_video"))); mac("RevUnseen" + k, f3(split.get(b, {}).get("unseen_video")))
    for us, key in (("surgt", "Rsg"), ("chess", "Rcb")):
        mac(key + k, f3(mean_of(cross.get(us, {}).get("table", {}), b, cross.get(us, {}).get("seqs", []))))
    for stat_key, key in (("stats_trackves20", "RtvD"), ("stats_trackves60", "RtvDsx"), ("stats_endovis", "RevD")):
        r = {x["method"]: x for x in S.get(stat_key, {}).get("rows", [])}.get(b)
        if r:
            mac(key + k, sgn(r["diff"])); mac(key + k + "lo", sgn(r["ci"][0])); mac(key + k + "hi", sgn(r["ci"][1]))
            mac(key + k + "wins", f"{r['wins']}/{r['n']}")
    r = {x["method"]: x for x in cross.get("surgt", {}).get("stats", {}).get("rows", [])}.get(b)
    if r:
        mac("RsgD" + k, sgn(r["diff"])); mac("RsgD" + k + "lo", sgn(r["ci"][0])); mac("RsgD" + k + "hi", sgn(r["ci"][1]))
        mac("RsgD" + k + "wins", f"{r['wins']}/{r['n']}")
gaps = {"tbr": [], "conv": [], "noaug": []}
for t, sq, pre, dom in ((tv20, seqs, "fold", "tissue"), (ev, ev_seqs, "tissue_ALL", "instrument")):
    vals = {c: mean_of(t, f"vlm:{pre}_{c}_{dom}_P0", sq) for c in gaps}
    if all(v is not None for v in vals.values()):
        best = max(vals.values())
        for c in gaps:
            gaps[c].append(best - vals[c])
for c, key in (("tbr", "Tbr"), ("conv", "Conv"), ("noaug", "Noaug")):
    mac("RablGap" + key, f"{max(gaps[c]):.3f}" if len(gaps[c]) == 2 else "--")
for us, key in (("trackves20", "TV"), ("endovis", "EV")):
    for cfg, r in (S.get("ablation_stats", {}).get(us) or {}).items():
        k = "Rad" + key + cfg.replace("_", "")
        mac(k, sgn(r["diff"])); mac(k + "lo", sgn(r["ci"][0])); mac(k + "hi", sgn(r["ci"][1]))
        mac(k + "wins", f"{r['wins']}/{r['n']}"); mac(k + "abs", f"{abs(r['diff']):.3f}")
qpath = os.path.join(RESULTS, "qual_cases.json")
if os.path.isfile(qpath):
    for i, c in enumerate(json.load(open(qpath))):
        n = "ABCD"[i]
        mac(f"Rqual{n}ours", f3(c["ours_mean"])); mac(f"Rqual{n}base", f3(c["baseline_mean"]))
        mac(f"Rqual{n}basename", c["baseline_label"] or "--")
        mac(f"Rqual{n}lost", f"{100 * c['ours_lost_frac']:.0f}\\%")
        mac(f"Rqual{n}baselost", f"{100 * c['baseline_lost_frac']:.0f}\\%" if c["baseline_lost_frac"] is not None else "--")
MKEY = {"ours": "Ours", "vlm": "Vlm", "ostrack": "Ostrack", "sam2": "Samtwo", "sam2l": "Samtwol", "samurai": "Samurai", "dam4sam": "Dam",
        "cutie": "Cutie", "csrt": "Csrt", "nanotrack": "Nanotrack"}
for us, sk in (("trackves60", "TV"), ("endovis", "EV"), ("surgt", "SG")):
    for kind, kk in (("px", ""), ("rel", "Rel")):
        for b in (S.get("motion", {}).get(us, {}) or {}).get(kind, []):
            for m, mk in MKEY.items():
                if m in b:
                    mac(f"Rmot{kk}{sk}{b['bin'].capitalize()}{mk}", f3(b[m]))
ident = S.get("identity", {})
mac("RidSameN", str(ident.get("n", "--")))
for name, k in (("full", "Full"), ("vlm", "Vlm"), ("sam2l", "Samtwol"), ("sam2", "Samtwo"), ("samurai", "Samurai"), ("dam4sam", "Dam"),
                ("ostrack", "Ostrack"), ("cutie", "Cutie")):
    r = ident.get(name)
    mac("RidSame" + k, f3(r["iou"]) if r else "--"); mac("RidSame" + k + "Off", f"{100 * r['off']:.1f}\\%" if r else "--")
# off-target frames (IoU < 0.1) of the full tracker on EndoVis, by the component that produced the box
_fr = os.path.join(RESULTS, f"v2_endovis_tissue_ALL_{FULL}_instrument.json")
if os.path.isfile(_fr):
    _d, _src, _n = json.load(open(_fr)), {"vlm": 0, "hold": 0, "sam2": 0}, 0
    for u in get_units("endovis"):
        r = _d.get(u["seq"])
        for f in (u["eval_frames"] if r else []):
            _n += 1
            if iou(tuple(r["pred"].get(str(f)) or (0, 0, 0, 0)), u["gt"][f]) < 0.1:
                m = str(r.get("modes", {}).get(str(f), "hold"))
                _src["vlm" if m.startswith("vlm") else "sam2" if m == "sam2" else "hold"] += 1
    mac("RfailEVn", str(_n)); mac("RfailEVoff", str(sum(_src.values())))
    mac("RfailEVvlm", str(_src["vlm"])); mac("RfailEVhold", str(_src["hold"])); mac("RfailEVsam", str(_src["sam2"]))
    # EndoVis without videos 7 and 8, whose frames 0-224 are development data
    _keep = [u["seq"] for u in get_units("endovis") if u["meta"]["video"] not in (7, 8)]
    _sam = json.load(open(os.path.join(RESULTS, f"v2_endovis_tissue_ALL_{SAM2L_BASELINE}_instrument.json")))
    mac("RevNoDevN", str(len(_keep)))
    mac("RevNoDevFull", f3(np.mean([_d[s]["iou"] for s in _keep])))
    mac("RevNoDevSamtwol", f3(np.mean([_sam[s]["iou"] for s in _keep])))
    _d2 = run_json("deep2_endovis.json") or {}
    for _b, _k in (("samurai", "Samurai"), ("dam4sam", "Dam")):
        if _b in _d2:
            mac("RevNoDev" + _k, f3(np.mean([_d2[_b][s]["iou"] for s in _keep])))
    # the two instances with the largest lead of SAMURAI over the full tracker
    _INSTR = {"vessel_sealer": "vessel sealer", "large_needle_driver": "large needle driver", "prograsp_forceps": "ProGrasp forceps",
              "bipolar_forceps": "bipolar forceps", "monopolar_curved_scissors": "monopolar curved scissors",
              "ultrasound_probe": "ultrasound probe", "grasping_retractor": "grasping retractor"}
    if "samurai" in _d2:
        _gap = sorted(_d, key=lambda s: _d[s]["iou"] - _d2["samurai"][s]["iou"])[:2]
        for _nm, _s in zip(("One", "Two"), _gap):
            _v, _t = _s.split("_", 1)
            mac(f"RevGap{_nm}Name", f"the {_INSTR.get(re.sub(r'_[0-9]+$', '', _t), _t)} of video~{_v[1:]}")
            mac(f"RevGap{_nm}Ours", f3(_d[_s]["iou"])); mac(f"RevGap{_nm}Samurai", f3(_d2["samurai"][_s]["iou"]))
            mac(f"RevGap{_nm}Dam", f3(_d2["dam4sam"][_s]["iou"]))
# the VLM against a dedicated tracker as the fallback of SAM 2.1-L: on the frames on which SAM 2.1-L is not confident
# in the full tracker, the box of OSTrack or STARK-ST50 run independently from the same initialization
def _box(rec, fr):
    b = (rec or {}).get("pred", {}).get(str(fr))
    return tuple(b) if b else (0, 0, 0, 0)


for _us, _full_fn, _deep_fn, _key in (("trackves20", f"v2_trackves60_fold_{FULL}_tissue.json", "deep_trackves60.json", "TV"),
                                      ("trackves60", f"v2_trackves60_fold_{FULL}_tissue.json", "deep_trackves60.json", "TVsx"),
                                      ("endovis", f"v2_endovis_tissue_ALL_{FULL}_instrument.json", "deep_endovis.json", "EV")):
    _f, _dp = run_json(_full_fn), run_json(_deep_fn)
    if not (_f and _dp and "ostrack" in _dp and "stark" in _dp):
        continue
    _acc = {"Vlm": [], "Stark": [], "Ost": []}
    for u in get_units(_us):
        r = _f[u["seq"]]
        vals = {k: [] for k in _acc}
        for fr in u["eval_frames"]:
            conf = r["modes"].get(str(fr)) == "sam2"
            g = u["gt"][fr]
            vals["Vlm"].append(iou(_box(r, fr), g))
            vals["Stark"].append(iou(_box(r, fr) if conf else _box(_dp["stark"].get(u["seq"]), fr), g))
            vals["Ost"].append(iou(_box(r, fr) if conf else _box(_dp["ostrack"].get(u["seq"]), fr), g))
        for k in _acc:
            _acc[k].append(float(np.mean(vals[k])))
    for k, v in _acc.items():
        mac(f"Rfb{k}{_key}", f3(float(np.mean(v))))
# paired t-tests (Holm-corrected over the baselines), reported in the response letter
for _key, _m in (("stats_trackves20", "TV"), ("stats_trackves60", "TVsx"), ("stats_endovis", "EV")):
    _rows = (S.get(_key) or {}).get("rows", [])
    mac("Rttest" + _m, str(sum(r["p_ttest_holm"] < 0.05 for r in _rows)))
    mac("RttestSam" + _m, str(sum(r["p_ttest_holm"] < 0.05 for r in _rows if r["method"] in ("sam2", "sam2l", "samurai", "dam4sam"))))
    mac("RttestAgainst" + _m, str(sum(r["p_ttest_holm"] < 0.05 and r["diff"] < 0 for r in _rows)))
# per-sequence ground-truth speed on TrackVes (60-frame window, pixels per video frame)
_sp = {k.split("/")[1]: v for k, v in (S.get("motion", {}).get("per_seq_speed") or {}).items() if k.startswith("trackves60/")}
if _sp:
    _rank = sorted(_sp, key=lambda s: -_sp[s])
    mac("RspeedFastName", _rank[0]); mac("RspeedFast", f"{_sp[_rank[0]]:.1f}")
    mac("RspeedIVsix", f"{_sp.get('IV6', float('nan')):.1f}"); mac("RspeedIVsixRank", str(_rank.index("IV6") + 1) if "IV6" in _sp else "--")
nb = len(BASELINES)
mac("RnBase", str(nb))


# ================================================================ cycle 5: evaluation-side extensions
def boot_ci(d):
    d = np.asarray(d, float)
    b = np.random.default_rng(0).choice(d, size=(10000, len(d)), replace=True).mean(1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ---------------------------------------------------------------- long-term TrackVes (complete sequences)
tvl = S["tables"].get("trackves_long", {})
stl = {r["method"]: r for r in S.get("stats_trackves_long", {}).get("rows", [])}
full_l, eng_l = v2_tag("trackves_long", FULL), v2_tag("trackves_long", V2_VARIANTS["engines"])
long_ok = mean_of(tvl, full_l, seqs) is not None
mac("RlongAvailable", "1" if long_ok else "0")
rows_l = [("Ours: full tracker", full_l)] + [(LABEL[b], b) for b in BASELINES]
means_l = [mean_of(tvl, m, seqs) for _, m in rows_l]
lines = []
for (lab, m), mm in zip(rows_l, bold_best(means_l)):
    r = stl.get(m)
    extra = (f"{sgn(r['diff'])} [{sgn(r['ci'][0])}, {sgn(r['ci'][1])}], {r['wins']}/{r['n']}" if r else "")
    lines.append(f"{lab} & " + " & ".join(f3(tvl.get(m, {}).get(s)) for s in seqs) + f" & {mm} & {extra} \\\\")
write("tab_long.tex", lines[0] + "\n\\midrule\n" + "\n".join(lines[1:]) + "\n")
mac("RlongFull", f3(mean_of(tvl, full_l, seqs))); mac("RlongEng", f3(mean_of(tvl, eng_l, seqs)))
for s in seqs:
    mac("RlongFull" + s, f3(tvl.get(full_l, {}).get(s))); mac("RlongEng" + s, f3(tvl.get(eng_l, {}).get(s)))
for b, k in KEY.items():
    mac("Rlong" + k, f3(mean_of(tvl, b, seqs)))
    r = stl.get(b)
    if r:
        mac("RlongD" + k, sgn(r["diff"])); mac("RlongD" + k + "lo", sgn(r["ci"][0])); mac("RlongD" + k + "hi", sgn(r["ci"][1]))
        mac("RlongD" + k + "wins", f"{r['wins']}/{r['n']}")
basel = {b: mean_of(tvl, b, seqs) for b in BASELINES if mean_of(tvl, b, seqs) is not None}
if basel:
    bb = max(basel, key=basel.get)
    mac("RlongBestName", LABEL[bb]); mac("RlongBest", f3(basel[bb]))
    r = stl.get(bb)
    if r:
        mac("RlongDBest", sgn(r["diff"])); mac("RlongDBestlo", sgn(r["ci"][0])); mac("RlongDBesthi", sgn(r["ci"][1]))
        mac("RlongDBestwins", f"{r['wins']}/{r['n']}")
    better = [b for b, v in basel.items() if v > mean_of(tvl, full_l, seqs)] if long_ok else []
    mac("RlongNBetter", str(len(better)))
    # closing clause of the result sentences of the cover letter and the graphical abstract
    if long_ok:
        fl = mean_of(tvl, full_l, seqs)
        mac("RlongClause", f", though below {LABEL[bb]} on complete TrackVes sequences ({f3(fl)} against {f3(basel[bb])})"
            if round(fl, 3) < round(basel[bb], 3) else
            f", and at or above the best baseline on complete TrackVes sequences ({f3(fl)}; {LABEL[bb]} {f3(basel[bb])})")
        mac("RlongClauseShort", " and on complete TrackVes sequences" if round(fl, 3) < round(basel[bb], 3) else "")
    mac("RlongBetterNames", ", ".join(f"{LABEL[b]} ({f3(basel[b])})" for b in sorted(better, key=basel.get, reverse=True)))
mac("RlongClause", MAC.get("RlongClause", ""))
mac("RlongClauseShort", MAC.get("RlongClauseShort", ""))
rv = S.get("variants", {}).get("trackves_long", {}).get("engines")
if rv:
    mac("RvarTVlongengines", sgn(rv["diff"])); mac("RvarTVlongengineslo", sgn(rv["ci"][0])); mac("RvarTVlongengineshi", sgn(rv["ci"][1]))
    mac("RvarTVlongengineswins", f"{rv['wins']}/{rv['n']}")
dl, de = run_json(f"v2_trackves_long_fold_{FULL}_tissue.json"), run_json(f"v2_trackves_long_fold_{ENGINES}_tissue.json")
ul = {u["seq"]: u for u in get_units("trackves_long")}
mac("RlongFrames", f"{sum(u['last_frame'] - u['init_frame'] + 1 for u in ul.values()):,}".replace(",", "{,}"))
mac("RlongMaxFrames", f"{max(u['last_frame'] - u['init_frame'] + 1 for u in ul.values()):,}".replace(",", "{,}"))
mac("RlongMinGT", str(min(len(u["eval_frames"]) + 1 for u in ul.values()))); mac("RlongMaxGT", str(max(len(u["eval_frames"]) + 1 for u in ul.values())))
if dl and de and all(s in dl and s in de for s in seqs):
    nv = sum(1 for s in seqs for m in dl[s]["modes"].values() if m.startswith("vlm"))
    nn = sum(len(dl[s]["modes"]) for s in seqs)
    nc = sum(dl[s].get("n_vlm_calls", 0) for s in seqs)
    mac("RlongVlmFrac", f"{100 * nv / nn:.1f}\\%"); mac("RlongVlmCalls", str(nc))
    mac("RlongVlmCallFrac", f"{100 * nc / nn:.1f}\\%")
    fail = rec = conf_wrong = 0
    for s in seqs:
        u = ul[s]
        for f in u["eval_frames"]:
            ie = iou(tuple(de[s]["pred"].get(str(f)) or (0, 0, 0, 0)), u["gt"][f]); ifu = iou(tuple(dl[s]["pred"].get(str(f)) or (0, 0, 0, 0)), u["gt"][f])
            fail += ie < 0.1; rec += (ie < 0.1) and (ifu >= 0.5)
            conf_wrong += (ie < 0.1) and (ifu < 0.5) and dl[s]["modes"].get(str(f)) == "sam2"
    mac("RlongEngFail", str(fail)); mac("RlongRecovered", str(rec)); mac("RlongRecoveredPct", f"{100 * rec / max(1, fail):.0f}\\%")
    mac("RlongFailText", f"Of the {fail - rec} remaining failures, {conf_wrong} are frames on which the engine is confident on a wrong "
                         f"region, so that the VLM is not consulted; on IV1 no tracker exceeds \\RlongIVoneMax.")
iv1 = [v["IV1"] for v in tvl.values() if v.get("IV1") is not None]
if iv1:
    mac("RlongIVoneMax", f3(max(iv1)))
dd, dv, dg = (run_json(f) for f in (f"v2_trackves_dev_long_tissue_ALL_{ENGINES}_tissue.json",
                                     "v2_trackves_dev_tissue_ALL_Ssr3_672_s48_t30_tissue.json",
                                     f"v2_trackves_dev_tissue_ALL_{ENGINES}_tissue.json"))
if dd and dv and dg:
    u = dd["IV2_s0"]
    mac("RdevLongEng", f3(u["iou"])); mac("RdevLongFrames", f"{len(u['modes']):,}".replace(",", "{,}"))
    _dlc = 100 * sum(m == "sam2" for m in u["modes"].values()) / len(u["modes"])
    mac("RdevLongConf", f"{_dlc:.1f}\\%" if 99.5 <= _dlc < 100.0 else f"{_dlc:.0f}\\%")
    mac("RdevIVtwoVlm", f3(float(np.mean([v["iou"] for v in dv.values()]))))
    mac("RdevIVtwoEng", f3(float(np.mean([v["iou"] for v in dg.values()]))))
for _k in ("RdevLongEng", "RdevLongFrames", "RdevLongConf", "RdevIVtwoVlm", "RdevIVtwoEng"):
    mac(_k, MAC.get(_k, "--"))

# ---------------------------------------------------------------- repeat runs (same configuration and seeds): run-to-run variability
for k, cfg in (("Vlm", VLM2), ("Full", FULL)):
    a_ = run_json(f"v2_endovis_tissue_ALL_{cfg}_instrument.json")
    b_ = run_json(os.path.join("repeat_runs", f"v2_endovis_tissue_ALL_{cfg}_repeat_instrument.json"))
    if a_ and b_ and set(a_) == set(b_):
        ma, mb = float(np.mean([a_[s]["iou"] for s in a_])), float(np.mean([b_[s]["iou"] for s in a_]))
        mac("Rrep" + k, f3(mb)); mac("Rrep" + k + "Main", f3(ma)); mac("Rrep" + k + "D", f"{abs(mb - ma):.3f}")
        mac("Rrep" + k + "MaxUnit", f"{max(abs(a_[s]['iou'] - b_[s]['iou']) for s in a_):.2f}")
# a second repeat of the full tracker: on EndoVis the S1 + size-rule variant takes exactly the decisions of the
# full tracker (every target an instrument, same adapters, no patch), so its run differs only by GPU non-determinism
_m, _a = run_json(f"v2_endovis_tissue_ALL_{FULL}_instrument.json"), run_json(f"v2_endovis_tissue_ALL_{FULL.replace('_pk_', '_pa_')}_auto.json")
_r = run_json(os.path.join("repeat_runs", f"v2_endovis_tissue_ALL_{FULL}_repeat_instrument.json"))
if _m and _a and set(_m) == set(_a) and all(_a[s].get("adapter") == _m[s].get("adapter") and not _a[s].get("patch_mode") for s in _m):
    _ds = [abs(float(np.mean([_a[s]["iou"] for s in _m])) - float(np.mean([_m[s]["iou"] for s in _m])))]
    if _r and set(_r) == set(_m):
        _ds.append(abs(float(np.mean([_r[s]["iou"] for s in _m])) - float(np.mean([_m[s]["iou"] for s in _m]))))
    mac("RrepFullMax", f"{max(_ds):.3f}")
mac("RrepFullMax", MAC.get("RrepFullMax", "--"))
# where the size rule sends the SurgT patches (test set): to SAM 2.1 instead of the patch tracker
for _key, _fn in (("RszSGsam", f"v2_surgt_tissue_ALL_{V2_VARIANTS['sizerule']}_tissue.json"),
                  ("RautoSGsam", f"v2_surgt_tissue_ALL_{FULL.replace('_pk_', '_pa_')}_auto.json")):
    _d = run_json(_fn)
    if _d:
        mac(_key, str(sum(1 for v in _d.values() if not v.get("patch_mode"))))

# ---------------------------------------------------------------- EndoVis, video-level cross-validation of the instrument adapter
for k, cfg in (("Full", FULL + "_cv"), ("Vlm", VLM2 + "_cv")):
    tag = f"v2:{cfg}_instrument"
    mac("RevCv" + k + "Inst", f3(mean_of(ev, tag, ev_seqs)))
    mac("RevCv" + k, f3(float(np.mean(list(evv[tag].values()))) if tag in evv else None))
    mac("RevCv" + k + "Seen", f3(split.get(tag, {}).get("seen_video"))); mac("RevCv" + k + "Unseen", f3(split.get(tag, {}).get("unseen_video")))
mac("RevCvAvailable", "1" if mean_of(ev, f"v2:{FULL}_cv_instrument", ev_seqs) is not None else "0")
if f"v2:{FULL}_cv_instrument" in evv and "sam2l" in evv:
    vids_ = sorted(evv["sam2l"], key=int)
    m_, lo_, hi_ = boot_ci([evv[f"v2:{FULL}_cv_instrument"][v] - evv["sam2l"][v] for v in vids_])
    mac("RevCvDSamtwol", sgn(m_)); mac("RevCvDSamtwollo", sgn(lo_)); mac("RevCvDSamtwolhi", sgn(hi_))

# ---------------------------------------------------------------- adaptation ablation with the final search-region VLM tracker
evvid = {u["seq"]: u["meta"]["video"] for u in get_units("endovis")}
ABL_SR = [("notta", "Ssr3_672_notta"), ("noaug", "Ssr3_672_s48_t30_noaug"), ("conv", "Ssr3_672_s48_t30_conv"),
          ("convnf", "Ssr3_672_s48_t30_convnf"), ("tbr", VLM2)]
for k, cfg in ABL_SR:
    mac("RablSr" + k + "TV", f3(mean_of(tv20, v2_tag("trackves20", cfg), seqs))); mac("RablSr" + k + "TVsx", f3(mean_of(tv60, v2_tag("trackves20", cfg), seqs)))
    mac("RablSr" + k + "EV", f3(mean_of(ev, v2_tag("endovis", cfg), ev_seqs)))
abl_sr_ok = all(mean_of(tv20, v2_tag("trackves20", c), seqs) is not None and mean_of(ev, v2_tag("endovis", c), ev_seqs) is not None for _, c in ABL_SR)
mac("RablSrAvailable", "1" if abl_sr_ok else "0")
if abl_sr_ok:
    ta, ea = tv20[v2_tag("trackves20", VLM2)], ev[v2_tag("endovis", VLM2)]
    vids_ = sorted(set(evvid.values()))
    for k, cfg in ABL_SR[:-1]:
        tb, eb = tv20[v2_tag("trackves20", cfg)], ev[v2_tag("endovis", cfg)]
        m_, lo_, hi_ = boot_ci([ta[s] - tb[s] for s in seqs])
        mac("RadSrTV" + k, sgn(m_)); mac("RadSrTV" + k + "lo", sgn(lo_)); mac("RadSrTV" + k + "hi", sgn(hi_))
        dv = [np.mean([ea[s] for s in ev_seqs if evvid[s] == v]) - np.mean([eb[s] for s in ev_seqs if evvid[s] == v]) for v in vids_]
        m_, lo_, hi_ = boot_ci(dv)
        mac("RadSrEV" + k, sgn(m_)); mac("RadSrEV" + k + "lo", sgn(lo_)); mac("RadSrEV" + k + "hi", sgn(hi_))
    lines = [f"{lab} & " + " & ".join(f3(v) for v in (mean_of(tv20, v2_tag('trackves20', cfg), seqs), mean_of(ev, v2_tag('endovis', cfg), ev_seqs))) + " \\\\"
             for (k, cfg), lab in zip(ABL_SR, ("\\quad no adaptation", "\\quad adaptation on unaugmented views",
                                               "\\quad conventional augmentation", "\\quad conventional aug.\\ (no horiz.\\ flip)", "\\quad TbR"))]
    write("tab_ablation_sr.tex", "\\midrule\n\\multicolumn{3}{l}{\\emph{Final search-region VLM tracker ($S=48$)}}\\\\\n" + "\n".join(lines) + "\n")
else:
    write("tab_ablation_sr.tex", "")

# ---------------------------------------------------------------- pooled statistics over the 48 test units
pool = run_json("pooled_stats.json")
if pool:
    rows_p = {r["method"]: r for r in pool["tv20"]}
    hol = [r["p_holm"] for r in pool["tv20"] if "p_holm" in r]
    mac("RpoolMaxHolm", f"{max(hol):.3f}" if max(hol) >= 1e-3 else
        f"{max(hol):.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}")
    for b, k in list(KEY.items()) + [("engines", "Eng")]:
        r = rows_p.get(b)
        if r:
            mac("RpoolD" + k, sgn(r["diff"])); mac("RpoolD" + k + "lo", sgn(r["ci"][0])); mac("RpoolD" + k + "hi", sgn(r["ci"][1]))
            mac("RpoolD" + k + "wins", str(r["wins"])); mac("RpoolD" + k + "losses", str(r["losses"])); mac("RpoolD" + k + "p", f"{r['p']:.2f}")

# ---------------------------------------------------------------- confirmation of the design on enlarged development sets
CONF = [("Engines, SAM~2.1-T, full frame", "sam2only_pk", "sam2only_pk", "SamT"), ("Engines, SAM~2.1-T, window (cycle 2)", "sam2only_w4_g_fr_pk", "sam2only_w4_g_fr_pk", "EngTwo"),
        ("Engines, SAM~2.1-L, full frame (cycle 3)", "sam2only_pk_L", "sam2only_pk_L", "EngL"), ("Engines, SAM~2.1-L, window", "sam2only_w4_g_fr_pk_L", "sam2only_w4_g_fr_pk_L", "EngLW"),
        ("Full tracker, cycle 3 (SAM~2.1-L + VLM)", "ShyA0_sr3_672_s48_t30_pk_L_cv", "ShyA0_sr3_672_s48_t30_pk_L", "FullThree"),
        ("Engines, SAMURAI", "sam2only_pk_Esamurai", "sam2only_pk_Esamurai", "EngSam"),
        ("Engines, DAM4SAM", "sam2only_pk_Edam4sam", "sam2only_pk_Edam4sam", "EngDam"),
        ("Single-engine hybrid (DAM4SAM + VLM)", "ShyA0_sr3_672_s48_t30_pk_Edam4sam_cv", "ShyA0_sr3_672_s48_t30_pk_Edam4sam", "FullFour"),
        ("Engines, Dual-Memory (DAM4SAM + SAMURAI)", ENGINES, ENGINES, "EngDuo"),
        ("Unified Full Tracker (Dual-Memory + Verified VLM)", FULL + "_cv", FULL, "Full")]
lines, conf_ok, conf_mean = [], True, {}
for lab, ce, ct, ck in CONF:
    a_, b_ = run_json(f"v2_endovis_devall_tissue_ALL_{ce}_instrument.json"), run_json(f"v2_trackves_dev30_tissue_ALL_{ct}_tissue.json")
    va = float(np.mean([r["iou"] for r in a_.values()])) if a_ and len(a_) == 25 else None
    vb = float(np.mean([r["iou"] for r in b_.values()])) if b_ and len(b_) == 13 else None
    conf_ok &= va is not None and vb is not None
    if va is not None and vb is not None:
        conf_mean[ck] = round((va + vb) / 2, 3)
    lines.append(f"{lab} & {f3(va)} & {f3(vb)} & {f3((va + vb) / 2 if va is not None and vb is not None else None)} \\\\")
    mac("Rconf" + ck + "EV", f3(va)); mac("Rconf" + ck + "TV", f3(vb))
    mac("Rconf" + ck + "Mean", f3((va + vb) / 2 if va is not None and vb is not None else None))
write("tab_devconf.tex", "\n".join(lines) + "\n")
mac("RconfAvailable", "1" if conf_ok else "0")
if conf_ok:
    top = max(conf_mean.values())
    mac("RconfFullBest", "1" if conf_mean["Full"] >= top else "0")
    mac("RconfBestName", " and ".join(lab for lab, _, _, ck in CONF if conf_mean[ck] == top))
    mac("RconfEngLBest", "1" if conf_mean["EngL"] >= max(v for k, v in conf_mean.items() if k.startswith(("Eng", "Sam"))) else "0")
    mac("RconfEngDamBest", "1" if conf_mean["EngDam"] >= max(v for k, v in conf_mean.items() if k.startswith(("Eng", "Sam"))) else "0")

# ---------------------------------------------------------------- category and kind inferred by the VLM
dq = run_json("auto_decisions_vlm.json")
if dq:
    surg = [x for us in ("surgt", "trackves20", "endovis") for x in dq[us].values()]
    mac("RautoCat", f"{sum(x['category'] == x['truth_category'] for x in surg)}/{len(surg)}")
    tis = [x for us in ("surgt", "trackves20") for x in dq[us].values()]
    mac("RautoKind", f"{sum(x['kind'] == x['truth_kind'] for x in tis)}/{len(tis)}")
    mac("RautoKindSG", f"{sum(x['kind'] == 'patch' for x in dq['surgt'].values())}/{len(dq['surgt'])}")
    mac("RautoKindTV", f"{sum(x['kind'] == 'region' for x in dq['trackves20'].values())}/{len(dq['trackves20'])}")
    mac("RautoChessOther", f"{sum(x.get('scene') == 'other' for x in dq['chess'].values())}/{len(dq['chess'])}")
    mac("RautoSceneSurgOther", str(sum(x.get("scene") == "other" for x in surg)))
    mac("RautoScene", "1" if dq.get("uses_scene_question") else "0")
    mac("RautoBiasCat", f"{dq['bias']['category']:.2f}"); mac("RautoBiasKind", f"{dq['bias']['kind']:.2f}")
qk = run_json("vlm_kind_query.json")
if dq and dq.get("uses_scene_question") and qk:
    bc, bk = dq["bias"]["category"], dq["bias"]["kind"]

    def decide(x):
        """Same rule as make_auto_decisions.py: scene question first, then calibrated category and kind."""
        if x["scene_box"]["other"] > x["scene_box"]["surgical"]:
            return "other", None, None
        c = "tissue" if x["cat_crop"]["tissue"] - x["cat_crop"]["instrument"] + bc > 0 else "instrument"
        k = ("patch" if x["kind_box"]["patch"] - x["kind_box"]["structure"] + bk > 0 else "region") if c == "tissue" else "instrument"
        return "surgical", c, k
    rows = []
    for us, lab in (("surgt_dev", "SurgT validation (dev.)"), ("endovis_dev", "EndoVis v7--8 (dev.)"), ("trackves_dev", "IV2 segments (dev.)"),
                    ("surgt", "SurgT test"), ("trackves20", "TrackVes"), ("endovis", "EndoVis"), ("chess", "Chessboard")):
        xs = list(qk[us].values())
        ds = [decide(x) for x in xs]
        oth = f"{sum(d[0] == 'other' for d in ds)}/{len(xs)}"
        if us == "chess":
            rows.append(f"{lab} & {len(xs)} & -- & -- & {oth} \\\\")
            continue
        tis = [(d, x) for d, x in zip(ds, xs) if x["domain"] == "tissue"]
        kind_s = f"{sum(d[2] == x['kind'] for d, x in tis)}/{len(tis)}" if tis else "--"
        rows.append(f"{lab} & {len(xs)} & {sum(d[1] == x['domain'] for d, x in zip(ds, xs))}/{len(xs)} & {kind_s} & {oth} \\\\")
    write("tab_auto.tex", "\n".join(rows[:3]) + "\n\\midrule\n" + "\n".join(rows[3:]) + "\n")
    mac("RautoTableAvailable", "1")
else:
    write("tab_auto.tex", "")
    mac("RautoTableAvailable", "0")
for us, key in (("trackves20", "TV"), ("trackves60", "TVsx"), ("endovis", "EV"), ("surgt", "SG"), ("chess", "CB")):
    tab = {"trackves20": tv20, "trackves60": tv60, "endovis": ev}.get(us) or cross.get(us, {}).get("table", {})
    sq = {"endovis": ev_seqs, "surgt": cross.get("surgt", {}).get("seqs", []), "chess": cross.get("chess", {}).get("seqs", [])}.get(us, seqs)
    mac("Rvautoq" + key, f3(mean_of(tab, f"v2:{FULL}_autoq", sq)))
    mac("Rvautoqone" + key, f3(mean_of(tab, f"v2:{FULL}_autoq1", sq)))
    a_, g_ = mean_of(tab, f"v2:{FULL}_autoq", sq), mean_of(tab, v2_tag("trackves20" if us == "trackves60" else us, FULL), sq)
    if a_ is not None and g_ is not None:
        mac("RvautoqLoss" + key, f"{g_ - a_:.3f}")

for n, key in ((8, "RminPTV"), (9, "RminPEV"), (20, "RminPSG")):
    pmin = 2 / 2 ** n
    mac(key, f"{pmin:.4f}"); mac(key + "holm", f"{min(1.0, nb * pmin):.3f}")

with open(os.path.join(MAN, "results_macros.tex"), "w", encoding="utf-8") as f:
    for k, v in sorted(MAC.items()):
        f.write(f"\\providecommand{{\\{k}}}{{{v}}}\n")
print(f"{len(MAC)} macros written")

