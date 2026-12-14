"""Macros for the reviewer-check follow-ups (2026-12-12) -> manuscript/reviewer_check_macros.tex.
  - real-frame feature distances stratified by brightness and geometric change (feature_stratify.py);
  - conventional augmentation without horizontal flip (run_v2.py / run_vlm.py token "convnf");
  - prompts P2-P4 after TbR (also fills the TbR columns of tab_prompt.tex);
  - extended frozen Cholec80-Boxes windows (cholec80_ext.py, eval_cholec80_ext_v2.py).
Missing inputs give "--". Differences use the same bootstrap as make_report.py (10,000 resamples, seed 0):
per sequence on TrackVes, per video on EndoVis, per surgery (cluster of windows) on Cholec80-Boxes."""
import json
import os
import re

import numpy as np

from common import RESULTS, iou
from eval_units import get_units

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(ROOT, "manuscript")
S = json.load(open(os.path.join(RESULTS, "summary.json")))
MAC = {}


def mac(name, value):
    MAC[name] = value


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def f4(x):
    return "--" if x is None else f"{x:.4f}"


def sgn(x, d=3):
    if x is None:
        return "--"
    return f"{x:+.{d}f}".replace("-", "$-$") if abs(x) >= 0.5 * 10 ** -d else f"{0:.{d}f}"


def boot_ci(d):
    d = np.asarray(d, float)
    b = np.random.default_rng(0).choice(d, size=(10000, len(d)), replace=True).mean(1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def per_unit(name):
    p = os.path.join(RESULTS, name)
    return {k: v["iou"] for k, v in json.load(open(p)).items()} if os.path.isfile(p) else None


def complete(d, seqs):
    return d is not None and all(s in d for s in seqs)


# ---------------------------------------------------------------- feature distances by kind of change
p = os.path.join(RESULTS, "invariance_stratified.json")
if os.path.isfile(p):
    st = json.load(open(p))
    rhos = []
    for name, key in (("trackves20", "TV"), ("endovis", "EV")):
        s = st[name]["summary"]
        rhos.append(s["spearman_illum_geom"])
        for state, sk in (("adapter", ""), ("adapter_tbr_tta", "Tbr")):
            c = s[state]["cells"]
            mac(f"Rstrat{key}Geom{sk}", f3(c["illum_low_geom_high"]["mean"]))
            mac(f"Rstrat{key}Illum{sk}", f3(c["illum_high_geom_low"]["mean"]))
            mac(f"Rstrat{key}Neither{sk}", f3(c["illum_low_geom_low"]["mean"]))
            mac(f"Rstrat{key}Both{sk}", f3(c["illum_high_geom_high"]["mean"]))
            mac(f"Rstrat{key}N", str(c["illum_low_geom_high"]["n"]))
            mac(f"Rstrat{key}Nsame", str(c["illum_low_geom_low"]["n"]))
        mac(f"Rstrat{key}Total", str(s["n"]))
    mac("RstratRhoMin", f"{min(rhos):.2f}"); mac("RstratRhoMax", f"{max(rhos):.2f}")

# ---------------------------------------------------------------- conventional augmentation without flip
T = S["tables"]
tv_seqs = ["EV1", "EV2", "EV3", "IV1", "IV3", "IV4", "IV5", "IV6"]
ev_units = get_units("endovis")
ev_seqs = [u["seq"] for u in ev_units]
ev_vid = {u["seq"]: u["meta"]["video"] for u in ev_units}
vids = sorted(set(ev_vid.values()))
REF = {  # (dataset, model) -> (reference TbR table key, conventional table key, new no-flip result file)
    ("TV", "Sr"): ("trackves20", "v2:Ssr3_672_s48_t30_tissue", "v2:Ssr3_672_s48_t30_conv_tissue",
                   "v2_trackves20_fold_Ssr3_672_s48_t30_convnf_tissue.json"),
    ("EV", "Sr"): ("endovis", "v2:Ssr3_672_s48_t30_instrument", "v2:Ssr3_672_s48_t30_conv_instrument",
                   "v2_endovis_tissue_ALL_Ssr3_672_s48_t30_convnf_instrument.json"),
    ("TV", ""): ("trackves20", "vlm:fold_tbr_tissue_P0", "vlm:fold_conv_tissue_P0", "vlm_trackves20_fold_convnf_tissue_P0.json"),
    ("EV", ""): ("endovis", "vlm:tissue_ALL_tbr_instrument_P0", "vlm:tissue_ALL_conv_instrument_P0",
                 "vlm_endovis_tissue_ALL_convnf_instrument_P0.json"),
}
for (ds, model), (table, tbr_key, conv_key, fname) in REF.items():
    seqs = tv_seqs if ds == "TV" else ev_seqs
    tbr, conv, nf = T[table].get(tbr_key), T[table].get(conv_key), per_unit(fname)
    ok = complete(nf, seqs) and complete(tbr, seqs) and complete(conv, seqs)
    mac(f"Rabl{model}convnf{ds}", f3(float(np.mean([nf[s] for s in seqs]))) if complete(nf, seqs) else "--")
    for other, name, key in ((tbr, "Tbr", "tbr"), (conv, "Conv", "conv")):
        if not ok:
            for sfx in ("", "lo", "hi"):
                mac(f"Rad{model}{ds}{key}Minusconvnf{sfx}", "--"); mac(f"Rad{model}{ds}convnfMinus{key}{sfx}", "--")
            continue
        if ds == "TV":
            d = [other[s] - nf[s] for s in seqs]
        else:
            d = [np.mean([other[s] for s in seqs if ev_vid[s] == v]) - np.mean([nf[s] for s in seqs if ev_vid[s] == v]) for v in vids]
        m_, lo_, hi_ = boot_ci(d)
        mac(f"Rad{model}{ds}{key}Minusconvnf", sgn(m_)); mac(f"Rad{model}{ds}{key}Minusconvnflo", sgn(lo_))
        mac(f"Rad{model}{ds}{key}Minusconvnfhi", sgn(hi_))
        mac(f"Rad{model}{ds}convnfMinus{key}", sgn(-m_)); mac(f"Rad{model}{ds}convnfMinus{key}lo", sgn(-hi_))
        mac(f"Rad{model}{ds}convnfMinus{key}hi", sgn(-lo_))
        if ds == "EV":
            mac(f"Rad{model}{ds}{key}MinusconvnfWins", str(sum(x > 0 for x in d)))

# ---------------------------------------------------------------- prompts P2-P4 after TbR
rows = open(os.path.join(MS, "tab_prompt.tex")).read().splitlines()
for i, line in enumerate(rows):
    m = re.match(r"(P[0-5]) & ([^&]+) & ([^&]+) & ([^&]+) & ([^\\]+) \\\\", line)
    if not m:
        continue
    p = m.group(1)
    tv = per_unit(f"vlm_trackves20_fold_detonly_tbr_tissue_{p}.json")
    ev = per_unit(f"vlm_endovis_tissue_ALL_detonly_tbr_instrument_{p}.json")
    c = f3(float(np.mean([tv[s] for s in tv_seqs]))) if complete(tv, tv_seqs) else m.group(3).strip()
    d = f3(float(np.mean([ev[s] for s in ev_seqs]))) if complete(ev, ev_seqs) else m.group(5).strip()
    rows[i] = f"{p} & {m.group(2).strip()} & {c} & {m.group(4).strip()} & {d} \\\\"
    word = "P" + ("zero", "one", "two", "three", "four", "five")[int(p[1])]
    mac(f"Rprompt{word}TVttaNew", c); mac(f"Rprompt{word}EVttaNew", d)
open(os.path.join(MS, "tab_prompt.tex"), "w").write("\n".join(rows) + "\n")
tta = {k: v for k, v in MAC.items() if k.startswith("Rprompt") and k.endswith("ttaNew") and v != "--"}
para = [abs(float(tta[f"RpromptP{w}{d}ttaNew"]) - float(tta[f"RpromptPzero{d}ttaNew"]))
        for w in ("one", "two", "three") for d in ("TV", "EV") if f"RpromptP{w}{d}ttaNew" in tta and f"RpromptPzero{d}ttaNew" in tta]
mac("RpromptTbrParaMax", f"{max(para):.3f}" if len(para) == 6 else "--")

# ---------------------------------------------------------------- extended frozen Cholec80-Boxes windows
units = get_units("cholec80_ext")
useqs = [u["seq"] for u in units]
surg = {u["seq"]: u["meta"]["video"] for u in units}
mac("RchxUnits", str(len(units))); mac("RchxFrames", f"{sum(len(u['eval_frames']) for u in units):,}".replace(",", "{,}"))
mac("RchxSurg", str(len(set(surg.values()))))


def engine_hold_last(fname):
    p = os.path.join(RESULTS, fname)
    if not os.path.isfile(p):
        return None
    d = json.load(open(p))
    out = {}
    for u in units:
        rec = d.get(u["seq"])
        if rec is None:
            return None
        last, vals = tuple(u["init_box"]), []
        for f in u["eval_frames"]:
            b = rec["box"].get(str(f))
            last = tuple(b) if b else last
            vals.append(iou(last, u["gt"][f]))
        out[u["seq"]] = vals
    return out


def frames_of(fname, key="per_frame_iou", arm=None):
    p = os.path.join(RESULTS, fname)
    if not os.path.isfile(p):
        return None
    d = json.load(open(p))
    d = d.get(arm, {}) if arm else d
    return {s: d[s][key] for s in useqs} if all(s in d for s in useqs) else None


ARMS = {"Dam": engine_hold_last("engine_dam4sam_cholec80_ext.json"),
        "Samurai": engine_hold_last("engine_samurai_cholec80_ext.json"),
        "Full": frames_of("v2_cholec80_ext_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_instrument.json"),
        "Vlm": frames_of("v2_cholec80_ext_tissue_ALL_Ssr3_672_s48_t30_instrument.json"),
        "VlmNotta": frames_of("v2_cholec80_ext_tissue_ALL_Ssr3_672_s48_t30_notta_instrument.json"),
        "VtwoMuted": frames_of("cholec80_ext_v2.json", arm="duo_v2_muted"),
        "VtwoVlm": frames_of("cholec80_ext_v2.json", arm="duo_v2_vlm"),
        "VtwoAbst": frames_of("cholec80_ext_v2.json", "per_frame_iou_abst", arm="duo_v2_vlm")}
unit_mean = {k: ({s: float(np.mean(v[s])) for s in useqs} if v else None) for k, v in ARMS.items()}
for k, v in ARMS.items():
    mac(f"Rchx{k}", f3(float(np.mean(list(unit_mean[k].values())))) if v else "--")
    mac(f"Rchx{k}Off", str(sum(x < 0.1 for s in useqs for x in v[s])) if v else "--")
surgeries = sorted(set(surg.values()))


def cluster_diff(a, b):
    """Mean window difference a-b with a bootstrap over surgeries (windows of a resampled surgery kept together)."""
    if not (unit_mean[a] and unit_mean[b]):
        return None
    by = {g: [unit_mean[a][s] - unit_mean[b][s] for s in useqs if surg[s] == g] for g in surgeries}
    rng = np.random.default_rng(0)
    boot = [np.mean(sum((by[g] for g in rng.choice(surgeries, len(surgeries))), [])) for _ in range(10000)]
    allv = sum(by.values(), [])
    return float(np.mean(allv)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), \
        sum(x > 1e-9 for x in allv), sum(x < -1e-9 for x in allv)


for a, b in (("Full", "Dam"), ("Full", "Samurai"), ("VtwoVlm", "VtwoMuted"), ("VtwoVlm", "Samurai"), ("VtwoMuted", "Samurai"),
             ("VtwoVlm", "Full"), ("Vlm", "VlmNotta"), ("VtwoAbst", "VtwoVlm")):
    r = cluster_diff(a, b)
    key = f"RchxD{a}{b}"
    if r is None:
        for sfx in ("", "lo", "hi", "Wins", "Losses"):
            mac(key + sfx, "--")
    else:
        mac(key, sgn(r[0])); mac(key + "lo", sgn(r[1])); mac(key + "hi", sgn(r[2]))
        mac(key + "Wins", str(r[3])); mac(key + "Losses", str(r[4]))
fp = os.path.join(RESULTS, "v2_cholec80_ext_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_Edam4sam_instrument.json")
if os.path.isfile(fp):
    d = json.load(open(fp))
    n = sum(len(u["eval_frames"]) for u in units)
    calls = sum(d[s].get("n_vlm_calls", 0) for s in useqs)
    boxes = sum(1 for s in useqs for f, m in d[s]["modes"].items() if str(m).startswith("vlm"))
    mac("RchxCallPct", f"{100 * calls / n:.1f}\\%"); mac("RchxBoxPct", f"{100 * boxes / n:.1f}\\%")
    mac("RchxCallUnits", str(sum(1 for s in useqs if d[s].get("n_vlm_calls", 0) > 0)))
else:
    mac("RchxCallPct", "--"); mac("RchxBoxPct", "--"); mac("RchxCallUnits", "--")
vp = os.path.join(RESULTS, "cholec80_ext_v2.json")
if os.path.isfile(vp):
    d = json.load(open(vp))["duo_v2_vlm"]
    mac("RchxVtwoOverrides", str(sum(d[s]["vlm_overrides"] for s in useqs)))
    mac("RchxVtwoEmpty", str(sum(d[s]["scored_empty"] for s in useqs)))
else:
    mac("RchxVtwoOverrides", "--"); mac("RchxVtwoEmpty", "--")

# Export all reviewer-check follow-up macros (stratified feature distances, prompt TbR, no-flip convnf, and 40-window Cholec80-Boxes)
USED = ("Rstrat", "Rprompt", "Rabl", "Rad", "Rchx")
with open(os.path.join(MS, "reviewer_check_macros.tex"), "w") as f:
    f.write("% Generated by scripts/make_reviewer_check_macros.py (reviewer-check follow-ups, 2026-12-12).\n")
    for k, v in MAC.items():
        if k.startswith(USED):
            f.write(f"\\providecommand{{\\{k}}}{{{v}}}\n")
for k, v in MAC.items():
    print(f"{k} = {v}")
