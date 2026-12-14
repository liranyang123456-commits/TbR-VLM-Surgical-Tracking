"""Aggregate all revision results into summary.json and LaTeX table rows.
Statistics use the sequence (or trial) as the unit: per-unit mean IoU, paired two-sided Wilcoxon
signed-rank and paired t-tests with Holm correction across baselines, and percentile-bootstrap
95% confidence intervals of the mean paired difference (10,000 resamples)."""
import glob
import json
import math
import os

import numpy as np
from scipy import stats

from common import RESULTS, iou
from eval_units import get_units

BASELINES = ["csrt", "kcf", "mosse", "mil", "vittrack", "nanotrack", "ostrack", "stark",
             "sam2", "sam2l", "samurai", "dam4sam", "cutie", "track_anything", "sam", "yolo"]
LABEL = {"csrt": "CSRT", "kcf": "KCF", "mosse": "MOSSE", "mil": "MIL", "vittrack": "ViTTrack",
         "nanotrack": "NanoTrack", "ostrack": "OSTrack", "stark": "STARK-ST50", "sam2": "SAM~2.1-T", "sam2l": "SAM~2.1-L", "samurai": "SAMURAI", "dam4sam": "DAM4SAM",
         "cutie": "Cutie", "track_anything": "Track-Anything", "sam": "SAM", "yolo": "YOLO11-seg"}
SAM2L_BASELINE = "sam2only_L"   # SAM 2.1 Hiera-L for every target, full frame, through our code path (= baseline row "sam2l")
RNG = np.random.default_rng(0)
PREFIX = {"trackves20": "fold", "trackves60": "fold", "trackves_long": "fold", "endovis": "tissue_ALL", "surgt": "tissue_ALL", "chess": "tissue_ALL"}
SEL_OF = {"trackves20": "trackves20", "trackves60": "trackves20", "trackves_long": "trackves20", "endovis": "endovis", "surgt": "surgt", "chess": "chess"}
CATEGORY = {"trackves20": "tissue", "trackves60": "tissue", "trackves_long": "tissue", "endovis": "instrument", "surgt": "tissue", "chess": None}
RULES = ("S1", "S2", "S3")


def ours_tag(unit_set, config="tbr"):
    """Full-frame VLM tracker of the first revision design (kept for the ablation)."""
    dom = CATEGORY[unit_set]
    return f"vlm:{PREFIX[unit_set]}_{config}_{dom if dom else 'autoS1'}_P0"


# Final configurations: unified dual-memory + verified-VLM tracker (`ShyV2`) and single-engine sub-variants.
ENGINES = "sam2only_pk_Eduov2"               # dual-memory consensus (DAM4SAM + SAMURAI) / CSRT by kind, VLM muted
FULL = "ShyV2_sr3_672_s48_t30_pk_Eduo"       # unified full tracker = dual-memory / CSRT + verified TbR-VLM
ENGINES4 = "sam2only_pk_Edam4sam"            # single-engine DAM4SAM / CSRT by kind
FULL4 = "ShyA0_sr3_672_s48_t30_pk_Edam4sam"  # single-engine DAM4SAM / CSRT + scheduled TbR-VLM
ENGINES3 = "sam2only_pk_L"                   # cycle-3 engines: SAM 2.1 Hiera-L, full frame / CSRT by kind
FULL3 = "ShyA0_sr3_672_s48_t30_pk_L"         # cycle-3 full tracker
VLM2 = "Ssr3_672_s48_t30"                   # VLM tracker alone (search-region design)
ENGINES2 = "sam2only_w4_g_fr_pk"             # cycle-2 engines: SAM 2.1 Hiera-T in a 4x window with growth and restart / CSRT
FULL2 = "ShyA0_sr3_672_s48_t30_w4_g_fr_pk"   # cycle-2 full tracker
V2_VARIANTS = {"full": FULL, "engines": ENGINES, "cycle4": FULL4, "cycle4eng": ENGINES4,
               "vlm": VLM2, "vlmnotta": "Ssr3_672_notta",
               "withwin": "sam2only_w4_g_fr_pk_L", "fullwin": "ShyA0_sr3_672_s48_t30_w4_g_fr_pk_L",
               "sizerule": "sam2only_pa_Eduov2", "nopatch": "sam2only_Eduov2", "cycle3": FULL3, "cycle3eng": ENGINES3,
               "cycle2": FULL2, "cycle2eng": ENGINES2, "tinyeng": "sam2only_pk",
               "nofr": "sam2only_w4_g_pk", "nowin": "sam2only_pk", "sizerule2": "sam2only_w4_g_pa", "nopatch2": "sam2only_w4_g_fr"}

def v2_tag(unit_set, config=FULL):
    dom = CATEGORY[unit_set]
    return f"v2:{config}_{dom if dom else 'auto'}"


def load(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.isfile(p) else None


def rescore(pred, unit):
    """IoU of stored predictions on a unit's evaluation frames (used to derive the 20-frame
    window from the 60-frame run, whose trajectory is identical up to the 20th GT frame)."""
    vals = [iou(tuple(pred.get(str(f)) or (0, 0, 0, 0)), unit["gt"][f]) for f in unit["eval_frames"]]
    return float(np.mean(vals)), vals


def method_table(unit_set, source_set=None):
    """{method: {seq: iou}} for baselines and VLM configs on a unit set."""
    units = {u["seq"]: u for u in get_units(unit_set)}
    src = source_set or unit_set
    table = {}
    for fname in (f"baselines_{src}.json", f"deep_{src}.json", f"deep2_{src}.json"):
        d = load(fname) or {}
        for m, per in d.items():
            for s, r in per.items():
                if s in units:
                    table.setdefault(m, {})[s] = rescore(r["pred"], units[s])[0] if source_set else r["iou"]
    for p in glob.glob(os.path.join(RESULTS, f"vlm_{src}_*.json")):
        tag = os.path.basename(p)[len(f"vlm_{src}_"):-5]
        for s, r in json.load(open(p)).items():
            if s in units:
                table.setdefault("vlm:" + tag, {})[s] = rescore(r["pred"], units[s])[0] if source_set else r["iou"]
    for p in glob.glob(os.path.join(RESULTS, f"v2_{src}_*.json")):
        rest = os.path.basename(p)[len(f"v2_{src}_"):-5]
        tag = rest[len("tissue_ALL_"):] if rest.startswith("tissue_ALL_") else rest.split("_", 1)[1]   # drop the rule
        for s, r in json.load(open(p)).items():
            if s in units:
                table.setdefault("v2:" + tag, {})[s] = rescore(r["pred"], units[s])[0] if source_set else r["iou"]
    if v2_tag(unit_set, SAM2L_BASELINE) in table:        # SAM 2.1-L baseline row
        table["sam2l"] = dict(table[v2_tag(unit_set, SAM2L_BASELINE)])
    if unit_set == "trackves_long" and v2_tag(unit_set, SAM2L_BASELINE) in table and v2_tag(unit_set, ENGINES) not in table:
        # TrackVes has no patch targets, so the engines-only configuration is SAM 2.1-L on the full frame
        table[v2_tag(unit_set, ENGINES)] = dict(table[v2_tag(unit_set, SAM2L_BASELINE)])
    if unit_set == "trackves_long" and v2_tag(unit_set, "sam2only_pk") in table:
        # complete sequences: SAM 2.1-T runs through the lazy full-frame path (identical predictions to the
        # official eager loader, which cannot hold sequences of several thousand frames in memory)
        table["sam2"] = dict(table[v2_tag(unit_set, "sam2only_pk")])
    add_auto(table, unit_set, list(units))
    return table, list(units)


def add_auto(table, unit_set, seqs):
    """Per-unit composition of the two category runs according to an automatic selection rule
    ('autoS1' etc.) and the run with the other category's adapter ('wrong')."""
    sel = load(f"selection_{SEL_OF[unit_set]}.json") or {}
    pre = PREFIX[unit_set]
    for cfg in ("tbr", "notta"):
        if f"vlm:{pre}_{cfg}_auto_P0" in table:  # run_vlm.py 'auto' = adapter chosen by S1
            table[f"vlm:{pre}_{cfg}_autoS1_P0"] = dict(table[f"vlm:{pre}_{cfg}_auto_P0"])
        runs = {d: table.get(f"vlm:{pre}_{cfg}_{d}_P0", {}) for d in ("tissue", "instrument")}
        for rule in RULES:
            if all(s in sel and s in runs[sel[s][rule]] for s in seqs):
                table[f"vlm:{pre}_{cfg}_auto{rule}_P0"] = {s: runs[sel[s][rule]][s] for s in seqs}
        dom = CATEGORY[unit_set]
        if dom:
            other = "instrument" if dom == "tissue" else "tissue"
            if all(s in runs[other] for s in seqs):
                table[f"vlm:{pre}_{cfg}_wrong_P0"] = dict(runs[other])


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def complete(table, tag, seqs):
    return tag in table and all(s in table[tag] for s in seqs)


def compare(table, seqs, ours):
    a = np.array([table[ours][s] for s in seqs])
    rows, ps_w, ps_t = [], [], []
    for b in BASELINES:
        if b not in table or any(s not in table[b] for s in seqs):
            continue
        v = np.array([table[b][s] for s in seqs])
        d = a - v
        boots = RNG.choice(d, size=(10000, len(d)), replace=True).mean(1)
        pw = stats.wilcoxon(a, v, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
        pt = stats.ttest_rel(a, v).pvalue if np.std(d) > 0 else 1.0
        rows.append({"method": b, "mean": float(v.mean()), "diff": float(d.mean()),
                     "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                     "wins": int((d > 0).sum()), "n": len(d), "p_wilcoxon": float(pw), "p_ttest": float(pt)})
        ps_w.append(pw); ps_t.append(pt)
    for r, hw, ht in zip(rows, holm(np.array(ps_w)) if rows else [], holm(np.array(ps_t)) if rows else []):
        r["p_wilcoxon_holm"], r["p_ttest_holm"] = float(hw), float(ht)
    return {"ours_mean": float(a.mean()), "rows": rows}


def bins(recs, key, names, q=(1 / 3, 2 / 3)):
    v = np.array([r[key] for r in recs])
    edges = np.quantile(v, q)
    out = []
    for lo, hi, lab in ((-np.inf, edges[0], "low"), (edges[0], edges[1], "medium"), (edges[1], np.inf, "high")):
        sel = [r for r in recs if lo < r[key] <= hi]
        out.append({"bin": lab, "range": [float(max(lo, v.min())), float(min(hi, v.max()))], "n": len(sel),
                    **{m: float(np.mean([r[m] for r in sel if m in r])) for m in names if any(m in r for r in sel)}})
    return out


def post_ablation(vlm_file, unit_set):
    import vlmtrack as vt
    d = load(vlm_file)
    if d is None:
        return None
    units = {u["seq"]: u for u in get_units(unit_set)}
    variants = {"full": {}, "no_gate": {"use_gate": False}, "no_outlier": {"use_outlier": False},
                "no_ema": {"use_ema": False}, "raw_only": {"use_gate": False, "use_outlier": False, "use_ema": False}}
    out = {}
    for name, kw in variants.items():
        per = {}
        for s, r in d.items():
            u = units[s]
            raw = {int(k): (tuple(v) if v else None) for k, v in r["raw"].items()}
            W, H = r["frame_size"]
            pred, acc = vt.smooth(raw, u["init_box"], W, H, **kw)
            per[s] = float(np.mean([iou(pred.get(f, (0, 0, 0, 0)), u["gt"][f]) for f in u["eval_frames"]]))
        out[name] = {"mean": float(np.mean(list(per.values()))), "per": per}
    return out


if __name__ == "__main__":
    S = {}
    tv20, seqs20 = method_table("trackves20", "trackves60")
    tv20_direct, _ = method_table("trackves20")
    for k, v in tv20_direct.items():
        tv20.setdefault(k, v)
    tv60, seqs60 = method_table("trackves60")
    ev, seqs_ev = method_table("endovis")
    add_auto(tv20, "trackves20", seqs20)
    S["tables"] = {"trackves20": tv20, "trackves60": tv60, "endovis": ev}
    vid = {u["seq"]: u["meta"]["video"] for u in get_units("endovis")}
    videos = sorted(set(vid.values()))
    ev_video = {m: {str(v): float(np.mean([per[s] for s in per if vid[s] == v])) for v in videos}
                for m, per in ev.items() if all(s in per for s in seqs_ev)}
    S["tables"]["endovis_video"] = ev_video
    meta = {u["seq"]: u["meta"]["seen_video"] for u in get_units("endovis")}
    seen = [s for s in seqs_ev if meta[s]]
    unseen = [s for s in seqs_ev if not meta[s]]
    S["endovis_split"] = {m: {"seen_video": float(np.mean([v[s] for s in seen])),
                              "unseen_video": float(np.mean([v[s] for s in unseen]))}
                          for m, v in ev.items() if all(s in v for s in seqs_ev)}
    # statistics against the baselines for the full tracker ("") and the VLM tracker alone ("_vlm")
    for sfx, tagf in (("", lambda us: v2_tag(us, FULL)), ("_vlm", lambda us: v2_tag(us, VLM2)),
                      ("_v1", lambda us: ours_tag(us))):
        if complete(tv20, tagf("trackves20"), seqs20):
            S["stats_trackves20" + sfx] = compare(tv20, seqs20, tagf("trackves20"))
        if complete(tv60, tagf("trackves60"), seqs60):
            S["stats_trackves60" + sfx] = compare(tv60, seqs60, tagf("trackves60"))
        if complete(ev, tagf("endovis"), seqs_ev):
            S["stats_endovis_instances" + sfx] = compare(ev, seqs_ev, tagf("endovis"))
            S["stats_endovis" + sfx] = compare(ev_video, [str(v) for v in videos], tagf("endovis"))
    # long-term TrackVes (complete sequences); every method is run on the same complete sequences
    tvl, seqsl = method_table("trackves_long")
    S["tables"]["trackves_long"] = tvl
    for sfx, cfg in (("", FULL), ("_engines", ENGINES)):
        if complete(tvl, v2_tag("trackves_long", cfg), seqsl):
            S["stats_trackves_long" + sfx] = compare(tvl, seqsl, v2_tag("trackves_long", cfg))
    cross = {}
    for us in ("surgt", "chess"):
        t, sq = method_table(us)
        cross[us] = {"table": t, "seqs": sq}
        for sfx, tagf in (("", lambda u_: v2_tag(u_, FULL)), ("_vlm", lambda u_: v2_tag(u_, VLM2)), ("_v1", ours_tag)):
            if complete(t, tagf(us), sq):
                cross[us]["stats" + sfx] = compare(t, sq, tagf(us))
    S["cross"] = cross

    # paired differences of the full tracker from its own variants (sequence / video / trial as unit)
    def paired(table, sq, a_tag, b_tag, groups=None):
        if not (complete(table, a_tag, sq) and complete(table, b_tag, sq)):
            return None
        if groups:
            gs = sorted(set(groups.values()))
            a = np.array([np.mean([table[a_tag][s] for s in sq if groups[s] == g]) for g in gs])
            b = np.array([np.mean([table[b_tag][s] for s in sq if groups[s] == g]) for g in gs])
        else:
            a = np.array([table[a_tag][s] for s in sq]); b = np.array([table[b_tag][s] for s in sq])
        d = a - b
        boots = RNG.choice(d, size=(10000, len(d)), replace=True).mean(1)
        return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(d.mean()),
                "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "wins": int((d > 0).sum()), "n": len(d)}

    var = {}
    for us, table, sq, groups in (("trackves20", tv20, seqs20, None), ("trackves60", tv60, seqs60, None),
                                  ("trackves_long", tvl, seqsl, None), ("endovis", ev, seqs_ev, vid),
                                  ("surgt", cross["surgt"]["table"], cross["surgt"]["seqs"], None),
                                  ("chess", cross["chess"]["table"], cross["chess"]["seqs"], None)):
        var[us] = {}
        for name, cfg in V2_VARIANTS.items():
            if name == "full":
                continue
            r = paired(table, sq, v2_tag(us, FULL), v2_tag(us, cfg), groups)
            if r:
                var[us][name] = r
        for b in ("sam2", "sam2l", "samurai", "dam4sam", "ostrack", "csrt", "track_anything"):
            r = paired(table, sq, v2_tag(us, FULL), b, groups)
            if r:
                var[us]["vs_" + b] = r
        # VLM tracker: search-region design versus the full-frame design of the first revision
        r = paired(table, sq, v2_tag(us, VLM2), ours_tag(us), groups)
        if r:
            var[us]["vlm_sr_vs_full"] = r
    S["variants"] = var
    # ablation: paired difference of each configuration from full TbR (TrackVes: sequences; EndoVis: videos)
    vid = {u["seq"]: u["meta"]["video"] for u in get_units("endovis")}
    abl = {}
    for us, table, sq, pre, dom in (("trackves20", tv20, seqs20, "fold", "tissue"),
                                    ("endovis", ev, seqs_ev, "tissue_ALL", "instrument")):
        ref = f"vlm:{pre}_tbr_{dom}_P0"
        if not complete(table, ref, sq):
            continue
        abl[us] = {}
        for cfg in ("zeroshot", "notta", "noaug", "conv", "tbr_geo", "tbr_photo", "fresh_tbr"):
            tag = f"vlm:{pre}_{cfg}_{dom}_P0"
            if not complete(table, tag, sq):
                continue
            if us == "endovis":
                vs = sorted(set(vid.values()))
                a = np.array([np.mean([table[ref][s] for s in sq if vid[s] == v]) for v in vs])
                b = np.array([np.mean([table[tag][s] for s in sq if vid[s] == v]) for v in vs])
            else:
                a = np.array([table[ref][s] for s in sq]); b = np.array([table[tag][s] for s in sq])
            d = a - b
            boots = RNG.choice(d, size=(10000, len(d)), replace=True).mean(1)
            abl[us][cfg] = {"diff": float(d.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                            "wins": int((d > 0).sum()), "n": len(d)}
    S["ablation_stats"] = abl
    # identity preservation: EndoVis instances whose video contains a second instrument of the same type
    try:
        import re as _re
        eunits = {u["seq"]: u for u in get_units("endovis")}
        types = {}
        for s in eunits:
            types.setdefault(_re.sub(r"_\d+$", "", s), []).append(s)
        same = sorted(s for v in types.values() if len(v) > 1 for s in v)
        srcs = {"full": (f"v2_endovis_tissue_ALL_{FULL}_instrument.json", None), "vlm": (f"v2_endovis_tissue_ALL_{VLM2}_instrument.json", None),
                "sam2l": (f"v2_endovis_tissue_ALL_{SAM2L_BASELINE}_instrument.json", None),
                "sam2": ("deep_endovis.json", "sam2"), "ostrack": ("deep_endovis.json", "ostrack"), "cutie": ("deep_endovis.json", "cutie"),
                "samurai": ("deep2_endovis.json", "samurai"), "dam4sam": ("deep2_endovis.json", "dam4sam")}
        ident = {"n": len(same), "instances": same}
        for name, (fname, key) in srcs.items():
            d = load(fname)
            if d is None:
                continue
            d = d.get(key, {}) if key else d
            if not all(s in d for s in same):
                continue
            vals, off = [], []
            for s in same:
                v = [iou(tuple(d[s]["pred"].get(str(f)) or (0, 0, 0, 0)), eunits[s]["gt"][f]) for f in eunits[s]["eval_frames"]]
                vals.append(float(np.mean(v))); off.append(float(np.mean(np.array(v) < 0.1)))
            ident[name] = {"iou": float(np.mean(vals)), "off": float(np.mean(off))}
        S["identity"] = ident
    except Exception as e:
        S["identity_error"] = repr(e)
    S["selection"] = {us: load(f"selection_{us}.json") for us in ("trackves20", "endovis", "surgt", "chess")}
    S["post_ablation"] = {"trackves20": post_ablation("vlm_trackves60_fold_tbr_tissue_P0.json", "trackves20"),
                          "endovis": post_ablation("vlm_endovis_tissue_ALL_tbr_instrument_P0.json", "endovis")}

    def methods_for(src, rule, dom):
        """'name|key' -> results file; key selects the tracker inside a baseline file."""
        m = {"ours|": f"v2_{src}_{rule}_{FULL}_{dom}.json", "vlm|": f"v2_{src}_{rule}_{VLM2}_{dom}.json",
             "sam2l|": f"v2_{src}_{rule}_{SAM2L_BASELINE}_{dom}.json"}
        for b in ("ostrack", "nanotrack", "csrt", "sam2", "cutie"):
            m[f"{b}|{b}"] = (f"deep_{src}.json" if b in ("ostrack", "sam2", "cutie") else f"baselines_{src}.json")
        for b in ("samurai", "dam4sam"):
            m[f"{b}|{b}"] = f"deep2_{src}.json"
        return m

    # Motion: GT centre speed between consecutive GT frames (px per video frame), and the same
    # speed divided by sqrt(GT area); evaluation frames pooled over TrackVes, EndoVis and SurgT.
    try:
        mrec = []
        for us, src, rule, dom in (("trackves60", "trackves60", "fold", "tissue"), ("endovis", "endovis", "tissue_ALL", "instrument"),
                                   ("surgt", "surgt", "tissue_ALL", "tissue")):
            files = methods_for(src, rule, dom)
            loaded = {k: load(f) for k, f in files.items()}
            for u in get_units(us):
                frames = [u["init_frame"]] + u["eval_frames"]
                for prev, f in zip(frames[:-1], frames[1:]):
                    g0, g1 = u["gt"][prev], u["gt"][f]
                    sp = math.hypot(g1[0] + g1[2] / 2 - g0[0] - g0[2] / 2, g1[1] + g1[3] / 2 - g0[1] - g0[3] / 2) / (f - prev)
                    row = {"set": us, "seq": u["seq"], "frame": f, "speed_px": sp, "speed_rel": sp / math.sqrt(g1[2] * g1[3])}
                    for k, d in loaded.items():
                        if d is None:
                            continue
                        name, key = k.split("|")
                        r = d.get(key, {}).get(u["seq"]) if key else d.get(u["seq"])
                        if r is not None:
                            row[name] = iou(tuple(r["pred"].get(str(f)) or (0, 0, 0, 0)), g1)
                    mrec.append(row)
        names = ["ours", "vlm", "ostrack", "nanotrack", "csrt", "sam2", "sam2l", "samurai", "dam4sam", "cutie"]
        # tertiles within each dataset, so that every bin is not dominated by one dataset
        S["motion"] = {us: {"px": bins([r for r in mrec if r["set"] == us], "speed_px", names),
                            "rel": bins([r for r in mrec if r["set"] == us], "speed_rel", names)}
                       for us in ("trackves60", "endovis", "surgt")}
        sp = {}
        for r in mrec:
            sp.setdefault(f"{r['set']}/{r['seq']}", []).append(r["speed_px"])
        S["motion"]["per_seq_speed"] = {k: float(np.mean(v)) for k, v in sp.items()}
    except Exception as e:
        S["motion_error"] = repr(e)
    S["prompt"] = {os.path.basename(p)[4:-5]: float(np.mean([r["iou"] for r in json.load(open(p)).values()]))
                   for p in glob.glob(os.path.join(RESULTS, "vlm_*detonly*.json"))}
    # P0 with TbR: raw detections of the main TbR runs on the evaluation frames, scored like detonly
    # (no temporal filtering, a missing detection scores zero); detection is independent per frame.
    for key, fname, us in (("trackves20_fold_detonly_tbr_tissue_P0", "vlm_trackves60_fold_tbr_tissue_P0.json", "trackves20"),
                           ("endovis_tissue_ALL_detonly_tbr_instrument_P0", "vlm_endovis_tissue_ALL_tbr_instrument_P0.json", "endovis")):
        d = load(fname)
        if d:
            units = {u["seq"]: u for u in get_units(us)}
            S["prompt"][key] = float(np.mean([np.mean([iou(tuple(d[s]["raw"].get(str(f)) or (0, 0, 0, 0)), u["gt"][f])
                                                       for f in u["eval_frames"]]) for s, u in units.items()]))
    S["invariance"] = {us: load(f"invariance_{us}.json") for us in ("trackves20", "endovis")}
    S["latency"] = load("latency.json")
    tta = {}
    for p in glob.glob(os.path.join(RESULTS, "vlm_*_tbr_*_P0.json")):
        if "detonly" in p:
            continue
        d = json.load(open(p))
        secs = [r["adapt_seconds"] for r in d.values() if "adapt_seconds" in r]
        fr = [r["sec_per_frame"] for r in d.values()]
        tta[os.path.basename(p)] = {"adapt_mean_s": float(np.mean(secs)) if secs else None,
                                    "adapt_sd_s": float(np.std(secs)) if secs else None,
                                    "bs8_sec_per_frame": float(np.mean(fr))}
    S["tta_cost"] = tta
    json.dump(S, open(os.path.join(RESULTS, "summary.json"), "w"), indent=2)
    print("summary written")
    for key in ("stats_trackves20", "stats_trackves60", "stats_endovis"):
        if key in S:
            print(key, "ours=%.3f" % S[key]["ours_mean"])
            for r in S[key]["rows"]:
                print("   %-14s %.3f diff %+.3f [%+.3f,%+.3f] wins %d/%d pW=%.3g pW_holm=%.3g" % (
                    r["method"], r["mean"], r["diff"], r["ci"][0], r["ci"][1], r["wins"], r["n"], r["p_wilcoxon"], r["p_wilcoxon_holm"]))
