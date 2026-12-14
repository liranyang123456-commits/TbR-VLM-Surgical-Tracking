"""Development-set summary for the v2/v3 configurations: mean IoU of the raw trajectory and of the
post-processing variants recomputed from the stored raw detections.
Selection rule, fixed in advance (cycle 2, 28 Oct): the configuration with the highest mean of the
three development-set means (SurgT validation; EndoVis videos 7-8 frames 0-224; TrackVes IV2
segments) among the configurations run on all three sets. Cycle 1 (27 Oct) used the mean of the
first two sets, the only ones available then."""
import glob
import json
import os
import sys

import numpy as np

import vlmtrack as vt
from common import RESULTS, iou
from eval_units import get_units

SETS = ("surgt_dev", "endovis_dev", "trackves_dev")
POST = {"raw": None, "ema": dict(use_gate=False, use_outlier=False, use_ema=True)}


def score(d, units, post):
    vals = []
    for s, u in units.items():
        if s not in d:
            return None
        r = d[s]
        if post is None:
            pred = {int(k): tuple(v) for k, v in r["pred"].items()}
        else:
            raw = {int(k): (tuple(v) if v else None) for k, v in r["raw"].items()}
            W, H = r["frame_size"]
            pred, _ = vt.smooth(raw, u["init_box"], W, H, **post)
        vals.append(np.mean([iou(pred.get(f, (0, 0, 0, 0)), u["gt"][f]) for f in u["eval_frames"]]))
    return float(np.mean(vals))


if __name__ == "__main__":
    units = {s: {u["seq"]: u for u in get_units(s)} for s in SETS}
    rows = {}
    for p in sorted(glob.glob(os.path.join(RESULTS, "v2_*_dev_*.json"))):
        name = os.path.basename(p)[3:-5]
        # exact set name followed by the adapter rule; the enlarged confirmation sets (endovis_devall,
        # trackves_dev30) and the complete IV2 sequence (trackves_dev_long) are not development-selection sets
        us = next((s for s in SETS if name.startswith(s + "_tissue_ALL_")), None)
        if us is None:
            continue
        rest = name[len(us) + 1:]
        rest = rest[len("tissue_ALL_"):] if rest.startswith("tissue_ALL_") else rest.split("_", 1)[1]
        cfg = rest.rsplit("_", 1)[0]   # strip the domain suffix
        d = json.load(open(p))
        for pk, post in POST.items():
            rows.setdefault(cfg, {})[(us, pk)] = score(d, units[us], post)
        rows[cfg][(us, "n")] = len(d)
    # classical references
    for s in SETS:
        p = os.path.join(RESULTS, f"baselines_{s}.json")
        if os.path.isfile(p):
            for m, per in json.load(open(p)).items():
                if all(q in per for q in units[s]):
                    rows.setdefault("ref:" + m, {})[(s, "raw")] = float(np.mean([per[q]["iou"] for q in units[s]]))
                    rows["ref:" + m][(s, "n")] = len(units[s])
    hdr = f"{'config':30s} " + " ".join(f"{s[:7]}-{pk[:3]:3s}" for s in SETS for pk in POST) + "   mean3   mean2"
    print(hdr)
    best3, best2 = None, None
    for cfg, r in sorted(rows.items()):
        cells = []
        for s in SETS:
            for pk in POST:
                v = r.get((s, pk))
                cells.append(f"{v:11.3f}" if v is not None else f"{'--':>11s}")
        a, b, c = r.get(("surgt_dev", "raw")), r.get(("endovis_dev", "raw")), r.get(("trackves_dev", "raw"))
        m3 = (a + b + c) / 3 if None not in (a, b, c) else None
        m2 = (a + b) / 2 if None not in (a, b) else None
        print(f"{cfg:30s} " + " ".join(cells) + (f"  {m3:.3f}" if m3 is not None else "     --")
              + (f"  {m2:.3f}" if m2 is not None else "     --"))
        if m3 is not None and not cfg.startswith("ref:") and (best3 is None or m3 > best3[1]):
            best3 = (cfg, m3)
        if m2 is not None and not cfg.startswith("ref:") and (best2 is None or m2 > best2[1]):
            best2 = (cfg, m2)
    if best3:
        print(f"best by the cycle-2 rule (three sets): {best3[0]} ({best3[1]:.3f})")
    if best2:
        print(f"best by the cycle-1 rule (two sets):   {best2[0]} ({best2[1]:.3f})")
    json.dump({cfg: {f"{s}|{pk}": v for (s, pk), v in r.items()} for cfg, r in rows.items()},
              open(os.path.join(RESULTS, "dev_summary.json"), "w"), indent=2)
