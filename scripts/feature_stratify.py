"""Real-frame feature distances of Table XI stratified by the kind of appearance change (Reviewer 3, comment 3).
For the six later frames of every unit used by feature_invariance.py, the change from the initialization
target is described by
  illumination: |log| ratio of the mean HSV value inside the target box (later frame vs. initialization),
  geometry:     |log| scale ratio sqrt(area_t / area_0) plus |log| aspect-ratio ratio (viewpoint, roll,
                articulation and deformation all change the box shape or size).
Frames are split at the pooled medians of both factors (2x2) and into tertiles of each factor; Spearman rank
correlations are given for each model state. Real frames change both factors at once, so the 2x2 cells
(illumination change with little geometric change, and vice versa) are the closest available separation.
Output: results/invariance_stratified.json. Usage: python feature_stratify.py"""
import json
import os

import cv2
import numpy as np
from scipy.stats import spearmanr

from common import RESULTS
from eval_units import get_units
from feature_invariance import N_REAL

STATES = ("base", "adapter", "adapter_tbr_tta", "adapter_conv_tta")


def value_in_box(img, box):
    x, y, w, h = [int(round(v)) for v in box]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    patch = img[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
    return float(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[..., 2].mean()) + 1.0


def samples(unit_set, inv):
    rows = []
    for u in get_units(unit_set):
        rec = inv.get(u["seq"])
        if rec is None:
            continue
        ids = [u["eval_frames"][i] for i in np.linspace(0, len(u["eval_frames"]) - 1, N_REAL).astype(int)]
        wanted = set(ids) | {u["init_frame"]}
        frames = {f: im for f, im in u["source"].frames(u["init_frame"], u["last_frame"]) if f in wanted}
        im0, b0 = frames[u["init_frame"]], u["init_box"]
        v0 = value_in_box(im0, b0)
        for k, f in enumerate(f for f in ids if f in frames):
            b = u["gt"][f]
            illum = abs(np.log(value_in_box(frames[f], b) / v0))
            scale = abs(np.log(np.sqrt((b[2] * b[3]) / max(1.0, b0[2] * b0[3]))))
            aspect = abs(np.log((b[2] / max(1.0, b[3])) / (b0[2] / max(1.0, b0[3]))))
            rows.append(dict(unit=u["seq"], frame=f, illum=illum, geom=scale + aspect,
                             **{s: rec[s]["real"][k] for s in STATES}))
    return rows


def summarize(rows):
    il = np.array([r["illum"] for r in rows])
    ge = np.array([r["geom"] for r in rows])
    mi, mg = np.median(il), np.median(ge)
    out = {"n": len(rows), "median_illum": float(mi), "median_geom": float(mg),
           "spearman_illum_geom": float(spearmanr(il, ge).statistic)}
    cells = {"illum_low_geom_low": (il <= mi) & (ge <= mg), "illum_high_geom_low": (il > mi) & (ge <= mg),
             "illum_low_geom_high": (il <= mi) & (ge > mg), "illum_high_geom_high": (il > mi) & (ge > mg)}
    for s in STATES:
        d = np.array([r[s] for r in rows])
        res = {"mean": float(d.mean()),
               "spearman_illum": float(spearmanr(il, d).statistic),
               "spearman_geom": float(spearmanr(ge, d).statistic)}
        for name, x in (("illum", il), ("geom", ge)):
            q = np.quantile(x, [1 / 3, 2 / 3])
            res[f"{name}_tertiles"] = [float(d[x <= q[0]].mean()), float(d[(x > q[0]) & (x <= q[1])].mean()),
                                       float(d[x > q[1]].mean())]
        res["cells"] = {k: dict(n=int(m.sum()), mean=float(d[m].mean()) if m.any() else None) for k, m in cells.items()}
        out[s] = res
    return out


if __name__ == "__main__":
    result = {}
    for unit_set, name in (("trackves20", "trackves20"), ("endovis", "endovis")):
        inv = json.load(open(os.path.join(RESULTS, f"invariance_{name}.json")))
        rows = samples(unit_set, inv)
        result[name] = dict(summary=summarize(rows), rows=rows)
        s = result[name]["summary"]
        print(name, "n", s["n"], "rho(illum,geom)", round(s["spearman_illum_geom"], 3))
        for st in STATES:
            r = s[st]
            print(f"  {st:17s} mean {r['mean']:.3f}  rho_illum {r['spearman_illum']:+.2f}  rho_geom {r['spearman_geom']:+.2f}  "
                  f"illum T {[round(v, 3) for v in r['illum_tertiles']]}  geom T {[round(v, 3) for v in r['geom_tertiles']]}  "
                  + "  ".join(f"{k}={v['mean']:.3f}(n{v['n']})" for k, v in r["cells"].items()))
    json.dump(result, open(os.path.join(RESULTS, "invariance_stratified.json"), "w"), indent=1)
