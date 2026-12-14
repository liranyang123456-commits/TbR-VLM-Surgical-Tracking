"""Category and kind of every unit inferred by the base VLM from the initialization frame only
(results/vlm_kind_query.json), with the two decision thresholds calibrated on the development sets:
category = tissue if  log p(tissue) - log p(instrument) + b_cat > 0   (crop query S1 of the manuscript)
kind     = patch  if  log p(patch) - log p(structure)  + b_kind > 0   (boxed-frame question; tissue targets only)
Each bias is the midpoint of the interval of values that classify every development unit correctly
(SurgT validation patches, EndoVis videos 7-8 instruments, IV2 regions). Writes results/auto_decisions_vlm.json."""
import json
import os

import numpy as np

from common import RESULTS

DEV = ("surgt_dev", "endovis_dev", "trackves_dev")
TEST = {"surgt": "surgt", "trackves20": "trackves20", "trackves60": "trackves20", "trackves_long": "trackves20",
        "endovis": "endovis", "chess": "chess"}


def interval(vals, labels):
    """Midpoint of the biases b for which (v + b > 0) == label on every development unit."""
    grid = np.arange(-8, 8.0001, 0.01)
    ok = [b for b in grid if all(((v + b) > 0) == l for v, l in zip(vals, labels))]
    if not ok:
        raise SystemExit("no bias separates the development units")
    return (min(ok) + max(ok)) / 2, (min(ok), max(ok))


def main():
    q = json.load(open(os.path.join(RESULTS, "vlm_kind_query.json")))
    cat = lambda x: x["cat_crop"]["tissue"] - x["cat_crop"]["instrument"]
    kind = lambda x: x["kind_box"]["patch"] - x["kind_box"]["structure"]
    dev = [x for us in DEV for x in q[us].values()]
    b_cat, r_cat = interval([cat(x) for x in dev], [x["domain"] == "tissue" for x in dev])
    tis = [x for x in dev if x["domain"] == "tissue"]
    b_kind, r_kind = interval([kind(x) for x in tis], [x["kind"] == "patch" for x in tis])
    out = {"bias": {"category": b_cat, "category_interval": r_cat, "kind": b_kind, "kind_interval": r_kind}}
    # optional first question (vlm_scene_query.py): a target that the VLM does not place in the surgical scene is
    # tracked as an object, with the adapter chosen by the category query S1 as in the main pipeline
    has_scene = all("scene_box" in x for us in TEST.values() for x in q[us].values())
    for us, src in TEST.items():
        out[us] = {}
        sel = json.load(open(os.path.join(RESULTS, f"selection_{src}.json")))
        for seq, x in q[src].items():
            if has_scene and x["scene_box"]["other"] > x["scene_box"]["surgical"]:
                out[us][seq] = {"category": sel[seq]["S1"], "kind": "region", "scene": "other",
                                "truth_category": x["domain"], "truth_kind": x["kind"]}
                continue
            c = "tissue" if cat(x) + b_cat > 0 else "instrument"
            k = ("patch" if kind(x) + b_kind > 0 else "region") if c == "tissue" else "instrument"
            out[us][seq] = {"category": c, "kind": k, "scene": "surgical", "truth_category": x["domain"], "truth_kind": x["kind"]}
    out["uses_scene_question"] = has_scene
    json.dump(out, open(os.path.join(RESULTS, "auto_decisions_vlm.json"), "w"), indent=1)
    print("bias category %.2f %s, kind %.2f %s" % (b_cat, r_cat, b_kind, r_kind))
    for us in ("surgt", "trackves20", "endovis", "chess"):
        v = out[us].values()
        print(us, "category %d/%d" % (sum(x["category"] == x["truth_category"] for x in v), len(v)),
              "kind %d/%d" % (sum(x["kind"] == x["truth_kind"] for x in v), len(v)))


if __name__ == "__main__":
    main()
