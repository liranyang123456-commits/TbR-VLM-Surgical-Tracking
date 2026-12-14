"""Direction 3 (development sets only): online Track-by-Rendering.

The VLM tracker (search-region design, configuration Ssr3_672_s48_t30) is run as usual; in addition, every
`every` frames the adapter is updated for `steps` steps on views rendered from the current frame with a pseudo
label: the box of the DAM4SAM engine when it is confident on that frame ('engine'), or, as an upper bound that is
not a tracker, the ground-truth box of the nearest annotated frame at or before it ('gt'). Four of the views of
the initialization frame are mixed in so that the update does not forget the initialization.
The question is whether the adapted VLM stays on the target more often than without the updates (it is the
re-detector of the full tracker, and off the target on 31% of the EndoVis development frames).
Usage: python run_online_tbr.py <unit_set> <tissue_rule> <domain> <engine|gt> <every> <steps>
Output: results/online_tbr_<unit_set>_<source>_e<every>_s<steps>.json"""
import json
import os
import sys
import time
import zlib

import numpy as np

import tracker2 as t2
import vlmtrack as vt
from common import RESULTS, iou
from eval_units import get_units
from run_v2 import K, LR, PROMPT_VARIANTS
from select_adapter import adapter_dir, tissue_adapter_for

SCALE, SIDE, TRANSLATE, STEPS = 3.0, 672, 0.30, 48


def main(unit_set, rule, dom, source, every, steps):
    units = get_units(unit_set)
    out_path = os.path.join(RESULTS, f"online_tbr_{unit_set}_{source}_e{every}_s{steps}.json")
    out = json.load(open(out_path)) if os.path.isfile(out_path) else {}
    E = json.load(open(os.path.join(RESULTS, f"engine_dam4sam_{unit_set}.json")))
    inst = ("instrument_EV16" if unit_set.endswith("_dev") else "instrument_EV17") + "_sr"
    adapter_for = (lambda u: tissue_adapter_for(u, rule) + "_sr") if dom == "tissue" else (lambda u: inst)
    needed = sorted({adapter_for(u) for u in units})
    model, proc = vt.load_model(adapters=tuple(needed), trainable=True, adapter_paths={n: adapter_dir(n) for n in needed})
    prompt = PROMPT_VARIANTS[dom]["P0"]
    for u in units:
        if u["seq"] in out:
            continue
        adapter = adapter_for(u)
        model.set_adapter(adapter)
        seed = zlib.crc32(u["seq"].encode())
        rng = np.random.default_rng(seed + 7)
        rec = E[u["seq"]]
        gt_frames = sorted(u["gt"])
        vlm = t2.SearchRegionTracker(model, proc, dom, prompt, SCALE, SIDE)
        raw, ref, handle, views0, k, n_up, t_up = {}, tuple(float(v) for v in u["init_box"]), None, None, 0, 0, 0.0
        t0 = time.time()
        for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
            if fi == u["init_frame"]:
                views0 = t2.make_views_sr(im, u["init_box"], "tbr", K, seed, SCALE, SIDE, translate=TRANSLATE)
                handle = vt.adapt(model, proc, adapter, dom, views0, STEPS, LR, seed=seed, prompt=prompt)
                continue
            b, _ = vlm.detect_around(im, ref)
            raw[fi] = b
            if b is not None:
                ref = b
            k += 1
            if every and k % every == 0:
                label = None
                if source == "engine":
                    eb, es = rec["box"].get(str(fi)), rec["score"].get(str(fi))
                    if eb is not None and not (es is not None and es < 0):
                        label = tuple(eb)
                else:
                    past = [f for f in gt_frames if f <= fi and fi - f <= 2]
                    if past:
                        label = tuple(float(v) for v in u["gt"][past[-1]])
                if label is not None:
                    tu = time.time()
                    new = t2.make_views_sr(im, label, "tbr", K, seed + k, SCALE, SIDE, translate=TRANSLATE)
                    mix = new + [views0[int(i)] for i in rng.choice(len(views0), 4, replace=False)]
                    vt.adapt(model, proc, adapter, dom, mix, steps, LR, seed=seed + k, prompt=prompt)
                    n_up += 1
                    t_up += time.time() - tu
        vt.restore(handle)
        pred = t2.hold_last(raw, u["init_box"])
        vals = [iou(pred.get(f, (0, 0, 0, 0)), u["gt"][f]) for f in u["eval_frames"]]
        out[u["seq"]] = {"iou": float(np.mean(vals)), "per_frame_iou": vals, "n_updates": n_up, "update_seconds": t_up,
                         "seconds": time.time() - t0, "pred": {str(f): list(b) for f, b in pred.items()}}
        json.dump(out, open(out_path, "w"))
        print(f"online_tbr {unit_set} {source} e{every} s{steps} {u['seq']:28s} IoU={np.mean(vals):.3f} off-target {np.mean(np.array(vals) < 0.1):.0%} "
              f"updates {n_up} ({t_up:.0f}s)", flush=True)
    print(f"online_tbr {unit_set} {source} e{every} s{steps} MEAN={np.mean([r['iou'] for r in out.values()]):.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
