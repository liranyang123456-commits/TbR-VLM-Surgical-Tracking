"""Diagnostic on DEVELOPMENT sets only: can the TbR-adapted VLM tell whether a candidate box is on the target?

For every unit the adapter is adapted exactly as in the trackers (run_v2.py, configuration Ssr3_672_s48_t30).
Then, on every `step`-th evaluation frame, candidate boxes are scored by the adapted model with teacher forcing:
    score(box) = - mean token cross-entropy of the answer that states `box`, given a search region that contains it.
Two regions are used: 'c' is the search region centred on the candidate (the box is then always near the centre),
's' is the same region displaced by (+0.2, -0.15) of its side, so that the answer depends on where the content is.
Candidates: the ground-truth box (positive reference), the ground-truth box displaced by 1.5 box widths (negative
reference), the DAM4SAM box and the SAMURAI box (held when the engine is not confident). The VLM detection around
the DAM4SAM box and its own score are stored as well, together with the IoU of every candidate with the ground truth
and the object scores of the engines. Nothing here is a tracker; the file is analysed offline.
Usage: python diag_verifier.py <unit_set> <tissue_rule> <domain> <step> [cv]
Output: results/diag_verifier_<unit_set>.json"""
import json
import os
import sys
import zlib

import cv2
import numpy as np
import torch

import tracker2 as t2
import vlmtrack as vt
from common import RESULTS, iou
from eval_units import get_units
from run_v2 import EV_CV, K, LR, PROMPT_VARIANTS
from select_adapter import adapter_dir, tissue_adapter_for

SCALE, SIDE, TRANSLATE, STEPS = 3.0, 672, 0.30, 48


def region(img, box, shift=(0.0, 0.0)):
    """Search region of `box` (side 3x its longer side, at least 224 px), optionally displaced; returns the
    resized region and the box in its coordinates, or the full frame when the region would cover it."""
    H, W = img.shape[:2]
    x, y, w, h = box
    s = max(SCALE * max(w, h), 224)
    ref = (x + shift[0] * s, y + shift[1] * s, w, h)
    sc = t2.search_crop(img, ref, SCALE, SIDE)
    if sc is None:
        return img, tuple(box)
    crop, m = sc
    cb = t2.to_crop_box(box, m)
    # the candidate must lie inside the region (it can leave it when the region is clipped at the frame border)
    if cb[0] < 0 or cb[1] < 0 or cb[0] + cb[2] > crop.shape[1] or cb[1] + cb[3] > crop.shape[0]:
        crop, m = t2.search_crop(img, box, SCALE, SIDE)
        cb = t2.to_crop_box(box, m)
    return crop, cb


@torch.no_grad()
def score(model, proc, img, box, dom, prompt, shift=(0.0, 0.0)):
    crop, cb = region(img, box, shift)
    return -float(model(**vt._train_inputs(proc, crop, cb, dom, prompt)).loss)


def held(rec, idx, init):
    """Engine boxes with the last confident box held; (box, confident, object score) per frame."""
    last, out = tuple(init), {}
    for f in idx[1:]:
        b, s = rec["box"].get(str(f)), rec["score"].get(str(f))
        ok = b is not None and not (s is not None and s < 0)
        if ok:
            last = tuple(b)
        out[f] = (last, ok, s)
    return out


def main(unit_set, rule, dom, step, cv):
    units = get_units(unit_set)
    out_path = os.path.join(RESULTS, f"diag_verifier_{unit_set}.json")
    out = json.load(open(out_path)) if os.path.isfile(out_path) else {}
    D = json.load(open(os.path.join(RESULTS, f"engine_dam4sam_{unit_set}.json")))
    S = json.load(open(os.path.join(RESULTS, f"engine_samurai_{unit_set}.json")))
    inst = ("instrument_EV16" if unit_set.endswith("_dev") else "instrument_EV17") + "_sr"

    def adapter_for(u):
        if dom == "tissue":
            return tissue_adapter_for(u, rule) + "_sr"
        return EV_CV[u["meta"]["video"]] + "_sr" if cv else inst
    needed = sorted({adapter_for(u) for u in units})
    model, proc = vt.load_model(adapters=tuple(needed), trainable=True, adapter_paths={n: adapter_dir(n) for n in needed})
    prompt = PROMPT_VARIANTS[dom]["P0"]
    for u in units:
        if u["seq"] in out:
            continue
        adapter = adapter_for(u)
        model.set_adapter(adapter)
        frames = {fi: im for fi, im in u["source"].frames(u["init_frame"], u["last_frame"])
                  if fi == u["init_frame"] or fi in set(u["eval_frames"][::step])}
        im0 = frames[u["init_frame"]]
        H, W = im0.shape[:2]
        seed = zlib.crc32(u["seq"].encode())
        views = t2.make_views_sr(im0, u["init_box"], "tbr", K, seed, SCALE, SIDE, translate=TRANSLATE)
        handle = vt.adapt(model, proc, adapter, dom, views, STEPS, LR, seed=seed, prompt=prompt)
        vlm = t2.SearchRegionTracker(model, proc, dom, prompt, SCALE, SIDE)
        hd, hs = held(D[u["seq"]], D[u["seq"]]["idx"], u["init_box"]), held(S[u["seq"]], S[u["seq"]]["idx"], u["init_box"])
        recs = []
        for f in u["eval_frames"][::step]:
            if f not in frames or f not in hd or f not in hs:
                continue
            # the same JPEG round trip as the frames that the VLM re-detector of the full tracker reads
            img = cv2.imdecode(cv2.imencode(".jpg", frames[f], [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)
            gt = tuple(float(v) for v in u["gt"][f])
            dx = 1.5 * gt[2] if gt[0] + 2.5 * gt[2] <= W else -1.5 * gt[2]
            cands = {"gt": gt, "neg": (gt[0] + dx, gt[1], gt[2], gt[3]), "dam": hd[f][0], "sam": hs[f][0]}
            r = {"frame": f, "dam_conf": hd[f][1], "sam_conf": hs[f][1], "dam_obj": hd[f][2], "sam_obj": hs[f][2]}
            for name, b in cands.items():
                r[name] = {"box": list(b), "iou": iou(b, gt), "c": score(model, proc, img, b, dom, prompt),
                           "s": score(model, proc, img, b, dom, prompt, (0.2, -0.15))}
            with torch.inference_mode(False), torch.autocast("cuda", enabled=False):
                det, mode = vlm.detect_around(img, cands["dam"])
            if det is not None:
                r["det"] = {"box": list(det), "iou": iou(det, gt), "mode": mode, "c": score(model, proc, img, det, dom, prompt),
                            "s": score(model, proc, img, det, dom, prompt, (0.2, -0.15))}
            recs.append(r)
        vt.restore(handle)
        out[u["seq"]] = recs
        json.dump(out, open(out_path, "w"))
        g = np.array([[r["gt"]["c"], r["neg"]["c"], r["gt"]["s"], r["neg"]["s"]] for r in recs])
        print(f"{unit_set} {u['seq']:28s} frames {len(recs)} | centred: gt {g[:, 0].mean():.2f} neg {g[:, 1].mean():.2f} "
              f"(gt>neg {np.mean(g[:, 0] > g[:, 1]):.0%}) | displaced: gt {g[:, 2].mean():.2f} neg {g[:, 3].mean():.2f} "
              f"(gt>neg {np.mean(g[:, 2] > g[:, 3]):.0%}) | DAM4SAM off-target {np.mean([r['dam']['iou'] < 0.1 for r in recs]):.0%}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), len(sys.argv) > 5 and sys.argv[5] == "cv")
