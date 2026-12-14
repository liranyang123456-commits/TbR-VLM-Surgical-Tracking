"""Adapter selection for every evaluation unit, computed once and cached.
S1 (used by the pipeline): the base model, with all adapters disabled, classifies the target crop
    defined by the initialization box as instrument or tissue; no ground truth is scored.
S2 (box-free): mean token log-probability of each adapter's own detections on the four frames
    after initialization; no box is used at all.
S3 (original Eq. 4, label-assisted): IoU between each adapter's detection on the initialization
    frame and the initialization box.
Usage: python select_adapter.py <unit_set> <tissue_adapter_rule>"""
import json
import os
import sys

import cv2
import numpy as np
import torch

import vlmtrack as vt
from common import RESULTS, ROOT, iou
from eval_units import get_units

QUERY = ("This image is a crop from an endoscopic surgery video. Does it mainly show a surgical "
         "instrument (a metal or plastic tool) or biological tissue (an organ, vessel or membrane)? "
         "Answer with exactly one word: instrument or tissue.")
FOLD_OF = {"EV1": "tissue_F1", "IV3": "tissue_F1", "EV2": "tissue_F2", "IV4": "tissue_F2",
           "EV3": "tissue_F3", "IV5": "tissue_F3", "IV1": "tissue_F4", "IV6": "tissue_F4"}


def adapter_dir(name):
    return os.path.join(ROOT, "adapters", name)


def tissue_adapter_for(unit, rule):
    return FOLD_OF[unit["seq"]] if rule == "fold" else rule


def crop(im, box, pad=0.2, long_side=448):
    x, y, w, h = box
    H, W = im.shape[:2]
    x0, y0 = int(max(0, x - pad * w)), int(max(0, y - pad * h))
    x1, y1 = int(min(W, x + w + pad * w)), int(min(H, y + h + pad * h))
    c = im[y0:y1, x0:x1]
    s = long_side / max(c.shape[:2])
    return cv2.resize(c, (max(28, int(c.shape[1] * s)), max(28, int(c.shape[0] * s))), interpolation=cv2.INTER_CUBIC)


@torch.no_grad()
def category_query(model, proc, im_crop):
    msgs = [{"role": "user", "content": [{"type": "image", "image": vt.to_pil(im_crop)},
                                         {"type": "text", "text": QUERY}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=[vt.to_pil(im_crop)], return_tensors="pt").to(vt.DEVICE)
    with model.disable_adapter():
        logits = model(**inp).logits[0, -1].float()
    tok = proc.tokenizer
    lp = torch.log_softmax(logits, -1)
    out = {}
    for k in ("instrument", "tissue"):
        ids = sorted({tok.encode(v, add_special_tokens=False)[0] for v in (k, k.capitalize(), " " + k)})
        out[k] = float(torch.logsumexp(lp[ids], 0))
    return out


def run(unit_set, rule, units=None):
    units = units if units is not None else get_units(unit_set)
    needed = sorted({tissue_adapter_for(u, rule) for u in units} | {"instrument_EV17"})
    model, proc = vt.load_model(adapters=tuple(needed), trainable=False,
                                adapter_paths={n: adapter_dir(n) for n in needed})
    out = {}
    for u in units:
        frames = dict(u["source"].frames(u["init_frame"], u["init_frame"] + 4))
        im0 = frames[u["init_frame"]]
        cand = {"tissue": tissue_adapter_for(u, rule), "instrument": "instrument_EV17"}
        q = category_query(model, proc, crop(im0, u["init_box"]))
        s2, s3 = {}, {}
        for dom, ad in cand.items():
            model.set_adapter(ad)
            nxt = [frames[f] for f in sorted(frames) if f != u["init_frame"]]
            _, _, sc = vt.detect(model, proc, nxt, dom, with_scores=True)
            s2[dom] = float(np.mean(sc))
            b0, _, _ = vt.detect(model, proc, [im0], dom)
            s3[dom] = iou(b0[0], u["init_box"]) if b0[0] else 0.0
        rec = {"truth": u["domain"], "adapters": cand, "S1_logp": q,
               "S1": max(q, key=q.get), "S2_score": s2, "S2": max(s2, key=s2.get),
               "S3_iou": s3, "S3": max(s3, key=s3.get)}
        out[u["seq"]] = rec
        print(f"{unit_set} {u['seq']:14s} truth={u['domain']:10s} S1={rec['S1']:10s} S2={rec['S2']:10s} S3={rec['S3']}", flush=True)
    json.dump(out, open(os.path.join(RESULTS, f"selection_{unit_set}.json"), "w"), indent=2)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])


