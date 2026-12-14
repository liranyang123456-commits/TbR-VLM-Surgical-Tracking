"""Can the base VLM infer the category and the kind of the target from the initialization frame?
Visual prompt: the whole frame I0 with b0 drawn as a green rectangle. Three questions, each scored by
the log-probability of the first token of every answer word (no generation): category (instrument /
tissue), kind among tissue targets (structure / patch), and a three-way question (instrument /
structure / patch). The crop query S1 of the manuscript is recomputed for reference.
Writes results/vlm_kind_query.json."""
import json
import os

import cv2
import numpy as np
import torch

import vlmtrack as vt
from common import save_json
from eval_units import get_units
from select_adapter import QUERY, adapter_dir, crop

SETS = ["surgt_dev", "endovis_dev", "trackves_dev", "surgt", "trackves20", "endovis", "chess"]
Q = {
    "cat_box": ("This is a frame from a surgical video. A green box marks the target to be tracked. Is the target inside "
                "the green box a surgical instrument (a metal or plastic tool) or biological tissue (an organ, vessel or "
                "membrane)? Answer with exactly one word: instrument or tissue.", ("instrument", "tissue")),
    "kind_box": ("This is a frame from a surgical video. A green box marks the target to be tracked. Does the green box "
                 "enclose a complete structure with its own boundary (such as an instrument, a vessel or an organ region), "
                 "or only a small patch of tissue surface around a point, whose boundary is arbitrary? Answer with exactly "
                 "one word: structure or patch.", ("structure", "patch")),
    "three_box": ("This is a frame from a surgical video. A green box marks the target to be tracked. What does the green "
                  "box enclose? Answer with exactly one word: instrument (a surgical tool), structure (a complete tissue "
                  "structure such as a vessel or an organ region), or patch (a small patch of tissue surface around a "
                  "point).", ("instrument", "structure", "patch")),
}


def boxed(im, box, long_side=896):
    x, y, w, h = [int(round(v)) for v in box]
    out = im.copy()
    t = max(2, int(round(max(im.shape[:2]) / 400)))
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), t)
    s = long_side / max(out.shape[:2])
    return cv2.resize(out, (int(out.shape[1] * s) // 28 * 28, int(out.shape[0] * s) // 28 * 28), interpolation=cv2.INTER_AREA)


@torch.no_grad()
def score(model, proc, img, question, answers):
    pil = vt.to_pil(img)
    msgs = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": question}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=[pil], return_tensors="pt").to(vt.DEVICE)
    with model.disable_adapter():
        lp = torch.log_softmax(model(**inp).logits[0, -1].float(), -1)
    tok = proc.tokenizer
    out = {}
    for a in answers:
        ids = sorted({tok.encode(v, add_special_tokens=False)[0] for v in (a, a.capitalize(), " " + a)})
        out[a] = float(torch.logsumexp(lp[ids], 0))
    return out


def main():
    model, proc = vt.load_model(adapters=("instrument_EV17",), trainable=False, adapter_paths={"instrument_EV17": adapter_dir("instrument_EV17")})
    res = {}
    for us in SETS:
        res[us] = {}
        for u in get_units(us):
            im0 = next(iter(u["source"].frames(u["init_frame"], u["init_frame"])))[1]
            r = {"kind": u["kind"], "domain": u["domain"],
                 "cat_crop": score(model, proc, crop(im0, u["init_box"]), QUERY, ("instrument", "tissue"))}
            b = boxed(im0, u["init_box"])
            for k, (q, ans) in Q.items():
                r[k] = score(model, proc, b, q, ans)
            res[us][u["seq"]] = r
        print(us, len(res[us]), flush=True)
    save_json(res, "vlm_kind_query.json")


if __name__ == "__main__":
    main()
