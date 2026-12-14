"""VLM tracking experiments of the revision.
Usage: python run_vlm.py <unit_set> <tissue_rule> <config> [domain] [prompt_id]
  tissue_rule: 'fold' (TrackVes cross-validation) or an adapter name (e.g. tissue_ALL)
  config: notta | tbr | conv | noaug | tbr_geo | tbr_photo | fresh_tbr | detonly | detonly_tbr | zeroshot
  (zeroshot: base model with all adapters disabled, no adaptation)
  domain: auto (adapter chosen by the GT-free selector S1) | tissue | instrument
  prompt_id: P0 (training prompt) .. P5, see PROMPT_VARIANTS"""
import json
import os
import sys
import time
import zlib

import numpy as np
import torch

import vlmtrack as vt
from common import RESULTS
from eval_units import get_units
from select_adapter import adapter_dir, tissue_adapter_for

K, STEPS, LR = 8, 24, 1e-4  # fixed before any test result was seen (pilot), never tuned
TTA_MODE = {"tbr": "tbr", "conv": "conventional", "convnf": "conventional_noflip", "noaug": "none",
            "tbr_geo": "tbr_geo", "tbr_photo": "tbr_photo", "fresh_tbr": "tbr", "detonly_tbr": "tbr"}
FMT = ' Output JSON: [{"bbox_2d":[x1,y1,x2,y2]}]'
PROMPT_VARIANTS = {
    "tissue": {
        "P0": vt.PROMPTS["tissue"],
        "P1": "Locate the target tissue region in this image and return its bounding box." + FMT,
        "P2": "Find the vessel area that is being tracked." + FMT,
        "P3": "Give the bounding box of the tracked anatomical structure." + FMT,
        "P4": "Detect the tracked tissue or vessel region in this image.",
        "P5": vt.PROMPTS["instrument"],
    },
    "instrument": {
        "P0": vt.PROMPTS["instrument"],
        "P1": "Locate the surgical tool in this image and return its bounding box." + FMT,
        "P2": "Find the instrument that is being tracked." + FMT,
        "P3": "Give the bounding box of the surgical instrument." + FMT,
        "P4": "Detect the surgical instrument in this image.",
        "P5": vt.PROMPTS["tissue"],
    },
}
SEL_SOURCE = {"trackves60": "trackves20"}


def main(unit_set, rule, config, domain="auto", prompt_id="P0"):
    units = get_units(unit_set)
    sel = None
    if domain == "auto":
        sel = json.load(open(os.path.join(RESULTS, f"selection_{SEL_SOURCE.get(unit_set, unit_set)}.json")))
    needed = sorted({tissue_adapter_for(u, rule) for u in units} | {"instrument_EV17"})
    model, proc = vt.load_model(adapters=tuple(needed), trainable=config not in ("notta", "detonly", "zeroshot"),
                                adapter_paths={n: adapter_dir(n) for n in needed})
    fresh_handle = None
    if config == "fresh_tbr":
        vt.add_fresh_adapter(model, "fresh")
        fresh_params = vt.lora_params(model, "fresh")
        fresh_handle = {"params": fresh_params, "backup": [p.detach().clone() for p in fresh_params]}
    tag = f"vlm_{unit_set}_{rule}_{config}_{domain}_{prompt_id}"
    out_path = os.path.join(RESULTS, tag + ".json")
    out = json.load(open(out_path)) if os.path.isfile(out_path) else {}
    for u in units:
        if u["seq"] in out:
            continue
        dom = sel[u["seq"]]["S1"] if domain == "auto" else domain
        adapter = "fresh" if config == "fresh_tbr" else (tissue_adapter_for(u, rule) if dom == "tissue" else "instrument_EV17")
        prompt = PROMPT_VARIANTS[dom][prompt_id]
        model.set_adapter(adapter)
        rec = {"domain": dom, "adapter": adapter, "prompt": prompt, "truth": u["domain"]}
        handle = None
        if config in TTA_MODE:
            im0 = next(iter(u["source"].frames(u["init_frame"], u["init_frame"])))[1]
            views = vt.make_views(im0, u["init_box"], TTA_MODE[config], K, seed=zlib.crc32(u["seq"].encode()))
            handle = vt.adapt(model, proc, adapter, dom, views, STEPS, LR, seed=zlib.crc32(u["seq"].encode()),
                              prompt=prompt)
            rec.update(adapt_seconds=handle["seconds"], adapt_losses=handle["losses"])
        if config.startswith("detonly"):
            raw, (W, H), sec, n = run_frames(model, proc, u, dom, prompt, only=set(u["eval_frames"]))
            pred = {f: (raw.get(f) or (0, 0, 0, 0)) for f in u["eval_frames"]}
        elif config == "zeroshot":
            with model.disable_adapter():
                raw, (W, H), sec, n = run_frames(model, proc, u, dom, prompt)
            pred, acc = vt.smooth(raw, u["init_box"], W, H)
            rec["accept_rate"] = float(np.mean([acc[f] for f in acc])) if acc else 0.0
        else:
            raw, (W, H), sec, n = run_frames(model, proc, u, dom, prompt)
            pred, acc = vt.smooth(raw, u["init_box"], W, H)
            rec["accept_rate"] = float(np.mean([acc[f] for f in acc])) if acc else 0.0
        vals = [vt.iou(pred.get(f, (0, 0, 0, 0)), u["gt"][f]) for f in u["eval_frames"]]
        rec.update(iou=float(np.mean(vals)), per_frame_iou=vals, sec_per_frame=sec / max(1, n), n_frames=n,
                   frame_size=[W, H], raw={str(k): v for k, v in raw.items()},
                   pred={str(k): v for k, v in pred.items()})
        if handle is not None:
            vt.restore(handle)
        if fresh_handle is not None:
            vt.restore(fresh_handle)
        out[u["seq"]] = rec
        json.dump(out, open(out_path, "w"))
        print(f"{tag} {u['seq']:14s} dom={dom:10s} IoU={rec['iou']:.3f} "
              f"({rec['sec_per_frame']:.2f}s/frame, adapt {rec.get('adapt_seconds', 0):.0f}s)", flush=True)
    m = np.mean([v["iou"] for v in out.values()])
    print(f"{tag} MEAN={m:.3f}", flush=True)


def run_frames(model, proc, u, dom, prompt, batch=8, only=None):
    """Detections for every frame after initialization (or only for the frames in `only`)."""
    raw, buf, idx = {}, [], []
    t0, n, size = time.time(), 0, None
    for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
        if size is None:
            size = (im.shape[1], im.shape[0])
            if size[0] * size[1] > 1.4e6:  # 1920x1080 Chessboard frames: 8 frames exceed GPU memory
                batch = min(batch, 2)
        if fi == u["init_frame"] or (only is not None and fi not in only):
            continue
        buf.append(im); idx.append(fi)
        if len(buf) == batch:
            boxes, _, _ = vt.detect(model, proc, buf, dom, prompt)
            raw.update(zip(idx, boxes)); n += len(buf); buf, idx = [], []
    if buf:
        boxes, _, _ = vt.detect(model, proc, buf, dom, prompt)
        raw.update(zip(idx, boxes)); n += len(buf)
    torch.cuda.synchronize()
    return raw, size, time.time() - t0, n


if __name__ == "__main__":
    main(*sys.argv[1:])
