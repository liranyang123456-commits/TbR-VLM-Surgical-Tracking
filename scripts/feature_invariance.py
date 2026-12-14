"""Empirical test of the appearance-invariance claim (Reviewer 3, comment 3; Reviewer 1, comment 4).
Feature phi(I, b): last-layer hidden states of Qwen2.5-VL at the image-token positions whose
28x28-pixel cells fall inside box b, averaged and L2-normalised, computed with the tracking prompt.
For each unit we compare the first-frame target feature with the same target under
 (a) TbR transformations (the family used for adaptation),
 (b) transformations outside that family (JPEG, noise, gamma, hue, occlusion, perspective),
 (c) real appearance changes at later frames of the same video,
and with (d) a background region of the same size, for four model states: base model, domain
adapter, adapter after TbR test-time adaptation, adapter after conventional-augmentation adaptation.
Usage: python feature_invariance.py <unit_set> <tissue_rule>"""
import json
import os
import sys
import zlib

import cv2
import numpy as np
import torch

import vlmtrack as vt
from common import RESULTS
from eval_units import get_units
from run_vlm import K, LR, STEPS
from select_adapter import adapter_dir, tissue_adapter_for

N_VIEWS, N_REAL = 6, 6


def unseen_views(img, box, rng):
    x, y, w, h = box
    H, W = img.shape[:2]
    out = []
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 15])
    out.append(("jpeg", cv2.imdecode(enc, cv2.IMREAD_COLOR), box))
    out.append(("noise", np.clip(img + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8), box))
    for g in (0.5, 1.8):
        out.append((f"gamma{g}", (255 * (img / 255.0) ** g).astype(np.uint8), box))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(int) + 20) % 180
    out.append(("hue", cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), box))
    occ = img.copy()
    ow, oh = int(0.45 * w), int(0.45 * h)
    occ[int(y):int(y) + oh, int(x):int(x) + ow] = 0
    out.append(("occlusion", occ, box))
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    d = 0.08
    dst = np.float32([[d * W, d * H], [W, 0], [(1 - d) * W, (1 - d) * H], [0, H]])
    M = cv2.getPerspectiveTransform(src, dst)
    pts = cv2.perspectiveTransform(np.float32([[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]]), M).reshape(-1, 2)
    pb = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])))
    out.append(("perspective", cv2.warpPerspective(img, M, (W, H), borderMode=cv2.BORDER_REFLECT_101), pb))
    return out


def background_box(box, W, H):
    x, y, w, h = box
    cands = [(x + 1.5 * w, y), (x - 1.5 * w, y), (x, y + 1.5 * h), (x, y - 1.5 * h)]
    for cx, cy in cands:
        if 0 <= cx and cx + w <= W and 0 <= cy and cy + h <= H:
            return (cx, cy, w, h)
    return (0, 0, min(w, W), min(h, H))


@torch.no_grad()
def feature(model, proc, img, box, domain):
    pil = vt.to_pil(img)
    text = proc.apply_chat_template(vt.build_messages(pil, domain), tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=[pil], return_tensors="pt").to(vt.DEVICE)
    hs = model(**inp, output_hidden_states=True).hidden_states[-1][0].float()
    pos = (inp["input_ids"][0] == model.config.image_token_id).nonzero().squeeze(-1)
    _, gh, gw = inp["image_grid_thw"][0].tolist()
    th, tw = gh // 2, gw // 2
    H, W = img.shape[:2]
    sx, sy = gw * 14 / W, gh * 14 / H
    x, y, w, h = box
    cols = (np.arange(tw) + 0.5) * 28
    rows = (np.arange(th) + 0.5) * 28
    cmask = (cols >= x * sx) & (cols <= (x + w) * sx)
    rmask = (rows >= y * sy) & (rows <= (y + h) * sy)
    if not cmask.any():
        cmask[int(np.clip((x + w / 2) * sx // 28, 0, tw - 1))] = True
    if not rmask.any():
        rmask[int(np.clip((y + h / 2) * sy // 28, 0, th - 1))] = True
    sel = (rmask[:, None] & cmask[None, :]).reshape(-1)
    f = hs[pos[torch.from_numpy(sel).to(pos.device)]].mean(0)
    return f / f.norm()


def measure(model, proc, u, dom, im0, views_tbr, unseen, real):
    f0 = feature(model, proc, im0, u["init_box"], dom)
    cd = lambda f: float(1 - (f0 @ f))
    H, W = im0.shape[:2]
    return {"tbr": [cd(feature(model, proc, v, b, dom)) for v, b in views_tbr],
            "unseen": {n: cd(feature(model, proc, v, b, dom)) for n, v, b in unseen},
            "real": [cd(feature(model, proc, v, b, dom)) for v, b in real],
            "background": cd(feature(model, proc, im0, background_box(u["init_box"], W, H), dom))}


if __name__ == "__main__":
    unit_set, rule = sys.argv[1], sys.argv[2]
    units = get_units(unit_set)
    needed = sorted({tissue_adapter_for(u, rule) for u in units} | {"instrument_EV17"})
    model, proc = vt.load_model(adapters=tuple(needed), trainable=True,
                                adapter_paths={n: adapter_dir(n) for n in needed})
    out_path = os.path.join(RESULTS, f"invariance_{unit_set}.json")
    out = json.load(open(out_path)) if os.path.isfile(out_path) else {}
    for u in units:
        if u["seq"] in out:
            continue
        dom = u["domain"] if u["domain"] in ("tissue", "instrument") else "instrument"
        adapter = tissue_adapter_for(u, rule) if dom == "tissue" else "instrument_EV17"
        seed = zlib.crc32(u["seq"].encode())
        rng = np.random.default_rng(seed + 7)
        frames = dict(u["source"].frames(u["init_frame"], u["last_frame"]))
        im0 = frames[u["init_frame"]]
        probe_tbr = vt.make_views(im0, u["init_box"], "tbr", N_VIEWS + 1, seed=seed + 99)[1:]
        unseen = unseen_views(im0, u["init_box"], rng)
        ids = [u["eval_frames"][i] for i in np.linspace(0, len(u["eval_frames"]) - 1, N_REAL).astype(int)]
        real = [(frames[f], u["gt"][f]) for f in ids if f in frames]
        rec = {}
        with model.disable_adapter():
            rec["base"] = measure(model, proc, u, dom, im0, probe_tbr, unseen, real)
        model.set_adapter(adapter)
        rec["adapter"] = measure(model, proc, u, dom, im0, probe_tbr, unseen, real)
        for name, mode in (("adapter_tbr_tta", "tbr"), ("adapter_conv_tta", "conventional")):
            h = vt.adapt(model, proc, adapter, dom, vt.make_views(im0, u["init_box"], mode, K, seed=seed),
                         STEPS, LR, seed=seed)
            rec[name] = measure(model, proc, u, dom, im0, probe_tbr, unseen, real)
            vt.restore(h)
        out[u["seq"]] = rec
        json.dump(out, open(out_path, "w"))
        print(unit_set, u["seq"], {k: (round(np.mean(v["tbr"]), 3), round(np.mean(v["real"]), 3), round(v["background"], 3))
                                    for k, v in rec.items()}, flush=True)

