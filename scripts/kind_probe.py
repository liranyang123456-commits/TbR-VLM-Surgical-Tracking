"""Automatic inference of the kind of target (patch vs object) from the initialization frame only.
SAM 2.1-L is prompted with b0 on I0; for an object (instrument, tissue region) its mask box coincides
with b0, for a patch (fixed-size neighbourhood of a point) it does not. Writes results/kind_probe.json
with, per unit, the mask-box IoU with b0, the fraction of the box covered by the mask and the relative
box size used by the size rule."""
import json
import os

import cv2
import numpy as np
import torch

from common import RESULTS, iou, save_json
from eval_units import get_units
from tracker2 import SAM2_MODELS, SAM2_REPO, mask_box

SETS = ["surgt_dev", "endovis_dev", "trackves_dev", "surgt", "trackves20", "endovis", "chess"]


def main():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    cfg, ckpt = SAM2_MODELS["l"]
    cwd = os.getcwd()
    os.chdir(SAM2_REPO)
    try:
        model = build_sam2("configs/sam2.1/" + cfg, os.path.join(SAM2_REPO, "checkpoints", ckpt), device="cuda")
    finally:
        os.chdir(cwd)
    pred = SAM2ImagePredictor(model)
    out = {}
    for us in SETS:
        out[us] = {}
        for u in get_units(us):
            im0 = next(iter(u["source"].frames(u["init_frame"], u["init_frame"])))[1]
            H, W = im0.shape[:2]
            x, y, w, h = u["init_box"]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred.set_image(cv2.cvtColor(im0, cv2.COLOR_BGR2RGB))
                masks, scores, _ = pred.predict(box=np.array([x, y, x + w, y + h], np.float32), multimask_output=False)
            m = masks[0] > 0
            mb = mask_box(m)
            x0, y0, x1, y1 = int(max(0, x)), int(max(0, y)), int(min(W, x + w)), int(min(H, y + h))
            fill = float(m[y0:y1, x0:x1].mean()) if x1 > x0 and y1 > y0 else 0.0
            out[us][u["seq"]] = {"kind": u["kind"], "domain": u["domain"], "mask_iou": float(iou(mb, u["init_box"])) if mb else 0.0,
                                 "fill": fill, "score": float(scores[0]), "rel_size": float(max(w, h) / max(W, H)), "frame": [W, H]}
        print(us, len(out[us]), flush=True)
    save_json(out, "kind_probe.json")


if __name__ == "__main__":
    main()
