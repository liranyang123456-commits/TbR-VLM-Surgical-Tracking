"""SAMURAI and DAM4SAM (official code, SAM 2.1 Hiera-L checkpoint) under the unified protocol: the box of the
initialization frame, every frame fed in order, the tight box of the predicted mask (the previous box when the mask
is empty), IoU on the evaluation frames. SAMURAI runs through its SAM 2.1 video predictor, which reads JPEG files
(quality 95, as for the SAM 2.1 baselines); DAM4SAM is fed the decoded frames one by one.
Results: results/deep2_<unit_set>.json, key "samurai" or "dam4sam".
Usage: python run_sam2variants.py <samurai|dam4sam> <unit_set> [max_units]"""
import gc
import json
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np

# SAMURAI's Kalman filter imports SciPy, whose OpenMP runtime clashes with PyTorch's on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(os.path.dirname(HERE), "external")
METHOD, UNIT_SET = sys.argv[1], sys.argv[2]
MAX_UNITS = int(sys.argv[3]) if len(sys.argv) > 3 else None
if METHOD == "samurai":
    sys.path.insert(0, os.path.join(EXT, "samurai", "sam2"))           # SAMURAI's fork of the sam2 package
elif METHOD == "dam4sam":
    sys.path.insert(0, os.path.join(EXT, "vot_shim"))
    sys.path.insert(0, os.path.join(EXT, "DAM4SAM"))                   # DAM4SAM's fork of the sam2 package
else:
    raise SystemExit(f"unknown method {METHOD}")
sys.path.insert(0, HERE)

import torch  # noqa: E402

from common import RESULTS, iou  # noqa: E402
from eval_units import get_units  # noqa: E402

SAM21_L = r"D:\MIS_Pose_Track_Re3D\sam2_repo\checkpoints\sam2.1_hiera_large.pt"


def mask_box(m):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1))


class Samurai:
    def __init__(self):
        from sam2.build_sam import build_sam2_video_predictor
        self.build = lambda: build_sam2_video_predictor("configs/samurai/sam2.1_hiera_l.yaml", SAM21_L, device="cuda:0")

    def track(self, frames, init_box):
        tmp = tempfile.mkdtemp(prefix="samurai_")
        for k, im in enumerate(frames):
            cv2.imwrite(os.path.join(tmp, f"{k:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        predictor = self.build()          # fresh predictor per unit: SAMURAI keeps its Kalman state in the model
        boxes = {}
        try:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                state = predictor.init_state(tmp, offload_video_to_cpu=True, offload_state_to_cpu=True, async_loading_frames=True)
                x, y, w, h = init_box
                predictor.add_new_points_or_box(state, box=(x, y, x + w, y + h), frame_idx=0, obj_id=0)
                for k, _, masks in predictor.propagate_in_video(state):
                    boxes[k] = mask_box((masks[0][0] > 0.0).cpu().numpy())
        finally:
            del predictor
            gc.collect(); torch.cuda.empty_cache()
            shutil.rmtree(tmp, ignore_errors=True)
        return boxes


class Dam4Sam:
    def __init__(self):
        from dam4sam_tracker import DAM4SAMTracker
        self.tracker = DAM4SAMTracker("sam21pp-L")

    def track(self, frames, init_box):
        from PIL import Image
        boxes = {}
        with torch.inference_mode():
            for k, im in enumerate(frames):
                img = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                out = self.tracker.initialize(img, None, bbox=list(init_box)) if k == 0 else self.tracker.track(img)
                if k > 0:
                    boxes[k] = mask_box(np.asarray(out["pred_mask"]) > 0)
        gc.collect(); torch.cuda.empty_cache()
        return boxes


def main():
    out_path = os.path.join(RESULTS, f"deep2_{UNIT_SET}.json")
    out = json.load(open(out_path)) if os.path.isfile(out_path) else {}
    done = out.setdefault(METHOD, {})
    units = [u for u in get_units(UNIT_SET) if u["seq"] not in done]
    if MAX_UNITS:
        units = units[:MAX_UNITS]
    tracker = Samurai() if METHOD == "samurai" else Dam4Sam()
    for u in units:
        idx, frames = [], []
        for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
            idx.append(fi); frames.append(im)
        t0 = time.perf_counter()
        boxes = tracker.track(frames, tuple(float(v) for v in u["init_box"]))
        sec = (time.perf_counter() - t0) / max(1, len(frames) - 1)
        preds, last, empty = {}, tuple(float(v) for v in u["init_box"]), 0
        for k in range(1, len(idx)):
            b = boxes.get(k)
            if b is None:
                empty += 1
            else:
                last = b
            preds[idx[k]] = last
        vals = [iou(preds.get(f, (0, 0, 0, 0)), u["gt"][f]) for f in u["eval_frames"]]
        done[u["seq"]] = {"iou": float(np.mean(vals)), "per_frame_iou": vals, "sec_per_frame": sec, "empty_masks": empty,
                          "pred": {str(k): list(v) for k, v in preds.items()}}
        json.dump(out, open(out_path, "w"))
        print(f"{METHOD} {UNIT_SET} {u['seq']:28s} IoU={done[u['seq']]['iou']:.3f} ({sec:.3f}s/frame, {empty} empty)", flush=True)
    print(f"{METHOD} {UNIT_SET} MEAN={np.mean([v['iou'] for v in done.values()]):.3f} over {len(done)} units", flush=True)


if __name__ == "__main__":
    main()
