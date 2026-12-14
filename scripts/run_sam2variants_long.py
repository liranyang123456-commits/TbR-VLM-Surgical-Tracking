"""SAMURAI and DAM4SAM on the complete TrackVes sequences (unit set trackves_long), same protocol as
run_sam2variants.py. Frames are streamed: DAM4SAM is fed them one by one, and SAMURAI's video predictor reads the
JPEG files lazily through a frame container that applies its own loader's preprocessing (resize, [0, 1] scaling,
normalization), because the eager loader would keep every frame of a 6000-frame sequence in memory.
Results: results/deep2_trackves_long.json. Usage: python run_sam2variants_long.py <samurai|dam4sam>"""
import gc
import json
import os
import shutil
import sys
import tempfile
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(os.path.dirname(HERE), "external")
METHOD, UNIT_SET = sys.argv[1], "trackves_long"
if METHOD == "samurai":
    sys.path.insert(0, os.path.join(EXT, "samurai", "sam2"))
elif METHOD == "dam4sam":
    sys.path.insert(0, os.path.join(EXT, "vot_shim"))
    sys.path.insert(0, os.path.join(EXT, "DAM4SAM"))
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


class LazyFrames:
    """Frames of a JPEG folder served on demand, preprocessed as the predictor's own JPEG loader does."""
    MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __init__(self, tmp, n, image_size):
        from sam2.utils.misc import _load_img_as_tensor
        self._load, self.tmp, self.n, self.image_size, self.cache = _load_img_as_tensor, tmp, n, image_size, {}

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        if k not in self.cache:
            img, _, _ = self._load(os.path.join(self.tmp, f"{k:05d}.jpg"), self.image_size)
            self.cache = {k: (img.float() - self.MEAN) / self.STD}
        return self.cache[k]


def track_samurai(frames, init_box):
    import sam2.sam2_video_predictor as svp
    from sam2.build_sam import build_sam2_video_predictor
    tmp = tempfile.mkdtemp(prefix="samurai_long_")
    idx, hw = [], None
    for k, (fi, im) in enumerate(frames):
        cv2.imwrite(os.path.join(tmp, f"{k:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        idx.append(fi); hw = hw or im.shape[:2]
    predictor = build_sam2_video_predictor("configs/samurai/sam2.1_hiera_l.yaml", SAM21_L, device="cuda:0")
    original = svp.load_video_frames
    svp.load_video_frames = lambda video_path, image_size, **kw: (LazyFrames(video_path, len(idx), image_size), hw[0], hw[1])
    boxes = {}
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            state = predictor.init_state(tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
            x, y, w, h = init_box
            predictor.add_new_points_or_box(state, box=(x, y, x + w, y + h), frame_idx=0, obj_id=0)
            for k, _, masks in predictor.propagate_in_video(state):
                boxes[k] = mask_box((masks[0][0] > 0.0).cpu().numpy())
    finally:
        svp.load_video_frames = original
        del predictor
        gc.collect(); torch.cuda.empty_cache()
        shutil.rmtree(tmp, ignore_errors=True)
    return idx, boxes


def track_dam4sam(frames, init_box, tracker):
    from PIL import Image
    idx, boxes = [], {}
    with torch.inference_mode():
        for k, (fi, im) in enumerate(frames):
            img = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            out = tracker.initialize(img, None, bbox=list(init_box)) if k == 0 else tracker.track(img)
            if k > 0:
                boxes[k] = mask_box(np.asarray(out["pred_mask"]) > 0)
            idx.append(fi)
    gc.collect(); torch.cuda.empty_cache()
    return idx, boxes


def main():
    out_path = os.path.join(RESULTS, f"deep2_{UNIT_SET}.json")
    out = json.load(open(out_path)) if os.path.isfile(out_path) else {}
    done = out.setdefault(METHOD, {})
    tracker = None
    if METHOD == "dam4sam":
        from dam4sam_tracker import DAM4SAMTracker
        tracker = DAM4SAMTracker("sam21pp-L")
    for u in [u for u in get_units(UNIT_SET) if u["seq"] not in done]:
        init_box = tuple(float(v) for v in u["init_box"])
        frames = u["source"].frames(u["init_frame"], u["last_frame"])
        t0 = time.perf_counter()
        idx, boxes = track_samurai(frames, init_box) if METHOD == "samurai" else track_dam4sam(frames, init_box, tracker)
        sec = (time.perf_counter() - t0) / max(1, len(idx) - 1)
        preds, last, empty = {}, init_box, 0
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
        print(f"{METHOD} {UNIT_SET} {u['seq']:8s} IoU={done[u['seq']]['iou']:.3f} ({len(idx)} frames, {sec:.3f}s/frame, {empty} empty)", flush=True)
    print(f"{METHOD} {UNIT_SET} MEAN={np.mean([v['iou'] for v in done.values()]):.3f} over {len(done)} units", flush=True)


if __name__ == "__main__":
    main()
