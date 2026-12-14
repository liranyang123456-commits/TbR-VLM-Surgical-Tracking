"""Re-runs the patch engine (CSRT) of every patch-mode unit in results/v2_*.json on the decoded frames.

The first runs wrote the frames of the patch engine as JPEG (quality 95), as the SAM 2.1 path does, so the
patch engine saw slightly different pixels than the CSRT baseline, which reads the decoded frames; CSRT is
sensitive to such differences (up to 0.12 IoU per SurgT unit). In patch mode the tracker is CSRT alone:
run_v2.py loads no VLM for a patch unit, so a frame on which CSRT reports a loss keeps the last box. Re-running
CSRT on the decoded frames with the semantics of csrt_worker.py and the scoring of run_v2.py therefore
reproduces what the tracker gives with the corrected input (tracker2.py now passes lossless PNG frames to the
worker). Originals are copied to results/backup_patch_jpeg/.
Run with the .venv_cv interpreter (OpenCV-contrib)."""
import glob
import json
import os
import shutil
import time

import cv2
import numpy as np

from common import RESULTS, iou
from eval_units import get_units

BACKUP = os.path.join(RESULTS, "backup_patch_jpeg")


def unit_set_of(fn):
    s = os.path.basename(fn)[3:]
    for sep in ("_tissue_ALL_", "_fold_"):
        if sep in s:
            return s.split(sep)[0]
    raise ValueError(fn)


def run_patch(u):
    """CSRT exactly as HybridTracker._track_csrt drives csrt_worker.py, on the decoded frames."""
    idx, frames = [], []
    for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
        idx.append(fi); frames.append(im)
    H, W = frames[0].shape[:2]
    x, y, w, h = (float(v) for v in u["init_box"])
    trk = cv2.TrackerCSRT_create()
    trk.init(frames[0], (int(round(x)), int(round(y)), max(2, int(round(w))), max(2, int(round(h)))))
    last, preds, modes, losses = (x, y, w, h), {}, {}, 0
    t0 = time.perf_counter()
    for k in range(1, len(idx)):
        ok, b = trk.update(frames[k])
        box = tuple(float(v) for v in b) if ok and b[2] > 0 and b[3] > 0 else None
        if box is None:
            losses += 1
            modes[idx[k]] = "hold"
        else:
            last = box
            modes[idx[k]] = "csrt"
        preds[idx[k]] = last
    sec = (time.perf_counter() - t0) / max(1, len(idx) - 1)
    vals = [iou(preds.get(f, (0, 0, 0, 0)), u["gt"][f]) for f in u["eval_frames"]]
    return {"iou": float(np.mean(vals)), "per_frame_iou": vals, "sec_per_frame": sec, "frame_size": [W, H],
            "raw": {str(k): list(v) for k, v in preds.items()}, "pred": {str(k): list(v) for k, v in preds.items()},
            "modes": {str(k): v for k, v in modes.items()}}, losses


if __name__ == "__main__":
    os.makedirs(BACKUP, exist_ok=True)
    cache, units, flagged, changed = {}, {}, [], 0
    for fn in sorted(glob.glob(os.path.join(RESULTS, "v2_*.json"))):
        d = json.load(open(fn))
        todo = [k for k, v in d.items() if isinstance(v, dict) and v.get("patch_mode") and v.get("engine") == "csrt"]
        if not todo:
            continue
        us = unit_set_of(fn)
        if us not in units:
            units[us] = {u["seq"]: u for u in get_units(us)}
        if not os.path.isfile(os.path.join(BACKUP, os.path.basename(fn))):
            shutil.copy(fn, os.path.join(BACKUP, os.path.basename(fn)))
        before = np.mean([d[k]["iou"] for k in todo])
        for k in todo:
            if d[k].get("n_vlm_calls", 0) or d[k].get("n_reanchor", 0):
                flagged.append((os.path.basename(fn), k, "VLM was consulted")); continue
            key = (us, k)
            if key not in cache:
                cache[key] = run_patch(units[us][k])
            rec, losses = cache[key]
            d[k].update(json.loads(json.dumps(rec)))
            d[k]["patch_frames"] = "decoded"
            changed += 1
        after = np.mean([d[k]["iou"] for k in todo])
        json.dump(d, open(fn, "w"))
        print(f"{os.path.basename(fn)}: {len(todo)} patch units, mean IoU {before:.4f} -> {after:.4f}", flush=True)
    print(f"units updated: {changed}; unique CSRT runs: {len(cache)}")
    print("flagged (left unchanged):", flagged if flagged else "none")
