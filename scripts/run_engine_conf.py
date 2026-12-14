"""Design cycle 4, stage 1: SAMURAI or DAM4SAM as the object engine of the full tracker. Each engine is run alone
from the initialization box over every frame (as in run_sam2variants.py) and its per-frame mask box and object
score are stored, so that the full tracker's rule (confident = non-empty mask and positive object score; the VLM
re-detects on the other frames) can be applied by tracker2.HybridTracker with engine_src=<name>; the engine never
receives feedback from the VLM, so this reproduces running both together.
Results: results/engine_<method>_<unit_set>.json. Usage: python run_engine_conf.py <samurai|dam4sam> <unit_set> [all]
("all": also the tissue patches, for the variants that send patches to the object engine)."""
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
METHOD, UNIT_SET = sys.argv[1], sys.argv[2]
INCLUDE_PATCHES = len(sys.argv) > 3 and sys.argv[3] == "all"
if METHOD == "samurai":
    sys.path.insert(0, os.path.join(EXT, "samurai", "sam2"))
elif METHOD == "dam4sam":
    sys.path.insert(0, os.path.join(EXT, "vot_shim"))
    sys.path.insert(0, os.path.join(EXT, "DAM4SAM"))
else:
    raise SystemExit(f"unknown method {METHOD}")
sys.path.insert(0, HERE)

import torch  # noqa: E402

from common import RESULTS  # noqa: E402
from eval_units import get_units  # noqa: E402
from run_sam2variants_long import LazyFrames, SAM21_L, mask_box  # noqa: E402


def _score(state, k):
    try:
        out = state["output_dict_per_obj"][0]["non_cond_frame_outputs"].get(k)
        if out is not None and out.get("object_score_logits") is not None:
            return float(out["object_score_logits"].reshape(-1)[0])
    except (KeyError, IndexError, TypeError):
        pass
    return None


def run_samurai(frames, init_box):
    import sam2.sam2_video_predictor as svp
    from sam2.build_sam import build_sam2_video_predictor
    tmp = tempfile.mkdtemp(prefix="eng_samurai_")
    idx, hw = [], None
    for k, (fi, im) in enumerate(frames):
        cv2.imwrite(os.path.join(tmp, f"{k:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        idx.append(fi); hw = hw or im.shape[:2]
    predictor = build_sam2_video_predictor("configs/samurai/sam2.1_hiera_l.yaml", SAM21_L, device="cuda:0")
    original = svp.load_video_frames
    svp.load_video_frames = lambda video_path, image_size, **kw: (LazyFrames(video_path, len(idx), image_size), hw[0], hw[1])
    boxes, scores = {}, {}
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            state = predictor.init_state(tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
            x, y, w, h = init_box
            predictor.add_new_points_or_box(state, box=(x, y, x + w, y + h), frame_idx=0, obj_id=0)
            for k, _, masks in predictor.propagate_in_video(state):
                boxes[k] = mask_box((masks[0][0] > 0.0).cpu().numpy())
                scores[k] = _score(state, k)
    finally:
        svp.load_video_frames = original
        del predictor
        gc.collect(); torch.cuda.empty_cache()
        shutil.rmtree(tmp, ignore_errors=True)
    return idx, boxes, scores


def run_dam4sam(frames, init_box, tracker):
    from PIL import Image
    idx, boxes, scores = [], {}, {}
    with torch.inference_mode():
        for k, (fi, im) in enumerate(frames):
            img = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            out = tracker.initialize(img, None, bbox=list(init_box)) if k == 0 else tracker.track(img)
            if k > 0:
                boxes[k] = mask_box(np.asarray(out["pred_mask"]) > 0)
                scores[k] = _score(tracker.inference_state, tracker.frame_index)
            idx.append(fi)
    gc.collect(); torch.cuda.empty_cache()
    return idx, boxes, scores


def main():
    out_path = os.path.join(RESULTS, f"engine_{METHOD}_{UNIT_SET}.json")
    out = json.load(open(out_path)) if os.path.isfile(out_path) else {}
    tracker = None
    if METHOD == "dam4sam":
        from dam4sam_tracker import DAM4SAMTracker
        tracker = DAM4SAMTracker("sam21pp-L")
    for u in [u for u in get_units(UNIT_SET) if u["seq"] not in out and (INCLUDE_PATCHES or u.get("kind") != "patch")]:
        init_box = tuple(float(v) for v in u["init_box"])
        t0 = time.perf_counter()
        frames = u["source"].frames(u["init_frame"], u["last_frame"])
        idx, boxes, scores = run_samurai(frames, init_box) if METHOD == "samurai" else run_dam4sam(frames, init_box, tracker)
        sec = (time.perf_counter() - t0) / max(1, len(idx) - 1)
        out[u["seq"]] = {"idx": idx, "sec_per_frame": sec,
                         "box": {str(idx[k]): (list(b) if b else None) for k, b in boxes.items()},
                         "score": {str(idx[k]): s for k, s in scores.items()}}
        json.dump(out, open(out_path, "w"))
        n_none = sum(1 for s in scores.values() if s is None)
        n_conf = sum(1 for k, b in boxes.items() if b is not None and (scores[k] is None or scores[k] > 0))
        print(f"{METHOD} {UNIT_SET} {u['seq']:28s} frames {len(idx)}, confident {n_conf}, no score {n_none}, {sec:.3f}s/frame", flush=True)


if __name__ == "__main__":
    main()
