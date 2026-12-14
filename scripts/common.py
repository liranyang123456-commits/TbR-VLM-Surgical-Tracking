"""Shared paths, ground-truth parsing and evaluation helpers for the revision experiments."""
import os
import re
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LOGS = os.path.join(ROOT, "logs")

TRACKVES = os.environ.get(
    "TRACKVES_DIR",
    r"F:\E_ZhiTai1_MovedData\Surgical_Tracking_Datasets\TrackVes\TrackVes\TrackVes",
)
TRACKVES_SEQS = ["EV1", "EV2", "EV3", "IV1", "IV3", "IV4", "IV5", "IV6"]
N_EVAL_GT = 20  # first-20-valid-GT-frame protocol of the original submission


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def parse_trackves_gt(seq):
    """Axis-aligned box of each annotated polygon; boxes narrower or shorter than 15 px are
    discarded, exactly as in the original submission."""
    txt = open(os.path.join(TRACKVES, seq, "GT.xml"), encoding="utf-8", errors="replace").read()
    gt = {}
    for m in re.finditer(r"<(GT\d+)\s+type_id=", txt):
        fi = int(m.group(1)[2:])
        st = m.end()
        dm = re.search(r"<data>(.*?)</data>", txt[st:st + 2000], re.S)
        if not dm:
            continue
        nums = [float(x) for x in re.findall(r"[\d.]+", dm.group(1))]
        if len(nums) >= 6:
            p = np.array(nums).reshape(-1, 2)
            x0, y0 = p.min(axis=0)
            x1, y1 = p.max(axis=0)
            w, h = int(x1 - x0), int(y1 - y0)
            if w >= 15 and h >= 15:
                gt[fi] = (int(x0), int(y0), w, h)
    return gt


def trackves_window(seq, n_gt=N_EVAL_GT):
    """Initialization frame, its box, and the evaluation frames (the following valid GT frames)."""
    gt = parse_trackves_gt(seq)
    keep = sorted(gt)[:n_gt]
    return {"video": os.path.join(TRACKVES, seq, "videoLeft.avi"), "init_frame": keep[0],
            "init_box": gt[keep[0]], "eval_frames": keep[1:], "gt": {f: gt[f] for f in keep},
            "last_frame": keep[-1]}


def save_json(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    return path
