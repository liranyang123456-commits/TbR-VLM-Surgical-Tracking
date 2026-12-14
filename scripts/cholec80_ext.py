"""Extended frozen external check on Cholec80-Boxes (surgeries 41-45, released 1-fps images).
Rule, fixed before any tracker was run on these windows:
  1. a tool class is a candidate target in frame t if exactly one box of that class is annotated in t;
  2. maximal runs of consecutive candidate frames are cut from their start into non-overlapping
     windows of WINDOW frames (remainders dropped); frames of the earlier 20-frame check are excluded;
  3. per surgery, at most PER_SURGERY windows are kept, evenly spaced over the windows sorted by
     (start frame, class name);
  4. each window is initialized on its first frame and scored on the remaining WINDOW-1 frames.
No identity labels exist, so a class with a single box is assumed to be one physical instrument.
The selected windows are written to results/cholec80_ext_units.json.
"""
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from cholec80_frozen import DATA, units as frozen_units
from common import RESULTS
from eval_units import ImageSource, _unit

WINDOW, PER_SURGERY = 60, 8


def _boxes():
    by_video = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with (DATA / "ROI_Labels.csv").open() as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            v = int(row["Surgery_num"])
            t = int(Path(row["FrameName"]).stem.rsplit("_", 1)[1])
            box = tuple(float(row[k]) for k in ("BBox_X", "BBox_Y", "BBox_Width", "BBox_Height"))
            by_video[v][t][row["ToolName"]].append(box)
    return by_video


def select_windows():
    by_video = _boxes()
    used = defaultdict(set)
    for u in frozen_units():
        v, start = u["meta"]["video"], u["meta"]["start"]
        used[v].update(range(start, start + 20))
    chosen = []
    for v, data in sorted(by_video.items()):
        frames = sorted(data)
        labels = sorted({c for t in frames for c in data[t]})
        cands = []
        for c in labels:
            ok = [t for t in frames if len(data[t].get(c, [])) == 1 and t not in used[v]]
            run = []
            for t in ok + [None]:
                if t is not None and run and t == run[-1] + 1:
                    run.append(t)
                    continue
                for k in range(len(run) // WINDOW):
                    cands.append((run[k * WINDOW], c))
                run = [t] if t is not None else []
        cands.sort()
        if not cands:
            continue
        keep = sorted({int(i) for i in np.round(np.linspace(0, len(cands) - 1, min(PER_SURGERY, len(cands))))})
        for i in keep:
            start, c = cands[i]
            chosen.append({"video": v, "start": start, "label": c,
                           "gt": [list(data[t][c][0]) for t in range(start, start + WINDOW)]})
    return chosen


def units():
    path = os.path.join(RESULTS, "cholec80_ext_units.json")
    if not os.path.isfile(path):
        json.dump({"window": WINDOW, "per_surgery": PER_SURGERY, "windows": select_windows()}, open(path, "w"))
    spec = json.load(open(path))
    result = []
    for w in spec["windows"]:
        v, start = w["video"], w["start"]
        paths = [str(DATA / "Images" / "Images" / f"video_{v}" / f"Video_{v}_{i:05d}.png")
                 for i in range(start, start + spec["window"])]
        if not all(Path(p).is_file() for p in paths):
            raise FileNotFoundError(paths[0])
        gt = {i: tuple(b) for i, b in enumerate(w["gt"])}
        result.append(_unit("cholec80_ext", f"c{v}_{start}_{w['label']}", ImageSource(paths), gt, list(gt),
                            "instrument", video=v, start=start))
    return result
