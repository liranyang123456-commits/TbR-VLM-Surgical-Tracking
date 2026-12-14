"""Frozen external localization check: earliest 20 consecutive singly annotated
appearances of one tool class per video. Ties resolved by class name. No identity labels.
Uses released images at their native sampling rate; score the final 19, same box protocol.
"""
import csv
from collections import defaultdict
from pathlib import Path

from eval_units import ImageSource, _unit

DATA = Path(r"G:\MIS_Pose_Track_Re3D\MIS_Pose_Track_Re3D\Datasets\Cholec80-Boxes")


def units():
    by_video = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with (DATA / "ROI_Labels.csv").open() as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            v = int(row["Surgery_num"])
            t = int(Path(row["FrameName"]).stem.rsplit("_",1)[1])
            box = tuple(float(row[k]) for k in ("BBox_X","BBox_Y","BBox_Width","BBox_Height"))
            if min(box[2:]) <= 0:
                raise ValueError(row)
            by_video[v][t][row["ToolName"]].append(box)
    result = []
    for v, data in sorted(by_video.items()):
        selected = None
        for t in sorted(data):
            for label in sorted(data[t]):
                if all(len(data.get(j,{}).get(label,[]))==1 for j in range(t,t+20)):
                    selected = (t,label)
                    break
            if selected:
                break
        if selected is None:
            raise ValueError(f"No eligible run in video {v}")
        start, label = selected
        paths = [str(DATA/"Images"/"Images"/f"video_{v}"/f"Video_{v}_{i:05d}.png") for i in range(start,start+20)]
        if not all(Path(p).is_file() for p in paths):
            raise FileNotFoundError(paths)
        gt = {i:data[t][label][0] for i,t in enumerate(range(start,start+20))}
        result.append(_unit("cholec80_frozen", f"c{v}_{start}_{label}", ImageSource(paths), gt, list(gt),
                            "instrument", video=v, start=start))
    return result

