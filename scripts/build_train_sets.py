"""Training sets for the revision.
TrackVes: 4 sequence-level folds (each test pair is excluded entirely from training) and one
adapter trained on all eight sequences (used only for cross-dataset tests).
EndoVis 2017: instrument adapter trained on train_seq_1..8 only (no SurgT, no duplicates)."""
import csv
import ast
import json
import os

import cv2
import numpy as np

from common import ROOT, TRACKVES, TRACKVES_SEQS, parse_trackves_gt

DATA = os.path.join(ROOT, "data")
IMG = os.path.join(DATA, "images")
ENDOVIS = r"G:\TMI_Tracking_3_datasets\data\endovis2017"
MAX_PER_SEQ = 100
FOLDS = {"F1": ["EV1", "IV3"], "F2": ["EV2", "IV4"], "F3": ["EV3", "IV5"], "F4": ["IV1", "IV6"]}


def uniform(frames, k):
    frames = sorted(frames)
    if len(frames) <= k:
        return frames
    return [frames[i] for i in np.linspace(0, len(frames) - 1, k).astype(int)]


def extract(video, frame_ids, prefix):
    out = {}
    cap = cv2.VideoCapture(video)
    for fi in frame_ids:
        p = os.path.join(IMG, f"{prefix}_f{fi}.jpg")
        if not os.path.isfile(p):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, im = cap.read()
            if not ok:
                continue
            cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        out[fi] = p
    cap.release()
    return out


def trackves_samples(seq):
    gt = parse_trackves_gt(seq)
    ids = uniform(list(gt), MAX_PER_SEQ)
    paths = extract(os.path.join(TRACKVES, seq, "videoLeft.avi"), ids, seq)
    return [{"image": paths[f], "box": gt[f], "domain": "tissue", "seq": seq, "frame": f} for f in ids if f in paths]


def endovis_samples(seq):
    rows = list(csv.DictReader(open(os.path.join(ENDOVIS, seq, "gt_bbox.csv"), encoding="utf-8")))
    gt = {int(r["frame_idx"]): tuple(ast.literal_eval(r["bbox"])) for r in rows}
    gt = {f: b for f, b in gt.items() if b[2] >= 10 and b[3] >= 10}
    ids = uniform(list(gt), MAX_PER_SEQ)
    paths = extract(os.path.join(ENDOVIS, seq, "video.mp4"), ids, "endovis_" + seq)
    return [{"image": paths[f], "box": gt[f], "domain": "instrument", "seq": seq, "frame": f} for f in ids if f in paths]


def write(name, samples):
    with open(os.path.join(DATA, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    per = {}
    for s in samples:
        per[s["seq"]] = per.get(s["seq"], 0) + 1
    print(name, len(samples), per, flush=True)


if __name__ == "__main__":
    os.makedirs(IMG, exist_ok=True)
    tv = {s: trackves_samples(s) for s in TRACKVES_SEQS}
    manifest = {}
    for fold, test in FOLDS.items():
        train = [s for s in TRACKVES_SEQS if s not in test]
        write(f"tissue_{fold}", [x for s in train for x in tv[s]])
        manifest[fold] = {"train": train, "test": test}
    write("tissue_ALL", [x for s in TRACKVES_SEQS for x in tv[s]])
    ev = [x for i in range(1, 9) for x in endovis_samples(f"train_seq_{i}")]
    write("instrument_EV17", ev)
    manifest["instrument_EV17"] = {"train": [f"train_seq_{i}" for i in range(1, 9)]}
    json.dump(manifest, open(os.path.join(DATA, "split_manifest.json"), "w"), indent=2)
