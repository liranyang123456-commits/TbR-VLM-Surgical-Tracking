"""Classical / OpenCV baselines under the unified protocol (every frame fed, standard IoU).
Usage: python run_classical.py <unit_set> [tracker,...]"""
import json
import os
import sys
import time

import cv2
import numpy as np

from common import RESULTS, iou
from eval_units import get_units

ONNX = r"D:\MIS_Pose_Track_Re3D"
TRACKERS = ["csrt", "kcf", "mosse", "mil", "vittrack", "nanotrack"]


def make(name):
    if name == "csrt":
        return cv2.TrackerCSRT_create()
    if name == "kcf":
        return cv2.TrackerKCF_create()
    if name == "mosse":
        return cv2.legacy.TrackerMOSSE_create()
    if name == "mil":
        return cv2.TrackerMIL_create()
    if name == "vittrack":
        p = cv2.TrackerVit_Params()
        p.net = os.path.join(ONNX, "object_tracking_vittrack_2023sep.onnx")
        return cv2.TrackerVit_create(p)
    if name == "nanotrack":
        p = cv2.TrackerNano_Params()
        p.backbone = os.path.join(ONNX, "nanotrack_backbone_sim.onnx")
        p.neckhead = os.path.join(ONNX, "nanotrack_head_sim.onnx")
        return cv2.TrackerNano_create(p)
    raise ValueError(name)


def run_unit(u, name):
    trk = None
    preds, prev = {}, tuple(u["init_box"])
    t_update, n_update, failed = 0.0, 0, None
    for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
        if fi == u["init_frame"]:
            trk = make(name)
            trk.init(im, tuple(int(round(v)) for v in u["init_box"]))
            continue
        ok, bb = False, None
        if failed is None:
            t0 = time.perf_counter()
            try:
                ok, bb = trk.update(im)
            except cv2.error:
                failed = fi      # the OpenCV tracker raised (e.g. its box left the frame): it is lost from here on
            t_update += time.perf_counter() - t0
            n_update += 1
        if ok and bb[2] > 0 and bb[3] > 0:
            prev = tuple(float(v) for v in bb)
        preds[fi] = prev  # a lost tracker keeps its last box
    vals = [iou(preds.get(f, (0, 0, 0, 0)), u["gt"][f]) for f in u["eval_frames"]]
    return {"iou": float(np.mean(vals)), "per_frame_iou": vals,
            "pred": {str(k): v for k, v in preds.items()},
            "sec_per_frame": t_update / max(1, n_update), "failed_at": failed}


if __name__ == "__main__":
    unit_set = sys.argv[1]
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else TRACKERS
    out_path = os.path.join(RESULTS, f"baselines_{unit_set}.json")
    out = json.load(open(out_path)) if os.path.isfile(out_path) else {}
    for name in names:
        for u in get_units(unit_set):
            key = f"{u['seq']}"
            if out.get(name, {}).get(key):
                continue
            r = run_unit(u, name)
            out.setdefault(name, {})[key] = r
            print(f"{unit_set} {name:10s} {key:14s} IoU={r['iou']:.3f}", flush=True)
            json.dump(out, open(out_path, "w"))
        m = np.mean([v["iou"] for v in out[name].values()])
        print(f"{unit_set} {name:10s} MEAN={m:.3f}", flush=True)
