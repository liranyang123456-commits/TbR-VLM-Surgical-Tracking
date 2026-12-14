"""Pilot: re-run OpenCV baselines on TrackVes with the same initialization frame,
init box and evaluation frames as the VLM evaluation (first 20 valid GT frames)."""
import os, re, json, sys
import cv2
import numpy as np

TV = r"F:\E_ZhiTai1_MovedData\Surgical_Tracking_Datasets\TrackVes\TrackVes\TrackVes"
ONNX = r"D:\MIS_Pose_Track_Re3D"
SEQS = ["EV1", "EV2", "EV3", "IV1", "IV3", "IV4", "IV5", "IV6"]
N_EVAL = 20


def parse_gt(xml_path):
    txt = open(xml_path, encoding="utf-8", errors="replace").read()
    gt = {}
    for m in re.finditer(r"<(GT\d+)\s+type_id=", txt):
        fi = int(m.group(1)[2:]); st = m.end()
        dm = re.search(r"<data>(.*?)</data>", txt[st:st + 2000], re.S)
        if not dm:
            continue
        nums = [float(x) for x in re.findall(r"[\d.]+", dm.group(1))]
        if len(nums) >= 6:
            p = np.array(nums).reshape(-1, 2)
            x0, y0 = p.min(axis=0); x1, y1 = p.max(axis=0)
            w, h = int(x1 - x0), int(y1 - y0)
            if w >= 15 and h >= 15:
                gt[fi] = (int(x0), int(y0), w, h)
    return gt


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


def make_tracker(name):
    if name == "vittrack":
        p = cv2.TrackerVit_Params(); p.net = os.path.join(ONNX, "object_tracking_vittrack_2023sep.onnx")
        return cv2.TrackerVit_create(p)
    if name == "nanotrack":
        p = cv2.TrackerNano_Params()
        p.backbone = os.path.join(ONNX, "nanotrack_backbone_sim.onnx")
        p.neckhead = os.path.join(ONNX, "nanotrack_head_sim.onnx")
        return cv2.TrackerNano_create(p)
    if name == "mil":
        return cv2.TrackerMIL_create()
    raise ValueError(name)


def run(seq, name):
    gt = parse_gt(os.path.join(TV, seq, "GT.xml"))
    keep = sorted(gt)[:N_EVAL]
    f0, f_last = keep[0], keep[-1]
    cap = cv2.VideoCapture(os.path.join(TV, seq, "videoLeft.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    ok, im = cap.read()
    trk = make_tracker(name)
    trk.init(im, tuple(int(v) for v in gt[f0]))
    preds = {f0: gt[f0]}
    fi = f0
    while fi < f_last:
        ok, im = cap.read(); fi += 1
        if not ok:
            break
        ok2, bb = trk.update(im)
        preds[fi] = tuple(bb) if ok2 else (0, 0, 0, 0)
    cap.release()
    ious = [iou(preds.get(f, (0, 0, 0, 0)), gt[f]) for f in keep[1:]]
    return float(np.mean(ious)), len(ious)


if __name__ == "__main__":
    out = {}
    for name in ["vittrack", "nanotrack", "mil"]:
        out[name] = {}
        for s in SEQS:
            m, n = run(s, name)
            out[name][s] = m
            print(f"{name:10s} {s}: IoU={m:.3f} (n={n})", flush=True)
        print(f"{name:10s} MEAN={np.mean(list(out[name].values())):.3f}", flush=True)
    os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results"), exist_ok=True)
    with open(os.path.join(os.path.dirname(__file__), "..", "results", "pilot_trackves_baselines.json"), "w") as f:
        json.dump(out, f, indent=2)
