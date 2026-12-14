"""Deep baselines with author-released weights under the unified protocol (box initialization on
the first frame of the unit, every frame fed, standard IoU on the unit's evaluation frames).
Usage: python run_deep.py <unit_set> <tracker,...>
Trackers: ostrack, stark, sam2, cutie, track_anything, sam, yolo"""
import contextlib
import json
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

from common import RESULTS, ROOT, iou
from eval_units import get_units

MFE = r"D:\MIS_Pose_Track_Re3D\BSPC_Submission_v2\08_Resubmission_Revision_20260917\Mathematics_Fair_Evaluation"
SAM2_REPO = r"D:\MIS_Pose_Track_Re3D\sam2_repo"
SAM2_CKPT = os.path.join(SAM2_REPO, "checkpoints", "sam2.1_hiera_tiny.pt")
CUTIE_REPO = os.path.join(ROOT, "external", "Cutie")
CUTIE_CKPT = os.path.join(ROOT, "weights", "cutie-base-mega.pth")
TA_REPO = r"D:\MIS_Pose_Track_Re3D\external_methods\Track-Anything"
TA_XMEM = os.path.join(TA_REPO, "checkpoints", "XMem-s012.pth")
SAM_B = r"D:\MIS_Pose_Track_Re3D\sam_b.pt"
YOLO_SEG = r"D:\MIS_Pose_Track_Re3D\yolo11x-seg.pt"


@contextlib.contextmanager
def pushd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1))


_SAM = None


def sam_model():
    global _SAM
    if _SAM is None:
        from ultralytics import SAM
        _SAM = SAM(SAM_B)
    return _SAM


def sam_mask_from_box(img_bgr, box):
    x, y, w, h = box
    res = sam_model().predict(source=img_bgr, bboxes=[[x, y, x + w, y + h]], verbose=False)
    m = res[0].masks.data[0].cpu().numpy() > 0.5 if res and res[0].masks is not None else None
    if m is None or m.sum() == 0:
        m = np.zeros(img_bgr.shape[:2], bool)
        m[int(y):int(y + h), int(x):int(x + w)] = True
    if m.shape != img_bgr.shape[:2]:
        m = cv2.resize(m.astype(np.uint8), (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return m


# ----------------------------------------------------------------------------- online trackers
class Official:
    """Author-released OSTrack (vitb_256_mae_ce_32x4_ep300) and STARK-ST50, via the wrapper and
    checkpoints of our earlier fair-evaluation study (official crop, normalization and heads)."""

    def __init__(self, name):
        if MFE not in sys.path:
            sys.path.insert(0, MFE)
        with pushd(MFE):
            from run_official_trackers import OfficialTracker
            self.t = OfficialTracker(name, "surgical")

    def init(self, im, box):
        self.t.initialize(im, tuple(float(v) for v in box))

    def update(self, im):
        return self.t.update(im)


class CutieTracker:
    def __init__(self):
        if CUTIE_REPO not in sys.path:
            sys.path.insert(0, CUTIE_REPO)
        from hydra import compose, initialize_config_module
        from hydra.core.global_hydra import GlobalHydra
        from omegaconf import open_dict
        from cutie.inference.inference_core import InferenceCore
        from cutie.model.cutie import CUTIE
        GlobalHydra.instance().clear()
        # video_config is the official configuration for processing arbitrary videos
        with initialize_config_module(version_base="1.3.2", config_module="cutie.config"):
            cfg = compose(config_name="video_config")
        with open_dict(cfg):
            cfg["weights"] = CUTIE_CKPT
        net = CUTIE(cfg).cuda().eval()
        net.load_weights(torch.load(CUTIE_CKPT, map_location="cuda", weights_only=True))
        self.proc = InferenceCore(net, cfg=cfg)
        self.prev = None

    @staticmethod
    def _t(im):
        return torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).cuda()

    @torch.inference_mode()
    def init(self, im, box):
        m = torch.from_numpy(sam_mask_from_box(im, box).astype(np.uint8)).cuda()
        self.proc.step(self._t(im), m, objects=[1])
        self.prev = tuple(box)

    @torch.inference_mode()
    def update(self, im):
        prob = self.proc.step(self._t(im))
        m = (self.proc.output_prob_to_mask(prob) == 1).cpu().numpy()
        b = mask_box(m)
        if b is not None:
            self.prev = b
        return self.prev


class TrackAnything:
    """Track-Anything: SAM (box prompt) first-frame mask propagated by its XMem tracker."""

    def __init__(self):
        for p in (TA_REPO, os.path.join(TA_REPO, "tracker")):
            if p not in sys.path:
                sys.path.insert(0, p)
        with pushd(TA_REPO):
            from tracker.base_tracker import BaseTracker
            self.t = BaseTracker(TA_XMEM, device="cuda:0")
        self.prev = None

    def init(self, im, box):
        m = sam_mask_from_box(im, box).astype(np.uint8)
        with pushd(TA_REPO):
            self.t.track(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), m)
        self.prev = tuple(box)

    def update(self, im):
        with pushd(TA_REPO):
            mask, _, _ = self.t.track(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), None)
        b = mask_box(np.asarray(mask) > 0)
        if b is not None:
            self.prev = b
        return self.prev

    def close(self):
        self.t.clear_memory()


class SamPropagation:
    """SAM ViT-B prompted on every frame with the previous box (segmentation-to-box by the tight
    box of the predicted mask)."""

    def init(self, im, box):
        self.prev = tuple(box)

    def update(self, im):
        x, y, w, h = self.prev
        res = sam_model().predict(source=im, bboxes=[[x, y, x + w, y + h]], verbose=False)
        if res and res[0].masks is not None and len(res[0].masks.data):
            b = mask_box(res[0].masks.data[0].cpu().numpy() > 0.5)
            if b is not None and b[2] >= 4 and b[3] >= 4:
                self.prev = b
        return self.prev


class YoloSeg:
    """COCO-pretrained YOLO11x-seg detections associated to the previous box by
    0.55*IoU + 0.25*centre proximity + 0.20*confidence (as in the original submission)."""

    def __init__(self):
        from ultralytics import YOLO
        self.m = YOLO(YOLO_SEG)

    def init(self, im, box):
        self.prev = tuple(box)

    def update(self, im):
        res = self.m.predict(source=im, verbose=False, conf=0.05, imgsz=1024)
        diag = float(np.hypot(im.shape[1], im.shape[0]))
        best, best_s = None, -1.0
        if res and res[0].boxes is not None:
            for (x1, y1, x2, y2), c in zip(res[0].boxes.xyxy.cpu().numpy(), res[0].boxes.conf.cpu().numpy()):
                b = (float(x1), float(y1), float(x2 - x1), float(y2 - y1))
                d = np.hypot(b[0] + b[2] / 2 - self.prev[0] - self.prev[2] / 2, b[1] + b[3] / 2 - self.prev[1] - self.prev[3] / 2)
                s = 0.55 * iou(b, self.prev) + 0.25 * (1 - min(1.0, d / (0.25 * diag))) + 0.20 * float(c)
                if s > best_s:
                    best, best_s = b, s
        if best is not None:
            self.prev = best
        return self.prev


def make(name):
    if name in ("ostrack", "stark"):
        return Official(name)
    return {"cutie": CutieTracker, "track_anything": TrackAnything, "sam": SamPropagation, "yolo": YoloSeg}[name]()


def run_online(u, name):
    trk, preds, prev = None, {}, tuple(u["init_box"])
    t_up, n_up = 0.0, 0
    for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
        if fi == u["init_frame"]:
            trk = make(name)
            trk.init(im, u["init_box"])
            continue
        torch.cuda.synchronize(); t0 = time.perf_counter()
        b = trk.update(im)
        torch.cuda.synchronize(); t_up += time.perf_counter() - t0; n_up += 1
        if b is not None and b[2] > 0 and b[3] > 0:
            prev = tuple(float(v) for v in b)
        preds[fi] = prev
    if hasattr(trk, "close"):
        trk.close()
    del trk
    torch.cuda.empty_cache()
    return preds, t_up / max(1, n_up)


# ----------------------------------------------------------------------------- SAM 2.1 video predictor
_SAM2 = None


def run_sam2(u):
    global _SAM2
    from sam2.build_sam import build_sam2_video_predictor
    if _SAM2 is None:
        with pushd(SAM2_REPO):
            _SAM2 = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml", SAM2_CKPT, device="cuda")
    tmp = tempfile.mkdtemp(prefix="sam2_")
    idx = []
    for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
        cv2.imwrite(os.path.join(tmp, f"{len(idx):05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        idx.append(fi)
    t0 = time.perf_counter()
    preds, prev = {}, tuple(u["init_box"])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = _SAM2.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
        x, y, w, h = u["init_box"]
        _SAM2.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=np.array([x, y, x + w, y + h], np.float32))
        for k, _, logits in _SAM2.propagate_in_video(state):
            if k == 0:
                continue
            b = mask_box((logits[0, 0] > 0).cpu().numpy())
            if b is not None:
                prev = b
            preds[idx[k]] = prev
        _SAM2.reset_state(state)
    sec = (time.perf_counter() - t0) / max(1, len(idx) - 1)
    shutil.rmtree(tmp, ignore_errors=True)
    torch.cuda.empty_cache()
    return preds, sec


if __name__ == "__main__":
    unit_set = sys.argv[1]
    names = sys.argv[2].split(",")
    out_path = os.path.join(RESULTS, f"deep_{unit_set}.json")
    out = json.load(open(out_path)) if os.path.isfile(out_path) else {}
    for name in names:
        for u in get_units(unit_set):
            key = u["seq"]
            if out.get(name, {}).get(key):
                continue
            preds, sec = run_sam2(u) if name == "sam2" else run_online(u, name)
            vals = [iou(preds.get(f, (0, 0, 0, 0)), u["gt"][f]) for f in u["eval_frames"]]
            out.setdefault(name, {})[key] = {"iou": float(np.mean(vals)), "per_frame_iou": vals,
                                             "pred": {str(k): v for k, v in preds.items()}, "sec_per_frame": sec}
            print(f"{unit_set} {name:14s} {key:14s} IoU={np.mean(vals):.3f} ({sec * 1000:.0f} ms/frame)", flush=True)
            json.dump(out, open(out_path, "w"))
        print(f"{unit_set} {name:14s} MEAN={np.mean([v['iou'] for v in out[name].values()]):.3f}", flush=True)
