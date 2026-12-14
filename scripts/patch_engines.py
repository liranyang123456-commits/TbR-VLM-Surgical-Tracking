"""Direction 1: candidate engines for tissue patches (the neighbourhood of a tracked point), strictly causal:
every frame is processed in temporal order and nothing after the current frame is used.

  lk     MedianFlow-style tracker: pyramidal Lucas-Kanade on a grid of points in the box, forward-backward check,
         median displacement (box size fixed); the grid is re-seeded in the new box on every frame.
  lks    the same, with the box scaled by the median ratio of the pairwise point distances.
  raft   dense optical flow (RAFT-large, torchvision weights) between consecutive frames, median flow inside the
         box, box size fixed.
  raft0  as raft, plus a flow from the initialization frame to the current frame as a drift check: when the patch
         found by the chained flow and the one found by the direct flow differ by less than half a box, their
         mean is used (the direct flow does not accumulate drift, the chained flow follows large motion).
  cotu, cotr  CoTracker3 point tracker on a causal clip from the initialization frame to the current frame (class CoT).
  coto   reference: CoTracker3 in its released online mode (run_coto), which sees up to seven later frames;
         cotos: the same with the box resized by the spread of the points (for objects).
  cots   CoTracker3 online model used strictly causally with eight shifted instances (run_cots).

Usage: python patch_engines.py <unit_set> <engine> [...]   Output: results/patch_<engine>_<unit_set>.json
The unit sets are the SurgT validation split (development) and, after selection, the SurgT test split."""
import json
import os
import sys
import time

import cv2
import numpy as np

from common import RESULTS, iou
from eval_units import get_units


def clip_box(b, W, H):
    x = min(max(b[0], 0.0), W - b[2])
    y = min(max(b[1], 0.0), H - b[3])
    return (x, y, b[2], b[3])


class LK:
    def __init__(self, scale=False, n=9):
        self.scale, self.n = scale, n
        self.kw = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def init(self, img, box):
        self.prev = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.box = tuple(float(v) for v in box)

    def update(self, img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        x, y, w, h = self.box
        xs, ys = np.linspace(x + 0.1 * w, x + 0.9 * w, self.n), np.linspace(y + 0.1 * h, y + 0.9 * h, self.n)
        p0 = np.array([[a, b] for b in ys for a in xs], dtype=np.float32).reshape(-1, 1, 2)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None, **self.kw)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(g, self.prev, p1, None, **self.kw)
        fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1)
        self.prev = g
        if ok.sum() < 6:
            return None
        keep = ok & (fb <= np.median(fb[ok]))
        a, b = p0.reshape(-1, 2)[keep], p1.reshape(-1, 2)[keep]
        d = np.median(b - a, axis=0)
        s = 1.0
        if self.scale and len(a) >= 4:
            i, j = np.triu_indices(len(a), 1)
            da, db = np.linalg.norm(a[i] - a[j], axis=1), np.linalg.norm(b[i] - b[j], axis=1)
            m = da > 2
            if m.any():
                s = float(np.clip(np.median(db[m] / da[m]), 0.95, 1.05))
        cx, cy = x + w / 2 + d[0], y + h / 2 + d[1]
        w, h = w * s, h * s
        self.box = clip_box((cx - w / 2, cy - h / 2, w, h), g.shape[1], g.shape[0])
        return self.box


class Raft:
    _model = None

    def __init__(self, anchor=False):
        import torch
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.torch, self.anchor = torch, anchor
        if Raft._model is None:
            Raft._model = raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False).eval().cuda()

    def _t(self, img):
        t = self.torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(127.5).sub(1.0)
        H, W = img.shape[:2]
        self.pad = ((8 - H % 8) % 8, (8 - W % 8) % 8)
        t = self.torch.nn.functional.pad(t, (0, self.pad[1], 0, self.pad[0]), mode="replicate")
        return t[None].cuda()

    def _flow(self, a, b, box):
        """Median flow from image tensor a to b over the pixels of `box` (in a)."""
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.float16):
            f = Raft._model(a, b, num_flow_updates=12)[-1][0].float()
        x, y, w, h = (int(round(v)) for v in box)
        x, y = max(0, x), max(0, y)
        patch = f[:, y:y + max(2, h), x:x + max(2, w)].reshape(2, -1)
        return patch.median(dim=1).values.cpu().numpy()

    def init(self, img, box):
        self.t0 = self.prev = self._t(img)
        self.box0 = self.box = tuple(float(v) for v in box)
        self.size = img.shape[1], img.shape[0]

    def update(self, img):
        cur = self._t(img)
        d = self._flow(self.prev, cur, self.box)
        x, y, w, h = self.box
        cand = (x + d[0], y + d[1], w, h)
        if self.anchor:
            d0 = self._flow(self.t0, cur, self.box0)
            direct = (self.box0[0] + d0[0], self.box0[1] + d0[1], w, h)
            if np.hypot(direct[0] - cand[0], direct[1] - cand[1]) < 0.5 * max(w, h):
                cand = ((cand[0] + direct[0]) / 2, (cand[1] + direct[1]) / 2, w, h)
        self.prev = cur
        self.box = clip_box(cand, *self.size)
        return self.box


class CoT:
    """CoTracker3 (offline model, released weights) used causally: at frame t it tracks a 5 x 5 grid of points of
    the initialization box through a clip of at most 16 frames that starts with the initialization frame and ends
    with frame t (mode 'u': history sampled uniformly; mode 'r': the 15 most recent frames), and the box is moved
    by the median displacement of the points it reports visible in frame t. No later frame is used and nothing
    is carried over from one clip to the next, so the estimate does not drift."""
    _pred = None
    LEN = 16

    def __init__(self, mode):
        import torch
        self.torch, self.mode = torch, mode
        if CoT._pred is None:
            root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external", "co-tracker")
            sys.path.insert(0, root)
            from cotracker.predictor import CoTrackerPredictor
            CoT._pred = CoTrackerPredictor(checkpoint=os.path.join(root, "checkpoints", "scaled_offline.pth")).cuda().eval()
        self.h, self.w = CoT._pred.interp_shape

    def _small(self, img):
        return self.torch.from_numpy(cv2.cvtColor(cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)).permute(2, 0, 1)

    def init(self, img, box):
        H, W = img.shape[:2]
        self.size, self.sx, self.sy = (W, H), (self.w - 1) / (W - 1), (self.h - 1) / (H - 1)
        self.box0 = self.box = tuple(float(v) for v in box)
        x, y, w, h = self.box0
        pts = [[0.0, (x + a * w) * self.sx, (y + b * h) * self.sy] for b in np.linspace(0.1, 0.9, 5) for a in np.linspace(0.1, 0.9, 5)]
        self.q = self.torch.tensor(pts, dtype=self.torch.float32)[None].cuda()
        self.frames = [self._small(img)]

    def update(self, img):
        self.frames.append(self._small(img))
        n = len(self.frames)
        if n <= self.LEN:
            idx = list(range(n))
        elif self.mode == "r":
            idx = [0] + list(range(n - self.LEN + 1, n))
        else:
            idx = sorted(set(int(round(v)) for v in np.linspace(0, n - 1, self.LEN)))
        video = self.torch.stack([self.frames[i] for i in idx])[None].float().cuda()
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.float16):
            tracks, vis = CoT._pred(video, queries=self.q)
        p, v = tracks[0, -1].float().cpu().numpy(), vis[0, -1].cpu().numpy().astype(bool)
        if v.sum() < 3:
            return None
        d = np.median(p[v] - self.q[0, :, 1:].cpu().numpy()[v], axis=0)
        x, y, w, h = self.box0
        self.box = clip_box((x + d[0] / self.sx, y + d[1] / self.sy, w, h), *self.size)
        return self.box


def run_coto(u, scale=False):
    """Reference: CoTracker3 in its released online mode (online checkpoint, 16-frame windows with a stride of 8,
    as in online_demo.py of the official repository), with the same 5 x 5 grid of query points. The estimate of a
    frame is the one of the first window that contains it, which has seen up to seven later frames; the box is
    moved by the median displacement of the visible points and, with `scale` (for targets whose size changes),
    resized by the median ratio of the distances between them."""
    import torch
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external", "co-tracker")
    if root not in sys.path:
        sys.path.insert(0, root)
    from cotracker.predictor import CoTrackerOnlinePredictor
    if not hasattr(run_coto, "model"):
        run_coto.model = CoTrackerOnlinePredictor(checkpoint=os.path.join(root, "checkpoints", "scaled_online.pth")).cuda().eval()
    model = run_coto.model
    h, w = model.interp_shape
    idx, frames = [], []
    for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
        if not frames:
            H, W = im.shape[:2]
        idx.append(fi)
        frames.append(torch.from_numpy(cv2.cvtColor(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)).permute(2, 0, 1))
    sx, sy = (w - 1) / (W - 1), (h - 1) / (H - 1)
    x, y, bw, bh = (float(v) for v in u["init_box"])
    q = torch.tensor([[0.0, (x + a * bw) * sx, (y + b * bh) * sy] for b in np.linspace(0.1, 0.9, 5) for a in np.linspace(0.1, 0.9, 5)], dtype=torch.float32)[None].cuda()
    q0 = q[0, :, 1:].cpu().numpy()
    last, pred, done, first = (x, y, bw, bh), {}, 0, True

    def step(window):
        nonlocal first, last, done
        chunk = torch.stack(window[-model.step * 2:])[None].float().cuda()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            tracks, vis = model(chunk, is_first_step=first, queries=q, add_support_grid=True)
        first = False
        if tracks is None:
            return
        for k in range(done + 1, tracks.shape[1]):
            p, v = tracks[0, k].float().cpu().numpy(), vis[0, k].cpu().numpy().astype(bool)
            if v.sum() >= 3:
                d = np.median(p[v] - q0[v], axis=0)
                s = 1.0
                if scale and v.sum() >= 4:
                    a0, a1 = q0[v] / [sx, sy], p[v] / [sx, sy]
                    i, j = np.triu_indices(len(a0), 1)
                    s = float(np.median(np.linalg.norm(a1[i] - a1[j], axis=1) / np.maximum(np.linalg.norm(a0[i] - a0[j], axis=1), 1e-6)))
                cx, cy = x + bw / 2 + d[0] / sx, y + bh / 2 + d[1] / sy
                last = (cx - s * bw / 2, cy - s * bh / 2, s * bw, s * bh) if scale else clip_box((x + d[0] / sx, y + d[1] / sy, bw, bh), W, H)
            pred[idx[k]] = last
        done = tracks.shape[1] - 1

    window = []
    for i, fr in enumerate(frames):
        if i % model.step == 0 and i != 0:
            step(window)
        window.append(fr)
    step(window[-(i % model.step) - model.step - 1:])
    for k in range(done + 1, len(idx)):
        pred[idx[k]] = last
    return pred


def run_cots(u):
    """CoTracker3 online model used strictly causally. The released online mode processes 16-frame windows with a
    stride of 8, so only the last frame of a window is estimated without later frames. Here the model is run as
    eight instances whose windows are shifted by one frame each (instance j sees the initialization frame j extra
    times before the video), and the estimate of frame i is taken from the instance whose window ends at frame i;
    frames 1-7 come from seven further instances that only process their first window. Every estimate therefore
    uses the frames up to i and nothing later. (Run here one instance after the other; the result is the same as
    running them side by side.)"""
    import torch
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external", "co-tracker")
    if root not in sys.path:
        sys.path.insert(0, root)
    from cotracker.predictor import CoTrackerOnlinePredictor
    if not hasattr(run_coto, "model"):
        run_coto.model = CoTrackerOnlinePredictor(checkpoint=os.path.join(root, "checkpoints", "scaled_online.pth")).cuda().eval()
    model = run_coto.model
    h, w = model.interp_shape
    idx, frames = [], []
    for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
        if not frames:
            H, W = im.shape[:2]
        idx.append(fi)
        frames.append(torch.from_numpy(cv2.cvtColor(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)).permute(2, 0, 1))
    sx, sy = (w - 1) / (W - 1), (h - 1) / (H - 1)
    x, y, bw, bh = (float(v) for v in u["init_box"])
    q = torch.tensor([[0.0, (x + a * bw) * sx, (y + b * bh) * sy] for b in np.linspace(0.1, 0.9, 5) for a in np.linspace(0.1, 0.9, 5)], dtype=torch.float32)[None].cuda()
    q0 = q[0, :, 1:].cpu().numpy()
    disp, S = {}, model.step
    for j in range(2 * S - 1):
        padded = [frames[0]] * j + frames
        first = True
        for c in range(S, len(padded) + 1, S):
            chunk = torch.stack(padded[max(0, c - 2 * S):c])[None].float().cuda()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                tracks, vis = model(chunk, is_first_step=first, queries=q, add_support_grid=True)
            first = False
            if tracks is None:
                continue
            i = c - 1 - j                       # original index of the last frame of this window
            if i >= 1 and i not in disp:
                p, v = tracks[0, -1].float().cpu().numpy(), vis[0, -1].cpu().numpy().astype(bool)
                disp[i] = np.median(p[v] - q0[v], axis=0) if v.sum() >= 3 else None
            if j >= S:                          # the extra instances only provide frames 1-7
                break
    last, pred = (x, y, bw, bh), {}
    for i in range(1, len(idx)):
        d = disp.get(i)
        if d is not None:
            last = clip_box((x + d[0] / sx, y + d[1] / sy, bw, bh), W, H)
        pred[idx[i]] = last
    return pred


ENGINES = {"lk": lambda: LK(False), "lks": lambda: LK(True), "raft": lambda: Raft(False), "raft0": lambda: Raft(True),
           "cotu": lambda: CoT("u"), "cotr": lambda: CoT("r")}


def main(unit_set, names):
    every = "--all" in names        # reference trackers are run on every unit, engines on the patches only
    names = [n for n in names if n != "--all"]
    units = [u for u in get_units(unit_set) if every or u.get("kind") == "patch"]
    for name in names:
        path = os.path.join(RESULTS, f"patch_{name}_{unit_set}.json")
        out = json.load(open(path)) if os.path.isfile(path) else {}
        for u in units:
            if u["seq"] in out:
                continue
            last, pred, n = tuple(float(v) for v in u["init_box"]), {}, 0
            t0 = time.perf_counter()
            if name in ("coto", "cotos", "cots"):
                pred = run_cots(u) if name == "cots" else run_coto(u, scale=name == "cotos")
                n = len(pred)
            else:
                eng = ENGINES[name]()
                for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
                    if fi == u["init_frame"]:
                        eng.init(im, last)
                        continue
                    b = eng.update(im)
                    if b is not None:
                        last = tuple(float(v) for v in b)
                    pred[fi] = last
                    n += 1
            vals = [iou(pred.get(f, (0, 0, 0, 0)), u["gt"][f]) for f in u["eval_frames"]]
            out[u["seq"]] = {"iou": float(np.mean(vals)), "per_frame_iou": vals, "sec_per_frame": (time.perf_counter() - t0) / max(1, n),
                             "pred": {str(k): [float(x) for x in v] for k, v in pred.items()}}
            json.dump(out, open(path, "w"))
        print(f"{unit_set} {name:6s} mean {np.mean([out[u['seq']]['iou'] for u in units]):.3f} | "
              + " ".join(f"{out[u['seq']]['iou']:.2f}" for u in units)
              + f" | {np.mean([out[u['seq']]['sec_per_frame'] for u in units]):.3f} s/frame", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
