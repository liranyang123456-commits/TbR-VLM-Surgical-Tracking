"""Revision v2 trackers.

SearchRegionTracker: the VLM detects the target in a square search region centred on its last
accepted detection (side = scale x the longer box side, resized so that its longer side is `side`
pixels, a multiple of 28), which gives small targets more visual tokens and restricts same-type
distractors. If the region yields no valid detection, the full frame is used (recovery). TbR
adaptation renders the views from the initialization search region (plus the unaugmented full
frame). Post-processing (EMA, gating) is applied afterwards to the raw trajectory, so that it can
be evaluated from the stored raw detections; the search region itself follows the raw detections.

HybridTracker: SAM 2.1 propagates the target mask; when SAM 2.1 reports a loss (empty mask or
negative object score, optionally an area collapse), the adapted VLM re-detects the target in the
search region (full frame as fallback) and SAM 2.1 is re-initialized at that frame with the
initialization box kept as a second conditioning frame. Optionally the VLM also checks the SAM 2.1
box every `check_every` frames.

All design choices were made on the development units (SurgT validation split; EndoVis videos
7-8, frames 0-224, with an adapter trained on videos 1-6) and then frozen.
"""
import math
import os
import shutil
import tempfile
import time
import zlib

import cv2
import numpy as np
import torch

import vlmtrack as vt
from common import iou

SAM2_REPO = os.environ.get("SAM2_REPO", r"D:\MIS_Pose_Track_Re3D\sam2_repo")
SAM2_CKPT = os.path.join(SAM2_REPO, "checkpoints", "sam2.1_hiera_tiny.pt")


# ----------------------------------------------------------------------------- search region
def _round28(v):
    return max(28, int(round(v / 28.0)) * 28)


def search_crop(img, box, scale, side, min_crop=224):
    """Square window of side max(scale*max(w,h), min_crop) centred on `box`, clipped to the frame,
    resized so that its longer side is `side` (shorter side rounded to a multiple of 28).
    Returns (crop, (x0, y0, sx, sy)) or None when the window covers (almost) the whole frame."""
    H, W = img.shape[:2]
    x, y, w, h = box
    s = max(scale * max(w, h), min_crop)
    if s >= 0.9 * max(W, H):
        if side <= max(W, H):
            return None
        x0, y0, x1, y1 = 0, 0, W, H      # whole frame, upsampled to `side`
    else:
        cx, cy = x + w / 2.0, y + h / 2.0
        x0 = int(round(min(max(0.0, cx - s / 2.0), max(0.0, W - s))))
        y0 = int(round(min(max(0.0, cy - s / 2.0), max(0.0, H - s))))
        x1, y1 = int(min(W, x0 + s)), int(min(H, y0 + s))
    crop = img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if cw >= ch:
        ow, oh = side, _round28(side * ch / cw)
    else:
        oh, ow = side, _round28(side * cw / ch)
    out = cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_CUBIC if ow > cw else cv2.INTER_AREA)
    return out, (x0, y0, ow / cw, oh / ch)


def to_crop_box(box, m):
    x0, y0, sx, sy = m
    x, y, w, h = box
    return ((x - x0) * sx, (y - y0) * sy, w * sx, h * sy)


def from_crop_box(box, m):
    x0, y0, sx, sy = m
    x, y, w, h = box
    return (x / sx + x0, y / sy + y0, w / sx, h / sy)


def plausible(box, ref, lo=0.2, hi=5.0, W=None, H=None):
    if box is None or box[2] < 5 or box[3] < 5:
        return False
    if W is not None and (box[0] + box[2] <= 0 or box[1] + box[3] <= 0 or box[0] >= W or box[1] >= H):
        return False
    r = (box[2] * box[3]) / max(1e-6, ref[2] * ref[3])
    return lo <= r <= hi


def make_views_sr(img, box, mode, K, seed, scale, side, translate=0.15):
    """TbR (or ablation) views for the search-region tracker: the unaugmented initialization
    search region, the unaugmented full frame, and K-2 rendered views of the search region."""
    sc = search_crop(img, box, scale, side) if scale else None
    if sc is None:
        return vt.make_views(img, box, mode, K, seed, translate=translate)
    crop, m = sc
    cb = to_crop_box(box, m)
    views = vt.make_views(crop, cb, mode, K - 1, seed, translate=translate)   # first view: unaugmented crop
    return [views[0], (img, tuple(box))] + views[1:]


class SearchRegionTracker:
    def __init__(self, model, proc, domain, prompt, scale=4.0, side=448, zeroshot=False, prefix=vt.ANSWER_PREFIX):
        self.model, self.proc, self.domain, self.prompt = model, proc, domain, prompt
        self.scale, self.side, self.zeroshot, self.prefix = scale, side, zeroshot, prefix

    def _detect(self, img):
        kw = dict(prompt=self.prompt, prefix=self.prefix, max_new_tokens=24 if self.prefix else 48)
        if self.zeroshot:
            with self.model.disable_adapter():
                boxes, _, _ = vt.detect(self.model, self.proc, [img], self.domain, **kw)
        else:
            boxes, _, _ = vt.detect(self.model, self.proc, [img], self.domain, **kw)
        return boxes[0]

    def detect_around(self, img, ref):
        """(box or None, mode) with mode in {crop, full, none}."""
        H, W = img.shape[:2]
        sc = search_crop(img, ref, self.scale, self.side) if self.scale else None
        if sc is not None:
            crop, m = sc
            b = self._detect(crop)
            if b is not None:
                b = from_crop_box(b, m)
                if plausible(b, ref, W=W, H=H):
                    return b, "crop"
        b = self._detect(img)
        if plausible(b, ref, 0.1, 10.0, W=W, H=H):
            return b, "full"
        return None, "none"

    def track(self, unit):
        raw, modes = {}, {}
        ref = tuple(float(v) for v in unit["init_box"])
        t0, n, size = time.time(), 0, None
        for fi, im in unit["source"].frames(unit["init_frame"], unit["last_frame"]):
            if size is None:
                size = (im.shape[1], im.shape[0])
            if fi == unit["init_frame"]:
                continue
            b, mode = self.detect_around(im, ref)
            raw[fi], modes[fi] = b, mode
            n += 1
            if b is not None:
                ref = b
        torch.cuda.synchronize()
        return raw, modes, size, time.time() - t0, n


def hold_last(raw, init_box):
    """Raw trajectory: the last valid detection is kept on frames without one."""
    prev, out = tuple(float(v) for v in init_box), {}
    for f in sorted(raw):
        if raw[f] is not None:
            prev = tuple(raw[f])
        out[f] = prev
    return out


# ----------------------------------------------------------------------------- hybrid
_SAM2 = {}
SAM2_MODELS = {"t": ("sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"), "s": ("sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
               "b": ("sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"), "l": ("sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt")}


def sam2_predictor(size="t"):
    """SAM 2.1 video predictor of the given Hiera size (t: tiny, b: base-plus, l: large); one instance each."""
    if size not in _SAM2:
        from sam2.build_sam import build_sam2_video_predictor
        cfg, ckpt = SAM2_MODELS[size]
        cwd = os.getcwd()
        os.chdir(SAM2_REPO)
        try:
            _SAM2[size] = build_sam2_video_predictor("configs/sam2.1/" + cfg, os.path.join(SAM2_REPO, "checkpoints", ckpt), device="cuda")
        finally:
            os.chdir(cwd)
    return _SAM2[size]


def mask_box(m):
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1))


class LazyWindow:
    """Frames of a search window that follows the target, served lazily to the SAM 2.1 video
    predictor in place of its preloaded video tensor. The window of frame k is a rectangle
    (x0, y0, w, h) inside the frame, set by the tracker from the output of frame k-1; it is
    resized to the predictor's input size and normalized like SAM 2.1's loader. Masks and
    prompts are expressed in a fixed S0 x S0 window coordinate system."""
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __init__(self, tmp, n, W, H, image_size=1024):
        self.tmp, self.n, self.W, self.H, self.image_size = tmp, n, W, H, image_size
        self.S0 = image_size
        self.win = {}
        self.cache = {}

    def set_window(self, k, cx, cy, side):
        w, h = int(min(side, self.W)), int(min(side, self.H))
        x0 = int(round(min(max(0.0, cx - w / 2.0), self.W - w)))
        y0 = int(round(min(max(0.0, cy - h / 2.0), self.H - h)))
        self.win[k] = (x0, y0, w, h)

    def get(self, k):
        return self.win.get(k, self.win[max(self.win)])

    def to_win(self, b, k):
        x0, y0, w, h = self.get(k)
        return ((b[0] - x0) * self.S0 / w, (b[1] - y0) * self.S0 / h, b[2] * self.S0 / w, b[3] * self.S0 / h)

    def from_win(self, b, k):
        if b is None:
            return None
        x0, y0, w, h = self.get(k)
        return (x0 + b[0] * w / self.S0, y0 + b[1] * h / self.S0, b[2] * w / self.S0, b[3] * h / self.S0)

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        if k in self.cache:
            return self.cache[k]
        im = cv2.imread(os.path.join(self.tmp, f"{k:05d}.jpg"))
        x0, y0, w, h = self.get(k)
        crop = im[y0:y0 + h, x0:x0 + w]
        crop = cv2.resize(crop, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
        t = (t - self.MEAN) / self.STD
        self.cache = {k: t}   # only the current frame is kept
        return t

class LazyFrames:
    """Every frame of a sequence served lazily to the SAM 2.1 video predictor, preprocessed exactly as its
    JPEG loader does (resize to the model input, scale to [0, 1], normalize). Used for long sequences, whose
    decoded frames would not fit in memory; the predictions are those of the eager loader."""
    MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __init__(self, tmp, n, image_size=1024):
        from sam2.utils.misc import _load_img_as_tensor
        self._load, self.tmp, self.n, self.image_size = _load_img_as_tensor, tmp, n, image_size
        self.cache = {}

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        if k not in self.cache:
            img, _, _ = self._load(os.path.join(self.tmp, f"{k:05d}.jpg"), self.image_size)
            self.cache = {k: (img.float() - self.MEAN) / self.STD}   # only the current frame is kept
        return self.cache[k]


_DEFAULT_CV_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".venv_cv", "Scripts", "python.exe")
CV_PY = os.environ.get("CV_PY", _DEFAULT_CV_PY)


class CsrtWorker:
    """CSRT in a .venv_cv subprocess (see csrt_worker.py)."""
    def __init__(self):
        import subprocess
        self.p = subprocess.Popen([CV_PY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrt_worker.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)

    def _call(self, req):
        import json
        self.p.stdin.write(json.dumps(req) + "\n"); self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())["box"]

    def init(self, d, k, box, ext=".jpg"):
        return self._call({"cmd": "init", "dir": d, "k": k, "box": [float(v) for v in box], "ext": ext})

    def update(self, k):
        b = self._call({"cmd": "update", "k": k})
        return tuple(b) if b else None

    def close(self):
        try:
            self._call({"cmd": "quit"})
        except Exception:
            pass
        self.p.kill()


class HybridTracker:
    def __init__(self, vlm: SearchRegionTracker, lost_rule="A", check_every=0, confirm=False, engine="sam2",
                 reprompt_after=0, wscale=None, grow=False, vlm_first=False, reinit_mode="reset",
                 fixed_size="off", patch_thr=0.5, patch="off", patch_rel=0.15, domain=None,
                 full_restart=False, collapse=0.15, unconf_patience=10, sam2_size="t", min_win=0, lazy_full=False,
                 engine_src=None, engine_src2=None, arbiter=None):
        """patch: 'off' | 'auto' | 'on'. In auto mode a tissue target whose longer side is below
        `patch_rel` of the frame's longer side is treated as a texture patch and tracked by the
        template tracker (CSRT) alone; objects (instruments, large tissue regions) are tracked by
        SAM 2.1 with the fallbacks below. The rule and its threshold were fixed on the development
        sets (SurgT validation targets are at most 10.5% of the frame, IV2 and EndoVis targets at
        least 20.5%)."""
        """engine: 'sam2' (mask propagation), 'csrt' (template tracking) or 'fused' (SAM 2.1 when it
        is confident about the object, CSRT otherwise; CSRT is re-initialized from every confident
        SAM 2.1 box). check_every > 0: the VLM also verifies the engine's box every `check_every`
        frames and re-anchors when they do not overlap; with `confirm`, a disagreement must be
        repeated on the next frame with a consistent VLM box before re-anchoring."""
        self.vlm, self.lost_rule, self.check_every, self.confirm = vlm, lost_rule, check_every, confirm
        self.engine, self.collapse, self.unconf_patience = engine, collapse, unconf_patience
        self.reprompt_after, self.wscale = reprompt_after, wscale
        self.grow, self.vlm_first, self.reinit_mode = grow, vlm_first, reinit_mode
        self.fixed_size, self.patch_thr = fixed_size, patch_thr
        self.patch, self.patch_rel, self.domain = patch, patch_rel, domain
        self.full_restart = full_restart   # after 15 unconfident frames in the window: restart SAM 2.1 in full-frame mode from frame 0
        self.sam2_size = sam2_size         # Hiera size of the SAM 2.1 engine: t (tiny), b (base-plus) or l (large)
        self.min_win = min_win             # minimum side of the search window in pixels (0: none); limits the upsampling of small windows
        self.lazy_full = lazy_full         # full-frame mode with lazily loaded frames (long sequences)
        self.engine_src = engine_src       # cycle 4: stored outputs of another object engine (run_engine_conf.py)
        self.engine_src2 = engine_src2     # cycle 5: stored outputs of a second object engine (SAMURAI)
        self.arbiter = arbiter             # cycle 5: 'vlm' or 'score', decides between the engines when they disagree

    def _score(self, state, k):
        out = state["output_dict_per_obj"][0]["non_cond_frame_outputs"].get(k)
        if out is not None and out.get("object_score_logits") is not None:
            return float(out["object_score_logits"].reshape(-1)[0])
        return None

    def _lost(self, state, k, box, area, hist):
        if box is None:
            return True
        s = self._score(state, k)
        if s is not None and s < 0:
            return True
        if self.lost_rule == "B" and len(hist) >= 5 and area < self.collapse * float(np.median(hist[-15:])):
            return True
        return False

    def _confident(self, state, k, box, area, hist):
        """SAM 2.1 confidence for the fused engine: positive object score and a stable mask area."""
        if box is None:
            return False
        s = self._score(state, k)
        if s is not None and s < 0:
            return False
        if len(hist) >= 5:
            med = float(np.median(hist[-15:]))
            if not (0.5 * med <= area <= 2.0 * med):
                return False
        return True

    def is_patch(self, unit, W, H):
        if self.patch == "on":
            return True
        if self.patch == "given":          # kind of target given at initialization
            return unit.get("kind") == "patch"
        if self.patch != "auto":
            return False
        dom = self.domain or getattr(self.vlm, "domain", None) or unit.get("domain")
        return dom == "tissue" and max(unit["init_box"][2], unit["init_box"][3]) < self.patch_rel * max(W, H)

    def track(self, unit):
        if self.engine == "csrt":
            return self._track_csrt(unit)
        if self.patch != "off":
            im0 = next(iter(unit["source"].frames(unit["init_frame"], unit["init_frame"])))[1]
            if self.is_patch(unit, im0.shape[1], im0.shape[0]):
                preds, modes, size, sec, info = self._track_csrt(unit)
                info["patch_mode"] = True
                return preds, modes, size, sec, info
        if self.engine_src and self.engine_src2:
            return self._track_duo(unit)
        if self.engine_src:
            return self._track_precomputed(unit)
        return self._track_sam(unit)

    def _track_csrt(self, unit):
        # lossless frames: the patch engine must see the same pixels as the CSRT baseline (JPEG is only
        # needed by the SAM 2.1 video predictor)
        tmp = tempfile.mkdtemp(prefix="hyb_")
        idx = []
        for fi, im in unit["source"].frames(unit["init_frame"], unit["last_frame"]):
            cv2.imwrite(os.path.join(tmp, f"{len(idx):05d}.png"), im)
            idx.append(fi)
        H, W = im.shape[:2]
        b0 = tuple(float(v) for v in unit["init_box"])
        w = CsrtWorker()
        w.init(tmp, 0, b0, ext=".png")
        preds, modes = {}, {}
        n_vlm, n_reanchor, t_vlm, last, pending = 0, 0, 0.0, b0, None
        t0 = time.perf_counter()
        for k in range(1, len(idx)):
            box = w.update(k)
            lost = box is None
            check = (not lost) and self.check_every and (k % self.check_every == 0 or pending is not None)
            if (lost or check) and self.vlm is not None:
                tv = time.perf_counter()
                det, mode = self.vlm.detect_around(cv2.imread(os.path.join(tmp, f"{k:05d}.png")), last)
                t_vlm += time.perf_counter() - tv
                n_vlm += 1
                if lost:
                    reanchor, pending = det is not None, None
                else:
                    disagree = det is not None and iou(det, box) < 0.1
                    if pending is not None:
                        reanchor, pending = disagree and iou(det, pending) > 0.5, None
                    elif disagree and self.confirm:
                        pending, reanchor = det, False
                    else:
                        reanchor = disagree
                if reanchor:
                    w.init(tmp, k, det)
                    box, modes[idx[k]] = det, "reanchor_" + mode
                    n_reanchor += 1
            if box is not None:
                last = box
                modes.setdefault(idx[k], "csrt")
            else:
                modes[idx[k]] = "hold"
            preds[idx[k]] = last
        w.close()
        sec = (time.perf_counter() - t0) / max(1, len(idx) - 1)
        shutil.rmtree(tmp, ignore_errors=True)
        return preds, modes, (W, H), sec, {"n_vlm_calls": n_vlm, "n_reanchor": n_reanchor, "vlm_seconds": t_vlm,
                                           "patch_mode": False, "engine": "csrt"}

    _engine_files = {}

    def _track_precomputed(self, unit):
        """Object mode with another engine (design cycle 4: SAMURAI or DAM4SAM), whose per-frame mask box and object
        score were stored by run_engine_conf.py. The engine receives no feedback from the VLM, so the rule of the
        full-frame branch of _track_sam (confident: a mask and a non-negative object score; otherwise the VLM on the
        first ten unconfident frames and every fifth one after, the last box when it returns none) applied to the
        stored outputs gives the boxes of running both together."""
        if self.engine_src not in HybridTracker._engine_files:
            import json
            HybridTracker._engine_files[self.engine_src] = json.load(open(self.engine_src))
        rec = HybridTracker._engine_files[self.engine_src][unit["seq"]]
        tmp = tempfile.mkdtemp(prefix="hyb_")
        idx = []
        for fi, im in unit["source"].frames(unit["init_frame"], unit["last_frame"]):
            cv2.imwrite(os.path.join(tmp, f"{len(idx):05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            idx.append(fi)
        if idx != rec["idx"]:
            raise RuntimeError(f"{unit['seq']}: frames differ from the stored engine run")
        H, W = im.shape[:2]
        last, lost_run = tuple(float(v) for v in unit["init_box"]), 0
        preds, modes, n_vlm, t_vlm = {}, {}, 0, 0.0
        t0 = time.perf_counter()
        for k in range(1, len(idx)):
            b, s = rec["box"].get(str(idx[k])), rec["score"].get(str(idx[k]))
            out, mode = None, "hold"
            if b is not None and not (s is not None and s < 0):
                out, mode, lost_run = tuple(b), "sam2", 0
            else:
                lost_run += 1
                if self.vlm is not None and (lost_run <= 10 or lost_run % 5 == 0):
                    tv = time.perf_counter()
                    with torch.inference_mode(False), torch.autocast("cuda", enabled=False):
                        det, dm = self.vlm.detect_around(cv2.imread(os.path.join(tmp, f"{k:05d}.jpg")), last)
                    t_vlm += time.perf_counter() - tv
                    n_vlm += 1
                    if det is not None:
                        out, mode = det, "vlm_" + dm
            if out is not None:
                last = out
            modes[idx[k]] = mode
            preds[idx[k]] = last
        sec = rec["sec_per_frame"] + (time.perf_counter() - t0) / max(1, len(idx) - 1)
        shutil.rmtree(tmp, ignore_errors=True)
        return preds, modes, (W, H), sec, {"n_vlm_calls": n_vlm, "n_reanchor": 0, "vlm_seconds": t_vlm, "patch_mode": False,
                                           "engine": os.path.basename(self.engine_src)}

    DUO_AGREE = 0.5     # the engines agree when their boxes overlap by at least this IoU (fixed, not tuned)
    DUO_MATCH = 0.1     # the VLM box supports an engine when it overlaps its box by at least this IoU (as in the check rule)

    def _track_duo(self, unit):
        """Object mode with two engines (design cycle 5): DAM4SAM (primary) and SAMURAI, both run alone from the
        initialization box and stored by run_engine_conf.py; neither receives feedback, so applying the rule to the
        stored outputs gives the boxes of running them together. Per frame:
          both confident and IoU >= DUO_AGREE: the primary box;
          both confident, IoU < DUO_AGREE (disagreement): the box of the engine that is followed. The arbiter decides
            which one: 'vlm' - the adapted VLM detects the target around the last output on the first ten frames of
            a disagreement and on every fifth one after, and the engine whose box overlaps the detection more is
            followed (no change when the detection overlaps neither or is missing); 'score' - the engine with the
            higher object score;
          one confident: its box;
          none confident: VLM re-detection with the schedule of the cycle-4 tracker, the last box when it returns none."""
        import json
        recs = []
        for p in (self.engine_src, self.engine_src2):
            if p not in HybridTracker._engine_files:
                HybridTracker._engine_files[p] = json.load(open(p))
            recs.append(HybridTracker._engine_files[p][unit["seq"]])
        tmp = tempfile.mkdtemp(prefix="hyb_")
        idx = []
        for fi, im in unit["source"].frames(unit["init_frame"], unit["last_frame"]):
            cv2.imwrite(os.path.join(tmp, f"{len(idx):05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            idx.append(fi)
        if idx != recs[0]["idx"] or idx != recs[1]["idx"]:
            raise RuntimeError(f"{unit['seq']}: frames differ from the stored engine runs")
        H, W = im.shape[:2]

        def conf(rec, f):
            b, s = rec["box"].get(str(f)), rec["score"].get(str(f))
            return (tuple(b) if b is not None and not (s is not None and s < 0) else None), (s if s is not None else 0.0)

        def ask(k, ref):
            with torch.inference_mode(False), torch.autocast("cuda", enabled=False):
                return self.vlm.detect_around(cv2.imread(os.path.join(tmp, f"{k:05d}.jpg")), ref)

        last, follow, dis_run, lost_run = tuple(float(v) for v in unit["init_box"]), 0, 0, 0
        preds, modes, n_vlm, n_arb, t_vlm = {}, {}, 0, 0, 0.0
        t0 = time.perf_counter()
        for k in range(1, len(idx)):
            (b0, s0), (b1, s1) = conf(recs[0], idx[k]), conf(recs[1], idx[k])
            out, mode = None, "hold"
            if b0 is not None and b1 is not None:
                lost_run = 0
                if iou(b0, b1) >= self.DUO_AGREE:
                    out, mode, follow, dis_run = b0, "agree", 0, 0
                else:
                    dis_run += 1
                    if self.arbiter == "score":
                        follow = 1 if s1 > s0 else 0
                    elif self.vlm is not None and (dis_run <= 10 or dis_run % 5 == 0):
                        tv = time.perf_counter()
                        det, _ = ask(k, last)
                        t_vlm += time.perf_counter() - tv
                        n_vlm += 1
                        n_arb += 1
                        if det is not None:
                            i0, i1 = iou(b0, det), iou(b1, det)
                            if max(i0, i1) >= self.DUO_MATCH:
                                follow = 0 if i0 >= i1 else 1
                    out, mode = (b0, "arb_dam4sam") if follow == 0 else (b1, "arb_samurai")
            elif b0 is not None or b1 is not None:
                lost_run, dis_run = 0, 0
                out, mode, follow = (b0, "only_dam4sam", 0) if b0 is not None else (b1, "only_samurai", 1)
            else:
                lost_run += 1
                dis_run = 0
                if self.vlm is not None and (lost_run <= 10 or lost_run % 5 == 0):
                    tv = time.perf_counter()
                    det, dm = ask(k, last)
                    t_vlm += time.perf_counter() - tv
                    n_vlm += 1
                    if det is not None:
                        out, mode = det, "vlm_" + dm
            if out is not None:
                last = out
            modes[idx[k]] = mode
            preds[idx[k]] = last
        sec = recs[0]["sec_per_frame"] + recs[1]["sec_per_frame"] + (time.perf_counter() - t0) / max(1, len(idx) - 1)
        shutil.rmtree(tmp, ignore_errors=True)
        return preds, modes, (W, H), sec, {"n_vlm_calls": n_vlm, "n_arbitrations": n_arb, "n_reanchor": 0, "vlm_seconds": t_vlm,
                                           "patch_mode": False, "engine": "dam4sam+samurai", "arbiter": self.arbiter}

    def _track_sam(self, unit):
        """SAM 2.1 propagation, optionally inside a search window that follows the target (side =
        wscale x the longer side of the initialization box; the window is resized to the model's
        1024x1024 input, which gives small targets more resolution). Frames on which SAM 2.1 is not
        confident are filled by the fallback engines (VLM re-detection and/or CSRT, in the order
        given by `vlm_first`); with `grow`, the window doubles every 5 unconfident frames up to the
        full frame so that SAM 2.1 can recover by itself. SAM 2.1 is re-initialized with b0 and a
        VLM box only after `reprompt_after` consecutive unconfident frames with two consistent VLM
        detections (`reinit_mode`: 'reset' the memory or 'add' the prompt to the existing memory).
        Patch mode (`fixed_size`): when the target is a texture patch rather than an object, which
        is decided on the initialization frame (SAM 2.1's mask for b0 overlaps b0 by less than
        `patch_thr`), every output box has the size of b0 and only its centre is tracked."""
        pred = sam2_predictor(self.sam2_size)
        tmp = tempfile.mkdtemp(prefix="hyb_")
        idx = []
        for fi, im in unit["source"].frames(unit["init_frame"], unit["last_frame"]):
            cv2.imwrite(os.path.join(tmp, f"{len(idx):05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            idx.append(fi)
        H, W = im.shape[:2]
        b0 = tuple(float(v) for v in unit["init_box"])
        base_side = max(self.wscale * max(b0[2], b0[3]), 224, self.min_win) if self.wscale else None
        win = base_side is not None and base_side < 0.9 * max(W, H)
        lazy = LazyWindow(tmp, len(idx), W, H) if win else None
        cur_side = base_side
        preds, modes, areas = {}, {}, []
        n_vlm, n_reanchor, t_vlm = 0, 0, 0.0
        csrt = CsrtWorker() if self.engine in ("fused", "csrt_sam") else None
        if csrt:
            csrt.init(tmp, 0, b0)
        patch = self.fixed_size == "on"
        restarted_full = False
        t0 = time.perf_counter()

        def frame(k):
            return cv2.imread(os.path.join(tmp, f"{k:05d}.jpg"))

        def fixed(b):
            """Box of the initialization size centred on the centre of b (patch mode)."""
            if b is None or not patch:
                return b
            return (b[0] + b[2] / 2.0 - b0[2] / 2.0, b[1] + b[3] / 2.0 - b0[3] / 2.0, b0[2], b0[3])

        def to_win(b, k):
            return lazy.to_win(b, k) if win else b

        def from_win(b, k):
            return lazy.from_win(b, k) if win else b

        def set_next(k, b, side):
            if win and k < len(idx):
                lazy.set_window(k, b[0] + b[2] / 2.0, b[1] + b[3] / 2.0, side)

        def xyxy(b):
            return np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]], np.float32)

        def query(k, ref):
            nonlocal n_vlm, t_vlm
            with torch.inference_mode(False), torch.autocast("cuda", enabled=False):
                tv = time.perf_counter()
                det, mode = self.vlm.detect_around(frame(k), ref)
                t_vlm += time.perf_counter() - tv
            n_vlm += 1
            return det, mode

        def add_box(k, b):
            return pred.add_new_points_or_box(state, frame_idx=k, obj_id=1, box=xyxy(to_win(b, k)))

        def reinit(k, det):
            nonlocal n_reanchor
            if self.reinit_mode == "reset":
                pred.reset_state(state)
                add_box(0, b0)
            add_box(k, det)
            n_reanchor += 1
            if csrt:
                csrt.init(tmp, k, det)
            return det

        def full_state():
            """Full-frame inference state; with `lazy_full` the frames are loaded on demand (same preprocessing)."""
            if not self.lazy_full:
                return pred.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
            dummy = os.path.join(tmp, "dummy")
            os.makedirs(dummy, exist_ok=True)
            shutil.copy(os.path.join(tmp, "00000.jpg"), os.path.join(dummy, "00000.jpg"))
            st = pred.init_state(video_path=dummy, offload_video_to_cpu=True, offload_state_to_cpu=True)
            st["images"], st["num_frames"] = LazyFrames(tmp, len(idx), pred.image_size), len(idx)
            st["cached_features"] = {}
            return st

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if win:
                dummy = os.path.join(tmp, "dummy")
                os.makedirs(dummy, exist_ok=True)
                shutil.copy(os.path.join(tmp, "00000.jpg"), os.path.join(dummy, "00000.jpg"))
                state = pred.init_state(video_path=dummy, offload_video_to_cpu=True, offload_state_to_cpu=True)
                state["images"], state["num_frames"] = lazy, len(idx)
                state["video_height"] = state["video_width"] = lazy.S0
                state["cached_features"] = {}
                set_next(0, b0, cur_side)
            else:
                state = full_state()
            _, _, lg0 = add_box(0, b0)
            m0 = (lg0[0, 0] > 0).cpu().numpy()
            mb0 = from_win(mask_box(m0), 0)
            iou0 = iou(mb0, b0) if mb0 else 0.0
            if self.fixed_size == "auto":
                patch = iou0 < self.patch_thr
            last, start, pending = b0, 1, None
            lost_run, vlm_hist = 0, []
            set_next(1, b0, cur_side)
            while start < len(idx):
                restarted = False
                for k, _, logits in pred.propagate_in_video(state, start_frame_idx=start):
                    if k < start:
                        continue
                    m = (logits[0, 0] > 0).cpu().numpy()
                    sbox, area = from_win(mask_box(m), k), float(m.sum())
                    conf = self._confident(state, k, sbox, area, areas) if self.lost_rule == "B" else not self._lost(state, k, sbox, area, areas)
                    out, mode = None, "hold"
                    if conf:
                        out, mode = fixed(sbox), "sam2"
                        areas.append(area)
                        lost_run, vlm_hist, cur_side = 0, [], base_side
                        if csrt:
                            csrt.init(tmp, k, out)
                        if self.check_every and (k % self.check_every == 0 or pending is not None):
                            det, dm = query(k, last)
                            disagree = det is not None and iou(det, sbox) < 0.1
                            if pending is not None:
                                reanchor, pending = disagree and iou(det, pending) > 0.5, None
                            elif disagree and self.confirm:
                                pending, reanchor = det, False
                            else:
                                reanchor = disagree
                            if reanchor:
                                out, mode = fixed(reinit(k, det)), "reinit_check_" + dm
                    else:
                        lost_run += 1
                        if self.grow and win and lost_run % 5 == 0 and cur_side < max(W, H):
                            cur_side = min(cur_side * 2, max(W, H))
                        ask = self.vlm is not None and (lost_run <= 10 or lost_run % 5 == 0)
                        det = None
                        if ask and (self.vlm_first or csrt is None):
                            det, dm = query(k, last)
                            if det is not None:
                                out, mode = fixed(det), "vlm_" + dm
                                vlm_hist.append((k, det))
                                if csrt:
                                    csrt.init(tmp, k, out)
                        if out is None and csrt:
                            cb = csrt.update(k)
                            if cb is not None:
                                out, mode = fixed(cb), "csrt"
                        if out is None and ask and det is None and not (self.vlm_first or csrt is None):
                            det, dm = query(k, last)
                            if det is not None:
                                out, mode = fixed(det), "vlm_" + dm
                                vlm_hist.append((k, det))
                        elif out is not None and det is None and ask and self.reprompt_after and lost_run % 5 == 0:
                            det, dm = query(k, last)          # VLM evidence for a later re-initialization
                            if det is not None:
                                vlm_hist.append((k, det))
                        if (self.reprompt_after and lost_run >= self.reprompt_after and len(vlm_hist) >= 2
                                and vlm_hist[-1][0] == k and iou(vlm_hist[-1][1], vlm_hist[-2][1]) > 0.5):
                            out, mode = fixed(reinit(k, vlm_hist[-1][1])), "reinit_lost"
                            lost_run, vlm_hist = 0, []
                        elif self.full_restart and win and not restarted_full and lost_run >= 15:
                            # the windowed memory no longer matches: continue as SAM 2.1 would have
                            # tracked the full frame from the start (silent propagation up to k-1)
                            pred.reset_state(state)
                            state = full_state()
                            win, lazy, restarted_full = False, None, True
                            add_box(0, b0)
                            for _k, _, _lg in pred.propagate_in_video(state, start_frame_idx=1, max_frame_num_to_track=max(0, k - 2)):
                                pass
                            mode = mode if out is not None else "hold"
                            modes[idx[k]] = mode + "_restart"
                            preds[idx[k]] = out if out is not None else last
                            if out is not None:
                                last = out
                            start, restarted = k, True
                            lost_run = 0
                            break
                    if out is not None:
                        last = out
                    modes[idx[k]] = mode
                    preds[idx[k]] = last
                    set_next(k + 1, last, cur_side)
                    if mode.startswith("reinit"):
                        start, restarted = k + 1, True
                        break
                if not restarted:
                    break
            pred.reset_state(state)
        if csrt:
            csrt.close()
        sec = (time.perf_counter() - t0) / max(1, len(idx) - 1)
        shutil.rmtree(tmp, ignore_errors=True)
        torch.cuda.empty_cache()
        return preds, modes, (W, H), sec, {"n_vlm_calls": n_vlm, "n_reanchor": n_reanchor, "vlm_seconds": t_vlm,
                                           "window_side": base_side if win else None, "patch_mode": False, "fixed_size": bool(patch),
                                           "init_mask_iou": float(iou0)}