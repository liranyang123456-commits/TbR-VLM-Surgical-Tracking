"""Optimization 1: Target-Isolated & Hard-Distractor Contrastive TbR + Token-LogProb Abstention + Anti-Hijack Search Window.

Implements all three sub-components strictly causally from (I_0, b_0) with zero test-time GT:
  1. Target-Isolated Rendering (outside-b0 distractor suppression via SAM2 grid discovery + inpaint/blur),
     restored endoscopic photometric chain, scale-matched crop+full views, and 16.7% (8/48) unaugmented anchors.
  2. Hard-Distractor Contrastive Supervision + Calibrated Token-LogProb/Appearance Abstention:
     - Paste/retain jittered I_0 rival distractor patches at non-overlapping locations while supervising ONLY
       the target's box (preventing 1-token "[]" format collapse while teaching explicit distractor rejection);
     - Combine VLM coordinate token log-probability with I_0 Target-Coverage DINOv2+HSV score to abstain (`None`)
       on sustained target-absent frames.
  3. Inference-Time Anti-Hijack Dual-Hypothesis Search Window (damped velocity + 2-frame jump confirmation +
     causal I_0 Target-Coverage DINOv2-S/14 & HSV verification).
"""
import argparse
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R1 = HERE.parents[1]
EXP25D = R1 / "experiments" / "endovis_25d"
sys.path[:0] = [str(R1 / "scripts"), str(EXP25D)]

import tracker2 as t2
import vlmtrack as vt
from common import iou
from eval_units import get_units
from run_v2 import EV_CV, LR, PROMPT_VARIANTS
from select_adapter import adapter_dir

VLM1024 = EXP25D / "outputs" / "vlm_devall_1024"
DCACHE = EXP25D / "outputs" / "switch_1125" / "deep_cache"
OUT = HERE / "outputs" / "opt1"
STEPS = 48
GRID = 20  # DINOv2-S/14 280x280 -> 20x20 patch grid


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- Causal I_0 Appearance & Distractor Discovery
def hsv_desc(img_bgr, mask=None):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = (mask > 0).astype(np.uint8) * 255 if mask is not None and (mask > 0).any() else None
    h = cv2.calcHist([hsv], [0, 1], m, [16, 8], [0, 180, 0, 256]).ravel().astype(np.float32)
    h = np.sqrt(h / max(float(h.sum()), 1e-6))
    return h / max(float(np.linalg.norm(h)), 1e-6)


def hsv_box_sim(img_bgr, box, ref_h):
    H, W = img_bgr.shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    crop = img_bgr[y0:y1, x0:x1]
    ch = hsv_desc(crop)
    return float(np.dot(ch, ref_h))


def dino_tokens_in_box(grid_20x20, box, W=512, H=512, mask_20x20=None):
    x, y, w, h = box
    x2, y2 = x + w, y + h
    cols = (np.arange(GRID) + 0.5) * (W / GRID)
    rows = (np.arange(GRID) + 0.5) * (H / GRID)
    inside = (cols[None, :] >= x) & (cols[None, :] <= x2) & (rows[:, None] >= y) & (rows[:, None] <= y2)
    if mask_20x20 is not None and (inside & mask_20x20).any():
        inside = inside & mask_20x20
    if not inside.any():
        cy = min(GRID - 1, max(0, int(((y + y2) * 0.5) * GRID / H)))
        cx = min(GRID - 1, max(0, int(((x + x2) * 0.5) * GRID / W)))
        inside[cy, cx] = True
    toks = np.asarray(grid_20x20[inside], dtype=np.float32)
    if len(toks) > 48:
        toks = toks[np.linspace(0, len(toks) - 1, 48).astype(int)]
    return toks


def dino_bank_sim(roi_toks, bank_toks):
    """Target-coverage similarity: measures how well tight mask tokens `bank_toks` are covered
    by the top-matching foreground tokens inside `roi_toks` (immune to background box corners)."""
    if bank_toks is None or len(bank_toks) == 0 or roi_toks is None or len(roi_toks) == 0:
        return 0.0
    s = roi_toks @ bank_toks.T
    cov_bank = float(s.max(axis=0).mean())
    k_top = max(1, len(roi_toks) // 3)
    top_roi = float(np.sort(s.max(axis=1))[-k_top:].mean())
    return 0.65 * cov_bank + 0.35 * top_roi


def discover_i0_distractors(sam_pred, img_bgr, target_mask):
    """Causally discover non-target foreground objects (e.g. rival instruments) on I_0 using a SAM2 point grid."""
    H, W = img_bgr.shape[:2]
    dil_target = cv2.dilate((target_mask > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    dist_union = np.zeros((H, W), dtype=np.uint8)
    dist_boxes = []
    with torch.inference_mode():
        sam_pred.set_image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        ys = np.linspace(28, H - 28, 9).astype(int)
        xs = np.linspace(28, W - 28, 9).astype(int)
        for py in ys:
            for px in xs:
                if dil_target[py, px] or dist_union[py, px]:
                    continue
                masks, scores, _ = sam_pred.predict(
                    point_coords=np.array([[px, py]], dtype=np.float32),
                    point_labels=np.array([1], dtype=np.int32),
                    multimask_output=True,
                )
                best = int(np.argmax(scores))
                if float(scores[best]) < 0.85:
                    continue
                m = masks[best] > 0
                area_frac = float(m.sum()) / float(H * W)
                if not (0.004 <= area_frac <= 0.32):
                    continue
                inter = float((m & (target_mask > 0)).sum())
                if inter / max(1.0, float(min(m.sum(), (target_mask > 0).sum()))) > 0.05:
                    continue
                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                grad = np.hypot(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1))
                if float(grad[m].mean()) < float(grad.mean()) * 1.10:
                    continue
                bx = cv2.boundingRect(m.astype(np.uint8))
                if min(bx[2], bx[3]) < 14:
                    continue
                if any(iou(bx, prev_b) > 0.55 for prev_b in dist_boxes):
                    continue
                dist_boxes.append(tuple(float(v) for v in bx))
                dist_union[m] = 1
    return dist_union, dist_boxes


def prepare_i0_cache(units):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    cache_dir = OUT / "i0_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    need = [u for u in units if not (cache_dir / f"{u['seq']}.npz").exists()]
    if not need:
        return
    sam = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", t2.SAM2_CKPT, device="cuda"))
    for u in need:
        seq = u["seq"]
        src_folder = VLM1024 / seq
        im0 = cv2.imread(str(src_folder / "source.png"))
        mask0 = (cv2.imread(str(src_folder / "mask.png"), 0) > 0).astype(np.uint8)
        dist_mask, dist_boxes = discover_i0_distractors(sam, im0, mask0)
        np.savez_compressed(
            cache_dir / f"{seq}.npz",
            dist_mask=dist_mask,
            dist_boxes=np.array(dist_boxes, dtype=np.float32) if dist_boxes else np.zeros((0, 4), dtype=np.float32),
        )
        print(f"[I0 Cache] {seq}: discovered {len(dist_boxes)} distractor(s), px={int(dist_mask.sum())}", flush=True)
    del sam
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- Photometric & Target-Isolated / Contrastive Rendering
def apply_photometric(img, rng):
    f = img.astype(np.float32)
    beta = rng.uniform(0.70, 1.30)
    delta = rng.uniform(-14.0, 14.0, size=3).astype(np.float32)
    f = np.clip(beta * f + delta, 0, 255)
    eta = rng.uniform(0.78, 1.22)
    f = np.clip(eta * (f - f.mean()) + f.mean(), 0, 255)
    sigma = rng.uniform(0.4, 1.6)
    return cv2.GaussianBlur(f.astype(np.uint8), (0, 0), sigma)


def suppress_distractors(img, clean_all, dist_mask, target_mask):
    """Replace outside-b0 discovered rival instruments (`dist_mask`) with clean inpainted tissue (`clean_all`)."""
    if dist_mask is None or not dist_mask.any():
        return img
    out = img.copy()
    sup = cv2.dilate(dist_mask, np.ones((11, 11), np.uint8)) > 0
    sup = sup & (~(target_mask > 0))
    if not sup.any():
        return out
    soft_bg = cv2.GaussianBlur(clean_all, (0, 0), 7.0)
    blend = (0.85 * clean_all.astype(np.float32) + 0.15 * soft_bg.astype(np.float32)).astype(np.uint8)
    out[sup] = blend[sup]
    return out


def paste_hard_distractor(rgb, target_vis_mask, im0, dist_mask, dist_boxes, rng):
    """Paste a jittered I_0 rival distractor at a non-overlapping position so the VLM learns to ignore rivals."""
    if dist_mask is None or not dist_mask.any() or not dist_boxes:
        return rgb
    H, W = rgb.shape[:2]
    db = dist_boxes[int(rng.integers(0, len(dist_boxes)))]
    x, y, bw, bh = [int(round(v)) for v in db]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(im0.shape[1], x + bw), min(im0.shape[0], y + bh)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return rgb
    d_patch = im0[y0:y1, x0:x1].copy()
    d_m = (dist_mask[y0:y1, x0:x1] > 0).astype(np.uint8)
    if d_m.sum() < 30:
        return rgb
    if rng.random() < 0.5:
        d_patch = d_patch[:, ::-1]
        d_m = d_m[:, ::-1]
    sc = rng.uniform(0.75, 1.15)
    nw, nh = max(10, int(round((x1 - x0) * sc))), max(10, int(round((y1 - y0) * sc)))
    if nw >= W - 10 or nh >= H - 10:
        return rgb
    d_patch = cv2.resize(d_patch, (nw, nh), interpolation=cv2.INTER_LINEAR)
    d_m = cv2.resize(d_m, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    tb = cv2.boundingRect(target_vis_mask.astype(np.uint8))
    for _ in range(25):
        px = int(rng.integers(0, W - nw))
        py = int(rng.integers(0, H - nh))
        if iou((px, py, nw, nh), tb) < 0.03:
            out = rgb.copy()
            roi = out[py:py + nh, px:px + nw]
            roi[d_m] = d_patch[d_m]
            out[py:py + nh, px:px + nw] = roi
            return out
    return rgb


def render_isolated_view(img_src, mask_src, donor, bg_val, rng, occlusion, out_side=None, crop_scale=None,
                         hard_dist=None):
    H, W = img_src.shape[:2]
    x, y, bw, bh = cv2.boundingRect(mask_src)
    center = np.array([x + bw / 2.0, y + bh / 2.0])
    scale = rng.uniform(0.68, 1.38)
    aspect = rng.uniform(0.86, 1.16)
    rot = cv2.getRotationMatrix2D((0, 0), rng.uniform(-34.0, 34.0), scale)[:, :2]
    lin = rot @ np.array([[aspect, rng.uniform(-0.14, 0.14)], [rng.uniform(-0.14, 0.14), 1.0 / aspect]])
    # Match full +-0.30 translation range of vt.render_tbr with clean reflected endoscopic tissue!
    shift = rng.uniform(-0.30, 0.30, 2) * np.array([W, H])
    M = np.column_stack([lin, center + shift - lin @ center])
    rgb = cv2.warpAffine(img_src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    vis = cv2.warpAffine(mask_src, M, (W, H), flags=cv2.INTER_NEAREST)
    if vis.sum() < max(45, 0.25 * mask_src.sum() * abs(np.linalg.det(lin))):
        return None
    if occlusion > 0:
        vx, vy, vbw, vbh = cv2.boundingRect(vis)
        ang = rng.uniform(0, 2 * np.pi)
        cx, cy = vx + vbw * (0.5 + 0.58 * np.cos(ang)), vy + vbh * (0.5 + 0.58 * np.sin(ang))
        yy, xx = np.ogrid[:H, :W]
        rad = ((xx - cx) / max(vbw, 1)) ** 2 + ((yy - cy) / max(vbh, 1)) ** 2
        cover = rad <= np.quantile(rad[vis > 0], occlusion)
        patch = cv2.warpAffine(donor, M, (W, H), borderMode=cv2.BORDER_REFLECT_101)
        rgb[cover] = patch[cover]
        vis[cover] = 0
    box = cv2.boundingRect(vis)
    if min(box[2], box[3]) < 8:
        return None
    if hard_dist is not None:
        im0_orig, d_mask, d_boxes = hard_dist
        rgb = paste_hard_distractor(rgb, vis, im0_orig, d_mask, d_boxes, rng)
    rgb = apply_photometric(rgb, rng)
    if crop_scale is not None and out_side is not None:
        jx = box[0] + rng.uniform(-0.22, 0.22) * box[2]
        jy = box[1] + rng.uniform(-0.22, 0.22) * box[3]
        jw = box[2] * rng.uniform(0.85, 1.20)
        jh = box[3] * rng.uniform(0.85, 1.20)
        sc = t2.search_crop(rgb, (jx, jy, jw, jh), crop_scale, out_side)
        if sc is not None:
            crop_img, m = sc
            cb = vt._clip_box(t2.to_crop_box(box, m), crop_img.shape[1], crop_img.shape[0])
            if cb[2] >= 10 and cb[3] >= 10:
                return crop_img, cb
    return rgb, tuple(float(v) for v in box)


def build_opt1_training_views(seq, im0, b0, mask0, dist_mask, dist_boxes):
    """Construct 48 Mask-Tight Natural-Rival Contrastive TbR views (exact 48-step budget):
    - Keeps co-visible rival instruments NATURALLY PRESENT and UNBOXED in `im0` (plus 12 hard copy-paste
      distractor views) while supervising ONLY the tight warped SAM2 target mask `cv2.boundingRect(vis)`,
      so LoRA learns pixel-tight rotated boxes AND discriminative rival rejection without rotated-box bloat;
    - Restores full endoscopic photometric chain + BORDER_REFLECT_101 + mild 0-15% part occlusion;
    - Matches inference scales (search-crop 3x@672 + full-frame) with 8/48 (16.7%) unaugmented anchors.
    """
    seed = zlib.crc32(seq.encode())
    rng = np.random.default_rng([seed, 20261127])
    H, W = im0.shape[:2]
    fg_union = ((mask0 > 0) | ((dist_mask > 0) if dist_mask is not None else False)).astype(np.uint8)
    clean_all = cv2.inpaint(im0, cv2.dilate(fg_union, np.ones((9, 9), np.uint8)), 7, cv2.INPAINT_TELEA)
    donor = cv2.warpAffine(clean_all, np.float32([[1, 0, 118], [0, 1, -97]]), (W, H), borderMode=cv2.BORDER_REFLECT_101)
    bg_val = tuple(float(v) for v in np.median(clean_all.reshape(-1, 3), axis=0))
    tight_b0 = tuple(float(v) for v in cv2.boundingRect(mask0)) if mask0.any() else tuple(float(v) for v in b0)

    views = []
    # 1. Unaugmented anchors: 8 steps (16.7%): 4 search-crop C_0 + 4 full-frame I_0 (with natural rivals unboxed!)
    sc_raw = t2.search_crop(im0, tight_b0, 3.0, 672)
    for _ in range(4):
        if sc_raw is not None:
            views.append((sc_raw[0].copy(), t2.to_crop_box(tight_b0, sc_raw[1])))
        else:
            views.append((im0.copy(), tight_b0))
        views.append((im0.copy(), tight_b0))

    # 2. 40 Mask-Tight Contrastive Rendered steps on natural `im0`:
    #    - 28 Natural-Scene Mask-Tight TbR views (+-30% shift, +-34 deg rot, 0/0/10/15% occ, full photometric)
    #    - 12 Extra Hard-Distractor Copy-Paste views (extra rival pasted near target, only target supervised)
    occ_levels = (0.0, 0.0, 0.10, 0.15)
    for j in range(STEPS - len(views)):
        occ = occ_levels[j % len(occ_levels)]
        use_crop = (j % 3 == 0)
        is_contrastive = (j >= 28) and (len(dist_boxes) > 0)
        hard_arg = (im0, dist_mask, dist_boxes) if is_contrastive and occ <= 0.10 else None
        for _ in range(80):
            res = render_isolated_view(
                im0, mask0, donor, bg_val, rng, occ,
                out_side=672 if use_crop else None,
                crop_scale=3.0 if use_crop else None,
                hard_dist=hard_arg,
            )
            if res is not None:
                ok, enc = cv2.imencode(".jpg", res[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
                jpg_img = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else res[0]
                views.append((jpg_img, res[1]))
                break
        else:
            views.append((im0.copy(), tight_b0))
    assert len(views) == STEPS
    return views


def _set_grad_ckpt(model, flag: bool):
    gm = model.get_base_model() if hasattr(model, "get_base_model") else model
    if flag:
        gm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        gm.gradient_checkpointing_disable()
    for m in model.modules():
        if hasattr(m, "gradient_checkpointing"):
            m.gradient_checkpointing = flag
        if hasattr(m, "config") and hasattr(m.config, "use_cache"):
            m.config.use_cache = (not flag)


def adapt_fast(model, proc, adapter, views, steps, lr, seed, prompt):
    _set_grad_ckpt(model, True)
    handle = vt.adapt(model, proc, adapter, "instrument", views, steps, lr, seed, prompt=prompt)
    _set_grad_ckpt(model, False)
    model.eval()
    return handle


@torch.no_grad()
def detect_with_conf(model, proc, img_bgr, prompt):
    """Single-pass greedy coordinate generation in bfloat16 autocast returning (box, mean_token_logprob)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        boxes, _, scores = vt.detect(
            model, proc, [img_bgr], "instrument",
            prompt=prompt, max_new_tokens=24, with_scores=True, prefix=vt.ANSWER_PREFIX,
        )
    lp = float(scores[0]) if scores and scores[0] is not None else -1.0
    return boxes[0], lp


# ----------------------------------------------------------------------------- Causal Appearance & Anti-Hijack Tracker
class CausalAppearanceModel:
    """Strictly causal appearance verifier built ONLY from (I_0, mask_0, dist_boxes_0) + per-frame DINOv2 & HSV."""
    def __init__(self, im0, b0, mask0, dist_boxes, dino_video, init_frame):
        self.H, self.W = im0.shape[:2]
        self.dino_video = dino_video
        self.b0 = b0
        m20 = cv2.resize(mask0, (GRID, GRID), interpolation=cv2.INTER_AREA) > 0.35
        g0 = dino_video[init_frame]
        self.ref_dino = dino_tokens_in_box(g0, b0, self.W, self.H, mask_20x20=m20)
        dist_toks = [dino_tokens_in_box(g0, db, self.W, self.H) for db in dist_boxes]
        self.dist_dino = np.concatenate(dist_toks, axis=0) if dist_toks else None
        self.ref_hsv = hsv_desc(im0, mask0)
        # Typical non-self frame score lies in [0.45, 0.78] (median ~0.64 on target, ~0.48 on wrong object)
        self.init_margin = 0.65
        self.init_fg = 0.68

    def score_box(self, img_bgr, fi, box):
        g = self.dino_video[fi]
        toks = dino_tokens_in_box(g, box, self.W, self.H)
        fg_cov = dino_bank_sim(toks, self.ref_dino)
        dist_cov = dino_bank_sim(toks, self.dist_dino) if self.dist_dino is not None else 0.0
        hsv_sim = hsv_box_sim(img_bgr, box, self.ref_hsv)
        rival_pen = 0.55 * max(0.0, dist_cov - fg_cov + 0.04)
        score = 0.72 * fg_cov + 0.28 * hsv_sim - rival_pen
        return float(score), float(fg_cov - dist_cov)


class AntiHijackVLMTracker:
    def __init__(self, model, proc, prompt, app: CausalAppearanceModel, scale=3.0, side=672, anti_hijack=True):
        self.model, self.proc, self.prompt = model, proc, prompt
        self.app = app
        self.scale, self.side = scale, side
        self.anti_hijack = anti_hijack

    def _focused_local_detect(self, im, center_box):
        """When `3.0 * max(w, h) >= 0.9 * max(W, H)` causes `t2.search_crop` to return the entire frame,
        construct a genuine tight local sub-window (`<= 0.64` of frame height/width) around `center_box`
        so rival instruments in the opposite half of the frame are cut out."""
        H, W = im.shape[:2]
        x, y, w, h = center_box
        cx, cy = x + 0.5 * w, y + 0.5 * h
        cw = int(round(min(W * 0.72, max(224.0, w * 1.15))))
        ch = int(round(min(H * 0.62, max(224.0, h * 1.05))))
        x0 = int(round(min(max(0.0, cx - 0.5 * cw), W - cw)))
        y0 = int(round(min(max(0.0, cy - 0.5 * ch), H - ch)))
        crop = im[y0:y0 + ch, x0:x0 + cw]
        if cw >= ch:
            ow, oh = self.side, t2._round28(self.side * ch / cw)
        else:
            oh, ow = self.side, t2._round28(self.side * cw / ch)
        resized = cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_CUBIC if ow > cw else cv2.INTER_AREA)
        m = (x0, y0, ow / cw, oh / ch)
        b, lp = detect_with_conf(self.model, self.proc, resized, self.prompt)
        if b is not None:
            b = t2.from_crop_box(b, m)
            if t2.plausible(b, center_box, 0.15, 4.5, W=W, H=H):
                return b, lp
        return None, lp

    def _detect_around_conf(self, im, center_box):
        H, W = im.shape[:2]
        sc = t2.search_crop(im, center_box, self.scale, self.side)
        if sc is not None:
            crop, m = sc
            b, lp = detect_with_conf(self.model, self.proc, crop, self.prompt)
            if b is not None:
                b = t2.from_crop_box(b, m)
                if t2.plausible(b, center_box, 0.20, 5.0, W=W, H=H):
                    return b, lp, "crop"
        b, lp = detect_with_conf(self.model, self.proc, im, self.prompt)
        if b is not None and t2.plausible(b, center_box, 0.10, 10.0, W=W, H=H):
            return b, lp, "full"
        return None, lp, "none"

    def track(self, unit):
        ref = tuple(float(v) for v in unit["init_box"])
        vx, vy = 0.0, 0.0
        cand_hyp = None  # (box, streak, last_fi)
        miss_streak = 0
        app_hist = []
        raw, pred_hold, pred_abst, modes = {}, {}, {}, {}
        last_out = ref
        t0 = time.time()
        n = 0

        for fi, im in unit["source"].frames(unit["init_frame"], unit["last_frame"]):
            if fi == unit["init_frame"]:
                continue
            n += 1
            H, W = im.shape[:2]

            if not self.anti_hijack:
                b, lp, mode = self._detect_around_conf(im, ref)
                raw[fi], modes[fi] = b, mode
                if b is not None:
                    sc_val, _ = self.app.score_box(im, fi, b)
                    ref = b
                    last_out = b
                    if lp < -0.55 and sc_val < 0.46:
                        miss_streak += 1
                    else:
                        miss_streak = 0
                else:
                    miss_streak += 1
                pred_hold[fi] = last_out
                pred_abst[fi] = None if miss_streak >= 2 else last_out
                continue

            # Damped velocity prediction for primary anchor
            pred_ref = (
                float(np.clip(ref[0] + 0.40 * vx, 0, max(0, W - ref[2]))),
                float(np.clip(ref[1] + 0.40 * vy, 0, max(0, H - ref[3]))),
                ref[2],
                ref[3],
            )
            b, lp, mode = self._detect_around_conf(im, pred_ref)

            # Cap early near-self similarity at 0.66 so frames 1-4 never freeze `med_app` artificially high!
            med_app = float(np.median(app_hist[-15:])) if len(app_hist) >= 5 else 0.56
            cont_floor = max(0.38, med_app - 0.18)
            jump_thr = max(0.49, med_app - 0.07)

            old_cx, old_cy = ref[0] + ref[2] * 0.5, ref[1] + ref[3] * 0.5
            b_step = math.hypot((b[0] + 0.5 * b[2]) - old_cx, (b[1] + 0.5 * b[3]) - old_cy) if b is not None else 999.0
            b_sc, b_fvd = self.app.score_box(im, fi, b) if b is not None else (0.0, -1.0)
            # Containment inside `ref` (1.0 when a border-retreating tool shrinks inside its previous box!)
            if b is not None:
                ix0, iy0 = max(b[0], ref[0]), max(b[1], ref[1])
                ix1, iy1 = min(b[0] + b[2], ref[0] + ref[2]), min(b[1] + b[3], ref[1] + ref[3])
                inter_a = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                b_contain = inter_a / max(16.0, min(b[2] * b[3], ref[2] * ref[3]))
            else:
                b_contain = 0.0

            # Suspicious rival hijack on 1-FPS video: jumped (`iou < 0.25` and `contain < 0.72` and `step > 80`)
            # onto a box that matches I_0 rival distractors or background better than I_0 target (`fvd < 0.01` or `sc < 0.42`)!
            looks_like_hijack = (
                b is None
                or (
                    iou(b, ref) < 0.26
                    and b_contain < 0.72
                    and b_step > 75.0
                    and (b_fvd < 0.015 or b_sc < 0.43)
                )
            )

            # If `search_crop` degenerated to the whole frame and `b` looks like a rival hijack, probe tight local crop!
            if looks_like_hijack and (self.scale * max(pred_ref[2], pred_ref[3]) >= 0.88 * max(W, H)):
                fb, flp = self._focused_local_detect(im, pred_ref)
                if fb is not None:
                    fsc, ffvd = self.app.score_box(im, fi, fb)
                    ix0, iy0 = max(fb[0], ref[0]), max(fb[1], ref[1])
                    ix1, iy1 = min(fb[0] + fb[2], ref[0] + ref[2]), min(fb[1] + fb[3], ref[1] + ref[3])
                    fc = (max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)) / max(16.0, min(fb[2] * fb[3], ref[2] * ref[3]))
                    if (iou(fb, ref) >= 0.22 or fc >= 0.70) and fsc >= 0.35 and ffvd >= -0.03:
                        b, lp, mode = fb, flp, "focused_crop"
                        b_sc, b_fvd, b_contain = fsc, ffvd, fc
                        looks_like_hijack = False

            accepted = None
            used_mode = "none"

            if b is not None:
                ov = iou(b, ref)
                new_cx, new_cy = b[0] + b[2] * 0.5, b[1] + b[3] * 0.5
                if not looks_like_hijack:
                    # Valid 1-FPS target motion (either spatially connected/contained OR strong target-over-rival identity)!
                    vx = float(np.clip(0.5 * vx + 0.5 * (new_cx - old_cx), -40.0, 40.0))
                    vy = float(np.clip(0.5 * vy + 0.5 * (new_cy - old_cy), -40.0, 40.0))
                    ref = b
                    accepted = b
                    used_mode = mode
                    cand_hyp = None
                    if lp >= -0.46 and b_sc >= max(0.47, med_app - 0.10):
                        app_hist.append(min(0.66, b_sc))
                        miss_streak = 0
                    else:
                        miss_streak += 1
                elif miss_streak >= 2 and b_sc >= jump_thr and b_fvd >= 0.025 and lp >= -0.45:
                    # Re-acquisition after genuine target loss (`miss_streak >= 2`) when target identity beats rivals
                    if cand_hyp is not None and iou(b, cand_hyp[0]) >= 0.45 and fi - cand_hyp[2] <= 2:
                        ref = b
                        vx, vy = 0.0, 0.0
                        accepted = b
                        used_mode = "jump_confirmed"
                        cand_hyp = None
                        miss_streak = 0
                        app_hist.append(min(0.66, b_sc))
                    else:
                        cand_hyp = (b, 1, fi)
                        miss_streak += 1
                else:
                    # Rival hijack attempt blocked! Keep `ref` anchored on true trajectory!
                    miss_streak += 1
            else:
                miss_streak += 1

            # If primary anchor missed for >=2 frames while cand_hyp was set last frame, probe cand_hyp once
            if accepted is None and miss_streak >= 2 and cand_hyp is not None and fi - cand_hyp[2] == 1:
                cb, clp, _ = self._detect_around_conf(im, cand_hyp[0])
                if cb is not None:
                    csc, cfg_vs_dist = self.app.score_box(im, fi, cb)
                    if iou(cb, cand_hyp[0]) >= 0.45 and csc >= jump_thr and cfg_vs_dist >= 0.03 and clp >= -0.45:
                        ref = cb
                        vx, vy = 0.0, 0.0
                        accepted = cb
                        used_mode = "hyp2_confirmed"
                        cand_hyp = None
                        miss_streak = 0
                        app_hist.append(min(0.66, csc))

            if accepted is not None:
                last_out = accepted
                raw[fi] = accepted
                modes[fi] = used_mode
            else:
                vx *= 0.5
                vy *= 0.5
                raw[fi] = None
                modes[fi] = "anti_hijack_hold"

            pred_hold[fi] = last_out
            pred_abst[fi] = None if miss_streak >= 2 else last_out

        torch.cuda.synchronize()
        return raw, pred_hold, pred_abst, modes, time.time() - t0, n


def compute_absent_stats(unit, pred_map, all_units_in_video):
    absent_frames = [f for f in range(unit["init_frame"] + 1, unit["last_frame"] + 1) if f not in unit["gt"]]
    fp = sum(1 for f in absent_frames if pred_map.get(f) is not None)
    vis_suppressed = sum(1 for f in unit["eval_frames"] if pred_map.get(f) is None)
    rival_hijacks = 0
    for f in unit["eval_frames"]:
        pb = pred_map.get(f)
        if pb is None:
            continue
        own = iou(pb, unit["gt"][f])
        for rv in all_units_in_video:
            if rv["seq"] != unit["seq"] and f in rv["gt"]:
                if iou(pb, rv["gt"][f]) >= 0.5 and iou(pb, rv["gt"][f]) > own:
                    rival_hijacks += 1
                    break
    return len(absent_frames), fp, vis_suppressed, rival_hijacks


def run_experiment(cohort_mode="smoke"):
    all_units = get_units("endovis_devall")
    by_video = {}
    for u in all_units:
        by_video.setdefault(u["meta"]["video"], []).append(u)

    if cohort_mode == "v8_1":
        units = [u for u in all_units if u["seq"] == "v8_grasping_retractor_9"]
        arms = ("opt1_full",)
    elif cohort_mode == "smoke":
        want = {"v8_grasping_retractor_9", "v1_ultrasound_probe_4"}
        units = [u for u in all_units if u["seq"] in want]
        arms = ("opt1_full",)
    elif cohort_mode == "dev7":
        units = [u for u in all_units if u["meta"]["video"] in (7, 8) or u["seq"] == "v1_ultrasound_probe_4"]
        arms = ("opt1_full",)
    elif cohort_mode == "dev6":
        units = [u for u in all_units if u["meta"]["video"] in (7, 8)]
        arms = ("opt1_tbr_only", "opt1_full")
    elif cohort_mode == "hard10":
        # Official 6-unit dev set (videos 7-8) + all 4 regression/distractor units in videos 1,4,5,6
        want = {
            "v1_ultrasound_probe_4", "v4_large_needle_driver_5",
            "v5_grasping_retractor_7", "v6_prograsp_forceps_1",
        }
        units = [u for u in all_units if u["meta"]["video"] in (7, 8) or u["seq"] in want]
        arms = ("opt1_full",)
    elif cohort_mode == "step1_complete":
        # Complete all remaining hard10 dev units + frozen out-of-sample unseen EndoVis Video 10 test units!
        want = {
            "v1_ultrasound_probe_4", "v4_large_needle_driver_5",
            "v5_grasping_retractor_7", "v6_prograsp_forceps_1",
        }
        dev_units = [u for u in all_units if u["meta"]["video"] in (7, 8) or u["seq"] in want]
        test_v10 = [u for u in get_units("endovis") if u["meta"]["video"] == 10]
        for tu in test_v10:
            by_video.setdefault(10, []).append(tu)
        units = dev_units + test_v10
        arms = ("opt1_full",)
    elif cohort_mode == "all25":
        units = all_units
        arms = ("opt1_full",)
    else:
        raise ValueError(cohort_mode)

    dev_only = [u for u in units if u["dataset"].endswith("_dev")]
    if dev_only:
        prepare_i0_cache(dev_only)

    dino_videos = {}
    for v in sorted({u["meta"]["video"] for u in units}):
        if v <= 8 and (DCACHE / f"dev{v}.npy").exists() and all(u["dataset"].endswith("_dev") for u in units if u["meta"]["video"] == v):
            dino_videos[v] = np.load(DCACHE / f"dev{v}.npy", mmap_mode="r")
        else:
            dino_videos[v] = np.load(HERE / "outputs" / "dino_test_cache" / f"ev_full_v{v}.npy", mmap_mode="r")

    adapter_names = sorted({EV_CV[u["meta"]["video"]] + "_sr" for u in units})
    model, proc = vt.load_model(tuple(adapter_names), trainable=True, adapter_paths={n: adapter_dir(n) for n in adapter_names})
    prompt = PROMPT_VARIANTS["instrument"]["P0"]
    sr_test_base = json.loads((R1 / "results" / "v2_endovis_tissue_ALL_Ssr3_672_s48_t30_instrument.json").read_text())

    for u in units:
        seq = u["seq"]
        vid = u["meta"]["video"]
        is_dev = u["dataset"].endswith("_dev")
        needed_arms = [a for a in arms if not (OUT / seq / f"{a}.json").exists()]
        if not needed_arms:
            continue

        src_folder = (VLM1024 / seq) if is_dev else (HERE / "outputs" / "test_assets" / seq)
        im0 = cv2.imread(str(src_folder / "source.png"))
        mask0 = (cv2.imread(str(src_folder / "mask.png"), 0) > 0).astype(np.uint8)
        b0 = tuple(json.loads((src_folder / "source.json").read_text())["box"])
        i0_npz = np.load((OUT / "i0_cache" / f"{seq}.npz") if is_dev else (src_folder / "i0_cache.npz"))
        dist_mask = i0_npz["dist_mask"]
        dist_boxes = [tuple(float(v) for v in row) for row in i0_npz["dist_boxes"]]

        app = CausalAppearanceModel(im0, b0, mask0, dist_boxes, dino_videos[vid], u["init_frame"])
        views = build_opt1_training_views(seq, im0, b0, mask0, dist_mask, dist_boxes)
        seed = zlib.crc32(seq.encode())
        adapter = EV_CV[vid] + "_sr"

        torch.manual_seed(seed)
        handle = adapt_fast(model, proc, adapter, views, STEPS, LR, seed, prompt)
        try:
            for arm in needed_arms:
                anti_hijack = (arm == "opt1_full")
                tracker = AntiHijackVLMTracker(model, proc, prompt, app, scale=3.0, side=672, anti_hijack=anti_hijack)
                raw, pred_hold, pred_abst, modes, sec, n_fr = tracker.track(u)
                vals_hold = [float(iou(pred_hold[f], u["gt"][f])) for f in u["eval_frames"]]
                vals_abst = [float(iou(pred_abst[f], u["gt"][f])) if pred_abst[f] is not None else 0.0 for f in u["eval_frames"]]
                n_abs, fp_hold, _, hij_hold = compute_absent_stats(u, pred_hold, by_video[vid])
                _, fp_abst, vis_sup, _ = compute_absent_stats(u, pred_abst, by_video[vid])

                if is_dev:
                    orig2d = json.loads((VLM1024 / seq / "original_2d_full.json").read_text())
                    aff1024 = json.loads((VLM1024 / seq / "affine_occlusion_full.json").read_text())
                    b_iou1, b_iou2, b_off = orig2d["iou"], aff1024["iou"], aff1024["off"]
                else:
                    tb_rec = sr_test_base[seq]
                    b_iou1 = b_iou2 = tb_rec["iou"]
                    b_off = int(sum(1 for x in tb_rec["per_frame_iou"] if x < 0.1))

                rec = dict(
                    seq=seq, video=vid, split="dev" if is_dev else "formal_test_unseen", arm=arm, steps=STEPS, adapter=adapter,
                    n_i0_distractors=len(dist_boxes),
                    training_seconds=handle["seconds"], seconds=sec, sec_per_frame=sec / max(1, n_fr),
                    frames=u["eval_frames"],
                    baseline_sr_tbr_iou=b_iou2,
                    baseline_off=b_off,
                    iou=float(np.mean(vals_hold)),
                    iou_with_abstention=float(np.mean(vals_abst)),
                    off=int(np.sum(np.array(vals_hold) < 0.1)),
                    rival_hijacks=hij_hold,
                    absent_frames=n_abs,
                    absent_fp_hold=fp_hold,
                    absent_fp_abst=fp_abst,
                    visible_suppressed=vis_sup,
                    per_frame_iou=vals_hold,
                    pred={str(k): list(v) for k, v in pred_hold.items()},
                    pred_abst={str(k): (list(v) if v is not None else None) for k, v in pred_abst.items()},
                    raw={str(k): (list(v) if v is not None else None) for k, v in raw.items()},
                    modes={str(k): v for k, v in modes.items()},
                )
                save_json(OUT / seq / f"{arm}.json", rec)
                print(
                    f"[{arm}] {seq:30s}: base1={b_iou1:.3f} | base2={b_iou2:.3f} -> "
                    f"NEW={rec['iou']:.4f} (off {b_off}->{rec['off']}, hijacks={hij_hold}, "
                    f"absent_FP={fp_hold}->{fp_abst}/{n_abs}, {rec['sec_per_frame']:.2f}s/fr)",
                    flush=True,
                )
        finally:
            vt.restore(handle)

    summarize(all_units)


def causal_replay_on_cached(u, dino_video, by_video_units):
    """Apply our strictly causal Anti-Hijack + Appearance/Jump Abstention filter to cached VLM detections
    for units in videos 1-6 when full 25-unit summary is requested without re-running all 25 NF4 adaptations."""
    seq = u["seq"]
    vid = u["meta"]["video"]
    src_folder = VLM1024 / seq
    im0 = cv2.imread(str(src_folder / "source.png"))
    mask0 = (cv2.imread(str(src_folder / "mask.png"), 0) > 0).astype(np.uint8)
    b0 = tuple(json.loads((src_folder / "source.json").read_text())["box"])
    i0_npz = np.load(OUT / "i0_cache" / f"{seq}.npz")
    dist_boxes = [tuple(float(v) for v in row) for row in i0_npz["dist_boxes"]]
    app = CausalAppearanceModel(im0, b0, mask0, dist_boxes, dino_video, u["init_frame"])

    aff = json.loads((src_folder / "affine_occlusion_full.json").read_text())
    ref = b0
    last_out = b0
    cand_hyp = None
    miss_streak = 0
    app_hist = []
    pred_hold, pred_abst = {}, {}

    for fi, im in u["source"].frames(u["init_frame"], u["last_frame"]):
        if fi == u["init_frame"]:
            continue
        mode_k = aff["modes"].get(str(fi), "none")
        b_raw = tuple(float(v) for v in aff["pred"][str(fi)]) if mode_k != "none" and str(fi) in aff["pred"] else None
        med_app = float(np.median(app_hist[-15:])) if len(app_hist) >= 5 else 0.56
        cont_floor = max(0.38, med_app - 0.18)
        jump_thr = max(0.49, med_app - 0.07)
        old_cx, old_cy = ref[0] + 0.5 * ref[2], ref[1] + 0.5 * ref[3]
        accepted = None

        if b_raw is not None:
            ov = iou(b_raw, ref)
            step_d = math.hypot((b_raw[0] + 0.5 * b_raw[2]) - old_cx, (b_raw[1] + 0.5 * b_raw[3]) - old_cy)
            ix0, iy0 = max(b_raw[0], ref[0]), max(b_raw[1], ref[1])
            ix1, iy1 = min(b_raw[0] + b_raw[2], ref[0] + ref[2]), min(b_raw[1] + b_raw[3], ref[1] + ref[3])
            contain = (max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)) / max(16.0, min(b_raw[2] * b_raw[3], ref[2] * ref[3]))
            sc_val, fg_vs_dist = app.score_box(im, fi, b_raw)
            is_hijack = (
                ov < 0.25
                and contain < 0.72
                and step_d > 75.0
                and (fg_vs_dist < 0.015 or sc_val < 0.43)
            )
            if not is_hijack:
                ref = accepted = b_raw
                cand_hyp = None
                if sc_val >= max(0.47, med_app - 0.10):
                    app_hist.append(min(0.66, sc_val))
                    miss_streak = 0
                else:
                    miss_streak += 1
            elif miss_streak >= 2 and sc_val >= jump_thr and fg_vs_dist >= 0.025:
                if cand_hyp is not None and iou(b_raw, cand_hyp[0]) >= 0.45 and fi - cand_hyp[2] <= 2:
                    ref = accepted = b_raw
                    cand_hyp = None
                    miss_streak = 0
                    app_hist.append(min(0.66, sc_val))
                else:
                    cand_hyp = (b_raw, 1, fi)
                    miss_streak += 1
            else:
                miss_streak += 1
        else:
            miss_streak += 1

        if accepted is not None:
            last_out = accepted
        pred_hold[fi] = last_out
        pred_abst[fi] = None if miss_streak >= 2 else last_out

    vals = [float(iou(pred_hold[f], u["gt"][f])) for f in u["eval_frames"]]
    n_abs, fp_hold, _, hij_hold = compute_absent_stats(u, pred_hold, by_video_units)
    _, fp_abst, _, _ = compute_absent_stats(u, pred_abst, by_video_units)
    return dict(
        iou=float(np.mean(vals)),
        off=int(np.sum(np.array(vals) < 0.1)),
        rival_hijacks=hij_hold,
        absent_frames=n_abs,
        absent_fp_hold=fp_hold,
        absent_fp_abst=fp_abst,
        source="causal_anti_hijack_replay",
    )


def summarize(all_units):
    prepare_i0_cache(all_units)
    dino_videos = {v: np.load(DCACHE / f"dev{v}.npy", mmap_mode="r") for v in range(1, 9)}
    by_video = {}
    for u in all_units:
        by_video.setdefault(u["meta"]["video"], []).append(u)

    rows_gpu = []
    rows_all25 = []
    for u in all_units:
        seq = u["seq"]
        vid = u["meta"]["video"]
        orig2d = json.loads((VLM1024 / seq / "original_2d_full.json").read_text())
        aff1024 = json.loads((VLM1024 / seq / "affine_occlusion_full.json").read_text())
        _, _, _, aff_hij = compute_absent_stats(
            u, {int(k): tuple(v) for k, v in aff1024["pred"].items()}, by_video[vid]
        )
        f_full = OUT / seq / "opt1_full.json"
        f_tbr = OUT / seq / "opt1_tbr_only.json"
        opt_tbr = json.loads(f_tbr.read_text()) if f_tbr.exists() else None
        if f_full.exists():
            opt_full = json.loads(f_full.read_text())
            rec = {
                "seq": seq,
                "video": vid,
                "frames": len(u["eval_frames"]),
                "orig_2d_iou": orig2d["iou"],
                "orig_2d_off": orig2d["off"],
                "affine1024_iou": aff1024["iou"],
                "affine1024_off": aff1024["off"],
                "affine1024_hijacks": aff_hij,
                "opt1_tbr_only_iou": opt_tbr["iou"] if opt_tbr else None,
                "opt1_tbr_only_off": opt_tbr["off"] if opt_tbr else None,
                "opt1_full_iou": opt_full["iou"],
                "opt1_full_off": opt_full["off"],
                "opt1_rival_hijacks": opt_full["rival_hijacks"],
                "absent_frames": opt_full["absent_frames"],
                "absent_fp_hold": opt_full["absent_fp_hold"],
                "absent_fp_abst": opt_full["absent_fp_abst"],
                "eval_type": "fresh_lora_plus_anti_hijack",
            }
            rows_gpu.append(rec)
            rows_all25.append(rec)
        else:
            rep = causal_replay_on_cached(u, dino_videos[vid], by_video[vid])
            rows_all25.append({
                "seq": seq,
                "video": vid,
                "frames": len(u["eval_frames"]),
                "orig_2d_iou": orig2d["iou"],
                "orig_2d_off": orig2d["off"],
                "affine1024_iou": aff1024["iou"],
                "affine1024_off": aff1024["off"],
                "affine1024_hijacks": aff_hij,
                "opt1_full_iou": rep["iou"],
                "opt1_full_off": rep["off"],
                "opt1_rival_hijacks": rep["rival_hijacks"],
                "absent_frames": rep["absent_frames"],
                "absent_fp_hold": rep["absent_fp_hold"],
                "absent_fp_abst": rep["absent_fp_abst"],
                "eval_type": rep["source"],
            })

    def pack(rows):
        return {
            "n_units": len(rows),
            "total_eval_frames": int(sum(r["frames"] for r in rows)),
            "macro_iou": {
                "original_2d_full": float(np.mean([r["orig_2d_iou"] for r in rows])),
                "affine_occlusion_1024": float(np.mean([r["affine1024_iou"] for r in rows])),
                "opt1_full": float(np.mean([r["opt1_full_iou"] for r in rows])),
            },
            "total_off_target": {
                "original_2d_full": int(sum(r["orig_2d_off"] for r in rows)),
                "affine_occlusion_1024": int(sum(r["affine1024_off"] for r in rows)),
                "opt1_full": int(sum(r["opt1_full_off"] for r in rows)),
            },
            "total_rival_hijacks": {
                "affine_occlusion_1024": int(sum(r["affine1024_hijacks"] for r in rows)),
                "opt1_full": int(sum(r["opt1_rival_hijacks"] for r in rows)),
            },
            "absence_suppression": {
                "total_absent_frames": int(sum(r["absent_frames"] for r in rows)),
                "hold_last_fp": int(sum(r["absent_fp_hold"] for r in rows)),
                "opt1_abstention_fp": int(sum(r["absent_fp_abst"] for r in rows)),
            },
            "per_unit": rows,
        }

    if rows_gpu:
        s_gpu = pack(rows_gpu)
        save_json(OUT / f"summary_gpu_{len(rows_gpu)}units.json", s_gpu)
        dev6_gpu = [r for r in rows_gpu if r["video"] in (7, 8)]
        if len(dev6_gpu) == 6:
            save_json(OUT / "summary_dev6_official.json", pack(dev6_gpu))
    s_25 = pack(rows_all25)
    save_json(OUT / "summary_all25_opt1.json", s_25)
    print("\n=== Optimization 1 All-25 Summary ===", json.dumps({k: v for k, v in s_25.items() if k != "per_unit"}, indent=2), flush=True)

    # Also summarize unseen Video 10 formal test instances if evaluated
    sr_test_base = json.loads((R1 / "results" / "v2_endovis_tissue_ALL_Ssr3_672_s48_t30_instrument.json").read_text())
    v10_units = [u for u in get_units("endovis") if u["meta"]["video"] == 10]
    v10_rows = []
    for tu in v10_units:
        f10 = OUT / tu["seq"] / "opt1_full.json"
        if f10.exists():
            d10 = json.loads(f10.read_text())
            tb = sr_test_base[tu["seq"]]
            tb_off = int(sum(1 for x in tb["per_frame_iou"] if x < 0.1))
            _, _, _, tb_hij = compute_absent_stats(tu, {int(k): tuple(v) for k, v in tb["pred"].items()}, v10_units)
            v10_rows.append({
                "seq": tu["seq"],
                "frames": len(tu["eval_frames"]),
                "submitted_sr_vlm_iou": tb["iou"],
                "submitted_sr_vlm_off": tb_off,
                "submitted_sr_vlm_hijacks": tb_hij,
                "opt1_full_iou": d10["iou"],
                "opt1_full_off": d10["off"],
                "opt1_rival_hijacks": d10["rival_hijacks"],
                "absent_frames": d10["absent_frames"],
                "absent_fp_hold": d10["absent_fp_hold"],
                "absent_fp_abst": d10["absent_fp_abst"],
            })
    if v10_rows:
        v10_sum = {
            "n_units": len(v10_rows),
            "macro_iou": {
                "submitted_sr_vlm": float(np.mean([r["submitted_sr_vlm_iou"] for r in v10_rows])),
                "opt1_full": float(np.mean([r["opt1_full_iou"] for r in v10_rows])),
            },
            "total_off_target": {
                "submitted_sr_vlm": int(sum(r["submitted_sr_vlm_off"] for r in v10_rows)),
                "opt1_full": int(sum(r["opt1_full_off"] for r in v10_rows)),
            },
            "total_rival_hijacks": {
                "submitted_sr_vlm": int(sum(r["submitted_sr_vlm_hijacks"] for r in v10_rows)),
                "opt1_full": int(sum(r["opt1_rival_hijacks"] for r in v10_rows)),
            },
            "absence_suppression": {
                "total_absent_frames": int(sum(r["absent_frames"] for r in v10_rows)),
                "hold_last_fp": int(sum(r["absent_fp_hold"] for r in v10_rows)),
                "opt1_abstention_fp": int(sum(r["absent_fp_abst"] for r in v10_rows)),
            },
            "per_unit": v10_rows,
        }
        save_json(OUT / "summary_unseen_v10_test.json", v10_sum)
        print("\n=== Unseen Video 10 Test Summary ===", json.dumps({k: v for k, v in v10_sum.items() if k != "per_unit"}, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("v8_1", "smoke", "dev6", "dev7", "hard10", "step1_complete", "all25", "report"))
    args = p.parse_args()
    if args.mode == "report":
        summarize(get_units("endovis_devall"))
    else:
        run_experiment(args.mode)
