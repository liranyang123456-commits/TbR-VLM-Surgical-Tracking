"""VLM tracker used in the revision: domain LoRA detection, confidence gating and EMA as
described in the manuscript, image-level Track-by-Rendering (TbR) and first-frame test-time
adaptation (TTA) of the active LoRA adapter."""
import json
import math
import re
import time

import cv2
import numpy as np
import torch
from PIL import Image

from common import iou

BASE = r"F:\E_ZhiTai1_MovedData\models\Qwen2.5-VL-7B-Instruct-bf16"
ADAPTER_PATHS = {
    "tissue": r"F:\E_ZhiTai1_MovedData\contour_sim_runs\tissue_detect_lora\lora_output",
    "instrument": r"F:\E_ZhiTai1_MovedData\contour_sim_runs\unified_lora\lora_output\checkpoint-780",
}
PROMPTS = {
    "tissue": 'Detect the tracked tissue or vessel region in this image. Output JSON: [{"bbox_2d":[x1,y1,x2,y2]}]',
    "instrument": 'Detect the surgical instrument in this image. Output JSON: [{"bbox_2d":[x1,y1,x2,y2]}]',
}
# Adapters retrained for the revision share one message format: no system prompt and a
# box-only answer. The original submission's instrument adapter used the legacy format below.
SYSTEMS = {"tissue": None, "instrument": None}
ANSWER_EXTRA = {"tissue": {}, "instrument": {}}
LEGACY_INSTRUMENT_SYSTEM = "You are a surgical instrument detection assistant. Output ONLY the JSON bbox."

DEVICE = "cuda"
_BOX_RE = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


def to_pil(img_bgr):
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def parse_box(text):
    m = _BOX_RE.search(text or "")
    if not m:
        return None
    x1, y1, x2, y2 = (float(v) for v in m.groups())
    return (x1, y1, x2 - x1, y2 - y1)


# ----------------------------------------------------------------------------- model
def load_base_model(trainable=True):
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
    from peft import prepare_model_for_kbit_training

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE, quantization_config=bnb, device_map="cuda", dtype=torch.bfloat16)
    if trainable:
        base = prepare_model_for_kbit_training(
            base, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    proc = AutoProcessor.from_pretrained(BASE)
    proc.tokenizer.padding_side = "left"
    return base, proc


def load_model(adapters=("tissue",), trainable=True, adapter_paths=None):
    from peft import PeftModel

    base, proc = load_base_model(trainable)
    paths = dict(ADAPTER_PATHS)
    paths.update(adapter_paths or {})
    model = PeftModel.from_pretrained(base, paths[adapters[0]], adapter_name=adapters[0],
                                      is_trainable=trainable)
    for name in adapters[1:]:
        model.load_adapter(paths[name], adapter_name=name, is_trainable=trainable)
    model.eval()
    return model, proc


def fresh_lora_config(r=16, alpha=32):
    from peft import LoraConfig
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def add_fresh_adapter(model, name="fresh", r=16, alpha=32):
    model.add_adapter(name, fresh_lora_config(r, alpha))
    return name


def build_messages(img_pil, domain, prompt=None, answer_box=None):
    msgs = []
    if SYSTEMS[domain]:
        msgs.append({"role": "system", "content": SYSTEMS[domain]})
    msgs.append({"role": "user", "content": [{"type": "image", "image": img_pil},
                                             {"type": "text", "text": prompt or PROMPTS[domain]}]})
    if answer_box is not None:
        x, y, w, h = answer_box
        ans = {"bbox_2d": [int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))]}
        ans.update(ANSWER_EXTRA[domain])
        msgs.append({"role": "assistant", "content": json.dumps([ans])})
    return msgs


ANSWER_PREFIX = '[{"bbox_2d": ['


@torch.no_grad()
def detect(model, proc, frames_bgr, domain, prompt=None, max_new_tokens=48, with_scores=False, prefix=None):
    """Greedy detection. With `prefix`, the fixed beginning of the JSON answer is given to the
    model and only the coordinates are generated (same answer format, fewer decoding steps)."""
    pils = [to_pil(f) for f in frames_bgr]
    texts = [proc.apply_chat_template(build_messages(p, domain, prompt), tokenize=False,
                                      add_generation_prompt=True) + (prefix or "") for p in pils]
    inputs = proc(text=texts, images=pils, padding=True, return_tensors="pt").to(DEVICE)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                         return_dict_in_generate=True, output_scores=with_scores)
    gen = out.sequences[:, inputs["input_ids"].shape[1]:]
    txt = proc.batch_decode(gen, skip_special_tokens=True)
    if prefix:
        txt = [prefix + t for t in txt]
    boxes = [parse_box(t) for t in txt]
    scores = [None] * len(boxes)
    if with_scores:
        steps = len(out.scores)
        logp = torch.stack([torch.log_softmax(s.float(), dim=-1) for s in out.scores], dim=1)
        tok = gen[:, :steps]
        tok_lp = logp.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
        valid = (tok != proc.tokenizer.pad_token_id).float()
        scores = ((tok_lp * valid).sum(1) / valid.sum(1).clamp(min=1)).tolist()
    return boxes, txt, scores


# ----------------------------------------------------------------------------- post-processing
def postprocess(raw, init_box, W, H, tau=0.1, kappa=3.0, alpha=0.7,
                use_gate=True, use_outlier=True, use_ema=True):
    """Confidence gating (area plausibility x temporal IoU), outlier rejection and EMA,
    starting from the initialization box. raw: list of boxes (or None) in frame order."""
    prev = tuple(float(v) for v in init_box)
    out, accepted = [], []
    for det in raw:
        if det is None or det[2] < 5 or det[3] < 5:
            out.append(prev); accepted.append(False); continue
        if use_gate:
            r = det[2] * det[3] / float(W * H)
            c_area = 1.0 if 0.001 <= r <= 0.5 else (r / 0.001 if r < 0.001 else 0.5 / r)
            c = c_area * (0.3 + 0.7 * iou(det, prev))
            if c < tau:
                out.append(prev); accepted.append(False); continue
        if use_outlier:
            jump = math.hypot(det[0] + det[2] / 2 - prev[0] - prev[2] / 2,
                              det[1] + det[3] / 2 - prev[1] - prev[3] / 2)
            if jump > kappa * max(prev[2], prev[3]):
                out.append(prev); accepted.append(False); continue
        cur = tuple(alpha * d + (1 - alpha) * p for d, p in zip(det, prev)) if use_ema else tuple(det)
        out.append(cur); accepted.append(True)
        prev = cur
    return out, accepted


# ----------------------------------------------------------------------------- rendering
def _clip_box(b, W, H):
    x0, y0 = max(0.0, b[0]), max(0.0, b[1])
    x1, y1 = min(float(W), b[0] + b[2]), min(float(H), b[1] + b[3])
    return (x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0))


def render_tbr(img, box, rng, geometric=True, photometric=True, translate=0.15):
    """Target-centric composite B o C o L o A o R o S applied to the full first frame.
    The linear part acts about the target centre; the box is mapped through the ellipse
    inscribed in it, which avoids the loose boxes produced by rotating box corners."""
    H, W = img.shape[:2]
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0
    out = img
    nb = tuple(box)
    if geometric:
        s = rng.uniform(0.75, 1.25)
        th = math.radians(rng.uniform(-30.0, 30.0))
        gx, gy = rng.uniform(-0.15, 0.15, size=2)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        A = R @ np.array([[1.0, gx], [gy, 1.0]]) @ (s * np.eye(2))
        hw = math.hypot(A[0, 0] * w / 2, A[0, 1] * h / 2)
        hh = math.hypot(A[1, 0] * w / 2, A[1, 1] * h / 2)
        ncx = float(np.clip(cx + rng.uniform(-translate, translate) * W, hw, W - hw)) if 2 * hw < W else W / 2
        ncy = float(np.clip(cy + rng.uniform(-translate, translate) * H, hh, H - hh)) if 2 * hh < H else H / 2
        M = np.hstack([A, (np.array([ncx, ncy]) - A @ np.array([cx, cy])).reshape(2, 1)])
        out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        nb = _clip_box((ncx - hw, ncy - hh, 2 * hw, 2 * hh), W, H)
    if photometric:
        f = out.astype(np.float32)
        beta = rng.uniform(0.65, 1.35)
        delta = rng.uniform(-15.0, 15.0, size=3).astype(np.float32)
        f = np.clip(beta * f + delta, 0, 255)
        eta = rng.uniform(0.75, 1.25)
        f = np.clip(eta * (f - f.mean()) + f.mean(), 0, 255)
        sigma = rng.uniform(0.5, 2.0)
        out = cv2.GaussianBlur(f.astype(np.uint8), (0, 0), sigma)
    return out, nb


def render_conventional(img, box, rng, flip=True):
    """Standard detection augmentation: horizontal flip, target-preserving random crop with
    resize back to the frame size, and colour jitter (brightness/contrast/saturation).
    flip=False draws the same random numbers but never mirrors the image."""
    H, W = img.shape[:2]
    x, y, w, h = box
    out = img.copy()
    if rng.random() < 0.5 and flip:
        out = out[:, ::-1].copy()
        x = W - x - w
    c = rng.uniform(0.7, 1.0)
    cw, ch = c * W, c * H
    lo_x, hi_x = max(0.0, x + w - cw), min(x, W - cw)
    lo_y, hi_y = max(0.0, y + h - ch), min(y, H - ch)
    ox = rng.uniform(lo_x, hi_x) if hi_x > lo_x else max(0.0, min(x, W - cw))
    oy = rng.uniform(lo_y, hi_y) if hi_y > lo_y else max(0.0, min(y, H - ch))
    crop = out[int(oy):int(oy + ch), int(ox):int(ox + cw)]
    sx, sy = W / crop.shape[1], H / crop.shape[0]
    out = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
    nb = _clip_box(((x - int(ox)) * sx, (y - int(oy)) * sy, w * sx, h * sy), W, H)
    f = out.astype(np.float32) * rng.uniform(0.8, 1.2)
    f = np.clip(f, 0, 255)
    m = f.mean()
    f = np.clip(rng.uniform(0.8, 1.2) * (f - m) + m, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.8, 1.2), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out, nb


def make_views(img, box, mode, K, seed, translate=0.15):
    """K training views of the first frame; the first view is always the original frame."""
    rng = np.random.default_rng(seed)
    views = [(img, tuple(box))]
    tries = 0
    while len(views) < K and tries < 20 * K:
        tries += 1
        if mode == "tbr":
            v, b = render_tbr(img, box, rng, translate=translate)
        elif mode == "tbr_geo":
            v, b = render_tbr(img, box, rng, photometric=False, translate=translate)
        elif mode == "tbr_photo":
            v, b = render_tbr(img, box, rng, geometric=False)
        elif mode == "conventional":
            v, b = render_conventional(img, box, rng)
        elif mode == "conventional_noflip":
            v, b = render_conventional(img, box, rng, flip=False)
        elif mode == "none":
            v, b = img, tuple(box)
        else:
            raise ValueError(mode)
        if b[2] >= 8 and b[3] >= 8:
            views.append((v, b))
    return views


# ----------------------------------------------------------------------------- test-time adaptation
def lora_params(model, adapter):
    return [p for n, p in model.named_parameters() if "lora_" in n and f".{adapter}." in n]


def _train_inputs(proc, img_bgr, box, domain, prompt):
    pil = to_pil(img_bgr)
    msgs = build_messages(pil, domain, prompt, answer_box=box)
    full = proc.apply_chat_template(msgs, tokenize=False)
    pre = proc.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    enc = proc(text=[full], images=[pil], return_tensors="pt")
    n_pre = proc(text=[pre], images=[pil], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :n_pre] = -100
    enc["labels"] = labels
    return enc.to(DEVICE)


def adapt(model, proc, adapter, domain, views, steps, lr, seed, prompt=None):
    """Fine-tune the active adapter on the rendered first-frame views. Returns a restore handle."""
    model.set_adapter(adapter)
    params = lora_params(model, adapter)
    backup = [p.detach().clone() for p in params]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed + 1)
    order = np.concatenate([rng.permutation(len(views)) for _ in range(math.ceil(steps / len(views)))])[:steps]
    model.train()
    losses = []
    t0 = time.time()
    for i in order:
        img, box = views[int(i)]
        loss = model(**_train_inputs(proc, img, box, domain, prompt)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.3)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
    model.eval()
    opt.zero_grad(set_to_none=True)
    del opt
    torch.cuda.synchronize()
    torch.cuda.empty_cache()   # release the adaptation peak so that inference keeps a small footprint
    return {"params": params, "backup": backup, "losses": losses, "seconds": time.time() - t0}


def restore(handle):
    with torch.no_grad():
        for p, b in zip(handle["params"], handle["backup"]):
            p.copy_(b)


# ----------------------------------------------------------------------------- tracking
def read_frame(video, idx):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, im = cap.read()
    cap.release()
    return im if ok else None


def run_detector(model, proc, video, init_frame, last_frame, domain, batch=8, prompt=None,
                 frame_list=None):
    """Raw per-frame detections for every frame after the initialization frame (or only for
    frame_list if given). Returns dict frame_idx -> box (or None), frame size and seconds."""
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, init_frame)
    ok, im0 = cap.read()
    H, W = im0.shape[:2]
    wanted = set(frame_list) if frame_list is not None else None
    raw, buf, idx = {}, [], []
    fi = init_frame
    t0 = time.time()
    n_det = 0
    while fi < last_frame:
        ok, im = cap.read()
        fi += 1
        if not ok:
            break
        if wanted is not None and fi not in wanted:
            continue
        buf.append(im); idx.append(fi)
        if len(buf) == batch:
            boxes, _, _ = detect(model, proc, buf, domain, prompt)
            raw.update(zip(idx, boxes)); n_det += len(buf); buf, idx = [], []
    if buf:
        boxes, _, _ = detect(model, proc, buf, domain, prompt)
        raw.update(zip(idx, boxes)); n_det += len(buf)
    cap.release()
    torch.cuda.synchronize()
    return raw, (W, H), time.time() - t0, n_det


def smooth(raw, init_box, W, H, **kw):
    frames = sorted(raw)
    out, acc = postprocess([raw[f] for f in frames], init_box, W, H, **kw)
    return dict(zip(frames, out)), dict(zip(frames, acc))


def score(pred, gt, eval_frames):
    vals = [iou(pred.get(f, (0, 0, 0, 0)), gt[f]) for f in eval_frames]
    return float(np.mean(vals)) if vals else float("nan"), vals

