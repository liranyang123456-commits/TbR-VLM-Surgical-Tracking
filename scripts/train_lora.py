"""QLoRA fine-tuning of a domain adapter with a fixed recipe (no validation-based selection).
Usage: python train_lora.py <name>   (reads data/<name>.jsonl, writes adapters/<name>)"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

import vlmtrack as vt
from common import ROOT

EPOCHS, LR, ACCUM, WARMUP, CLIP, SEED = 2, 1e-4, 8, 0.03, 0.3, 0
# Search-region training (adapter names ending in `_sr`): each sample is, with probability 1/2,
# the full frame and otherwise a square search region of side U(2.5, 6) x the longer box side
# (at least 224 px) whose centre is displaced from the box centre by up to 35% of the side, resized
# so that its longer side is 448 or 672 px. This is the regime in which the tracker detects.
SR_EPOCHS, SR_P_FULL, SR_SCALE, SR_SHIFT, SR_SIDES = 3, 0.5, (2.5, 6.0), 0.35, (448, 672)


def sr_sample(img, box, rng):
    from tracker2 import _round28
    H, W = img.shape[:2]
    x, y, w, h = box
    s = max(rng.uniform(*SR_SCALE) * max(w, h), 224)
    side = int(rng.choice(SR_SIDES))
    if s >= 0.9 * max(W, H):
        if side <= max(W, H):
            return img, tuple(box)
        x0, y0, x1, y1 = 0, 0, W, H          # whole frame upsampled to `side`, as at inference
    else:
        cx = x + w / 2 + rng.uniform(-SR_SHIFT, SR_SHIFT) * s
        cy = y + h / 2 + rng.uniform(-SR_SHIFT, SR_SHIFT) * s
        x0 = int(round(min(max(0.0, cx - s / 2), max(0.0, W - s))))
        y0 = int(round(min(max(0.0, cy - s / 2), max(0.0, H - s))))
        x1, y1 = int(min(W, x0 + s)), int(min(H, y0 + s))
    # the box must stay (almost) inside the region
    bx0, by0, bx1, by1 = max(x, x0), max(y, y0), min(x + w, x1), min(y + h, y1)
    if bx1 - bx0 < 0.6 * w or by1 - by0 < 0.6 * h:
        return img, tuple(box)
    crop = img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if cw >= ch:
        ow, oh = side, _round28(side * ch / cw)
    else:
        oh, ow = side, _round28(side * cw / ch)
    sx, sy = ow / cw, oh / ch
    out = cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_CUBIC if ow > cw else cv2.INTER_AREA)
    return out, ((bx0 - x0) * sx, (by0 - y0) * sy, (bx1 - bx0) * sx, (by1 - by0) * sy)


def main(name):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    sr = name.endswith("_sr")
    data_name = name[:-3] if sr else name
    epochs = SR_EPOCHS if sr else EPOCHS
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", f"{data_name}.jsonl"), encoding="utf-8")]
    out_dir = os.path.join(ROOT, "adapters", name)
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(SEED)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        vt.BASE, quantization_config=bnb, device_map="cuda", dtype=torch.bfloat16)
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, cfg)
    proc = AutoProcessor.from_pretrained(vt.BASE)
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    total = math.ceil(len(rows) * epochs / ACCUM)
    warm = max(1, math.ceil(WARMUP * total))

    def lr_at(step):
        if step < warm:
            return LR * (step + 1) / warm
        return LR * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    rng = np.random.default_rng(SEED)
    model.train()
    log, step, micro, run_loss, t0 = [], 0, 0, 0.0, time.time()
    for ep in range(epochs):
        for i in rng.permutation(len(rows)):
            r = rows[int(i)]
            img, box = cv2.imread(r["image"]), tuple(r["box"])
            if sr and rng.random() >= SR_P_FULL:
                img, box = sr_sample(img, box, rng)
            loss = model(**vt._train_inputs(proc, img, box, r["domain"], None)).loss / ACCUM
            loss.backward()
            run_loss += float(loss.detach())
            micro += 1
            if micro % ACCUM == 0:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(params, CLIP)
                opt.step()
                opt.zero_grad(set_to_none=True)
                log.append({"step": step, "epoch": ep, "loss": run_loss, "lr": lr_at(step),
                            "elapsed_s": time.time() - t0})
                if step % 10 == 0:
                    print(f"[{name}] step {step}/{total} ep {ep} loss {run_loss:.4f} "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
                run_loss = 0.0
                step += 1
    model.save_pretrained(out_dir)
    meta = {"name": name, "data": data_name, "n_samples": len(rows), "epochs": epochs, "lr": LR, "grad_accum": ACCUM,
            "search_region_training": sr,
            "warmup_ratio": WARMUP, "schedule": "cosine", "max_grad_norm": CLIP, "lora_r": 16,
            "lora_alpha": 32, "lora_dropout": 0.05, "trainable_params": n_params,
            "quantization": "4-bit NF4 (double quant), bf16 compute", "optimizer_steps": step,
            "minutes": (time.time() - t0) / 60, "selection": "final checkpoint, no validation-based selection"}
    json.dump({"meta": meta, "log": log}, open(os.path.join(out_dir, "train_log.json"), "w"), indent=2)
    print(f"[{name}] saved -> {out_dir} ({meta['minutes']:.1f} min, {n_params} trainable params)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
