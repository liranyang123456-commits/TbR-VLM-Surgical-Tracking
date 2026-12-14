"""Direction 4 (development protocol): a TRAINED verifier. A separate low-rank adapter of the same VLM learns to
answer whether a candidate box shows the same target as a reference box:

    user:  <reference crop> <candidate crop>  "The first image shows the target to track at its centre. Is the
           object at the centre of the second image the same target? Answer yes or no."
    model: yes | no        score = logit(yes) - logit(no)

Crops are squares of twice the longer box side around the box (grey padding outside the frame), resized to 336 px.
Training pairs come from the instance annotations of frames 0-224 of EndoVis 2017 videos 1-6 only (the development
protocol: videos 7 and 8 are the development set, later frames and video 10 are test data and are never read):
  yes: the same instance in another frame (box jittered by up to 10% as a tracker's box would be);
  no:  another instrument of the same video in that frame, a box of DAM4SAM or SAMURAI that is off the target
       (IoU < 0.1; from their runs on these training videos), or the box displaced beside the target.
Commands:
  python verifier.py train <name> <n_pairs>      -> adapters/<name>            (videos 1-6)
  python verifier.py eval <name>                 -> results/verifier_eval_<name>.json   (development videos 7-8)
The evaluation asks two questions on the development set: (A) can it tell the target from another instrument and
from a displaced box, (B) can it tell whether an engine's box is on the target, compared with the engine's own
object score and with the untrained likelihood score of diag_verifier.py."""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

import vlmtrack as vt
from common import RESULTS, ROOT, iou
from eval_units import get_units

PROMPT = ("The first image shows the target to track at its centre. Is the object at the centre of the second image "
          "the same target? Answer yes or no.")
SIDE, CONTEXT = 336, 2.0
TRAIN_VIDEOS, DEV_VIDEOS = (1, 2, 3, 4, 5, 6), (7, 8)
LR, ACCUM, WARMUP, CLIP, SEED = 1e-4, 4, 0.03, 0.3, 0


def crop(img, box):
    """Square of CONTEXT x the longer box side centred on the box, padded with grey outside the frame."""
    H, W = img.shape[:2]
    x, y, w, h = box
    s = max(CONTEXT * max(w, h), 64.0)
    cx, cy = x + w / 2.0, y + h / 2.0
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    s = int(round(s))
    out = np.full((s, s, 3), 127, np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + s), min(H, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (SIDE, SIDE), interpolation=cv2.INTER_AREA if s > SIDE else cv2.INTER_CUBIC)


def encode(proc, ref, cand, answer=None):
    pr, pc = vt.to_pil(ref), vt.to_pil(cand)
    msgs = [{"role": "user", "content": [{"type": "image", "image": pr}, {"type": "image", "image": pc}, {"type": "text", "text": PROMPT}]}]
    pre = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if answer is None:
        return proc(text=[pre], images=[pr, pc], return_tensors="pt")
    full = proc.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], tokenize=False)
    enc = proc(text=[full], images=[pr, pc], return_tensors="pt")
    n_pre = proc(text=[pre], images=[pr, pc], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :n_pre] = -100
    enc["labels"] = labels
    return enc


@torch.no_grad()
def score(model, proc, ref, cand):
    """logit(yes) - logit(no) for the first answer token."""
    tok = proc.tokenizer
    yes, no = tok("yes", add_special_tokens=False).input_ids[0], tok("no", add_special_tokens=False).input_ids[0]
    logits = model(**encode(proc, ref, cand).to(vt.DEVICE)).logits[0, -1].float()
    return float(logits[yes] - logits[no])


# ----------------------------------------------------------------------------- pairs
def jitter(box, rng, amount=0.10):
    x, y, w, h = box
    s = 1.0 + rng.uniform(-amount, amount)
    cx, cy = x + w / 2 + rng.uniform(-amount, amount) * w, y + h / 2 + rng.uniform(-amount, amount) * h
    return (cx - s * w / 2, cy - s * h / 2, s * w, s * h)


def displaced(box, rng, W, H):
    x, y, w, h = box
    for _ in range(20):
        a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.9, 2.0)
        b = (x + r * w * math.cos(a), y + r * h * math.sin(a), w, h)
        if 0 <= b[0] and b[0] + w <= W and 0 <= b[1] and b[1] + h <= H and iou(b, box) < 0.1:
            return b
    return (min(max(0.0, x + 1.5 * w), W - w), y, w, h) if x + 2.5 * w <= W else (max(0.0, x - 1.5 * w), y, w, h)


def load_instances(videos):
    units = [u for u in get_units("endovis_devall") if u["meta"]["video"] in videos]
    wrong = {}          # unit -> {frame: [off-target engine boxes]}
    for eng in ("dam4sam", "samurai"):
        E = json.load(open(os.path.join(RESULTS, f"engine_{eng}_endovis_devall.json")))
        for u in units:
            rec = E.get(u["seq"])
            if rec is None:
                continue
            for f in u["gt"]:
                b, s = rec["box"].get(str(f)), rec["score"].get(str(f))
                if b is not None and not (s is not None and s < 0) and iou(tuple(b), u["gt"][f]) < 0.1:
                    wrong.setdefault(u["seq"], {}).setdefault(f, []).append(tuple(b))
    return units, wrong


def sample_pair(units, wrong, rng):
    """(unit, reference frame, reference box, candidate frame, candidate box, label, kind)"""
    u = units[int(rng.integers(len(units)))]
    frames = sorted(u["gt"])
    i = frames[0] if rng.random() < 0.5 else frames[int(rng.integers(len(frames)))]
    j = frames[int(rng.integers(len(frames)))]
    ref = tuple(float(v) for v in u["gt"][i])
    gt = tuple(float(v) for v in u["gt"][j])
    if rng.random() < 0.5:
        return u, i, ref, j, jitter(gt, rng), "yes", "same"
    others = [tuple(float(v) for v in o["gt"][j]) for o in units
              if o["meta"]["video"] == u["meta"]["video"] and o["seq"] != u["seq"] and j in o["gt"] and iou(o["gt"][j], gt) < 0.1]
    r = rng.random()
    if others and r < 0.5:
        return u, i, ref, j, jitter(others[int(rng.integers(len(others)))], rng), "no", "other"
    wf = wrong.get(u["seq"], {})
    if wf and r < 0.75:
        j = sorted(wf)[int(rng.integers(len(wf)))]
        return u, i, ref, j, wf[j][int(rng.integers(len(wf[j])))], "no", "engine"
    return u, i, ref, j, displaced(gt, rng, 512, 512), "no", "displaced"


def frame(u, f, cache={}):
    key = (u["seq"], f)
    if key not in cache:
        if len(cache) > 3000:
            cache.clear()
        cache[key] = next(iter(u["source"].frames(f, f)))[1]
    return cache[key]


# ----------------------------------------------------------------------------- training
def load_base():
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
    from peft import prepare_model_for_kbit_training
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(vt.BASE, quantization_config=bnb, device_map="cuda", dtype=torch.bfloat16)
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    return base, AutoProcessor.from_pretrained(vt.BASE)


def train(name, n_pairs):
    from peft import LoraConfig, get_peft_model
    out_dir = os.path.join(ROOT, "adapters", name)
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    units, wrong = load_instances(TRAIN_VIDEOS)
    base, proc = load_base()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    total = math.ceil(n_pairs / ACCUM)
    warm = max(1, math.ceil(WARMUP * total))
    lr_at = lambda s: LR * (s + 1) / warm if s < warm else LR * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    model.train()
    log, kinds, step, run, t0 = [], {}, 0, 0.0, time.time()
    for m in range(1, n_pairs + 1):
        u, i, ref, j, cand, label, kind = sample_pair(units, wrong, rng)
        kinds[kind] = kinds.get(kind, 0) + 1
        enc = encode(proc, crop(frame(u, i), ref), crop(frame(u, j), cand), label).to(vt.DEVICE)
        loss = model(**enc).loss / ACCUM
        loss.backward()
        run += float(loss.detach())
        if m % ACCUM == 0:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            opt.step()
            opt.zero_grad(set_to_none=True)
            log.append({"step": step, "loss": run, "elapsed_s": time.time() - t0})
            if step % 25 == 0:
                print(f"[{name}] step {step}/{total} loss {run:.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
            run = 0.0
            step += 1
    model.save_pretrained(out_dir)
    json.dump({"meta": {"name": name, "videos": TRAIN_VIDEOS, "units": [u["seq"] for u in units], "n_pairs": n_pairs, "kinds": kinds,
                        "lr": LR, "grad_accum": ACCUM, "minutes": (time.time() - t0) / 60,
                        "selection": "final weights, no validation-based selection"}, "log": log},
              open(os.path.join(out_dir, "train_log.json"), "w"), indent=2)
    print(f"[{name}] saved ({(time.time() - t0) / 60:.1f} min) pairs by kind: {kinds}", flush=True)


# ----------------------------------------------------------------------------- evaluation
def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def evaluate(name):
    from peft import PeftModel
    base, proc = load_base()
    model = PeftModel.from_pretrained(base, os.path.join(ROOT, "adapters", name), adapter_name="verifier")
    model.eval()
    units = get_units("endovis_dev")
    diag = json.load(open(os.path.join(RESULTS, "diag_verifier_endovis_dev.json")))
    rng = np.random.default_rng(1)
    out = {}
    for u in units:
        ref = crop(frame(u, u["init_frame"]), u["init_box"])
        recs = []
        for r in diag[u["seq"]]:
            f = r["frame"]
            img = frame(u, f)
            gt = tuple(float(v) for v in u["gt"][f])
            cands = {"gt": gt, "displaced": displaced(gt, rng, img.shape[1], img.shape[0]), "dam": tuple(r["dam"]["box"]), "sam": tuple(r["sam"]["box"])}
            for k, o in enumerate(o for o in units if o["meta"]["video"] == u["meta"]["video"] and o["seq"] != u["seq"] and f in o["gt"]
                                  and iou(o["gt"][f], gt) < 0.1):
                cands[f"other{k}"] = tuple(float(v) for v in o["gt"][f])
            row = {"frame": f, "dam_iou": r["dam"]["iou"], "sam_iou": r["sam"]["iou"], "dam_obj": r["dam_obj"], "sam_obj": r["sam_obj"],
                   "dam_lik": r["dam"]["c"], "sam_lik": r["sam"]["c"], "dam_conf": r["dam_conf"], "sam_conf": r["sam_conf"]}
            for k, b in cands.items():
                c = crop(img, b)
                row[k] = score(model, proc, ref, c)
                with model.disable_adapter():
                    row[k + "_base"] = score(model, proc, ref, c)
            recs.append(row)
        out[u["seq"]] = recs
        json.dump(out, open(os.path.join(RESULTS, f"verifier_eval_{name}.json"), "w"))
        print(f"[{name}] {u['seq']:28s} frames {len(recs)}", flush=True)
    R = [r for recs in out.values() for r in recs]
    for sfx, label in (("", "trained verifier"), ("_base", "base model, untrained")):
        pos = [r["gt" + sfx] for r in R]
        oth = [v for r in R for k, v in r.items() if k.startswith("other") and k.endswith(sfx) and (sfx or not k.endswith("_base"))]
        print(f"[{name}] {label}: (A) target vs another instrument AUC {auc(pos, oth):.3f} (n={len(oth)}); target vs displaced box AUC "
              f"{auc(pos, [r['displaced' + sfx] for r in R]):.3f}", flush=True)
        for e in ("dam", "sam"):
            on = [r for r in R if r[e + "_iou"] > 0.5]
            off = [r for r in R if r[e + "_iou"] < 0.1]
            print(f"[{name}] {label}: (B) {e} box on/off target ({len(on)}/{len(off)} frames): AUC {auc([r[e + sfx] for r in on], [r[e + sfx] for r in off]):.3f} | "
                  f"object score {auc([r[e + '_obj'] or 0 for r in on], [r[e + '_obj'] or 0 for r in off]):.3f} | untrained likelihood "
                  f"{auc([r[e + '_lik'] for r in on], [r[e + '_lik'] for r in off]):.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], int(sys.argv[3]))
    else:
        evaluate(sys.argv[2])
