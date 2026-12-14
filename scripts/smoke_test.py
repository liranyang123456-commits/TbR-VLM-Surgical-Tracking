"""CPU smoke test of the selection and experiment code paths with Qwen2.5-VL-3B and freshly
initialized adapters (no GPU, no real results). Exercises: multi-adapter model, adapter-disabled
category query, generation scores, TTA, fresh adapter + restore, video and image sources, JSON."""
import os
import tempfile

import torch

import vlmtrack as vt
import run_vlm
import select_adapter as sa
from eval_units import get_units

TMP = tempfile.mkdtemp(prefix="smoke_")
SMALL = r"F:\E_ZhiTai1_MovedData\models\Qwen2.5-VL-3B-Instruct"
vt.DEVICE = "cpu"


def fake_load(adapters=("tissue",), trainable=True, adapter_paths=None):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(SMALL, dtype=torch.bfloat16, device_map="cpu")
    proc = AutoProcessor.from_pretrained(SMALL, min_pixels=64 * 28 * 28, max_pixels=96 * 28 * 28)
    proc.tokenizer.padding_side = "left"
    cfg = LoraConfig(r=4, lora_alpha=8, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"])
    model = get_peft_model(base, cfg, adapter_name=adapters[0])
    for a in adapters[1:]:
        model.add_adapter(a, cfg)
    model.eval()
    return model, proc


vt.load_model = fake_load
sa.vt.load_model = fake_load
run_vlm.vt.load_model = fake_load
sa.RESULTS = TMP
run_vlm.RESULTS = TMP
run_vlm.K, run_vlm.STEPS = 2, 1
_add = vt.add_fresh_adapter

def add_fp32(model, name="fresh", r=16, alpha=32):
    _add(model, name, r=4, alpha=8)
    for p in vt.lora_params(model, name):
        p.data = p.data.float()
    return name

vt.add_fresh_adapter = add_fp32



def tiny(unit_set, n_eval=2):
    u = get_units(unit_set)[0]
    u["eval_frames"] = u["eval_frames"][:n_eval]
    u["last_frame"] = u["eval_frames"][-1]
    u["gt"] = {f: u["gt"][f] for f in [u["init_frame"]] + u["eval_frames"]}
    return [u]


for us, rule in (("endovis", "tissue_ALL"), ("chess", "tissue_ALL"), ("trackves20", "fold")):
    units = tiny(us)
    sa.run(us, rule, units=units)
    run_vlm.get_units = lambda name, _u=units: _u
    for cfg in (("notta", "detonly", "tbr") if us != "trackves20" else ("detonly",)):
        run_vlm.main(us, rule, cfg, "auto", "P1")
print("SMOKE TEST PASSED", TMP)


