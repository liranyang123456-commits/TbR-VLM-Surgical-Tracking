"""Cost of the tracker on an otherwise idle GPU, for every frame size used in the evaluation:
one-time TbR adaptation (K views, S steps) and per-frame detection latency at batch size 1
(causal, online use) and at the batch size of the accuracy experiments (offline throughput).
The model is loaded as in the TbR experiments (trainable adapters)."""
import time
import zlib

import numpy as np
import torch

import vlmtrack as vt
from common import save_json
from eval_units import get_units
from run_vlm import K, LR, STEPS
from select_adapter import adapter_dir

model, proc = vt.load_model(adapters=("tissue_ALL", "instrument_EV17"), trainable=True,
                            adapter_paths={n: adapter_dir(n) for n in ("tissue_ALL", "instrument_EV17")})
cases = [("endovis", "v1_prograsp_forceps_1", "instrument_EV17", "instrument"),
         ("trackves20", "EV1", "tissue_ALL", "tissue"),
         ("trackves20", "IV1", "tissue_ALL", "tissue"),
         ("surgt", "test_case_1_1", "tissue_ALL", "tissue"),
         ("chess", "captured_photos1", "instrument_EV17", "instrument")]
res = {}
for us, seq, ad, dom in cases:
    u = [x for x in get_units(us) if x["seq"] == seq][0]
    frames = [im for _, im in u["source"].frames(u["init_frame"], u["init_frame"] + 16)]
    im0, frames = frames[0], frames[1:17]
    model.set_adapter(ad)
    vt.detect(model, proc, frames[:1], dom)  # warm-up
    r = {"size": list(im0.shape[:2])}
    torch.cuda.synchronize(); t0 = time.time()
    views = vt.make_views(im0, u["init_box"], "tbr", K, seed=zlib.crc32(seq.encode()))
    h = vt.adapt(model, proc, ad, dom, views, STEPS, LR, seed=0)
    torch.cuda.synchronize()
    r["adapt_s"] = time.time() - t0
    big = im0.shape[0] * im0.shape[1] > 1.4e6
    r["batch"] = 2 if big else 8
    for bs in (1, r["batch"]):
        n = len(frames) - len(frames) % bs
        torch.cuda.synchronize(); t0 = time.time()
        for i in range(0, n, bs):
            vt.detect(model, proc, frames[i:i + bs], dom)
        torch.cuda.synchronize()
        r[f"bs{1 if bs == 1 else 'N'}_s_per_frame"] = (time.time() - t0) / n
    vt.restore(h)
    res[f"{us}/{seq}"] = r
    print(us, seq, r, flush=True)
res["gpu"] = torch.cuda.get_device_name(0)
save_json(res, "latency.json")
