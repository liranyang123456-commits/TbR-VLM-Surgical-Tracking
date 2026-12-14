"""Per-frame detection latency for the 4-bit model with and without the k-bit training wrapper,
at batch size 1 and 8, on TrackVes EV (736x576) and IV (1280x720) frames."""
import sys
import time

import torch

import vlmtrack as vt
from common import trackves_window, save_json

mode = sys.argv[1] if len(sys.argv) > 1 else "train_wrapper"
model, proc = vt.load_model(adapters=("tissue",), trainable=(mode == "train_wrapper"))
res = {"mode": mode}
for seq in ["EV1", "IV1"]:
    w = trackves_window(seq)
    frames = [vt.read_frame(w["video"], w["init_frame"] + i) for i in range(1, 17)]
    vt.detect(model, proc, frames[:2], "tissue")  # warm-up
    for bs in (1, 8):
        torch.cuda.synchronize(); t0 = time.time()
        for i in range(0, 16, bs):
            vt.detect(model, proc, frames[i:i + bs], "tissue")
        torch.cuda.synchronize()
        res[f"{seq}_bs{bs}"] = (time.time() - t0) / 16
        print(f"{mode} {seq} H,W={frames[0].shape[:2]} bs={bs}: {res[f'{seq}_bs{bs}']:.3f} s/frame", flush=True)
save_json(res, f"bench_speed_{mode}.json")
