"""Pilot: does first-frame TbR test-time adaptation help on TrackVes sequences that the
original tissue adapter never saw during training (IV1, IV6)?"""
import sys
import time

import numpy as np

import vlmtrack as vt
from common import trackves_window, save_json

SEQS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["IV1", "IV6"]
K, STEPS, LR = 8, 24, 1e-4

t0 = time.time()
model, proc = vt.load_model(adapters=("tissue",), trainable=True)
print(f"model loaded in {time.time() - t0:.0f}s", flush=True)

out = {}
for seq in SEQS:
    w = trackves_window(seq)
    f0 = vt.read_frame(w["video"], w["init_frame"])
    rec = {}
    raw, (W, H), sec, n = vt.run_detector(model, proc, w["video"], w["init_frame"], w["last_frame"], "tissue")
    pred, _ = vt.smooth(raw, w["init_box"], W, H)
    m, _ = vt.score(pred, w["gt"], w["eval_frames"])
    rec["no_tta"] = {"iou": m, "sec_per_frame": sec / max(n, 1),
                     "raw": {str(k): v for k, v in raw.items()}}
    print(f"{seq} no-TTA IoU={m:.3f}  ({sec / max(n, 1):.2f}s/frame, n={n})", flush=True)

    views = vt.make_views(f0, w["init_box"], "tbr", K, seed=0)
    h = vt.adapt(model, proc, "tissue", "tissue", views, STEPS, LR, seed=0)
    raw2, _, sec2, n2 = vt.run_detector(model, proc, w["video"], w["init_frame"], w["last_frame"], "tissue")
    vt.restore(h)
    pred2, _ = vt.smooth(raw2, w["init_box"], W, H)
    m2, _ = vt.score(pred2, w["gt"], w["eval_frames"])
    rec["tbr_tta"] = {"iou": m2, "adapt_seconds": h["seconds"], "losses": h["losses"],
                      "raw": {str(k): v for k, v in raw2.items()}}
    print(f"{seq} TbR-TTA IoU={m2:.3f}  (adapt {h['seconds']:.0f}s, loss {h['losses'][0]:.3f}->{np.mean(h['losses'][-4:]):.3f})", flush=True)
    out[seq] = rec

save_json(out, "pilot_tta_" + "_".join(SEQS) + ".json")
print("done", flush=True)
