"""Per-frame cost of DAM4SAM, the object engine of the cycle-4 full tracker, on the five cases of
bench_latency2.py (first 24 frames after initialization, batch size 1, frames already decoded), on an otherwise
idle GPU; the GPU state before the run is recorded. Results: results/bench_dam4sam.json."""
import os
import subprocess
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(os.path.dirname(HERE), "external")
sys.path.insert(0, os.path.join(EXT, "vot_shim"))
sys.path.insert(0, os.path.join(EXT, "DAM4SAM"))
sys.path.insert(0, HERE)

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from common import RESULTS, save_json  # noqa: E402
from eval_units import get_units  # noqa: E402

N_FRAMES = 24
CASES = [("endovis", "v1_prograsp_forceps_1"), ("trackves20", "EV1"), ("trackves20", "IV1"), ("chess", "captured_photos1")]


def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    util, used, total = [int(v) for v in q.split(",")]
    return {"util_pct": util, "mem_used_mb": used, "mem_total_mb": total}


def main():
    from dam4sam_tracker import DAM4SAMTracker
    res = {"gpu": torch.cuda.get_device_name(0), "before": gpu_state(), "n_frames": N_FRAMES, "cases": {}}
    tracker = DAM4SAMTracker("sam21pp-L")
    for us, seq in CASES:
        u = [x for x in get_units(us) if x["seq"] == seq][0]
        frames = [im for _, im in u["source"].frames(u["init_frame"], u["init_frame"] + N_FRAMES)]
        imgs = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in frames]
        with torch.inference_mode():
            tracker.initialize(imgs[0], None, bbox=[float(v) for v in u["init_box"]])
            tracker.track(imgs[1])                      # warm-up frame, not timed
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for img in imgs[2:]:
                tracker.track(img)
            torch.cuda.synchronize()
        sec = (time.perf_counter() - t0) / (len(imgs) - 2)
        h, w = frames[0].shape[:2]
        res["cases"][f"{us}/{seq}"] = {"frame_size": [w, h], "sec_per_frame": sec, "fps": 1.0 / sec}
        print(f"{us} {seq} {w}x{h}: {sec:.3f} s/frame ({1 / sec:.1f} fps)", flush=True)
    res["after"] = gpu_state()
    save_json(res, "bench_dam4sam.json")


if __name__ == "__main__":
    main()
