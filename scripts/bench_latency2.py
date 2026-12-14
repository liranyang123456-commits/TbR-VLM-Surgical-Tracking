"""Cost of the final design, for every frame size of the evaluation, on an otherwise idle GPU:
(1) one-time TbR adaptation of the region-trained adapter on the 672-px initialization search
    region (K=8, S=48, 30% translation), as in the main experiments;
(2) VLM search-region detection per frame at batch size 1 (the VLM tracker alone; sequential by
    construction, since each search region depends on the previous output);
(3) per-frame cost of the full tracker's engines on the same frames, built from the final configuration
    (analyze.FULL): SAM 2.1 of the selected size for instruments and regions, CSRT for patches (the VLM
    is not called on these short clips, so this is the per-frame cost between losses).
Also records the GPU utilization and memory used by other processes before the run, so that the
idleness of the GPU can be documented."""
import copy
import subprocess
import time
import zlib

import numpy as np
import torch

import tracker2 as t2
import vlmtrack as vt
from analyze import FULL
from common import save_json
from eval_units import get_units
from run_v2 import parse_config
from run_vlm import K, LR, PROMPT_VARIANTS
from select_adapter import adapter_dir

SCALE, SIDE, TRANSLATE, STEPS = 3.0, 672, 0.30, 48   # dev-selected configuration (Section IV-D)
N_FRAMES = 24
CASES = [("endovis", "v1_prograsp_forceps_1", "instrument_EV17_sr", "instrument"),
         ("trackves20", "EV1", "tissue_ALL_sr", "tissue"),
         ("trackves20", "IV1", "tissue_ALL_sr", "tissue"),
         ("surgt", "test_case_1_1", "tissue_ALL_sr", "tissue"),
         ("chess", "captured_photos1", "instrument_EV17_sr", "instrument")]


def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    util, used, total = [int(v) for v in q.split(",")]
    return {"util_pct": util, "mem_used_mb": used, "mem_total_mb": total}


def short_unit(u, n):
    """The same unit truncated to its first n video frames after initialization."""
    v = copy.copy(u)
    last = u["init_frame"] + n
    v["last_frame"] = last
    v["eval_frames"] = [f for f in u["eval_frames"] if f <= last] or [last]
    return v


def main():
    res = {"gpu": torch.cuda.get_device_name(0), "before": gpu_state(), "full_config": FULL,
           "config": dict(K=K, S=STEPS, lr=LR, scale=SCALE, side=SIDE, translate=TRANSLATE, n_frames=N_FRAMES)}
    adapters = sorted({c[2] for c in CASES})
    model, proc = vt.load_model(adapters=tuple(adapters), trainable=True,
                                adapter_paths={n: adapter_dir(n) for n in adapters})
    for us, seq, ad, dom in CASES:
        u = [x for x in get_units(us) if x["seq"] == seq][0]
        frames = [im for _, im in u["source"].frames(u["init_frame"], u["init_frame"] + N_FRAMES)]
        im0, frames = frames[0], frames[1:]
        r = {"size": [im0.shape[1], im0.shape[0]], "kind": u["kind"], "adapter": ad}
        prompt = PROMPT_VARIANTS[dom]["P0"]
        model.set_adapter(ad)
        vlm = t2.SearchRegionTracker(model, proc, dom, prompt, SCALE, SIDE)
        vlm.detect_around(frames[0], u["init_box"])                       # warm-up
        # (1) adaptation
        torch.cuda.synchronize(); t0 = time.perf_counter()
        views = t2.make_views_sr(im0, u["init_box"], "tbr", K, zlib.crc32(seq.encode()), SCALE, SIDE, translate=TRANSLATE)
        h = vt.adapt(model, proc, ad, dom, views, STEPS, LR, seed=0, prompt=prompt)
        torch.cuda.synchronize()
        r["adapt_s"] = time.perf_counter() - t0
        # (2) VLM tracker alone, batch size 1
        ref, modes = tuple(float(v) for v in u["init_box"]), []
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for im in frames:
            b, mode = vlm.detect_around(im, ref)
            modes.append(mode)
            if b is not None:
                ref = b
        torch.cuda.synchronize()
        r["vlm_s_per_frame"] = (time.perf_counter() - t0) / len(frames)
        r["vlm_modes"] = {m: modes.count(m) for m in set(modes)}
        vt.restore(h)
        # (3) engines of the full tracker on the same clip (VLM available but only called on a loss)
        c = parse_config(FULL)
        hy = t2.HybridTracker(vlm, c["lost_rule"], c["check_every"], c["confirm"], engine=c["engine"],
                              reprompt_after=c["reprompt_after"], wscale=c["wscale"], grow=c["grow"], vlm_first=c["vlm_first"],
                              reinit_mode=c["reinit_mode"], fixed_size=c["fixed_size"], patch=c["patch"], domain=dom,
                              full_restart=c["full_restart"], sam2_size=c["sam2_size"], min_win=c["min_win"])
        su = short_unit(u, N_FRAMES)
        hy.track(su)                                                       # warm-up (SAM 2.1 load, CSRT worker)
        _, md, _, sec, info = hy.track(su)
        r["engine_s_per_frame"] = sec
        r["engine_modes"] = {m: sum(1 for v in md.values() if v == m) for m in set(md.values())}
        r["engine_vlm_calls"] = info.get("n_vlm_calls", 0)
        r["engine"] = "csrt" if info.get("patch_mode") else ("sam2_window" if info.get("window_side") else "sam2_full")
        res[f"{us}/{seq}"] = r
        print(us, seq, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    res["after"] = gpu_state()
    save_json(res, "latency2.json")


if __name__ == "__main__":
    main()
