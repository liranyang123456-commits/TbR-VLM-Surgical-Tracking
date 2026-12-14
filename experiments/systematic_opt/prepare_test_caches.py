"""Strictly causal first-frame (I_0, b_0) asset & label-free DINOv2-S/14 cache builder
for the 22 formal held-out EndoVis test instances (videos 1-8 frames 225-299 + unseen video 10 frames 0-299)
and unseen external EndoVis video 9 (`switch9`). Zero test-set ground truth beyond (I_0, b_0) is touched.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
R1 = HERE.parents[1]
EXP25D = R1 / "experiments" / "endovis_25d"
sys.path[:0] = [str(R1 / "scripts"), str(EXP25D), str(HERE)]

import tracker2 as t2
from eval_units import get_units
from full_frame_views import prompted_mask
from opt1_tbr_anti_hijack import DCACHE, GRID, discover_i0_distractors, save_json
import switch_external as sw9

ASSET_DIR = HERE / "outputs" / "test_assets"
DINO_TEST_DIR = HERE / "outputs" / "dino_test_cache"
SIDE = 280


def load_dinov2_cuda():
    hub = Path.home() / ".cache" / "torch" / "hub"
    model = torch.hub.load(str(hub / "facebookresearch_dinov2_main"), "dinov2_vits14", source="local", pretrained=False)
    model.load_state_dict(torch.load(hub / "checkpoints" / "dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True))
    return model.eval().cuda()


def build_dino_300(unit, model, vid: int):
    """Build (300, 20, 20, 384) float16 DINOv2 patch grid indexed directly by global frame index 0..299."""
    DINO_TEST_DIR.mkdir(parents=True, exist_ok=True)
    out_p = DINO_TEST_DIR / f"ev_full_v{vid}.npy"
    if out_p.exists():
        return
    if vid == 9:
        ev9 = np.load(DCACHE / "ev9.npy")
        assert ev9.shape == (300, GRID, GRID, 384)
        np.save(out_p, ev9)
        return

    arr = np.zeros((300, GRID, GRID, 384), dtype=np.float16)
    start_f = 0
    if vid <= 8 and (DCACHE / f"dev{vid}.npy").exists():
        dev_arr = np.load(DCACHE / f"dev{vid}.npy")
        arr[:225] = dev_arr
        start_f = 225

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
    batch, idxs = [], []
    with torch.inference_mode():
        for fi, im in unit["source"].frames(start_f, 299):
            rgb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
            batch.append(rgb)
            idxs.append(fi)
            if len(batch) == 16 or fi == 299:
                x = torch.from_numpy(np.stack(batch)).cuda().permute(0, 3, 1, 2).float() / 255.0
                toks = model.forward_features((x - mean) / std)["x_norm_patchtokens"]
                normed = F.normalize(toks, dim=-1).reshape(-1, GRID, GRID, 384).half().cpu().numpy()
                for k_i, f_i in enumerate(idxs):
                    arr[f_i] = normed[k_i]
                batch, idxs = [], []
    tmp = out_p.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, out_p)
    print(f"[DINO Cache] Saved ev_full_v{vid}.npy (computed frames {start_f}..299)", flush=True)


def build_i0_assets(units):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    need = [u for u in units if not (ASSET_DIR / u["seq"] / "i0_cache.npz").exists()]
    if not need:
        return
    cwd = os.getcwd()
    os.chdir(t2.SAM2_REPO)
    try:
        sam = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", t2.SAM2_CKPT, device="cuda"))
    finally:
        os.chdir(cwd)
    for u in need:
        seq = u["seq"]
        u_dir = ASSET_DIR / seq
        u_dir.mkdir(parents=True, exist_ok=True)
        im0 = next(u["source"].frames(u["init_frame"], u["init_frame"]))[1]
        b0 = tuple(float(v) for v in u["init_box"])
        with torch.inference_mode():
            sam.set_image(cv2.cvtColor(im0, cv2.COLOR_BGR2RGB))
            mask0 = prompted_mask(sam, b0)
        assert mask0.any(), f"Empty I_0 mask for {seq}"
        dist_mask, dist_boxes = discover_i0_distractors(sam, im0, mask0)
        cv2.imwrite(str(u_dir / "source.png"), im0)
        cv2.imwrite(str(u_dir / "mask.png"), mask0 * 255)
        save_json(u_dir / "source.json", {"frame": u["init_frame"], "box": list(b0)})
        np.savez_compressed(
            u_dir / "i0_cache.npz",
            dist_mask=dist_mask,
            dist_boxes=np.array(dist_boxes, dtype=np.float32) if dist_boxes else np.zeros((0, 4), dtype=np.float32),
        )
        print(f"[Test I0 Asset] {seq} (f0={u['init_frame']}): {len(dist_boxes)} distractor(s)", flush=True)
    del sam
    torch.cuda.empty_cache()


def main():
    t0 = time.time()
    ev_test = get_units("endovis")
    v9_units = sw9.units()
    by_vid = {}
    for u in ev_test + v9_units:
        by_vid.setdefault(u["meta"]["video"], u)

    dino = load_dinov2_cuda()
    for vid, rep_u in sorted(by_vid.items()):
        build_dino_300(rep_u, dino, vid)
    del dino
    torch.cuda.empty_cache()

    build_i0_assets(ev_test + v9_units)
    print(f"Prepared all test DINOv2 + I_0 caches in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
