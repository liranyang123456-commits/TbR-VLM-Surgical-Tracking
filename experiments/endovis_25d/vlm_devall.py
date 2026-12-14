"""Full-frame first-frame adaptation and causal standalone VLM evaluation on EndoVis devall."""
import argparse
import json
import os
import time
import zlib

import cv2
import numpy as np
import torch

from full_frame_views import prompted_mask
from pilot import HERE, load_depth
from eval_units import get_units
from run_v2 import EV_CV, LR, PROMPT_VARIANTS
from select_adapter import adapter_dir
import tracker2 as t2
import vlmtrack as vt

OUT = HERE / "outputs" / "vlm_devall_1024"
COUNT, STEPS = 1024, 48
ARMS = ("original_2d_full", "affine_occlusion_full")


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def prepare(units):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    depth = load_depth()
    sam = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", t2.SAM2_CKPT, device="cuda"))
    for u in units:
        folder = OUT / u["seq"]
        folder.mkdir(exist_ok=True)
        if (folder/"source.json").exists():
            continue
        im = next(u["source"].frames(u["init_frame"], u["init_frame"]))[1]
        assert im.shape == (512, 512, 3)
        z, conf, intrinsics = depth(im)
        with torch.inference_mode():
            sam.set_image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            mask = prompted_mask(sam, u["init_box"])
        if not mask.any() or not np.isfinite(z).all():
            raise ValueError(u["seq"])
        write_image(folder/"source.png", im)
        write_image(folder/"mask.png", mask*255)
        np.savez_compressed(folder/"depth.npz", depth=z, confidence=conf, K=intrinsics)
        save(folder/"source.json", {"frame": u["init_frame"], "box": list(map(float,u["init_box"]))})
        print("Prepared", u["seq"], flush=True)


def render_global(image, mask, donor, rng, occlusion, grid):
    h,w = mask.shape
    x,y,bw,bh = cv2.boundingRect(mask)
    center = np.array([x+bw/2,y+bh/2])
    scale, aspect = rng.uniform(.65,1.45), rng.uniform(.85,1.18)
    rotation = cv2.getRotationMatrix2D((0,0), rng.uniform(-40,40), scale)[:, :2]
    linear = rotation @ np.array([[aspect,rng.uniform(-.16,.16)],[rng.uniform(-.16,.16),1/aspect]])
    matrix = np.column_stack([linear, center+rng.uniform(-.15,.15,2)*[w,h]-linear@center])
    # Constant padding avoids mirrored duplicate targets at frame boundaries.
    background = tuple(float(v) for v in image[0,0])
    rgb = cv2.warpAffine(image,matrix,(w,h),borderValue=background)
    visible = cv2.warpAffine(mask,matrix,(w,h),flags=cv2.INTER_NEAREST)
    if visible.sum() < max(50, .25*mask.sum()*abs(np.linalg.det(linear))):
        return None
    if occlusion:
        x,y,bw,bh = cv2.boundingRect(visible)
        angle = rng.uniform(0,2*np.pi)
        cx,cy = x+bw*(.5+.6*np.cos(angle)), y+bh*(.5+.6*np.sin(angle))
        yy,xx = grid
        radius = ((xx-cx)/bw)**2 + ((yy-cy)/bh)**2
        cover = radius <= np.quantile(radius[visible>0],occlusion)
        patch = cv2.warpAffine(donor,matrix,(w,h),borderMode=cv2.BORDER_REFLECT_101)
        rgb[cover] = patch[cover]
        visible[cover] = 0
    box = cv2.boundingRect(visible)
    if min(box[2:]) < 8:
        return None
    return rgb, box, matrix.tolist()


def render_pool(seq):
    folder = OUT / seq
    manifest = folder/"views.json"
    if manifest.exists():
        return
    image = cv2.imread(str(folder/"source.png"))
    mask = (cv2.imread(str(folder/"mask.png"),0)>0).astype(np.uint8)
    clean = cv2.inpaint(image,cv2.dilate(mask,np.ones((5,5),np.uint8)),4,cv2.INPAINT_TELEA)
    donor = cv2.warpAffine(clean,np.float32([[1,0,118],[0,1,-97]]),(512,512),borderMode=cv2.BORDER_REFLECT_101)
    seed = zlib.crc32(seq.encode())
    grid = np.ogrid[:512,:512]
    images = folder/"affine"
    images.mkdir(exist_ok=True)
    rows = []
    for i in range(COUNT):
        rng = np.random.default_rng([seed,i])
        occ = (0,.15,.30,.45)[i%4]
        for attempt in range(100):
            result = render_global(image, mask, donor, rng, occ, grid)
            if result is not None:
                break
        else:
            raise ValueError(f"No valid box for {seq} {i}")
        rgb, box, matrix = result
        filename = f"{i:04}.jpg"
        write_image(images/filename, rgb)
        rows.append({"image":filename,"box":box,"matrix":matrix,"occlusion":occ})
    save(manifest,rows)
    print("Rendered",seq,COUNT,flush=True)


def training_set(seq, arm, seed, pool_size=COUNT):
    folder = OUT/seq
    image = cv2.imread(str(folder/"source.png"))
    box = json.loads((folder/"source.json").read_text())["box"]
    indices = np.concatenate([np.random.default_rng([seed,917,i]).choice(
        np.arange(i,pool_size,4),STEPS//4,replace=False) for i in range(4)])
    manifest = json.loads((folder/"views.json").read_text())
    mask = cv2.imread(str(folder/"mask.png"),0) if arm=="affine_no_occlusion" else None
    batch = []
    for i in indices:
        if arm == "original_2d_full":
            rgb,b = vt.render_tbr(image,box,np.random.default_rng([seed,int(i)]),translate=.30)
            ok, encoded = cv2.imencode(".jpg",rgb)
            if not ok:
                raise OSError("JPEG encoding failed")
            rgb = cv2.imdecode(encoded,cv2.IMREAD_COLOR)
        elif arm=="affine_no_occlusion":
            entry = manifest[int(i)]
            matrix = np.asarray(entry["matrix"],dtype=np.float64)
            rgb = cv2.warpAffine(image,matrix,(512,512),borderValue=tuple(map(float,image[0,0])))
            full_mask = cv2.warpAffine(mask,matrix,(512,512),flags=cv2.INTER_NEAREST)
            b = cv2.boundingRect(full_mask)
            ok,encoded = cv2.imencode(".jpg",rgb)
            if not ok:
                raise OSError("JPEG encoding failed")
            rgb = cv2.imdecode(encoded,cv2.IMREAD_COLOR)
            if entry["occlusion"]==0:
                assert list(b)==entry["box"] and np.array_equal(rgb,cv2.imread(str(folder/"affine"/entry["image"])))
        else:
            entry = manifest[int(i)]
            rgb,b = cv2.imread(str(folder/"affine"/entry["image"])), entry["box"]
        if rgb is None or min(b[2:])<=0:
            raise ValueError(f"Invalid view {seq} {i}")
        batch.append((rgb,b))
    return indices.tolist(), batch


def track(units, pool_size=COUNT, arms=None):
    names = sorted({EV_CV[u["meta"]["video"]]+"_sr" for u in units})
    model, proc = vt.load_model(tuple(names), trainable=True, adapter_paths={n:adapter_dir(n) for n in names})
    prompt = PROMPT_VARIANTS["instrument"]["P0"]
    for u in units:
        seq = u["seq"]
        for arm in (arms or (ARMS if pool_size==COUNT else (ARMS[1],))):
            path = OUT/seq/(arm+("" if pool_size==COUNT else f"_pool{pool_size}")+".json")
            if path.exists():
                continue
            seed = zlib.crc32(seq.encode())
            indices, batch = training_set(seq,arm,seed,pool_size)
            adapter = EV_CV[u["meta"]["video"]]+"_sr"
            torch.manual_seed(seed)
            handle = vt.adapt(model,proc,adapter,"instrument",batch,STEPS,LR,seed,prompt=prompt)
            try:
                if not np.isfinite(handle["losses"]).all():
                    raise ValueError("Non-finite adaptation loss")
                tracker = t2.SearchRegionTracker(model,proc,"instrument",prompt,3.0,672)
                raw,modes,_,seconds,n = tracker.track(u)
                assert n == u["last_frame"]-u["init_frame"]
                pred = t2.hold_last(raw,u["init_box"])
                vals = [float(vt.iou(pred[f],u["gt"][f])) for f in u["eval_frames"]]
                save(path,dict(seq=seq, arm=arm, pool_size=pool_size, adapter=adapter, steps=STEPS, lr=LR, indices=indices,
                               losses=handle["losses"], seconds=seconds, training_seconds=handle["seconds"],
                               frames=u["eval_frames"], iou=float(np.mean(vals)), per_frame_iou=vals,
                               pred=pred, modes=modes, off=int(np.sum(np.array(vals)<.1))))
                print("Tracked",seq,arm,round(np.mean(vals),4),flush=True)
            finally:
                vt.restore(handle)


def report(units):
    pairs = []
    for u in units:
        files = [OUT/u["seq"]/(arm+".json") for arm in ARMS]
        if all(path.exists() for path in files):
            a,b = [json.loads(path.read_text()) for path in files]
            assert a["frames"]==b["frames"]==u["eval_frames"] and a["indices"]==b["indices"]
            pairs.append((a,b))
    if len(pairs) != len(units):
        raise RuntimeError(f"Only {len(pairs)} of {len(units)} pairs are complete")
    totals = {}
    for index, arm in enumerate(ARMS):
        rows = [pair[index] for pair in pairs]
        values = np.concatenate([r["per_frame_iou"] for r in rows])
        totals[arm] = dict(macro_iou=float(np.mean([r["iou"] for r in rows])),
                           frame_iou=float(values.mean()), off_rate=float((values<.1).mean()),
                           off=int((values<.1).sum()), frames=len(values))
    save(OUT/"summary.json",dict(units=len(pairs), metrics=totals,
         paired=[dict(seq=a["seq"],baseline=a["iou"],affine=b["iou"],
                      baseline_off=a["off"],affine_off=b["off"],frames=len(a["frames"])) for a,b in pairs]))
    print(totals,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare","render","track","track512","v8noocc","report","all"))
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True,parents=True)
    units = get_units("endovis_devall")
    if stage in ("prepare","all"):
        prepare(units)
        torch.cuda.empty_cache()
    if stage in ("render","all"):
        cv2.setNumThreads(2)
        for unit in units:
            render_pool(unit["seq"])
    if stage in ("track","all"):
        track(units)
    if stage=="track512":
        track(units,512)
    if stage=="v8noocc":
        track([u for u in units if u["seq"]=="v8_grasping_retractor_9"],arms=("affine_no_occlusion",))
    if stage in ("report","all"):
        report(units)
