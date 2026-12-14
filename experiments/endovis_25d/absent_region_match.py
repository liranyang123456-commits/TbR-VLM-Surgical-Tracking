"""Fold-local target-absence readout for the fixed one-step memory tracker."""
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

E = Path(__file__).resolve().parent
ROOT = E / "outputs/vlm_devall_1024"
MEM = ROOT / "previous_frame_match"
DEST = ROOT / "absent_region_match"
GRID = 24
ARMS = ("native_empty", "learned_empty", "empty_reset", "corroborated_empty")
OPERATING_QUANTILE = .025


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False), encoding="utf8")
    temp.replace(p)


def coverage(mask):
    return cv2.resize(mask.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA).ravel()


def reference(features, mask):
    area = coverage(mask)
    fg = area >= max(.15, .5 * area.max())
    if not fg.any():
        raise ValueError("Empty first-frame reference")
    around = cv2.dilate(fg.reshape(GRID, GRID).astype(np.uint8), np.ones((5, 5), np.uint8)).ravel() > 0
    bg = around & (area < .08)
    def sample(selected):
        indices = np.flatnonzero(selected)
        return features[indices[np.linspace(0,len(indices)-1,min(64,len(indices)),dtype=int)]].astype(np.float32)
    return sample(fg), sample(bg)


def affinities(ref, image):
    fg, bg = ref
    image = image.astype(np.float32)
    sim = image @ fg.T
    rival = np.max(image @ bg.T, axis=1) if len(bg) else np.zeros(len(image))
    return sim, sim.max(1), rival


def evidence(aff, keep):
    sim, best, bg = aff
    best = best[keep]
    margin = best - bg[keep]
    if len(best) < 8:
        raise ValueError("Insufficient scene patches")
    def peaks(a):
        top = np.partition(a, -8)[-8:]
        return [top.max(), np.sort(top)[-3:].mean(), top.mean()]
    # In addition to the best local matches, measure how much of the
    # first-frame reference can still be explained by patches in this frame.
    reference_matches = sim[keep].max(axis=0)
    return peaks(best) + peaks(margin) + list(np.quantile(reference_matches, [.25,.5,.9]))


def training_examples(video, features):
    folder = ROOT / f"fourfold_multiframe_mesh/clips/v{video}"
    times = read(folder / "clip.json")["frames"]
    assert len(times) == 4 and times == list(range(times[0],times[0]+4))
    X, y = [], []
    with np.load(folder / "masks.npz") as arrays:
        for oid in arrays.files:
            masks = arrays[oid]
            if masks[0].sum() < 128:
                continue
            ref = reference(features[times[0]], masks[0])
            for i, t in enumerate(times[1:], 1):
                area = coverage(masks[i])
                target = area > .01
                if area.sum() < 1 or target.all():
                    continue
                aff = affinities(ref, features[t])
                all_patches = np.ones(len(area), bool)
                X.append(evidence(aff, all_patches)); y.append(1)
                # Preserve one side of each instrument as a visible positive.
                yy, xx = np.unravel_index(np.flatnonzero(target), (GRID, GRID))
                axis = np.indices((GRID,GRID))[int(np.ptp(xx) >= np.ptp(yy))].ravel()
                for coord in (axis, -axis):
                    cut = np.quantile(coord[target], .25)
                    keep = ~target | (coord <= cut)
                    X.append(evidence(aff, keep)); y.append(1)
                # A counterfactual empty scene retains other instruments and
                # background. Erasure is in feature space, not a new RGB image.
                X.append(evidence(aff, ~target)); y.append(0)
    return np.asarray(X), np.asarray(y)


def fit(train, data):
    def model(videos):
        X, y = (np.concatenate([data[v][i] for v in videos]) for i in (0, 1))
        return make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=300)).fit(X,y)
    pos = []
    for v in train:
        inner = model([x for x in train if x != v])
        X,y = data[v]
        pos.extend(inner.decision_function(X[y==1]))
    return model(train), float(min(0., np.quantile(pos, OPERATING_QUANTILE)))


def decisions(seq, alt, video, features, model, cutoff):
    with np.load(MEM/"fields"/seq/(alt+".npz")) as f:
        times = f["times"].tolist()
        native = f["presence"]
    start = times[0]-1
    assert times == list(range(start+1,times[-1]+1))
    with np.load(MEM/f"candidates/v{video}/{start:04d}.npz") as f:
        idx = f["init_keys"].tolist().index(seq+"|"+alt)
        mask = np.unpackbits(f["init_masks"][idx]).reshape(64,64)
    ref = reference(features[start],mask)
    all_patches = np.ones(GRID**2,bool)
    X = [evidence(affinities(ref,features[t]),all_patches) for t in times]
    score = model.decision_function(X)
    return {t:dict(native=float(p), appearance=float(q), native_empty=bool(p<0),
                   learned_empty=bool(p<0 or q<cutoff)) for t,p,q in zip(times,native,score,strict=True)}


def region_agreement(a,b):
    if a is None or b is None:
        return 0.
    x,y,w,h=a
    u,v,s,t=b
    inter=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
    return inter/max(w*h+s*t-inter,1)


def add_spatial_check(video, seq, flags):
    for t in sorted(set().union(*(f.keys() for f in flags.values()))):
        with np.load(MEM/f"candidates/v{video}/{t:04d}.npz") as z:
            private={key:box.tolist() for key,box in zip(z["keys"],z["boxes"]) if key!="grid"}
        for alt,series in flags.items():
            if t in series:
                series[t]["point_box"]=private.get(seq+"|"+alt)


def pick(arm, flags, frame, memory_box, independent_box):
    if arm == "corroborated_empty":
        now=flags[frame]
        twice=now["learned_empty"] and flags.get(frame-1,{}).get("learned_empty",False)
        return None if twice and region_agreement(memory_box,now["point_box"])<.25 else memory_box
    key = "native_empty" if arm == "native_empty" else "learned_empty"
    if flags[frame][key]:
        return None
    if arm == "empty_reset" and frame-1 in flags and flags[frame-1][key]:
        return independent_box
    return memory_box


def run():
    folds = read(ROOT/"first_frame_corpus/folds.json")["folds"]
    feats = {v:np.load(ROOT/f"visual_memory_dev/vision_v{v}.npy",mmap_mode="r") for v in range(1,9)}
    train_data = {v:training_examples(v,feats[v]) for v in feats}
    record = {}
    for fold,cfg in folds.items():
        train, held = cfg["train_videos"], cfg["holdout"]
        assert len(train)==6 and len(held)==2 and not set(train)&set(held)
        model,cut = fit(train,train_data)
        record[fold] = dict(train=train, held_out=held, cutoff=cut, training_examples=sum(len(train_data[v][1]) for v in train))
        for v in held:
            for path in sorted((MEM/"one_step_memory").glob(f"v{v}_*.json")):
                seq = path.stem
                base = read(path)
                current = read(MEM/"region_current"/path.name)
                orig = read(ROOT/"fourfold_filtered_support"/fold/"dual/match/step48"/path.name)
                assert orig["steps"]==len(orig["indices"])==48
                assert len(read(ROOT/"shaft_crop_judge/pools"/seq/"views.json"))==512
                flags = {a:decisions(seq,a,v,feats[v],model,cut) for a in [seq]+[p["other"] for p in base["probes"]]}
                add_spatial_check(v,seq,flags)
                write(DEST/"scores"/path.name,flags)
                for arm in ARMS:
                    raw = {t:pick(arm,flags[seq],int(t),b,current["raw"][t]) for t,b in base["raw"].items()}
                    probes = []
                    for p,pc in zip(base["probes"],current["probes"],strict=True):
                        alt=p["other"]
                        assert alt == pc["other"]
                        frames = []
                        for i,j in zip(p["frames"],pc["frames"],strict=True):
                            t=i["frame"]
                            assert t==j["frame"] and raw[str(t)]==pick(arm,flags[seq],t,i["original"],j["original"])
                            frames.append(dict(frame=t,original=raw[str(t)],swapped=pick(arm,flags[alt],t,i["swapped"],j["swapped"])))
                        probes.append(dict(other=alt,frames=frames))
                    write(DEST/arm/path.name,dict(seq=seq,video=v,frames=base["frames"],raw=raw,probes=probes))
        print(fold,record[fold],flush=True)
    write(DEST/"protocol.json",dict(folds=record,upper_false_empty_training_quantile=OPERATING_QUANTILE,
          variants=list(ARMS),position_appearance_weight=.05,adaptation_steps=48,pool_size=512,
          corroboration="Exploratory follow-up after seeing the learned gate: 2 consecutive weak presence frames and same-frame region vs private point-mask box IoU below 0.25. No new learned weights or forward pass.",
          selection="Operating threshold from held-one-training-video-out partial and full positive scores; capped at equal odds. No held-out masks for tuning."))


if __name__=="__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        run()

