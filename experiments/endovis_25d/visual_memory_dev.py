"""Causal dev-only visual memory ablation. No future frames, tracker engines or supervision after initialization."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors import safe_open

from frame_match_results import aggregate
from query_swap_views import DEST as HISTORY
from replay import iou
from vlm_devall import OUT, get_units, save, vt

DEST=OUT/"visual_memory_dev"
N=24
SIDE=28*N


def normalized(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-7)


def extract(sets):
    from transformers import AutoConfig, AutoProcessor
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
    modelpath=Path(vt.BASE)
    config=AutoConfig.from_pretrained(modelpath).vision_config
    net=Qwen2_5_VisionTransformerPretrainedModel(config).to(dtype=torch.bfloat16)
    index=json.loads((modelpath/"model.safetensors.index.json").read_text())["weight_map"]
    keys={k:v for k,v in index.items() if k.startswith("visual.")}
    weights={}
    for shard in sorted(set(keys.values())):
        with safe_open(str(modelpath/shard),framework="pt") as f:
            weights.update({k[7:]:f.get_tensor(k) for k,v in keys.items() if v==shard})
    net.load_state_dict(weights,strict=True)
    del weights
    net.cuda().eval()
    proc=AutoProcessor.from_pretrained(modelpath).image_processor
    gen=torch.Generator().manual_seed(912)
    projection=torch.randn(config.out_hidden_size,128,generator=gen).cuda()
    with torch.inference_mode():
        for v,units in sets.items():
            file=DEST/f"vision_v{v}.npy"
            if file.exists():continue
            ims=[]; features=[]
            source=units[0]["source"]
            end=max(u["last_frame"] for u in units)
            for t,bgr in source.frames(0,end):
                ims.append(vt.to_pil(cv2.resize(bgr,(SIDE,SIDE))))
                if len(ims)==4 or t==end:
                    p=proc(images=ims,return_tensors="pt").to("cuda")
                    out=net(p.pixel_values.bfloat16(),grid_thw=p.image_grid_thw).pooler_output
                    x=out.float().reshape(len(ims),N*N,-1)
                    x=torch.nn.functional.layer_norm(x,(x.shape[-1],))
                    x=(x-x.mean(1,keepdim=True)) @ projection
                    features.extend(torch.nn.functional.normalize(x,dim=-1).half().cpu().numpy())
                    ims=[]
            assert len(features)==end+1
            tmp=file.with_suffix(".partial.npy")
            np.save(tmp,np.asarray(features));os.replace(tmp,file)
            print("Features",v,flush=True)


def color_features(image):
    small=cv2.resize(image,(N*3,N*3),interpolation=cv2.INTER_AREA)
    lab=cv2.cvtColor(small,cv2.COLOR_BGR2LAB).astype(np.float32)
    row=lab.reshape(N,3,N,3,3).transpose(0,2,1,3,4).reshape(N*N,-1)
    return normalized(row-row.mean(axis=0))


def seed_mask(image,box):
    x,y,w,h=map(int,box); x=max(1,x);y=max(1,y)
    rect=(x,y,min(w,511-x),min(h,511-y))
    mask=np.zeros((512,512),np.uint8)
    cv2.setRNGSeed(182)
    cv2.grabCut(image,mask,rect,None,None,3,cv2.GC_INIT_WITH_RECT)
    fg=((mask&1)>0).astype(np.float32)
    if fg.sum()<max(25,.025*w*h):
        fg[y:y+rect[3],x:x+rect[2]]=1
    return cv2.resize(fg,(N,N),interpolation=cv2.INTER_AREA).reshape(-1)


def affinities(x,z,penalty=None):
    sim=x @ z.T
    if penalty is not None:sim-=penalty
    idx=np.argpartition(sim,-5,axis=1)[:,-5:]
    val=np.take_along_axis(sim,idx,axis=1)
    wt=np.exp((val-val.max(1,keepdims=True))/.035)
    return idx,wt/wt.sum(1,keepdims=True)


def transfer(neighbors,mask):
    idx,wt=neighbors
    return (wt*mask[idx]).sum(1)


def decode(p,prev):
    seg=(p.reshape(N,N)>=.42).astype(np.uint8)
    count,labels,stats,centroids=cv2.connectedComponentsWithStats(seg,8)
    if count==1:return None,prev
    masses=np.bincount(labels.ravel(),weights=p,minlength=count)[1:]
    chosen=1+np.argmax(masses)
    keep=labels==chosen
    x,y,w,h=stats[chosen,:4]*512/N
    return [float(x),float(y),float(w),float(h)],keep.reshape(-1).astype(np.float32)


def evaluate_video(v,units,alg,frames,features):
    end=len(frames)-1
    points=np.stack(np.meshgrid(np.arange(N),np.arange(N)),axis=-1).reshape(-1,2).astype(np.float32)
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    states={}; tracks={}; requested={}
    for u in units:
        archived=next(HISTORY.glob(f"*/match/step0/{u['seq']}.json"))
        record=json.loads(archived.read_text())
        targets={u["seq"]:u["init_box"]}|{p["other"]:p["alternate_reference_box"] for p in record["probes"]}
        for seq,box in targets.items():
            key=(u["init_frame"],tuple(box))
            requested[key]=box
            tracks.setdefault(key,{})
    for t in range(end+1):
        x=features[t].astype(np.float32)
        if t and states and alg!="qwen_static":
            curr,old=[cv2.resize(cv2.cvtColor(frames[j],cv2.COLOR_BGR2GRAY),(256,256)) for j in (t,t-1)]
            flow=cv2.resize(dis.calc(curr,old,None),(N,N),interpolation=cv2.INTER_AREA).reshape(-1,2)*(N/256)
            mapped=points+flow
            dist=((mapped[:,None]-points[None])**2).sum(-1)
            near=affinities(x,features[t-1].astype(np.float32),np.minimum(dist,400)*.006)
            nearest=np.round(mapped).astype(int).clip(0,N-1)
            flat=nearest[:,1]*N+nearest[:,0]
        anchors={}
        for key,(anchor,previous) in list(states.items()):
            start=key[0]
            if start not in anchors:anchors[start]=affinities(x,features[start].astype(np.float32))
            direct=transfer(anchors[start],anchor)
            p=direct if alg=="qwen_static" else .32*direct+.49*transfer(near,previous)+.19*previous[flat]
            box,nextmask=decode(p,previous)
            tracks[key][t]=box
            states[key]=(anchor,nextmask)
        for key,box in requested.items():
            if key[0]==t:
                mask=seed_mask(frames[t],box)
                states[key]=(mask,mask)
    files=[]
    byname={u["seq"]:u for u in units}
    for u in units:
        init=u["init_frame"]
        raw=tracks[(init,tuple(u["init_box"]))]
        frames_eval=u["eval_frames"]
        vals=[iou(raw[f],u["gt"][f]) for f in frames_eval]
        archived=json.loads(next(HISTORY.glob(f"*/match/step0/{u['seq']}.json")).read_text())
        probes=[]
        for group in archived["probes"]:
            alt=tracks[(init,tuple(group["alternate_reference_box"]))]
            other=byname[group["other"]]; detail=[]
            for f in (item["frame"] for item in group["frames"]):
                before=[iou(raw[f],gt["gt"][f]) for gt in (u,other)]
                after=[iou(alt[f],gt["gt"][f]) for gt in (u,other)]
                detail.append(dict(frame=f,original=raw[f],swapped=alt[f],before=before,after=after,
                                   original_good=before[0]>=.5 and before[0]>before[1],
                                   swapped_good=after[1]>=.5 and after[1]>after[0]))
            probes.append(dict(other=other["seq"],frames=detail))
        last=u["init_box"]; held={}
        for f,box in raw.items():
            if box is not None:last=box
            held[f]=last
        row=dict(seq=u["seq"],video=v,raw={str(f):b for f,b in raw.items() if f<=u["last_frame"]},frames=frames_eval,
                 per_frame_iou=vals,hold_last_iou=[iou(held[f],u["gt"][f]) for f in frames_eval],probes=probes)
        save(DEST/alg/(u["seq"]+".json"),row)
        files.append(row)
    return files


def main():
    import sys
    cv2.setNumThreads(2)
    units=get_units("endovis_devall")
    sets={v:[u for u in units if u["meta"]["video"]==v] for v in (8,7,6,5,4,3,2,1)}
    DEST.mkdir(exist_ok=True)
    if "--extract" in sys.argv:
        extract(sets)
        return
    for alg in sys.argv[1:]:
        (DEST/alg).mkdir(exist_ok=True)
        allrows=[]
        for v,group in sets.items():
            end=max(u["last_frame"] for u in group)
            frames=[im for _,im in group[0]["source"].frames(0,end)]
            features=([color_features(im) for im in frames] if alg=="color_time"
                      else np.load(DEST/f"vision_v{v}.npy",mmap_mode="r"))
            allrows.extend(evaluate_video(v,group,alg,frames,features))
            print(alg,v,flush=True)
        a=aggregate(allrows)
        assert (a["tracking"]["n"],a["swap"]["pair_frames"],a["swap"]["clips"])==(4283,781,35)
        save(DEST/(alg+".json"),a)
        print(alg,a["tracking"],a["swap"],flush=True)


if __name__=="__main__":
    main()
