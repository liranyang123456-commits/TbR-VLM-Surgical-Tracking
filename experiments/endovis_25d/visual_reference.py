"""Paired devall test of an immutable first-frame visual reference, with a 512-view pool."""
import json
import zlib
from unittest.mock import patch

import cv2
import numpy as np
import torch

from vlm_devall import OUT, STEPS, LR, EV_CV, adapter_dir, get_units, save, training_set, t2, vt
from compare_pool_sizes import metrics

DEST = OUT / "visual_reference_512"
CASE = "v8_grasping_retractor_9"
PROMPT = ('Find the same instrument instance in the current image. Return its bounding box in '
          'pixel coordinates of the current image. Output JSON: [{"bbox_2d":[x1,y1,x2,y2]}]')


class TwoImages:
    def __init__(self, proc, reference):
        self.proc = proc
        self.reference = vt.to_pil(reference)

    def encode(self, current, answer=None):
        pil = vt.to_pil(current)
        images = [self.reference, pil]
        msg = [{"role":"user", "content":[
            {"type":"text","text":"Reference crop of the target instrument:"},
            {"type":"image","image":images[0]},
            {"type":"text","text":"Current image:"},
            {"type":"image","image":images[1]},
            {"type":"text","text":PROMPT}]}]
        prefix = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        if answer is None:
            return self.proc(text=[prefix+vt.ANSWER_PREFIX], images=images, return_tensors="pt").to(vt.DEVICE)
        x,y,w,h=answer
        text=json.dumps([{"bbox_2d":[round(x),round(y),round(x+w),round(y+h)]}])
        msg.append({"role":"assistant","content":text})
        full=self.proc.apply_chat_template(msg,tokenize=False)
        prefix_ids=self.proc(text=[prefix],images=images,return_tensors="pt")["input_ids"]
        enc=self.proc(text=[full],images=images,return_tensors="pt")
        n=prefix_ids.shape[1]
        assert enc["image_grid_thw"].shape[0]==2 and torch.equal(enc["input_ids"][:,:n],prefix_ids)
        labels=enc["input_ids"].clone()
        labels[:,:n]=-100
        enc["labels"]=labels
        return enc.to(vt.DEVICE)

    def train_inputs(self, proc, image, box, domain, prompt):
        return self.encode(image,box)


class ReferenceTracker(t2.SearchRegionTracker):
    def __init__(self, model, proc, inputs, unit, baseline):
        super().__init__(model,proc,"instrument",PROMPT,3.0,672)
        self.inputs=inputs
        self.frame=unit["init_frame"]
        self.last_box=unit["init_box"]
        self.inspect_case=unit["seq"]==CASE
        self.baseline=baseline

    @torch.no_grad()
    def _detect(self, image):
        enc=self.inputs.encode(image)
        out=self.model.generate(**enc,max_new_tokens=24,do_sample=False,use_cache=True)
        suffix=self.proc.batch_decode(out[:,enc["input_ids"].shape[1]:],skip_special_tokens=True)[0]
        return vt.parse_box(vt.ANSWER_PREFIX+suffix)

    def detect_around(self, image, ref):
        result,mode=super().detect_around(image,ref)
        self.frame+=1
        if result is not None:
            self.last_box=result
        if self.inspect_case and self.frame==27:
            rows=json.loads((OUT/CASE/"replay/overlaps.json").read_text())["frames"]
            truth=next(r["gt_boxes"] for r in rows if r["frame"]==27)
            original=self.baseline["pred"]["27"]
            report={"frame":27,"mode":mode,"box":self.last_box,"gt_boxes":truth,
                    "reference_ious":{k:vt.iou(v,self.last_box) for k,v in truth.items()},
                    "baseline_ious":{k:vt.iou(v,original) for k,v in truth.items()}}
            save(DEST/"frame27.json",report)
            print("Frame 27",report,flush=True)
        return result,mode


def run():
    units=get_units("endovis_devall")
    units.sort(key=lambda u:u["seq"]!=CASE)
    DEST.mkdir(exist_ok=True)
    names=sorted({EV_CV[u["meta"]["video"]]+"_sr" for u in units})
    model,proc=vt.load_model(tuple(names),trainable=True,adapter_paths={n:adapter_dir(n) for n in names})
    scores=[[],[]]
    pairs=[]
    for u in units:
        seq=u["seq"]
        path=DEST/(seq+".json")
        base=json.loads((OUT/seq/"affine_occlusion_full_pool512.json").read_text())
        if not path.exists():
            image=next(u["source"].frames(u["init_frame"],u["init_frame"]))[1]
            x,y,w,h=map(int,u["init_box"])
            reference=image[y:y+h,x:x+w].copy()
            assert reference.shape[:2]==(h,w)
            if not cv2.imwrite(str(DEST/(seq+"_reference.png")),reference):
                raise OSError(seq)
            inputs=TwoImages(proc,reference)
            seed=zlib.crc32(seq.encode())
            indices,batch=training_set(seq,"affine_occlusion_full",seed,512)
            adapter=EV_CV[u["meta"]["video"]]+"_sr"
            assert indices==base["indices"] and base["adapter"]==adapter and base["steps"]==STEPS
            torch.manual_seed(seed)
            # Keep the established optimiser and sampling order, changing only the model inputs.
            with patch.object(vt,"_train_inputs",inputs.train_inputs):
                handle=vt.adapt(model,proc,adapter,"instrument",batch,STEPS,LR,seed,PROMPT)
            try:
                assert len(handle["losses"])==STEPS and np.isfinite(handle["losses"]).all()
                tracker=ReferenceTracker(model,proc,inputs,u,base)
                raw,modes,_,duration,n=tracker.track(u)
                assert n==u["last_frame"]-u["init_frame"]
                pred=t2.hold_last(raw,u["init_box"])
                vals=[float(vt.iou(pred[f],u["gt"][f])) for f in u["eval_frames"]]
                save(path,dict(seq=seq,adapter=adapter,steps=STEPS,lr=LR,pool=512,indices=indices,
                               frames=u["eval_frames"],prompt=PROMPT,reference_box=u["init_box"],
                               losses=handle["losses"],seconds=duration,training_seconds=handle["seconds"],
                               pred=pred,modes=modes,per_frame_iou=vals,iou=float(np.mean(vals)),
                               off=int(np.sum(np.asarray(vals)<.1))))
            finally:
                vt.restore(handle)
        rec=json.loads(path.read_text())
        assert rec["frames"]==base["frames"] and rec["indices"]==base["indices"]
        for group,r in zip(scores,(base,rec)):
            group.append(r["per_frame_iou"])
        pairs.append(dict(seq=seq,video=u["meta"]["video"],baseline=base["iou"],reference=rec["iou"],
                          off_baseline=base["off"],off_reference=rec["off"],frames=len(rec["frames"])))
        print(seq,pairs[-1],flush=True)
    save(DEST/"summary.json",dict(baseline=metrics(scores[0]),reference=metrics(scores[1]),pairs=pairs))


if __name__=="__main__":
    run()
