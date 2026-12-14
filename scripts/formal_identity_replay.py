"""Counterfactual selection on the submitted DAM4SAM tracker's actual fallback boxes."""
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from reviewer_event_audit import OUT, ROOT, box_similarity, get_units, image, iou, load, native_boxes, outcome, subsequent, table
sys.path.insert(0,str(ROOT.parent / "experiments/endovis_25d"))
import render_crop_judge as scorer
import vlmtrack as vt


def main():
    model,proc=vt.load_base_model(False)
    model.eval()
    tokens=[proc.tokenizer.encode(c,add_special_tokens=False) for c in ("A","B")]
    assert all(len(t)==1 for t in tokens)
    tokens=[t[0] for t in tokens]
    pre="v2_endovis_tissue_ALL_"
    full=load(ROOT/(pre+"ShyA0_sr3_672_s48_t30_pk_Edam4sam_instrument.json"))
    engine=load(ROOT/(pre+"sam2only_pk_Edam4sam_instrument.json"))
    decisions,events,visible=[],[],[]
    for u in get_units("endovis"):
        s=u["seq"]
        v=u["meta"]["video"]
        engine_boxes=engine[s]["pred"]
        rec=full[s]
        boxes=native_boxes(v,u["init_frame"],u["last_frame"])
        ref_image=image(v,u["init_frame"])
        ref=scorer.tile(scorer.crop(ref_image,u["init_box"]))
        ref_hist=box_similarity(ref_image,u["init_box"])
        last={"hsv":u["init_box"],"qwen":u["init_box"]}
        tracks={m:{} for m in ("engine","full","hsv","qwen")}
        for t in range(u["init_frame"]+1,u["last_frame"]+1):
            k=str(t)
            left,right=engine_boxes[k],rec["pred"][k]
            mode=rec["modes"][k]
            if mode=="sam2":
                assert left==right
                last={"hsv":left,"qwen":left}
            elif mode.startswith("vlm_"):
                im=image(v,t)
                tick=time.perf_counter()
                d=float(box_similarity(im,right)@ref_hist-box_similarity(im,left)@ref_hist)
                hist_ms=1000*(time.perf_counter()-tick)
                torch.cuda.synchronize()
                tick=time.perf_counter()
                ab,ba=scorer.margins(model,proc,[scorer.board(ref,im,right,left),scorer.board(ref,im,left,right)],tokens)
                torch.cuda.synchronize()
                q_ms=1000*(time.perf_counter()-tick)
                last={"hsv":right if d>0 else left,"qwen":right if ab>ba else left}
                decisions.append(dict(seq=s,frame=t,mode=mode,hsv_margin=d,qwen_margin=ab-ba,hsv_ms=hist_ms,qwen_ms=q_ms))
            else:
                assert mode=="hold"
            for m,pred in dict(engine=left,full=right,**last).items():
                tracks[m][t]=pred
            if t in u["gt"]:
                visible.append(dict(seq=s,frame=t,**{m:iou(track[t],u["gt"][t]) for m,track in tracks.items()}))
        for a,b,stop in subsequent(u,boxes):
            row=dict(seq=s,first_absent=a+1,first_return=b,last_scored=stop)
            for m,track in tracks.items():
                result=outcome(u,boxes,track,b,stop)
                row[m+"_delay"]=result["delay"]
                row[m+"_wrong_first"]=result["wrong_first"]
                row[m+"_boxes_in_gap"]=sum(track[t] is not None for t in range(a+1,b))
            events.append(row)
    table("dam_decisions.csv",decisions)
    table("dam_events.csv",events)
    table("dam_frames.csv",visible)
    summary={"decisions":len(decisions),"visible_frames":len(visible),"events":len(events)}
    for m in tracks:
        delay=[r[m+"_delay"] for r in events if r[m+"_delay"] is not None]
        summary[m]=dict(recovered=len(delay),immediate=delay.count(0),median_delay=float(np.median(delay)),
            wrong_first=sum(e[m+"_wrong_first"] for e in events),
            unique=sum(e[m+"_delay"] is not None and e["engine_delay"] is None for e in events),
            lost=sum(e[m+"_delay"] is None and e["engine_delay"] is not None for e in events),
            rescue_frames=sum(r[m]>=.5 and r["engine"]<.1 for r in visible),
            harmed_frames=sum(r["engine"]>=.5 and r[m]<.1 for r in visible))
        if m in ("hsv","qwen"):
            summary[m]["mean_score_ms"]=float(np.mean([r[m+"_ms"] for r in decisions]))
            summary[m]["choose_vlm"]=sum(r[m+"_margin"]>0 for r in decisions)
    (OUT/"dam_summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))


if __name__=="__main__":
    main()

