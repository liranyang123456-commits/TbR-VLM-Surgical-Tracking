"""Post-hoc EndoVis audits; consumes archived predictions and native instance annotations."""
import argparse
import csv
import json
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from common import RESULTS, iou
from eval_units import REF_EV17, REF_SPLIT, get_units

ROOT = Path(RESULTS)
JUDGE = ROOT.parent / "experiments/endovis_25d/outputs/vlm_devall_1024/symmetric_crop_judge"
OUT = ROOT / "reviewer_event_audit"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def folder(v, kind):
    return Path(REF_EV17) / REF_SPLIT[v] / kind / f"seq_{v}"


@lru_cache(maxsize=16)
def image(v, t):
    im = cv2.imread(str(folder(v, "JPEGImages") / f"{t:05d}.png"))
    if im is None or im.shape[:2] != (512, 512):
        raise ValueError((v, t))
    return im


def box_similarity(frame, box):
    x, y, w, h = box
    x0, y0 = np.clip(np.floor([x, y]), 0, 512).astype(int)
    x1, y1 = np.clip(np.ceil([x+w, y+h]), 0, 512).astype(int)
    if x0 >= x1 or y0 >= y1:
        return np.zeros(128, np.float32)
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    return np.sqrt(hist / hist.sum())


def native_boxes(v, start, stop):
    boxes = {}
    for t in range(start, stop + 1):
        with Image.open(folder(v, "Annotations") / f"{t:05d}.png") as im:
            mask = np.array(im)
        sy, sx = mask.shape
        boxes[t] = {}
        for oid in np.unique(mask):
            if oid == 0:
                continue
            y, x = np.where(mask == oid)
            boxes[t][int(oid)] = [float(x.min()*512/sx), float(y.min()*512/sy),
                                  float((1+x.max()-x.min())*512/sx), float((1+y.max()-y.min())*512/sy)]
    return boxes


def score(unit, t, pred, boxes):
    oid = int(unit["seq"].rsplit("_", 1)[1])
    target = boxes[t].get(oid)
    if target is None:
        return 0., False
    ov = iou(pred, target) if pred is not None else 0.
    wrong = max((iou(pred, b) for k, b in boxes[t].items() if k != oid and pred is not None), default=0.)
    return ov, wrong >= .5 and wrong > ov


def subsequent(u, boxes):
    oid = int(u["seq"].rsplit("_", 1)[1])
    seen = [t for t in range(u["init_frame"], u["last_frame"]+1) if oid in boxes[t]]
    for last, first in zip(seen, seen[1:]):
        if first > last + 1:
            stop = first
            while stop < u["last_frame"] and oid in boxes[stop+1]:
                stop += 1
            yield last, first, stop


def outcome(u, boxes, choices, first, stop):
    vals = [score(u, t, choices[t], boxes) for t in range(first, stop+1)]
    ok = [i for i,(ov,wrong) in enumerate(vals) if ov >= .5 and not wrong]
    return {"delay": ok[0] if ok else None, "wrong_first": int(vals[0][1]), "observed_frames":len(vals)}


def audit(dev, reviews=None, reviewed=None):
    units = get_units("endovis_devall" if dev else "endovis")
    if dev:
        native_engine = load(ROOT / "engine_samurai_endovis_devall.json")
        with (JUDGE / "frames.csv").open() as f:
            archived = {(row["seq"], int(row["frame"])): row for row in csv.DictReader(f) if row["engine"]=="samurai"}
    else:
        prefix = "v2_endovis_tissue_ALL_"
        full = load(ROOT / (prefix+"ShyA0_sr3_672_s48_t30_pk_Edam4sam_instrument.json"))
        eng = load(ROOT / (prefix+"sam2only_pk_Edam4sam_instrument.json"))
        samurai = load(ROOT/"deep2_endovis.json")["samurai"]
    frame_rows, event_rows = [], []
    for v0, group in groupby(sorted(units, key=lambda u:u["meta"]["video"]), key=lambda u:u["meta"]["video"]):
        group = list(group)
        box = native_boxes(v0, min(u["init_frame"] for u in group), max(u["last_frame"] for u in group))
        cats = load(Path(REF_EV17)/REF_SPLIT[v0]/"Meta"/f"seq_{v0}.json")["info"]["category"]
        for u in group:
            s = u["seq"]
            oid = int(s.rsplit("_",1)[1])
            if dev:
                lost_run = 0
                raw = load(JUDGE/(s+".json"))["rows"]
                ref = box_similarity(image(v0,u["init_frame"]), u["init_box"])
            choices = {}
            official = set(u["eval_frames"])
            for t in range(u["init_frame"]+1,u["last_frame"]+1):
                k=str(t)
                if dev:
                    r=raw[k]
                    options = [r["samurai"],r["vlm"]]
                    im=image(v0,t)
                    sim=[float(box_similarity(im,b)@ref) for b in options]
                    vote=r["samurai_scores"]
                    # Identical tie policy and invocation on every frame for both selectors.
                    pair = {"engine":options[0],"appearance":options[int(sim[1]>sim[0])],
                            "judge":options[int(vote["ab"]>vote["ba"])]}
                    record = native_engine[s]
                    engine_box, conf = record["box"].get(k), record["score"].get(k)
                    confident = engine_box is not None and (conf is None or conf >= 0)
                    lost_run = 0 if confident else lost_run + 1
                    trigger = lost_run > 0 and (lost_run <= 10 or lost_run % 5 == 0)
                    for name in ("appearance", "judge"):
                        pair[name + "_gate"] = pair[name] if trigger else pair["engine"]
                    if t in official:
                        saved=archived[s,t]
                        assert abs(iou(options[0],u["gt"][t])-float(saved["engine_iou"]))<1e-6
                        assert abs(iou(options[1],u["gt"][t])-float(saved["vlm_iou"]))<1e-6
                else:
                    # Use the same frame-by-frame output as the formal baseline table.
                    pair={"engine":eng[s]["pred"][k],"hybrid":full[s]["pred"][k],
                          "samurai":samurai[s]["pred"][k]}
                for name,pred in pair.items():
                    choices.setdefault(name,{})[t]=pred
                if t not in official:
                    continue
                same = [b for o,b in box[t].items() if o!=oid and cats.get(str(o))==cats.get(str(oid))]
                rr=dict(seq=s,video=v0,frame=t,covisible_same=int(bool(same)))
                if dev:
                    rr["trigger"] = int(trigger)
                for name,pred in pair.items():
                    ov=iou(pred,u["gt"][t]) if pred is not None else 0.
                    other=max((iou(pred,b) for b in same if pred is not None),default=0.)
                    rr[name]=ov
                    rr[name+"_wrong_same"]=int(other>=.5 and other>ov)
                frame_rows.append(rr)
            for last,first,stop in subsequent(u,box):
                event=dict(seq=s,video=v0,object_id=oid,last_visible=last,first_absent=last+1,
                           first_return=first,last_scored=stop,absent_frames=first-last-1)
                for name, tracks in choices.items():
                    out=outcome(u,box,tracks,first,stop)
                    event[name+"_delay"]=out["delay"]
                    event[name+"_wrong_first"]=out["wrong_first"]
                    event[name+"_boxes_in_gap"]=sum(tracks[t] is not None for t in range(last+1,first))
                event_rows.append(event)
                if reviews is not None:
                    cohort_name="development" if dev else "formal"
                    key=f"{cohort_name}_{s}_{last+1}_{first}"
                    if key in reviews:
                        r=reviews[key]
                        confirmed_absence = r.get("visibility") == "absent" or r["state"] in {"occlusion","out","mixed"}
                        record=dict(id=key, cohort=cohort_name, state=r["state"], identity=r["identity"], reviewer=r["reviewer"],
                                    confirmed_absence=confirmed_absence, cause=r.get("cause",r["state"]))
                        reviewed.append(record)
                        if confirmed_absence and r["identity"]=="same":
                            a,b=r["a"],r["b"]
                            valid=(isinstance(a,int) and isinstance(b,int) and
                                   u["init_frame"]<a<b<=u["last_frame"] and a-1>=u["init_frame"])
                            if not valid or oid not in box[b] or oid not in box[a-1]:
                                record["status"]="needs manual boundary box"
                                continue
                            end=b
                            while end<u["last_frame"] and oid in box[end+1]:
                                end+=1
                            record.update(status="eligible",first_absent=a,first_return=b,gap_frames=b-a)
                            for name,track in choices.items():
                                out=outcome(u,box,track,b,end)
                                record[name+"_delay"]=out["delay"]
                                record[name+"_wrong_first"]=out["wrong_first"]
                                record[name+"_boxes_in_gap"]=sum(track[t] is not None for t in range(a,b))
                        else:
                            record["status"]="outside confirmed same-instance absence endpoint"
    if not dev:
        for unit in units:
            seq = unit["seq"]
            replay = [r["samurai"] for r in frame_rows if r["seq"] == seq]
            np.testing.assert_allclose(replay, samurai[seq]["per_frame_iou"], atol=1e-7)
    cohort="development" if dev else "formal"
    table(cohort+"_frames.csv",frame_rows)
    table(cohort+"_events.csv",event_rows)
    return frame_rows,event_rows


def summarize(rows,events,names):
    co=[r for r in rows if r["covisible_same"]]
    base={"evaluated":len(rows),"covis_frames":len(co),"covis_targets":len({r["seq"] for r in co}),
          "events":len(events),"gap_frames":sum(r["absent_frames"] for r in events)}
    for n in names:
        delays=[r[n+"_delay"] for r in events if r[n+"_delay"] is not None]
        base[n]=dict(recovered=len(delays), immediate=delays.count(0),
                     median_delay=float(np.median(delays)) if delays else None,
                     missed=len(events)-len(delays),wrong_first=sum(r[n+"_wrong_first"] for r in events),
                     in_gap=sum(r[n+"_boxes_in_gap"] for r in events),
                     covis_iou=float(np.mean([r[n] for r in co])),wrong_same=sum(r[n+"_wrong_same"] for r in co),
                     rescued=sum(r[n]>=.5 and r["engine"]<.1 for r in rows),
                     harmed=sum(r[n]<.1 and r["engine"]>=.5 for r in rows),
                     unique_recoveries=sum(r[n+"_delay"] is not None and r["engine_delay"] is None for r in events),
                     lost_recoveries=sum(r[n+"_delay"] is None and r["engine_delay"] is not None for r in events))
    return base


def augmentation():
    s = load(ROOT/"summary.json")["tables"]
    rows=[]
    for dataset,domain in [("endovis_video","instrument"),("trackves20","tissue")]:
        t=s[dataset]
        for unit, tb in t["v2:Ssr3_672_s48_t30_"+domain].items():
            rr=dict(dataset=dataset,unit=unit,tbr=tb)
            for compare in ("conv","noaug"):
                rr[compare]=t[f"v2:Ssr3_672_s48_t30_{compare}_{domain}"][unit]
                rr["delta_"+compare]=tb-rr[compare]
            rows.append(rr)
    table("augmentation.csv",rows)
    out={}
    for d,sub in groupby(rows,key=lambda r:r["dataset"]):
        sub=list(sub)
        out[d]={}
        for cmp in ("conv","noaug"):
            diff=np.array([r["delta_"+cmp] for r in sub])
            boots=np.random.default_rng(20261120).choice(diff,(10000,len(diff)),replace=True).mean(axis=1)
            out[d][cmp]=dict(n=len(diff),gain=float(diff.mean()),positive=int(sum(diff>0)),
                             ci=np.quantile(boots,[.025,.975]).tolist())
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews",type=Path,help="Export from the blinded author review form")
    args=parser.parse_args()
    reviewed=[]
    reviews=None
    if args.reviews:
        items=load(args.reviews)
        reviews={r["id"]:r for r in items}
        if len(items)!=len(reviews) or any(not r.get("reviewer","").strip() for r in items):
            raise ValueError("Duplicate IDs or missing reviewer")
    report={"augmentation":augmentation()}
    for dev,names in [(False,["engine","hybrid","samurai"]),(True,["engine","appearance","judge","appearance_gate","judge_gate"])]:
        rows,events=audit(dev,reviews,reviewed)
        report["development" if dev else "formal"]=summarize(rows,events,names)
        (OUT/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf8")


    if reviews is not None:
        if set(reviews)!={r["id"] for r in reviewed}:
            raise ValueError("Unknown review IDs")
        (OUT/"human_review_results.json").write_text(json.dumps(reviewed,indent=2,ensure_ascii=False),encoding="utf8")
