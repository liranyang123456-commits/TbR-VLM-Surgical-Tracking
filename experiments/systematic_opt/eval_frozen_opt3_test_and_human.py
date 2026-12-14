"""Step 3: Strictly Frozen Out-of-Sample Evaluation of Optimization 3 (3-Gate Closed-Loop SAM 2.1-L + Abstention)
on the 22 Formal Held-Out EndoVis Test Instances AND the Attending-Physician-Reviewed Disappearance/Return Cohort
(13 timed return events + 48 / 49 confirmed absent-target frames under both endpoint conventions).

All 3 Hard Gates (`min_logit=2.5`, 3-frame IoU > 0.60, `hard_thresh=max(0.58, med_aff-0.02)`, `rival_margin>=0.07`)
and Soft/Abstention thresholds (`soft_thresh=max(0.49, med_aff-0.09)`, `absent_streak>=2 -> None`) are 100% FROZEN
from development (`opt3_hard_gated_closed_loop.py`).
"""
import copy
import csv
import json
import os
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
R1 = HERE.parents[1]
EXP25D = R1 / "experiments" / "endovis_25d"
sys.path[:0] = [str(R1 / "scripts"), str(EXP25D), str(HERE)]

import tracker2 as t2
from common import RESULTS, iou
from eval_units import get_units
from sam2 import sam2_video_predictor as native
from opt1_tbr_anti_hijack import CausalAppearanceModel, save_json
from formal_candidates import build_formal_loader
from opt3_hard_gated_closed_loop import _ShiftedImages, trial_sam2_box_prompt, xyxy
from reviewer_event_audit import OUT as REV_OUT, load as rev_load, native_boxes, score as rev_score

ASSET_DIR = HERE / "outputs" / "test_assets"
DINO_TEST_DIR = HERE / "outputs" / "dino_test_cache"
OUT = HERE / "outputs" / "opt3_test_formal_window_verified"


def discover_frame_rivals_sam(sam_img_pred, img_bgr, cand_box):
    """Causally sample a coarse 6x6 point grid on frame `t` using SAM2-Tiny to obtain non-overlapping rival boxes for Gate 3."""
    H, W = img_bgr.shape[:2]
    rivals = []
    with torch.inference_mode():
        sam_img_pred.set_image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        for py in np.linspace(42, H - 42, 6).astype(int):
            for px in np.linspace(42, W - 42, 6).astype(int):
                if cand_box[0] <= px <= cand_box[0] + cand_box[2] and cand_box[1] <= py <= cand_box[1] + cand_box[3]:
                    continue
                masks, scores, _ = sam_img_pred.predict(
                    point_coords=np.array([[px, py]], dtype=np.float32),
                    point_labels=np.array([1], dtype=np.int32),
                    multimask_output=True,
                )
                best = int(np.argmax(scores))
                if float(scores[best]) < 0.85:
                    continue
                m = masks[best] > 0
                if not (0.004 <= float(m.mean()) <= 0.32):
                    continue
                bx = tuple(float(v) for v in cv2.boundingRect(m.astype(np.uint8)))
                if min(bx[2], bx[3]) >= 12 and iou(bx, cand_box) < 0.20 and not any(iou(bx, rb) > 0.60 for rb in rivals):
                    rivals.append(bx)
    return rivals


def run_video_test_closed_loop(vid, group, dino_video, sam_pred, sam_img_pred, load_stream):
    lo = min(u["init_frame"] for u in group)
    hi = max(u["last_frame"] for u in group)
    src = group[0]["source"]

    tracks = {}
    with tempfile.TemporaryDirectory(prefix=f"opt3_test_v{vid}_") as tmp_dir:
        tmp = Path(tmp_dir)
        dummy = tmp / "first"
        dummy.mkdir()
        # Write 0..hi indices shifted by `lo`? LazyFrames expects 0..hi! Write `lo..hi` at their exact `t` index + dummy 0..lo-1 symlink/copy if needed
        first_im = next(src.frames(lo, lo))[1]
        assert cv2.imwrite(str(dummy / "00000.jpg"), first_im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        for t, img in src.frames(lo, hi):
            assert cv2.imwrite(str(tmp / f"{t:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        images = t2.LazyFrames(str(tmp), hi + 1, sam_pred.image_size)
        template = sam_pred.init_state(video_path=str(dummy), offload_video_to_cpu=True, offload_state_to_cpu=True)
        template["cached_features"] = {}
        template["images"] = None

        for u in group:
            seq = u["seq"]
            adir = ASSET_DIR / seq
            im0 = cv2.imread(str(adir / "source.png"))
            mask0 = (cv2.imread(str(adir / "mask.png"), 0) > 0).astype(np.uint8)
            dist_boxes = [tuple(float(v) for v in row) for row in np.load(adir / "i0_cache.npz")["dist_boxes"]]
            b0 = tuple(float(v) for v in u["init_box"])
            meta = read_json(adir / "source.json")
            if meta["frame"] != u["init_frame"] or tuple(meta["box"]) != b0:
                raise ValueError(f"Wrong first-frame asset for {seq}: {meta}")
            np.testing.assert_array_equal(im0, next(src.frames(u["init_frame"], u["init_frame"]))[1])
            app = CausalAppearanceModel(im0, b0, mask0, dist_boxes, dino_video, u["init_frame"])
            vlm_raw, vlm_hold, vlm_src = load_stream(seq)
            tracks[seq] = dict(
                unit=u, b0=b0, app=app, vlm_raw=vlm_raw, vlm_hold=vlm_hold, vlm_src=vlm_src,
                state=None, last_box=b0, prev_eb=b0, area_hist=[b0[2] * b0[3]], aff_hist=[],
                re_hist=[], absent_streak=0, hard_writes=0, soft_overrides=0,
                gate1_rejects=0, gate2_rejects=0, gate3_rejects=0,
                preds={}, preds_abst={}, modes={},
            )

        for t, img in src.frames(lo, hi):
            image_tensor = images[t].to("cuda").float().unsqueeze(0)
            encoded = (image_tensor, sam_pred.forward_image(image_tensor))

            for u in group:
                if not (u["init_frame"] <= t <= u["last_frame"]):
                    continue
                seq = u["seq"]
                tr = tracks[seq]
                k = t - u["init_frame"]
                if k == 0:
                    st = copy.deepcopy(template)
                    st["num_frames"] = u["last_frame"] - u["init_frame"] + 1
                    st["images"] = _ShiftedImages(images, u["init_frame"])
                    st["cached_features"] = {0: encoded}
                    sam_pred.add_new_points_or_box(st, frame_idx=0, obj_id=1, box=xyxy(tr["b0"]))
                    sam_pred.propagate_in_video_preflight(st)
                    st["cached_features"] = {}
                    tr["state"] = st
                    continue

                st = tr["state"]
                st["cached_features"] = {k: encoded}
                _, _, lg = next(sam_pred.propagate_in_video(st, start_frame_idx=k, max_frame_num_to_track=0))
                mask = (lg[0, 0] > 0).cpu().numpy()
                eb = t2.mask_box(mask)
                score = float(st["output_dict_per_obj"][0]["non_cond_frame_outputs"][k]["object_score_logits"].reshape(-1)[0])
                lost = (eb is None) or (score < 0.0)

                app = tr["app"]
                if not lost and eb is not None:
                    e_margin, _ = app.score_box(img, t, eb)
                    tr["absent_streak"] = 0
                    tr["last_box"] = eb
                    tr["prev_eb"] = eb
                    min_clean = max(0.42, float(np.median(tr["aff_hist"][-10:])) - 0.15) if len(tr["aff_hist"]) >= 3 else 0.42
                    if score > 1.0 and e_margin >= min_clean:
                        tr["area_hist"].append(eb[2] * eb[3])
                        tr["aff_hist"].append(e_margin)
                    vb_raw = tr["vlm_raw"][str(t)]
                    if vb_raw is not None:
                        tr["re_hist"].append((t, tuple(float(v) for v in vb_raw)))
                        if len(tr["re_hist"]) > 5:
                            tr["re_hist"] = tr["re_hist"][-5:]
                    tr["preds"][t] = eb
                    tr["preds_abst"][t] = eb
                    tr["modes"][t] = "sam2_conf"
                else:
                    vb_raw = tr["vlm_raw"][str(t)]
                    vb = tuple(float(v) for v in vb_raw) if vb_raw is not None else None
                    if vb is not None:
                        tr["re_hist"].append((t, vb))
                        if len(tr["re_hist"]) > 5:
                            tr["re_hist"] = tr["re_hist"][-5:]

                    # EXACT FROZEN THRESHOLDS FROM DEVELOPMENT (`opt3_hard_gated_closed_loop.py`)
                    med_aff = float(np.median(tr["aff_hist"][-15:])) if len(tr["aff_hist"]) >= 3 else 0.60
                    soft_thresh = max(0.49, med_aff - 0.09)
                    hard_thresh = max(0.58, med_aff - 0.02)

                    m_best, fvd_best = app.score_box(img, t, vb) if vb is not None else (-1.0, -1.0)
                    if vb is not None and m_best >= soft_thresh and fvd_best >= 0.0:
                        b_best = vb
                        rh = tr["re_hist"]
                        gate2_ok = (
                            len(rh) >= 3
                            and rh[-1][0] == t
                            and rh[-2][0] == t - 1
                            and rh[-3][0] == t - 2
                            and iou(rh[-1][1], rh[-2][1]) > 0.60
                            and iou(rh[-2][1], rh[-3][1]) > 0.60
                        )
                        committed = False
                        if not gate2_ok:
                            tr["gate2_rejects"] += 1
                        else:
                            rival_boxes = discover_frame_rivals_sam(sam_img_pred, img, b_best)
                            non_ov_rivals = [app.score_box(img, t, gb)[0] for gb in rival_boxes]
                            rival_margin = (m_best - max(non_ov_rivals)) if non_ov_rivals else m_best
                            gate3_ok = (m_best >= hard_thresh) and (rival_margin >= 0.07) and (fvd_best >= 0.04)
                            if not gate3_ok:
                                tr["gate3_rejects"] += 1
                            else:
                                gate1_ok, corr_mb, _ = trial_sam2_box_prompt(sam_pred, st, k, b_best, min_logit=2.5)
                                if gate1_ok:
                                    committed = True
                                    tr["hard_writes"] += 1
                                    tr["absent_streak"] = 0
                                    tr["last_box"] = corr_mb
                                    tr["prev_eb"] = corr_mb
                                    tr["preds"][t] = corr_mb
                                    tr["preds_abst"][t] = corr_mb
                                    tr["modes"][t] = "hard3_writeback"
                                else:
                                    tr["gate1_rejects"] += 1

                        if not committed:
                            tr["soft_overrides"] += 1
                            tr["absent_streak"] = 0
                            tr["last_box"] = b_best
                            tr["preds"][t] = b_best
                            tr["preds_abst"][t] = b_best
                            tr["modes"][t] = "soft_override"
                    else:
                        tr["absent_streak"] += 1
                        tr["preds"][t] = tr["last_box"]
                        tr["preds_abst"][t] = None if tr["absent_streak"] >= 2 else tr["last_box"]
                        tr["modes"][t] = "abstention" if tr["absent_streak"] >= 2 else "hold_1fr"

                st["cached_features"] = {}
                if t == u["last_frame"]:
                    tr["state"] = None

    torch.cuda.empty_cache()
    out_records = {}
    for seq, tr in tracks.items():
        u = tr["unit"]
        assert set(tr["preds"]) == set(range(u["init_frame"]+1,u["last_frame"]+1)) == set(tr["preds_abst"])
        vals = [float(iou(tr["preds"][f], u["gt"][f])) for f in u["eval_frames"]]
        vals_abst = [float(iou(tr["preds_abst"][f], u["gt"][f])) if tr["preds_abst"][f] is not None else 0.0 for f in u["eval_frames"]]
        out_records[seq] = dict(
            seq=seq, video=vid, vlm_source=tr["vlm_src"], init_frame=u["init_frame"], last_frame=u["last_frame"],
            iou=float(np.mean(vals)), iou_abst=float(np.mean(vals_abst)),
            off=int(np.sum(np.array(vals) < 0.1)), off_abst=int(np.sum(np.array(vals_abst)<0.1)),
            frames=len(vals), per_frame_iou_abst=vals_abst,
            hard_writes=tr["hard_writes"],
            soft_overrides=tr["soft_overrides"],
            gate1_rejects=tr["gate1_rejects"],
            gate2_rejects=tr["gate2_rejects"],
            gate3_rejects=tr["gate3_rejects"],
            per_frame_iou=vals,
            pred={str(k): list(v) for k, v in tr["preds"].items()},
            pred_abst={str(k): (list(v) if v is not None else None) for k, v in tr["preds_abst"].items()},
            modes={str(k): v for k, v in tr["modes"].items()},
        )
    return out_records


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def read_rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def score_outputs(units, outputs):
    units = {u["seq"]:u for u in units}
    previous=read_json(HERE/"outputs"/"opt3_test_frozen"/"opt3_test_all22_units.json")
    drift={}
    for seq,rec in outputs.items():
        old=previous[seq]
        assert set(old["pred"])==set(rec["pred"])
        wrong_source=old["vlm_source"]=="opt1_full" and rec["vlm_source"]!="opt1_full"
        drift[seq]=dict(repaired_candidate=wrong_source,
            different_hold_frames=sum(old["pred"][k]!=b for k,b in rec["pred"].items()),
            different_nullable_frames=sum(old["pred_abst"][k]!=b for k,b in rec["pred_abst"].items()),
            previous_soft=old["soft_overrides"], current_soft=rec["soft_overrides"],
            previous_writes=old["hard_writes"], current_writes=rec["hard_writes"])
    assert sum(r["repaired_candidate"] for r in drift.values())==7
    save_json(OUT/"legacy_trajectory_comparison.json",drift)
    root=Path(RESULTS)
    prefix="v2_endovis_tissue_ALL_"
    archives = {method:read_json(root/(prefix+suffix+"_instrument.json")) for method,suffix in {
        "sam2l_engine":"sam2only_pk_L", "sam2l_hybrid":"ShyA0_sr3_672_s48_t30_pk_L",
        "dam4sam_engine":"sam2only_pk_Edam4sam","submitted_full":"ShyA0_sr3_672_s48_t30_pk_Edam4sam"}.items()}
    for m,records in archives.items(): assert set(records)==set(units)
    def tracks(seq):
        d={m:v[seq]["pred"] for m,v in archives.items()}
        d.update(opt3_hold=outputs[seq]["pred"],opt3_abst=outputs[seq]["pred_abst"])
        return d
    @lru_cache(maxsize=10)
    def boxes(video):
        group=[u for u in units.values() if u["meta"]["video"]==video]
        return native_boxes(video,min(u["init_frame"] for u in group),max(u["last_frame"] for u in group))
    gaps={(r["seq"],t) for r in read_rows(REV_OUT/"formal_events.csv") for t in range(int(r["first_absent"]),int(r["first_return"]))}
    assert len(gaps)==51
    streams={}
    for seq,u in units.items():
        labels=boxes(u["meta"]["video"])
        oid=int(seq.rsplit("_",1)[1])
        times=set(range(u["init_frame"]+1,u["last_frame"]+1))
        mask_missing={t for t in times if oid not in labels[t]}
        gap={t for s,t in gaps if s==seq}
        assert gap.issubset(mask_missing)
        for m,track in tracks(seq).items():
            assert set(map(int,track))==times
            record=streams.setdefault(m,{})
            vals=[iou(track[str(t)],u["gt"][t]) if track[str(t)] is not None else 0.0 for t in u["eval_frames"]]
            record[seq]=dict(iou=float(np.mean(vals)),off=int(sum(x<.1 for x in vals)),scored=len(vals),
                absent=len(mask_missing),absent_fp=sum(track[str(t)] is not None for t in mask_missing),
                scored_empty=sum(track[str(t)] is None for t in u["eval_frames"]),
                bounded=len(gap),bounded_fp=sum(track[str(t)] is not None for t in gap),
                unannotated_gt=len(times-set(u["gt"])),
                unannotated_gt_fp=sum(track[str(t)] is not None for t in times-set(u["gt"])))
            if m in archives:
                np.testing.assert_allclose(vals,archives[m][seq]["per_frame_iou"],atol=1e-6)
    summary={}
    for m,records in streams.items():
        summary[m]={k:sum(row[k] for row in records.values()) for k in next(iter(records.values())) if k!="iou"}
        summary[m]["iou"]=float(np.mean([r["iou"] for r in records.values()]))
        assert summary[m]["scored"]==1944
    save_json(OUT/"full_sequence_unit_metrics.json",streams)
    clinician={}
    for end in (281,282):
        # Consume the actual reconciled patient-level audit, including its original censoring.
        src=REV_OUT/f"clarified_return_{end}"
        published=read_json(src/"human_summary.json")
        reviewed=read_rows(src/"human_scored_events.csv")
        absent=read_rows(src/"confirmed_absence_frames.csv")
        assert len(reviewed)==13 and len({r["id"] for r in reviewed})==13
        assert len(absent)==(48 if end==281 else 49) and len({r["id"] for r in absent})==14
        rows=[]
        for r in reviewed:
            s=r["seq"];u=units[s];labels=boxes(u["meta"]["video"])
            start,stop=int(r["b"]),int(r["last_scored"])
            entry={k:r[k] for k in ("id","seq","cause","a","b","last_scored","primary")}
            entry["method"]={}
            for m,track in tracks(s).items():
                scores=[rev_score(u,t,track[str(t)],labels) for t in range(start,stop+1)]
                success=next((d for d,(ov,wrong) in enumerate(scores) if ov>=.5 and not wrong),None)
                entry["method"][m]=dict(delay=success,wrong_first=bool(scores[0][1]),first_iou=scores[0][0])
                if m in ("dam4sam_engine","submitted_full"):
                    b="engine" if m=="dam4sam_engine" else "full"
                    assert success==(int(r[b+"_delay"]) if r[b+"_delay"]!="" else None)
                    assert scores[0][1]==bool(int(r[b+"_wrong_first"]))
            rows.append(entry)
        absence=[{**{k:r[k] for k in ("seq","frame","cause","id")},**{
            m:int(track[r["frame"]] is not None) for m,track in tracks(r["seq"]).items()}} for r in absent]
        rec={}
        for m in summary:
            ds=[r["method"][m]["delay"] for r in rows]
            ok=[d for d in ds if d is not None]
            rec[m]=dict(recovered=len(ok),immediate=ds.count(0),recovered5=sum(d<5 for d in ok),
                mean_delay=float(np.mean(ok)),median_delay=float(np.median(ok)),wrong_first=sum(r["method"][m]["wrong_first"] for r in rows),
                absent_fp=sum(r[m] for r in absence),transitions={})
            for b in ("sam2l_engine","submitted_full","dam4sam_engine"):
                rec[m]["transitions"][b] = {
                    "gains":[r["id"] for r in rows if r["method"][b]["delay"] is None and r["method"][m]["delay"] is not None],
                    "losses":[r["id"] for r in rows if r["method"][b]["delay"] is not None and r["method"][m]["delay"] is None]}
        probes=[]
        for p in published["missing_returns"]:
            ev=next(r for r in read_rows(src/"human_event_validation.csv") if r["id"]==p["id"])
            u=units[ev["seq"]]; t=p["first_later_box"]
            probes.append(dict(id=ev["id"],first_later_box=t,scores={m:rev_score(u,t,d[str(t)],boxes(u["meta"]["video"]))
                for m,d in tracks(ev["seq"]).items()}))
        clinician[str(end)]=dict(absence_n=len(absence),events_n=len(rows),methods=rec,probe=probes)
        save_json(OUT/f"clinician_events_{end}.json",rows)
        save_json(OUT/f"clinician_absent_frames_{end}.json",absence)
    modes=[m for r in outputs.values() for m in r["modes"].values()]
    hard=sum(r["hard_writes"] for r in outputs.values())
    soft=sum(r["soft_overrides"] for r in outputs.values())
    assert hard==modes.count("hard3_writeback") and soft==modes.count("soft_override")
    return dict(formal=summary,clinician=clinician,hard_writes=hard,soft_overrides=soft,
        gate_rejections={f"gate{i}":sum(r[f"gate{i}_rejects"] for r in outputs.values()) for i in (1,2,3)},
        hard_write_frames=[dict(seq=s,frame=int(k)) for s,r in outputs.items() for k,m in r["modes"].items() if m=="hard3_writeback"])


def main():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    OUT.mkdir(parents=True,exist_ok=True)
    native.tqdm=lambda x,**kw:x
    units=get_units("endovis")
    load_stream=build_formal_loader(units,"shared")
    for u in units:
        raw,pred,src=load_stream(u["seq"])
        expected=set(range(u["init_frame"]+1,u["last_frame"]+1))
        assert set(map(int,raw))==set(map(int,pred))==expected, (u["seq"],src)
    assert len(units)==22
    print("Validated all 22 candidate windows.",flush=True)
    preds={}
    videos=sorted({u["meta"]["video"] for u in units})
    assert videos==[1,2,3,4,5,6,7,8,10]
    sam_pred=t2.sam2_predictor("l")
    cwd=os.getcwd()
    os.chdir(t2.SAM2_REPO)
    try:
        img_pred=SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml",t2.SAM2_CKPT,device="cuda"))
    finally:
        os.chdir(cwd)
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        for v in videos:
            selected=[u for u in units if u["meta"]["video"]==v]
            dino=np.load(DINO_TEST_DIR/f"ev_full_v{v}.npy",mmap_mode="r")
            ret=run_video_test_closed_loop(v,selected,dino,sam_pred,img_pred,load_stream)
            save_json(OUT/f"video_{v}.json",ret)
            print(f"Video {v}: {len(ret)} instances",flush=True)
            preds.update(ret)
    save_json(OUT/"opt3_test_all22_units.json",preds)
    result=score_outputs(units,preds)
    save_json(OUT/"summary.json",result)
    print("Summary",result["formal"],flush=True)

if __name__=="__main__":
    cv2.setNumThreads(2)
    with threadpool_limits(limits=2):main()
