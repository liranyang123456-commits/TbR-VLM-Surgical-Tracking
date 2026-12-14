"""Score frozen predictions on reviewed, nonconflicting EndoVis absence intervals."""
import csv
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from reviewer_event_audit import OUT, ROOT, get_units, load, native_boxes, score


def write_csv(name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--clarified", type=int, choices=(281,282), help="Apply author clarifications; value is first forceps return")
    args = parser.parse_args()
    global OUT
    path = OUT / "EndoVis_human_event_review_20261121.json"
    reviews = load(path)
    if args.clarified:
        OUT = OUT / f"clarified_return_{args.clarified}"
        OUT.mkdir(exist_ok=True)
        for row in reviews:
            if row["id"] == "formal_v1_prograsp_forceps_2_279_281":
                row.update(a=280,b=args.clarified)
            if row["id"] in {"formal_v1_ultrasound_probe_4_284_286","formal_v1_ultrasound_probe_4_288_296"}:
                row.update(a=284,b=290)
        (OUT/"effective_records.json").write_text(json.dumps(reviews,indent=2,ensure_ascii=False),encoding="utf8")
    units = {u["seq"]: u for u in get_units("endovis")}
    with (path.parent / "formal_events.csv").open() as f:
        expected = {f"formal_{r['seq']}_{r['first_absent']}_{r['first_return']}": r for r in csv.DictReader(f)}
    assert len(reviews) == len(expected) == 20
    assert len({r["id"] for r in reviews}) == 20
    assert {r["id"] for r in reviews} == set(expected)
    checks = []
    for r in reviews:
        original = expected[r["id"]]
        u = units[original["seq"]]
        check = dict(id=r["id"],seq=original["seq"],video=int(original["video"]),
                     object_id=int(original["object_id"]),visibility=r["visibility"],
                     cause=r["cause"],identity=r["identity"],a=r["a"],b=r["b"],status="eligible")
        if r["visibility"] != "absent":
            check["status"] = "visible"
        elif r["timing_unknown"] or r["a"] is None or r["b"] is None:
            check["status"] = "timing_unknown"
        elif not u["init_frame"] < r["a"] < r["b"] <= u["last_frame"]:
            check["status"] = "outside_track"
        elif r["identity"] != "same":
            check["status"] = "identity_uncertain"
        checks.append(check)
    for i,a in enumerate(checks):
        if a["status"] != "eligible":
            continue
        for b in checks[i+1:]:
            if b["status"] != "eligible" or b["seq"] != a["seq"]:
                continue
            if (a["a"],a["b"]) == (b["a"],b["b"]):
                b["status"] = "duplicate"
                b["related_id"] = a["id"]
            elif max(a["a"],b["a"]) < min(a["b"],b["b"]):
                a["status"] = b["status"] = "conflicting_return"
                a["related_id"],b["related_id"] = b["id"],a["id"]
    for check in checks:
        original = expected[check["id"]]
        if check["status"] == "eligible" and max(check["a"],int(original["first_absent"])) >= min(check["b"],int(original["first_return"])):
            check["status"] = "shifted_from_candidate"
    write_csv("human_event_validation.csv",checks)
    prefix = "v2_endovis_tissue_ALL_"
    full = load(ROOT / (prefix+"ShyA0_sr3_672_s48_t30_pk_Edam4sam_instrument.json"))
    engine = load(ROOT / (prefix+"sam2only_pk_Edam4sam_instrument.json"))
    with (path.parent / "dam_decisions.csv").open() as f:
        decisions = {(r["seq"],int(r["frame"])):r for r in csv.DictReader(f)}

    @lru_cache(maxsize=10)
    def boxes_for_video(video):
        sub = [u for u in units.values() if u["meta"]["video"] == video]
        return native_boxes(video,min(u["init_frame"] for u in sub),max(u["last_frame"] for u in sub))

    @lru_cache(maxsize=22)
    def tracks_for_sequence(seq):
        u = units[seq]
        tracks = {m:{} for m in ("engine","full","histogram","qwen")}
        last = {"histogram":u["init_box"],"qwen":u["init_box"]}
        for t in range(u["init_frame"]+1,u["last_frame"]+1):
            k = str(t)
            left,right = engine[seq]["pred"][k],full[seq]["pred"][k]
            mode = full[seq]["modes"][k]
            if mode == "sam2":
                assert left == right
                last = {"histogram":left,"qwen":left}
            elif mode.startswith("vlm_"):
                decision = decisions[seq,t]
                last = {"histogram":right if float(decision["hsv_margin"])>0 else left,
                        "qwen":right if float(decision["qwen_margin"])>0 else left}
            else:
                assert mode == "hold"
            for name,pred in dict(engine=left,full=right,**last).items():
                tracks[name][t] = pred
        return tracks

    events, frame_rows, absence_rows, missing_returns = [],[],[],[]
    for r in checks:
        if r["status"] not in {"eligible","shifted_from_candidate"}:
            continue
        u = units[r["seq"]]
        a,b,oid = r["a"],r["b"],r["object_id"]
        boxes = boxes_for_video(r["video"])
        tracks = tracks_for_sequence(r["seq"])
        for t in range(a,b):
            absence_rows.append(dict(seq=r["seq"],frame=t,cause=r["cause"],id=r["id"],
                                      **{m:int(track[t] is not None) for m,track in tracks.items()}))
        if oid not in boxes[b]:
            next_box = next((t for t in range(b+1,u["last_frame"]+1) if oid in boxes[t]),None)
            if next_box is not None:
                missing_returns.append(dict(id=r["id"],return_frame=b,first_later_box=next_box,
                        scores={m:score(u,next_box,track[next_box],boxes) for m,track in tracks.items()}))
            r["status"] = "return_box_missing"
            continue
        stop = b
        while stop < u["last_frame"] and oid in boxes[stop+1]:
            stop += 1
        next_absence = [x["a"] for x in checks if x["seq"]==r["seq"] and
                        isinstance(x["a"],int) and x["a"]>b and x["visibility"]=="absent"]
        if next_absence:
            stop = min(stop,min(next_absence)-1)
        row = dict(id=r["id"],seq=r["seq"],cause=r["cause"],a=a,b=b,last_scored=stop,
                   absence_frames=b-a,followup_frames=stop-b+1,primary=r["status"]=="eligible")
        for name,track in tracks.items():
            values = [score(u,t,track[t],boxes) for t in range(b,stop+1)]
            correct = [i for i,(ov,wrong) in enumerate(values) if ov >= .5 and not wrong]
            row[name+"_delay"] = correct[0] if correct else None
            row[name+"_wrong_first"] = int(values[0][1])
            row[name+"_false_boxes"] = sum(track[t] is not None for t in range(a,b))
        events.append(row)
        for t in range(a,stop+1):
            fr=dict(id=r["id"],seq=r["seq"],frame=t,absent=t<b)
            for name,track in tracks.items():
                if t<b:
                    fr[name+"_box_present"] = int(track[t] is not None)
                else:
                    fr[name+"_iou"],fr[name+"_wrong"] = score(u,t,track[t],boxes)
            frame_rows.append(fr)
    write_csv("human_event_validation.csv",checks)
    write_csv("human_scored_events.csv",events)
    write_csv("human_scored_frames.csv",frame_rows)
    inclusive_events = events
    events = [r for r in events if r["primary"]]
    write_csv("human_primary_events.csv",events)
    summary = dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   reviewed=len(reviews),reviewers=sorted({r["reviewer"] for r in reviews}),
                   visibility=dict(Counter(r["visibility"] for r in reviews)),
                   cause=dict(Counter(r["cause"] for r in reviews if r["visibility"]=="absent")),
                   identity=dict(Counter(r["identity"] for r in reviews if r["visibility"]=="absent")),
                   validation=dict(Counter(r["status"] for r in checks)),
                   scored_events=len(events),absence_frames=sum(r["absence_frames"] for r in events))
    def aggregate(rows,name):
        delays = [r[name+"_delay"] for r in rows if r[name+"_delay"] is not None]
        return dict(recovered=len(delays),immediate=delays.count(0),
                            unrecovered_at_censoring=len(rows)-len(delays),
                            median_delay=float(np.median(delays)) if delays else None,
                            mean_delay=float(np.mean(delays)) if delays else None,
                            wrong_first=sum(r[name+"_wrong_first"] for r in rows),
                            false_boxes=sum(r[name+"_false_boxes"] for r in rows),
                            unique=sum(r[name+"_delay"] is not None and r["engine_delay"] is None for r in rows),
                            lost=sum(r[name+"_delay"] is None and r["engine_delay"] is not None for r in rows))
    for name in ("engine","full","histogram","qwen"):
        summary[name] = aggregate(events,name)
    summary["inclusive_sensitivity"] = dict(events=len(inclusive_events),absence_frames=sum(r["absence_frames"] for r in inclusive_events),
        **{name:aggregate(inclusive_events,name) for name in ("engine","full","histogram","qwen")})
    if args.clarified:
        assert len({(r["seq"],r["frame"]) for r in absence_rows}) == len(absence_rows)
        write_csv("confirmed_absence_frames.csv",absence_rows)
        summary["confirmed_absence"] = dict(events=len({r["id"] for r in absence_rows}),
            frames=len(absence_rows),false_boxes={m:sum(r[m] for r in absence_rows) for m in tracks})
        summary["missing_returns"] = missing_returns
    (OUT/"human_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()

