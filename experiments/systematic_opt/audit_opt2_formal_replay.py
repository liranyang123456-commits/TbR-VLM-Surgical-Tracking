"""Verify the corrected Opt-2 replay against native references, source windows and the historical replay."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from eval_frozen_opt2_test import OUT, HERE, iou, get_units, save_json

def main():
    units=get_units("endovis")
    with (HERE/"outputs/formal_candidate_verification/formal_candidate_manifest.csv").open(encoding="utf-8-sig") as fh:
        corrected={(r["adapter_policy"],r["seq"]) for r in csv.DictReader(fh) if r["rejected_legacy_archive"]}
    totals={};changes=[];per_video=[]
    for tag in ("shared","video_cv"):
        assert sum(policy==tag for policy,_ in corrected)==7
        totals[tag]={}
        summary=json.loads((OUT/f"summary_{tag}.json").read_text())
        for name in ("dam4sam_opt2","samurai_opt2","duo_opt2_full","duo_feat_no_vlm","duo_vlm_input_muted"):
            fname=f"{name}_endovis_formal_{tag}.json"
            now=json.loads((OUT/fname).read_text())
            old_file=HERE/"outputs"/"opt2_test_frozen"/fname
            old=json.loads(old_file.read_text()) if old_file.is_file() else None
            changed_cases=Counter()
            for u in units:
                seq=u["seq"];rec=now[seq];scored=u["eval_frames"]
                assert set(rec["pred"])=={str(t) for t in range(u["init_frame"]+1,u["last_frame"]+1)}
                independent=[iou(rec["pred"][str(t)],u["gt"][t]) for t in scored]
                np.testing.assert_allclose(independent,rec["per_frame_iou"],atol=1e-12,rtol=0)
                assert sum(x<.1 for x in independent)==rec["off"]
                if old is None:continue
                historic=old[seq]
                differences=[t for t in rec["pred"] if rec["pred"][t]!=historic["pred"][t]]
                fixed=(tag,seq) in corrected
                if not fixed or name=="duo_feat_no_vlm":
                    assert not differences,(tag,seq,name)
                if differences:
                    changed_cases["changed_instances"]+=1
                    changed_cases["changed_boxes"]+=len(differences)
                changes.append(dict(policy=tag,arm=name,seq=seq,wrong_window_corrected=int(fixed),
                                    boxes_changed=len(differences),old_iou=historic["iou"],
                                    corrected_iou=rec["iou"],old_off=historic["off"],corrected_off=rec["off"],
                                    selected_vlm_old=historic["vlm_overrides"],selected_vlm_corrected=rec["vlm_overrides"]))
            totals[tag][name]=dict(changed_cases)
        full=summary["duo_opt2_full"]
        for ctrl in ("samurai_baseline","duo_score_baseline","duo_vlm_input_muted"):
            for v,score in full["by_video_iou"].items():
                ref=summary[ctrl]["by_video_iou"][v]
                per_video.append(dict(policy=tag,video=v,control=ctrl,full_iou=score,control_iou=ref,difference=score-ref))
    for filename,rows in (("change_vs_old.csv",changes),("paired_video_differences.csv",per_video)):
        with (OUT/filename).open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
    save_json(OUT/"historical_audit.json",totals)
    print(json.dumps(totals))
if __name__=="__main__":main()

