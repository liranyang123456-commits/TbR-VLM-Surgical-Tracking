"""Reproduce the paired development absence and return counts from stored trajectories.

The unconditional arm is the Qwen-enabled arm of the earlier SAM writeback
experiment. The two three-gate arms use the same trajectory with different
output policies. No raw images, model checkpoints or new inference are needed.
"""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

EXPERIMENTS = Path(__file__).resolve().parents[1]
EARLIER = EXPERIMENTS / "endovis_25d/reference_recovery_dev/closed_loop_qwen"
THREE_GATE = EXPERIMENTS / "systematic_opt/outputs/opt3/opt3_all_units.json"
FRAME_IDS = EXPERIMENTS / "endovis_25d/outputs/vlm_devall_1024"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def compare():
    tracks = read_json(THREE_GATE)
    annotations = read_rows(EARLIER / "frames_scored.csv")
    keys = {(seq, frame) for seq, track in tracks.items() for frame in track["pred"]}
    row_keys = {(row["seq"], row["frame"]) for row in annotations}
    if keys != row_keys or len(row_keys) != len(annotations):
        raise ValueError("Two trajectories must cover identical, unique instance-frame keys.")
    cases = Counter()
    errors = Counter()
    scores = {}
    for seq, track in tracks.items():
        frame_ids = read_json(FRAME_IDS / seq / "affine_occlusion_full.json")["frames"]
        if set(track["pred"]) != set(track["pred_abst"]) or len(set(frame_ids)) != len(frame_ids):
            raise ValueError(f"Inconsistent frame IDs for {seq}")
        scores[seq] = dict(zip(map(str, frame_ids), track["per_frame_iou"], strict=True))
    for row in annotations:
        seq, frame = row["seq"], row["frame"]
        hold = tracks[seq]["pred"][frame]
        abstain = tracks[seq]["pred_abst"][frame]
        if hold is None or (abstain is not None and abstain != hold):
            raise ValueError(f"Output streams are not paired for {seq} frame {frame}")
        scored, visible = row["scored"] == "1", row["visible"] == "1"
        if scored != (frame in scores[seq]) or (scored and not visible):
            raise ValueError(f"Scoring frame mismatch for {seq} frame {frame}")
        group = "scored" if scored else ("small_visible" if visible else "absent")
        before = row["with_present"] == "1"
        after = abstain is not None
        cases[group, before, after] += 1
        if scored:
            overlap = scores[seq][frame]
            errors["hold"] += overlap < 0.1
            errors["abstain"] += not after or overlap < 0.1

    events = read_rows(EARLIER / "return_events.csv")
    gains, losses, recovered = [], [], Counter()
    for event in events:
        seq = event["seq"]
        window = event["scored_frames"].split()
        if not 1 <= len(window) <= 5:
            raise ValueError(f"Invalid return window in {seq}")
        old = bool(event["with_first_hit"])
        hold = any(scores[seq][f] >= 0.5 for f in window)
        abstain = any(tracks[seq]["pred_abst"][f] is not None and scores[seq][f] >= 0.5 for f in window)
        recovered.update({"unconditional": old, "gated_hold": hold, "gated_abstain": abstain})
        if old != abstain:
            (gains if abstain else losses).append([seq, int(event["return_frame"])])
    groups = {}
    for group in ("absent", "small_visible", "scored"):
        counts = {(old, new): cases[group, old, new] for old in (False, True) for new in (False, True)}
        groups[group] = dict(frames=sum(counts.values()), unconditional=counts[True, True]+counts[True, False],
                             gated_abstain=counts[True, True]+counts[False, True],
                             box_to_empty=counts[True, False], empty_to_box=counts[False, True])
    mean_hold = mean(mean(values.values()) for values in scores.values())
    mean_abstain = mean(mean(iou if tracks[seq]["pred_abst"][f] is not None else 0.0
                             for f, iou in values.items()) for seq, values in scores.items())
    return dict(instances=len(tracks), groups=groups, mean_instance_iou=dict(hold=mean_hold, abstain=mean_abstain),
                severe_errors=errors, return_events=len(events), recovered_within_five=recovered,
                gained_returns=gains, lost_returns=losses)


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
