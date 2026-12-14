"""Strict formal EndoVis proposal lookup for both frozen optimization evaluators."""
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R1 = HERE.parents[1]
RESULTS = R1 / "results"
ASSETS = HERE / "outputs" / "test_assets"
OPT1 = HERE / "outputs" / "opt1"
AUDIT = HERE / "outputs" / "formal_candidate_verification"
CONFIGS = {"shared": "Ssr3_672_s48_t30", "video_cv": "Ssr3_672_s48_t30_cv"}
CV = {1: "EVcv12", 2: "EVcv12", 3: "EVcv34", 4: "EVcv34", 5: "EVcv56", 6: "EVcv56",
      7: "EV16", 8: "EV16", 10: "EV17"}
EMPTY_MODES = {"none", "hold", "anti_hijack_hold"}
BOX_MODES = {"crop", "focused_crop", "full"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_candidate_record(unit, adapter_tag, record, kind):
    seq = unit["seq"]
    video = unit["meta"]["video"]
    start, end = unit["init_frame"], unit["last_frame"]
    context = f"{adapter_tag}/{seq} [{start + 1},{end}]"
    require(unit["dataset"] == "endovis" and video in CV and
            (225 if video <= 8 else 0) <= start < end <= 299, f"{context}: incorrect split/window")
    adapter = "instrument_" + ("EV17" if adapter_tag == "shared" else CV[video]) + "_sr"
    require(record.get("adapter") == adapter, f"{context}: incorrect adapter {record.get('adapter')}")
    if kind == "opt1":
        require(video == 10 and record.get("split") == "formal_test_unseen" and
                record.get("arm") == "opt1_full" and record.get("seq") == seq and
                record.get("video") == video and record.get("steps") == 48 and
                record.get("frames") == list(unit["eval_frames"]), f"{context}: incorrect Opt1 source")
    else:
        require(kind == "formal_sr" and record.get("config") == CONFIGS[adapter_tag] and
                record.get("domain") == "instrument" and record.get("frame_size") == [512, 512],
                f"{context}: incorrect formal source configuration")

    expected = {str(t) for t in range(start + 1, end + 1)}
    pred, modes = record["pred"], record["modes"]
    require(set(pred) == expected and set(modes) == expected, f"{context}: held/mode stream has wrong frame keys")
    # Neither a missing query nor a stale held box can silently become a fresh localization.
    raw = record.get("raw")
    if raw is None:
        raw = {k: None if modes[k] in EMPTY_MODES else pred[k] for k in expected}
    elif set(raw) != expected:
        missing = expected - set(raw)
        require(not (set(raw) - expected) and all(modes[k] in EMPTY_MODES for k in missing),
                f"{context}: missing positive/undocumented or extra raw proposal keys")
        raw = {**raw, **dict.fromkeys(missing)}
    require(set(raw) == expected, f"{context}: missing/extra raw proposal keys")
    last = list(unit["init_box"])
    for t in range(start + 1, end + 1):
        key = str(t)
        box, mode = raw[key], modes[key]
        require(mode in EMPTY_MODES | BOX_MODES and (mode in EMPTY_MODES) == (box is None),
                f"{context}: raw box and mode disagree at {t}")
        if box is not None:
            require(isinstance(box, list) and len(box) == 4 and all(math.isfinite(x) for x in box)
                    and min(box[2:]) > 0, f"{context}: malformed XYWH at {t}")
            last = box
        require(pred[key] == last, f"{context}: inconsistent held output at {t}")
    return raw, pred


def build_formal_loader(units, adapter_tag):
    """Load the full audited split before predictions. Return a callable with per-unit provenance rows."""
    require(adapter_tag in CONFIGS, f"Unsupported EndoVis adapter tag: {adapter_tag}")
    source = RESULTS / f"v2_endovis_tissue_ALL_{CONFIGS[adapter_tag]}_instrument.json"
    fallback = read(source)
    names = {unit["seq"] for unit in units}
    require(len(names) == len(units) == 22 and set(fallback) == names, "Formal 22-unit cohort mismatch")
    records, manifest, hashes = {}, [], {}
    for unit in units:
        seq, video = unit["seq"], unit["meta"]["video"]
        start, end = unit["init_frame"], unit["last_frame"]
        init_record = read(ASSETS / seq / "source.json")
        require(init_record["frame"] == start and init_record["box"] == list(unit["init_box"]),
                f"{seq}: formal first-frame asset mismatch")
        # step1_complete generated Opt1 for development and the two formal video-10 tracks only.
        # The video-10 opt1 adapter is EV17_sr under both of the frozen adapter protocols.
        if video == 10:
            kind = "opt1"
            path = OPT1 / seq / "opt1_full.json"
            record = read(path)
        else:
            kind, path, record = "formal_sr", source, fallback[seq]
        raw, held = validate_candidate_record(unit, adapter_tag, record, kind)
        records[seq] = (raw, held, "opt1_full" if kind == "opt1" else source.name)
        if path not in hashes:
            hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        frames = list(range(start + 1, end + 1))
        empties = [t for t in frames if raw[str(t)] is None]
        scores = set(unit["eval_frames"])
        legacy = OPT1 / seq / "opt1_full.json"
        collided = kind != "opt1" and legacy.is_file()
        rejected_start = rejected_end = rejected_overlap = None
        if collided:
            old = read(legacy)
            keys = set(map(int, old["raw"]))
            rejected_start, rejected_end = min(keys), max(keys)
            rejected_overlap = len(keys.intersection(frames))
            require(old.get("split") in ("dev", None) and max(keys) <= 224 and not rejected_overlap,
                    f"{seq}: unexpected legacy Opt1 provenance; inspect before use")
        manifest.append(dict(
            adapter_policy=adapter_tag, seq=seq, video=video, split="formal_endovis", adapter=record["adapter"],
            proposal_kind=kind, archive=str(path.relative_to(R1)), sha256=hashes[path], json_record=seq if kind=="formal_sr" else "",
            init_frame=start, first_query=start+1, last_query=end, post_init_frames=len(frames),
            scored_frames=len(scores), archive_raw_keys=len(record.get("raw") or {}), raw_keys=len(raw),
            nonempty_candidates=len(raw)-len(empties),
            explicit_empty=len(empties), missing_keys=0, scored_nonempty=len(scores-set(empties)),
            scored_empty=len(scores.intersection(empties)), empty_frames=" ".join(map(str, empties)),
            rejected_legacy_archive=str(legacy.relative_to(R1)) if collided else "",
            rejected_first_key=rejected_start, rejected_last_key=rejected_end, rejected_overlapping_keys=rejected_overlap))

    def load(seq):
        return records[seq]

    load.manifest = manifest
    return load


def main():
    sys.path.insert(0, str(R1 / "scripts"))
    from eval_units import get_units
    units = get_units("endovis")
    rows = [row for tag in CONFIGS for row in build_formal_loader(units, tag).manifest]
    AUDIT.mkdir(exist_ok=True, parents=True)
    path = AUDIT / "formal_candidate_manifest.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    print(f"Validated {len(rows)} adapter-instance records: {path}")


if __name__ == "__main__":
    main()
