"""Evaluation units shared by every method in the revision. A unit fixes the frame source, the
initialization frame and box (the only ground truth any method may use), and the frames on
which IoU is computed. Every method receives every frame between initialization and the last
evaluation frame."""
import ast
import csv
import os

import cv2

from common import TRACKVES, TRACKVES_SEQS, parse_trackves_gt

ENDOVIS = os.environ.get("ENDOVIS_DIR", r"G:\TMI_Tracking_3_datasets\data\endovis2017")
ENDOVIS_VAL = ["val1_seq_1", "val2_seq_2", "val3_seq_3", "val4_seq_4", "val5_seq_5", "val6_seq_6",
               "val7_seq_7", "val8_seq_8", "val10_seq_10"]
# EndoVis 2017 test clips 1-8 are later frames of the eight training videos; clip 10 is a new video.
ENDOVIS_SEEN_VIDEO = set(ENDOVIS_VAL[:8])


class VideoSource:
    def __init__(self, path):
        self.path = path

    def frames(self, start, stop):
        """Yield (index, frame) for start..stop inclusive."""
        cap = cv2.VideoCapture(self.path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        fi = start
        while fi <= stop:
            ok, im = cap.read()
            if not ok:
                break
            yield fi, im
            fi += 1
        cap.release()


class ImageSource:
    def __init__(self, paths):
        self.paths = paths

    def frames(self, start, stop):
        for fi in range(start, min(stop, len(self.paths) - 1) + 1):
            im = cv2.imread(self.paths[fi], cv2.IMREAD_COLOR)
            if im is None:
                break
            yield fi, im


def _unit(dataset, seq, source, gt, eval_ids, domain, kind=None, **meta):
    """kind: what the initialization box delineates -- 'instrument', 'region' (the extent of a
    tissue structure, as in TrackVes polygons) or 'patch' (a fixed-size neighbourhood of a tracked
    point, as in the SurgT keypoint benchmark). Given with the box at initialization."""
    init = eval_ids[0]
    if kind is None:
        kind = "instrument" if domain == "instrument" else "region"
    return {"dataset": dataset, "seq": seq, "source": source, "domain": domain, "kind": kind,
            "init_frame": init, "init_box": tuple(gt[init]), "eval_frames": eval_ids[1:],
            "last_frame": eval_ids[-1], "gt": {f: tuple(gt[f]) for f in eval_ids}, "meta": meta}


def trackves_units(n_gt=20, seqs=TRACKVES_SEQS):
    out = []
    for s in seqs:
        gt = parse_trackves_gt(s)
        ids = sorted(gt)[:n_gt]
        out.append(_unit("trackves", s, VideoSource(os.path.join(TRACKVES, s, "videoLeft.avi")), gt, ids,
                         "tissue", window=n_gt))
    return out


def endovis_units(seqs=ENDOVIS_VAL):
    out = []
    for s in seqs:
        rows = list(csv.DictReader(open(os.path.join(ENDOVIS, s, "gt_bbox.csv"), encoding="utf-8")))
        gt = {int(r["frame_idx"]): tuple(ast.literal_eval(r["bbox"])) for r in rows}
        ids = sorted(f for f, b in gt.items() if b[2] >= 10 and b[3] >= 10)
        out.append(_unit("endovis2017", s, VideoSource(os.path.join(ENDOVIS, s, "video.mp4")), gt, ids,
                         "instrument", seen_video=s in ENDOVIS_SEEN_VIDEO))
    return out


SURGT = os.environ.get("SURGT_DIR", r"G:\MIS_Pose_Track_Re3D\MIS_Pose_Track_Re3D\Datasets\ProcessedMono\SurgT")
RIGID15 = os.environ.get(
    "RIGID15_DIR",
    r"F:\E_ZhiTai1_MovedData\Surgical_Tracking_Datasets\EndoVis_InstrumentTracking\Tracking_Rigid_Training\Tracking_Rigid_Training\Training",
)
CHESS_IMG = os.environ.get("CHESS_IMG_DIR", r"F:\E_ZhiTai1_MovedData\Surgical_Tracking_Datasets\Chess_Box_1_8")
CHESS_GT = os.environ.get("CHESS_GT_DIR", r"F:\E_ZhiTai1_MovedData\Surgical_Tracking_Datasets\Chess_Box_Mask")


def _mask_box(m):
    import numpy as np
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))


def _num(p):
    import re
    return int(re.findall(r"\d+", os.path.basename(p))[-1])


def surgt_units(n_gt=100, split="test"):
    """SurgT official split (test, or validation as the development set), left eye, first n_gt
    valid GT frames (difficult or not-visible frames are skipped by the official loader)."""
    import sys
    _here = os.path.dirname(os.path.abspath(__file__))
    for _cand in (_here, os.environ.get("SURGT_HELPER_DIR", r"D:\MIS_Pose_Track_Re3D")):
        if _cand and _cand not in sys.path:
            sys.path.insert(0, _cand)
    os.environ["MIS_SURGT_PROCESSED_ROOT"] = SURGT
    import eval_surgt_processed_mono_full as ev
    from pathlib import Path
    out = []
    for t in ev.iter_trials(Path(SURGT), splits=(split,), eyes=("left",)):
        cap = cv2.VideoCapture(str(t.video_path))
        W, H = int(cap.get(3)), int(cap.get(4))
        cap.release()
        gt = {}
        for g in ev._gt_frames_from_yaml(ev._load_yaml(t.gt_yaml), t.eye):
            x, y, w, h = g.bbox
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(W, x + w), min(H, y + h)
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                gt[g.frame_idx] = (x0, y0, x1 - x0, y1 - y0)
        ids = sorted(gt)[:n_gt]
        if len(ids) >= 2:
            out.append(_unit("surgt" if split == "test" else "surgt_dev", t.trial_id.replace("_k0_left", ""),
                             VideoSource(str(t.video_path)), gt, ids, "tissue", kind="patch"))
    return out


def rigid15_units(n_gt=20, value=20):
    """EndoVis 2015 rigid-instrument sequences OP1-OP4; boxes from the instance masks of
    instrument 1 (sparse annotation, every frame in between is fed to the trackers)."""
    import glob
    import numpy as np
    out = []
    for op in range(1, 5):
        d = os.path.join(RIGID15, f"OP{op}")
        raws = sorted(glob.glob(os.path.join(d, "Raw", "*_raw.png")), key=_num)
        index = {_num(p): i for i, p in enumerate(raws)}
        gt = {}
        for mp in sorted(glob.glob(os.path.join(d, "Masks", "*_instrument.png")), key=_num):
            n = _num(mp)
            if n not in index:
                continue
            b = _mask_box(cv2.imread(mp, cv2.IMREAD_GRAYSCALE) == value)
            if b and b[2] >= 8 and b[3] >= 8:
                gt[index[n]] = b
        ids = sorted(gt)[:n_gt]
        if len(ids) >= 2:
            out.append(_unit("rigid15", f"OP{op}", ImageSource(raws), gt, ids, "instrument"))
    return out


def chess_units(n_gt=100):
    """Several boards of different sizes appear in some sequences and the automatic masks follow
    whichever board was detected; to keep the target identity fixed, only frames in which the
    board type of the initialization frame was detected are annotated frames of the unit."""
    import glob
    out = []
    summary = list(csv.DictReader(open(os.path.join(CHESS_GT, "summary_all.csv"), encoding="utf-8")))
    for i in range(1, 12):
        name = f"captured_photos{i}" if i <= 10 else f"capture_photos{i}"
        imgs = sorted(glob.glob(os.path.join(CHESS_IMG, name, "*.jpg")), key=_num)
        board = {r["image_rel"]: r["board_name"] for r in summary if r["folder_rel"] == name and r["success"] == "1"}
        target = None
        gt = {}
        for k, p in enumerate(imgs):
            bn = board.get(os.path.basename(p))
            if bn is None or bn.startswith("unknown") or (target is not None and bn != target):
                continue
            mp = os.path.join(CHESS_GT, name, "mask", os.path.splitext(os.path.basename(p))[0] + ".png")
            if os.path.isfile(mp):
                b = _mask_box(cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 0)
                if b and b[2] >= 8 and b[3] >= 8:
                    gt[k] = b
                    target = target or bn
        ids = sorted(gt)[:n_gt]
        if len(ids) >= 2:
            out.append(_unit("chessboard", name, ImageSource(imgs), gt, ids, "rigid"))
    return out


REF_EV17 = os.environ.get("REF_EV17_DIR", r"G:\MIS_Pose_Track_Re3D\MIS_Pose_Track_Re3D\Datasets\EndoVis2017\Ref-Endovis17")
REF_SPLIT = {1: "train", 3: "train", 4: "train", 7: "train", 8: "train", 9: "train", 10: "train",
             2: "valid", 5: "valid", 6: "valid"}


def endovis_instance_units(min_area=0.002, min_eval=10, videos=(1, 2, 3, 4, 5, 6, 7, 8, 10), dev=False):
    """EndoVis 2017 test frames with identity-consistent targets. Instance masks come from the
    Ref-EndoVis17 annotations of the same videos (frame indices verified to coincide); each
    instrument instance is one unit. Videos 1-8: test frames 225-299 (later frames of the training
    videos); video 10: frames 0-299 (unseen video). Frames are the 512x512 EndoVis copies used for
    adapter training; masks are resized with nearest-neighbour interpolation.
    dev=True: development units on frames 0-224 of the given videos (never evaluated as test
    frames; used with an adapter trained without these videos)."""
    import glob
    import json
    import numpy as np
    from PIL import Image
    out = []
    for v in videos:
        sp = REF_SPLIT[v]
        img_dir = os.path.join(REF_EV17, sp, "JPEGImages", f"seq_{v}")
        ann_dir = os.path.join(REF_EV17, sp, "Annotations", f"seq_{v}")
        cats = json.load(open(os.path.join(REF_EV17, sp, "Meta", f"seq_{v}.json")))["info"]["category"]
        lo, hi = (0, 224) if dev else ((225, 299) if v <= 8 else (0, 299))
        paths = [os.path.join(img_dir, f"{i:05d}.png") for i in range(300)]
        boxes = {}
        for i in range(lo, hi + 1):
            a = np.array(Image.open(os.path.join(ann_dir, f"{i:05d}.png")).resize((512, 512), Image.NEAREST))
            for oid in np.unique(a):
                if oid == 0:
                    continue
                m = a == oid
                b = _mask_box(m)
                if b and b[2] >= 10 and b[3] >= 10 and m.mean() >= min_area:
                    boxes.setdefault(int(oid), {})[i] = b
        for oid, gt in sorted(boxes.items()):
            ids = sorted(gt)
            if len(ids) - 1 < min_eval:
                continue
            name = f"v{v}_{cats.get(str(oid), 'obj').replace(' ', '_')}_{oid}"
            out.append(_unit("endovis_dev" if dev else "endovis", name, ImageSource(paths), gt, ids, "instrument",
                             seen_video=v <= 8, video=v))
    return out


# Development sets: used for every design decision of the tracker (search-region size, fallback
# rule, post-processing, hybrid gating). They share no frame with any test unit.
DEV_INSTRUMENT_VIDEOS = (7, 8)   # frames 0-224; the development adapter is trained on videos 1-6


def trackves_dev_units(n_gt=60, n_units=6):
    """TrackVes IV2 (in-vivo, 1280x720), which is not a test sequence and is in no adapter's
    training data: its video exists only as an MP4 whose frame indices coincide with the GT
    (verified visually) but which contains corrupted frames. Non-overlapping segments of n_gt
    annotated frames each serve as development units for medium-size tissue targets."""
    gt = parse_trackves_gt("IV2")
    ids_all = sorted(gt)
    out = []
    for i in range(n_units):
        ids = ids_all[i * n_gt:(i + 1) * n_gt]
        if len(ids) < 2:
            break
        out.append(_unit("trackves_dev", f"IV2_s{i}", VideoSource(os.path.join(TRACKVES, "IV2", "videLeft.mp4")),
                         gt, ids, "tissue", window=n_gt))
    return out


def get_units(name):
    if name == "cholec80_frozen":
        from cholec80_frozen import units
        return units()
    if name == "cholec80_ext":
        from cholec80_ext import units
        return units()
    if name == "trackves20":
        return trackves_units(20)
    if name == "trackves60":
        return trackves_units(60)
    if name == "trackves_long":
        # complete sequences (every valid annotated frame), the long-term protocol of the benchmark
        return trackves_units(10 ** 6)
    if name == "endovis":
        return endovis_instance_units()
    if name == "endovis_legacy":
        return endovis_units()
    if name == "surgt":
        return surgt_units()
    if name == "surgt_dev":
        return surgt_units(split="validation")
    if name == "endovis_dev":
        return endovis_instance_units(videos=DEV_INSTRUMENT_VIDEOS, dev=True)
    if name == "trackves_dev":
        return trackves_dev_units()
    # enlarged development sets (confirmation of the design decisions): frames 0-224 of all eight training
    # videos, each tracked with the cross-validation adapter trained without its video, and IV2 in 30-frame segments
    if name == "endovis_devall":
        return endovis_instance_units(videos=(1, 2, 3, 4, 5, 6, 7, 8), dev=True)
    if name == "trackves_dev30":
        return trackves_dev_units(n_gt=30, n_units=20)
    if name == "trackves_dev_long":
        # the complete IV2 sequence: long-term development unit (3771 frames, 376 annotated)
        return trackves_dev_units(n_gt=10 ** 6, n_units=1)
    if name == "rigid15":
        # Excluded: the instance label of instrument 1 switches between different tools across
        # annotated frames (verified visually on OP1), so a single-target box track is undefined.
        return []
    if name == "chess":
        return chess_units()
    raise ValueError(name)
