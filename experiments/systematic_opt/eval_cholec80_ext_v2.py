"""Frozen v2 consensus on the extended Cholec80-Boxes windows (results/cholec80_ext_units.json).
Same arms and default parameters as eval_verified_net_gain_v2.py; as on TrackVes, no instance mask or DINO
cache exists, so the initial mask is the box and appearance falls back to HSV. The VLM proposal stream is the
standalone search-region VLM tracker run on the same windows.
Output: results/cholec80_ext_v2.json. Usage: python eval_cholec80_ext_v2.py"""
import json
from pathlib import Path

import numpy as np

from eval_verified_net_gain_v2 import NetGainHybridTrackerV2, RESULTS, get_units


def main():
    units = get_units("cholec80_ext")
    res = Path(RESULTS)
    dam = json.loads((res / "engine_dam4sam_cholec80_ext.json").read_text())
    sam = json.loads((res / "engine_samurai_cholec80_ext.json").read_text())
    vlm = json.loads((res / "v2_cholec80_ext_tissue_ALL_Ssr3_672_s48_t30_instrument.json").read_text())
    arms = {"duo_v2_muted": NetGainHybridTrackerV2("duo", use_vlm=False),
            "duo_v2_vlm": NetGainHybridTrackerV2("duo", use_vlm=True),
            "dam_v2_vlm": NetGainHybridTrackerV2("dam4sam", use_vlm=True)}
    out = {k: {} for k in arms}
    for u in units:
        seq = u["seq"]
        frames = list(u["source"].frames(u["init_frame"], u["last_frame"]))
        im0 = frames[0][1]
        x, y, w, h = [int(round(v)) for v in u["init_box"]]
        m0 = np.zeros(im0.shape[:2], dtype=np.uint8)
        m0[max(0, y):min(im0.shape[0], y + h), max(0, x):min(im0.shape[1], x + w)] = 1
        rec = vlm[seq]
        modes = rec.get("modes", {})
        raw = {fk: (fv if modes.get(fk) not in ("none", "hold") else None) for fk, fv in rec["pred"].items()}
        for k, tr in arms.items():
            r = tr.run_unit(u, im0, m0, [], None, dam[seq], sam[seq], (raw, rec["pred"], "cholec_sr"), frames)
            out[k][seq] = {key: r[key] for key in ("iou", "iou_abst", "off", "off_abst", "scored_empty", "vlm_overrides",
                                                   "vlm_tiebreaks", "per_frame_iou", "per_frame_iou_abst")}
        print(seq, {k: round(out[k][seq]["iou"], 3) for k in arms}, flush=True)
    (res / "cholec80_ext_v2.json").write_text(json.dumps(out))
    for k, d in out.items():
        print(k, "IoU", round(float(np.mean([v["iou"] for v in d.values()])), 4), "off", sum(v["off"] for v in d.values()),
              "IoU(abst)", round(float(np.mean([v["iou_abst"] for v in d.values()])), 4),
              "empty", sum(v["scored_empty"] for v in d.values()))


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        main()
