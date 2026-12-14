"""Zero-shot question to the base VLM whether the target belongs to the surgical scene at all (instrument or
tissue) or is another kind of object. Added after the fully automatic run sent the chessboard, which is neither
an instrument nor tissue, to the patch tracker. The question and the decision rule (plain comparison of the two
answer log-probabilities, no threshold) were fixed before running it; the development sets contain no
out-of-domain target, so nothing could be calibrated. Adds the key "scene_box" to results/vlm_kind_query.json."""
import json
import os

import torch

import vlmtrack as vt
from common import RESULTS
from eval_units import get_units
from select_adapter import adapter_dir
from vlm_kind_query import SETS, boxed, score

QUESTION = ("This is a frame from a video. A green box marks the target to be tracked. Is the target part of a surgical "
            "scene, that is, a surgical instrument or the patient's tissue, or is it a different kind of object, such as "
            "a calibration pattern, a printed target or an everyday object? Answer with exactly one word: surgical or other.")
ANSWERS = ("surgical", "other")


def main():
    path = os.path.join(RESULTS, "vlm_kind_query.json")
    res = json.load(open(path))
    model, proc = vt.load_model(adapters=("instrument_EV17",), trainable=False, adapter_paths={"instrument_EV17": adapter_dir("instrument_EV17")})
    for us in SETS:
        for u in get_units(us):
            im0 = next(iter(u["source"].frames(u["init_frame"], u["init_frame"])))[1]
            res[us][u["seq"]]["scene_box"] = score(model, proc, boxed(im0, u["init_box"]), QUESTION, ANSWERS)
        n_other = sum(r["scene_box"]["other"] > r["scene_box"]["surgical"] for r in res[us].values())
        print(us, f"called other: {n_other}/{len(res[us])}", flush=True)
    json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
