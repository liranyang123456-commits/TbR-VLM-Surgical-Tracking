"""Training sets of the video-level cross-validation of the instrument adapter on EndoVis 2017: each adapter
is trained on frames 0-224 of six training videos and tests the test frames (225-299) of the two others.
The fold that holds out videos 7 and 8 is the development adapter instrument_EV16 (videos 1-6)."""
import json
import os

from build_train_sets import DATA, endovis_samples, write

FOLDS = {"instrument_EVcv12": (1, 2), "instrument_EVcv34": (3, 4), "instrument_EVcv56": (5, 6)}

if __name__ == "__main__":
    man_path = os.path.join(DATA, "split_manifest.json")
    manifest = json.load(open(man_path))
    for name, held in FOLDS.items():
        vids = [i for i in range(1, 9) if i not in held]
        write(name, [x for i in vids for x in endovis_samples(f"train_seq_{i}")])
        manifest[name] = {"train": [f"train_seq_{i}" for i in vids],
                          "use": f"video-level CV adapter; tests the EndoVis test frames of videos {held[0]} and {held[1]}"}
    json.dump(manifest, open(man_path, "w"), indent=2)
    print("written", list(FOLDS))
