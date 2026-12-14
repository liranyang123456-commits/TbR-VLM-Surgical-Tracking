"""Training set of the development instrument adapter: EndoVis 2017 training videos 1-6 only,
so that frames 0-224 of videos 7 and 8 can serve as development units for tracker design."""
import json
import os

from build_train_sets import DATA, endovis_samples, write

if __name__ == "__main__":
    ev = [x for i in range(1, 7) for x in endovis_samples(f"train_seq_{i}")]
    write("instrument_EV16", ev)
    man_path = os.path.join(DATA, "split_manifest.json")
    manifest = json.load(open(man_path))
    manifest["instrument_EV16"] = {"train": [f"train_seq_{i}" for i in range(1, 7)],
                                   "use": "development adapter; development units = videos 7-8, frames 0-224"}
    json.dump(manifest, open(man_path, "w"), indent=2)
