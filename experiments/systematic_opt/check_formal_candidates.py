"""Exercise split, adapter, dense-window and abstention validation on the authorized archives."""
import copy
import json
import sys

import formal_candidates as fc


def main():
    sys.path.insert(0, str(fc.R1 / "scripts"))
    from eval_units import get_units
    units = get_units("endovis")
    catalog = {u["seq"]: u for u in units}
    negative = []
    positive = []

    def reject(name, fn):
        try:
            fn()
        except ValueError as exc:
            negative.append({"test": name, "result": "rejected", "reason": str(exc)})
        else:
            raise AssertionError(name)

    for tag, config in fc.CONFIGS.items():
        load = fc.build_formal_loader(units, tag)
        source = fc.read(fc.RESULTS / f"v2_endovis_tissue_ALL_{config}_instrument.json")
        for row in load.manifest:
            if row["rejected_legacy_archive"]:
                old = fc.read(fc.R1 / row["rejected_legacy_archive"])
                unit = catalog[row["seq"]]
                reject(f"{tag}: actual wrong-window legacy stream for {row['seq']}",
                       lambda: fc.validate_candidate_record(unit, tag, old, "opt1"))
        unit = catalog["v6_prograsp_forceps_1"]
        rec = source[unit["seq"]]
        check = lambda r: fc.validate_candidate_record(unit, tag, r, "formal_sr")
        other = "shared" if tag == "video_cv" else "video_cv"
        reject(f"{tag}: other formal adapter", lambda: fc.validate_candidate_record(unit, other, rec, "formal_sr"))
        key = next(k for k,b in rec["raw"].items() if b is not None)
        sparse = copy.deepcopy(rec)
        del sparse["raw"][key]
        reject(f"{tag}: missing positive observation", lambda: check(sparse))
        mismatch = copy.deepcopy(rec)
        mismatch["modes"][key] = "none"
        reject(f"{tag}: put a candidate on an abstention", lambda: check(mismatch))
        shifted = copy.deepcopy(rec)
        shifted["raw"] = {str(int(k)-225):b for k,b in rec["raw"].items()}
        reject(f"{tag}: correct metadata but earlier window", lambda: check(shifted))
        sparse = copy.deepcopy(rec)
        sparse["raw"] = {k:b for k,b in rec["raw"].items() if b is not None}
        assert check(sparse) == (rec["raw"], rec["pred"])
        legacy_format = {k:v for k,v in rec.items() if k != "raw"}
        assert check(legacy_format) == (rec["raw"], rec["pred"])
        sampled = {k:v for k,v in rec.items()}
        sampled["modes"] = {k:"undocumented" for k in rec["modes"]}
        reject(f"{tag}: missing modes evidence", lambda: check(sampled))
        positive.extend([f"{tag}: explicit abstentions in sparse raw", f"{tag}: legacy mode-tagged held stream"])
    output = fc.AUDIT / "validation_checks.json"
    fc.AUDIT.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"expected_failures":negative, "format_equivalence_passes":positive}, indent=2))
    print(f"{len(negative)} rejected invalid inputs and {len(positive)} equivalent archival formats: {output}")


if __name__ == "__main__":
    main()
