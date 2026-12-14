"""Pooled paired comparison by trial and, in a sensitivity analysis, by SurgT case (8 TrackVes sequences, 9 EndoVis videos,
20 SurgT trials, 11 Chessboard sequences = 48 units): two-sided Wilcoxon signed-rank test of the full
tracker against each baseline, Holm-corrected over the baselines, and the mean paired difference with a
percentile-bootstrap 95% interval. Reads results/summary.json; writes results/pooled_stats.json."""
import json
import os

import numpy as np
from scipy import stats

from analyze import BASELINES, FULL, V2_VARIANTS, holm, v2_tag
from common import RESULTS
from collections import defaultdict

RNG = np.random.default_rng(0)


def units_of(S, window):
    tv = S["tables"]["trackves20" if window == 20 else "trackves60"]
    ev = S["tables"]["endovis_video"]
    sg, cb = S["cross"]["surgt"], S["cross"]["chess"]
    seqs = ["EV1", "EV2", "EV3", "IV1", "IV3", "IV4", "IV5", "IV6"]
    vids = sorted(next(iter(ev.values())).keys(), key=int)

    def vals(method_tv, method_ev, method_x):
        out = []
        for s in seqs:
            out.append(tv.get(method_tv, {}).get(s))
        for v in vids:
            out.append(ev.get(method_ev, {}).get(v))
        for s in sg["seqs"]:
            out.append(sg["table"].get(method_x["surgt"], {}).get(s))
        for s in cb["seqs"]:
            out.append(cb["table"].get(method_x["chess"], {}).get(s))
        return out
    return vals


def main():
    S = json.load(open(os.path.join(RESULTS, "summary.json")))
    res = {}
    for window, by_case in ((20, False), (60, False), (20, True)):
        case_rows = defaultdict(list)
        if by_case:
            offset = len(S["tables"]["endovis_video"][v2_tag("endovis", FULL)]) + 8
            for index, trial in enumerate(S["cross"]["surgt"]["seqs"], start=offset):
                case_id, _ = trial.rsplit("_", 1)
                case_rows[case_id].append(index)
        vals = units_of(S, window)
        tvset = "trackves20" if window == 20 else "trackves60"
        ours = vals(v2_tag(tvset, FULL), v2_tag("endovis", FULL), {"surgt": v2_tag("surgt", FULL), "chess": v2_tag("chess", FULL)})
        rows, ps = [], []
        comps = [(b, (b, b, {"surgt": b, "chess": b})) for b in BASELINES]
        eng = V2_VARIANTS["engines"]
        comps.append(("engines", (v2_tag(tvset, eng), v2_tag("endovis", eng), {"surgt": v2_tag("surgt", eng), "chess": v2_tag("chess", eng)})))
        for name, (mt, me, mx) in comps:
            b = vals(mt, me, mx)
            if any(x is None for x in b) or any(x is None for x in ours):
                continue
            a, bb = np.array(ours), np.array(b)
            d = a - bb
            if by_case:
                stop = offset + len(S["cross"]["surgt"]["seqs"])
                case_diffs = [d[indices].mean() for indices in case_rows.values()]
                d = np.concatenate((d[:offset], case_diffs, d[stop:]))
            p = stats.wilcoxon(d, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
            boots = RNG.choice(d, size=(10000, len(d)), replace=True).mean(1)
            rows.append({"method": name, "n": len(d), "diff": float(d.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                         "wins": int((d > 1e-9).sum()), "losses": int((d < -1e-9).sum()), "p": float(p)})
            if name != "engines":
                ps.append(p)
        adj = holm(np.array(ps))
        for r, h in zip([r for r in rows if r["method"] != "engines"], adj):
            r["p_holm"] = float(h)
        key = f"tv{window}_by_case" if by_case else f"tv{window}"
        res[key] = rows
        print(f"--- pooled over {len(ours) if not by_case else len(d)} units (TrackVes {window}-frame window)")
        for r in rows:
            print(f"  {r['method']:15s} diff {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  wins {r['wins']:2d} losses {r['losses']:2d}  p {r['p']:.2e}  Holm {r.get('p_holm', float('nan')):.2e}")
    json.dump(res, open(os.path.join(RESULTS, "pooled_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
