"""After the decisions of the fully automatic variant change (scene question added), keep the first-version
results under the suffix _autoq1 and remove the units whose decision changed from the _autoq result files, so
that run_v2.py re-runs exactly those units. Usage: python refresh_autoq.py <old decisions json>"""
import json
import os
import shutil
import sys

from common import RESULTS

FILES = {"trackves60": "v2_trackves60_fold_ShyA0_sr3_672_s48_t30_pk_L_autoq.json",
         "endovis": "v2_endovis_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_L_autoq.json",
         "surgt": "v2_surgt_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_L_autoq.json",
         "chess": "v2_chess_tissue_ALL_ShyA0_sr3_672_s48_t30_pk_L_autoq.json"}

old = json.load(open(sys.argv[1]))
new = json.load(open(os.path.join(RESULTS, "auto_decisions_vlm.json")))
for us, fname in FILES.items():
    p = os.path.join(RESULTS, fname)
    if not os.path.isfile(p):
        continue
    keep = p.replace("_autoq.json", "_autoq1.json")
    if not os.path.isfile(keep):
        shutil.copy(p, keep)
    d = json.load(open(p))
    changed = [s for s in d if (old[us][s]["category"], old[us][s]["kind"]) != (new[us][s]["category"], new[us][s]["kind"])]
    for s in changed:
        del d[s]
    json.dump(d, open(p, "w"))
    print(us, "re-run:", changed)
