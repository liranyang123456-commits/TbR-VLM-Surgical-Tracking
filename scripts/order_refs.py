"""Order manuscript/refs_body.tex by first citation (from JBHI_R1.aux) and drop uncited entries.
The full list is kept in refs_body_full.tex, which is the input of every run.
Only references added specifically in response to Reviewer 3 Comments 5 & 6 and Reviewer 1 Minor 4
are highlighted in blue in the marked manuscript; standard references stay in clean black."""
import os
import re
import shutil

from common import ROOT

MAN = os.path.join(ROOT, "manuscript")
full = os.path.join(MAN, "refs_body_full.tex")
if not os.path.isfile(full):
    shutil.copy(os.path.join(MAN, "refs_body.tex"), full)
text = open(full, encoding="utf-8").read()
blocks = re.split(r"(?=\\bibitem\{)", text)
head, items = blocks[0], {re.match(r"\\bibitem\{([^}]*)\}", b).group(1): b.rstrip() + "\n" for b in blocks[1:]}
order = []
for line in open(os.path.join(MAN, "JBHI_R1.aux"), encoding="utf-8", errors="ignore"):
    m = re.match(r"\\citation\{([^}]*)\}", line)
    if m:
        for k in m.group(1).split(","):
            if k.strip() not in order:
                order.append(k.strip())
missing = [k for k in order if k not in items]
if missing:
    raise SystemExit(f"cited but not in the bibliography: {missing}")
dropped = [k for k in items if k not in order]

# Only highlight references newly added to address reviewer comments (R3-C5 UDA, R3-C6 TTA/selection, R1-m4 baselines)
REVIEWER_NEW_REFS = set()   # Keep bibliography in clean black; reviewer-focused changes are highlighted in the body text


def entry(k):
    b = items[k]
    if k not in REVIEWER_NEW_REFS:
        return b
    m = re.match(r"(\\bibitem\{[^}]*\})\s*(.*?)\s*$", b, re.S)
    return f"{m.group(1)}\n\\rev{{{m.group(2)}}}\n"


open(os.path.join(MAN, "refs_body.tex"), "w", encoding="utf-8").write(head + "".join(entry(k) for k in order))
print(f"{len(order)} references in citation order; dropped (uncited): {dropped}")
