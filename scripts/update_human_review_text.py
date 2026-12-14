"""Insert the author-reviewed event analysis into the current revision."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/reviewer_event_audit"
summary = json.loads((OUT/"human_summary.json").read_text())
assert summary["scored_events"] == 12 and summary["absence_frames"] == 41
assert all(summary[m]["recovered"]==11 for m in ("engine","full","histogram","qwen"))

def replace(path, old, new):
    p = ROOT/path
    s = p.read_text(encoding="utf-8")
    assert s.count(old)==1,(path,old[:70],s.count(old))
    p.write_text(s.replace(old,new),encoding="utf-8")

p = ROOT/"manuscript/narrative_macros.tex"
s = p.read_text(encoding="utf-8")
a = s.index("On EndoVis the engine and full tracker recovered")
b = s.index(r"Of \RfailEVoff{}",a)
s = s[:a]+r"""A prediction-blind review of 20 EndoVis mask-gap clips by one author retained 12 distinct, timed disappearance events after excluding uncertain or conflicting boundaries, an interval shifted outside its candidate gap and a visible-target clip, and consolidating a duplicate. The engine, full tracker, histogram selector and frozen Qwen selector recovered the same 11/12 targets before censoring at the next annotation gap or clip end (eight immediately). All four emitted boxes on all 41 confirmed absent-target frames under the evaluated hold-last-box policy. The full tracker shortened one return delay from six to three frames; both selectors matched it. These results describe this reviewed subset. """+s[b:]
p.write_text(s,encoding="utf-8")

replace("response/Response_to_Reviewers.tex",
"Under the submitted trigger, the engine, the full tracker, an HSV selector and a frozen Qwen selector recovered the same 18 of 20 annotated EndoVis returns.",
"A prediction-blind author review of the 20 EndoVis mask-gap candidates yielded a conservative subset of 12 timed events. Under the submitted trigger, the engine, full tracker, HSV selector and frozen Qwen selector recovered the same 11 targets. All four emitted boxes on all 41 confirmed absent-target frames under the evaluated hold-last-box policy. The exclusions and an inclusive sensitivity analysis are reported under Reviewer~1, Major Comment~3.")
replace("cover/Cover_Letter_R1.tex",
"On the 20 bounded EndoVis annotation gaps, the full tracker and its engine recovered the same 18 events.",
"A prediction-blind author review yielded 12 timed EndoVis disappearance events after resolving duplicates and excluding uncertain records. The full tracker and its engine recovered the same 11 targets before censoring and both emitted boxes on all 41 absent-target frames under the evaluated output policy.")
replace("response/resp_r1.tex",
"Recovery following confirmed occlusion and discrimination between similar tissue regions require separate evidence.",
"The reviewed disappearance-event analysis below provides a separate measurement for instruments. Similar tissue-region identity requires further evidence.")

paragraph = r"""\textbf{Human review of disappearance and return.} One author reviewed all 20 candidate clips with the methods' predictions hidden. The reviewer saw an outlined reference target before the candidate gap, the original images, and the candidate annotation interval. Thus this review was blinded to predictions, while the annotation-derived candidate times were visible. Nineteen clip records reported a period of complete invisibility (12 exits, six occlusions and one combination), and one reported continuous partial visibility. Eighteen disappearance records identified the returned instrument as the same instance; one had uncertain identity. These are record counts before consolidating overlapping clips.

Sixteen records provided exact boundaries. Three had unknown timing, including the uncertain-identity record. Two ultrasound-probe records in video~1 marked the same disappearance at frame~284 but gave incompatible return frames (286 and 292). They were excluded pending reconciliation. Two vessel-sealer records in video~7 both marked frames 261--262 absent with return at 263; we counted this interval once. A video~1 forceps record changed the candidate interval 279--280 to 283--286 (return 287), outside its candidate gap, and disagreed with the existing masks throughout this new interval. We excluded it from the conservative analysis and retained it in a sensitivity analysis. The remaining 12 nonoverlapping, timed events had 41 confirmed absent-target frames.

We replayed the unchanged candidates, original trigger and archived identity scores with these human boundaries. Recovery required target IoU at least 0.5 and higher overlap with the target than any competing instrument meeting the wrong-instance threshold. Each event was followed through its contiguous post-return annotation run, censored at the next annotation gap, confirmed disappearance or clip end. Unannotated subsequent frames remained unknown. All 12 return frames had an existing target annotation.

\begin{center}\small
\begin{tabular}{lrrrrr}
\toprule
Method & Recovered & Immediate & Mean delay$^{*}$ & Wrong first & Absent-frame boxes\\
\midrule
Engine only & 11/12 & 8/12 & 1.82 & 0/12 & 41/41\\
Full tracker & 11/12 & 8/12 & 1.55 & 1/12 & 41/41\\
Histogram selector & 11/12 & 8/12 & 1.55 & 1/12 & 41/41\\
Frozen Qwen selector & 11/12 & 8/12 & 1.55 & 1/12 & 41/41\\
\bottomrule
\end{tabular}

{\footnotesize $^{*}$Mean frames to the first correct return among 11 recovered events. All medians were zero.}
\end{center}

The four methods recovered exactly the same 11 events. Their net additional recoveries relative to the engine were zero. The full tracker and both selectors improved one event, a video~1 forceps exit, from six to three frames. Each also chose a different instrument on the first return of the video~7 event beginning at frame~236, where the engine did not. The unrecovered video~7 event had only two annotated follow-up frames, 263--264, before censoring. Its subsequent outcome is unmeasured. The 41/41 false-presence rate describes the exported boxes of these pipelines with their hold-last-box rule. It does not quantify the raw segmentation engine's absence predictions.

Including the shifted forceps interval changes the denominator to 13 events and 45 absent frames. All four recover the same 12 events, nine immediately, and emit boxes on all 45 absent frames. The event-level conclusion is unchanged. This is a single-reviewer author audit of short candidate clips. The incompatible probe return times and the shifted forceps interval remain unresolved. Neither annotation reliability across reviewers nor general performance over all physical occlusions can be inferred from this subset.

\begin{center}\scriptsize
\begin{tabular}{lrrrrrrr}
\toprule
Video / object & First absent & Return & Last scored & Engine & Full & Histogram & Qwen\\
\midrule
"""
with (OUT/"human_primary_events.csv").open(encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        seq = row["seq"]
        cells = [seq.split("_")[0][1:]+"/"+seq.rsplit("_",1)[1],row["a"],row["b"],row["last_scored"]]
        for method in ("engine","full","histogram","qwen"):
            cells.append((row[method+"_delay"] or r"--")+(r"$^{w}$" if row[method+"_wrong_first"]=="1" else ""))
        paragraph += " & ".join(cells)+r"\\"+"\n"
paragraph += r"""\bottomrule
\end{tabular}

{\footnotesize Entries are return delays in frames. A dash indicates no correct return before censoring; $w$ indicates a wrong instance on the first return.}
\end{center}

"""
replace("response/resp_r1.tex",r"\newexp We measured ordinary tracking performance",paragraph+r"\newexp We measured ordinary tracking performance")
print("Updated manuscript, response overview, R1 Major 3 and cover letter.")

