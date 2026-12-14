# Hybrid Surgical Tracking of Instruments and Soft Tissues via One-Shot Vision-Language Adaptation

Official open-source implementation, benchmark protocols, Chessboard-11 annotations, and statistical reproduction suite for our manuscript:

> **Hybrid Surgical Tracking of Instruments and Soft Tissues via One-Shot Vision-Language Adaptation**

---

## Architecture Overview

Single-paradigm surgical trackers fail across heterogeneous clinical morphologies: foundation mask trackers drift across co-visible identical metallic instruments, degrade on low-frame-rate video when reliant on Kalman motion assumptions, emit persistent false boxes after physical instrument withdrawal, and collapse on boundaryless soft-tissue keypoint patches.

Our unified **Morphology-Routed Dual-Memory & Verified VLM Tracker** integrates:
1. **Domain-Specific Offline QLoRA Specialization**: Two lightweight low-rank adapters (`r=16`, `<1%` parameters) trained on disjoint tissue and robotic-instrument datasets atop a 4-bit NF4 `Qwen2.5-VL-7B-Instruct` backbone using sequence-level cross-validation and fixed epoch schedules without validation early stopping.
2. **Chirality-Preserving One-Shot Track-by-Rendering (TbR) Initialization (`t=0`)**: Synthesizes `K=8` in-plane rotated (`SO(2)` without horizontal reflection, preserving trocar entry chirality), sheared, translated, and photometrically perturbed views with tight analytical inscribed-ellipse bounding boxes, performs `S=48` QLoRA updates, and immediately discards all rendered views (zero runtime template bank).
3. **Morphology-Routed Dual-Memory Consensus, Two-Frame Verified VLM Rescue & Online Physical-Absence Gate**:
   - **Surface Tissue Patches** -> routed to spatially reliable correlation filtering (`CSRT`, 39 fps).
   - **Bounded Instruments & Vascular Regions** -> propagated via complementary distractor-aware (`DAM4SAM`) and motion-aware (`SAMURAI`) memories arbitrated by a collapse-gated consensus functional, rescued under dual-memory uncertainty by two-frame stability- and affinity-verified `TbR-VLM` proposals (`0` VLM-induced severe errors), and silenced upon physical withdrawal by an online absence gate.
   - **Fully Automatic Box-Only Mode** -> calibrated first-frame VLM queries infer domain category, target morphology, and surgical scene from `(I_0, b_0)` alone (`0.905` IoU on EndoVis 2017 without operator labels).

---

## Summary of Benchmark Results (Mean IoU)

| Benchmark | Targets & Horizon | Standalone VLM (`No TTA -> +TbR`) | SAM 2.1-L | DAM4SAM | SAMURAI | CSRT | **Ours (Unified)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TrackVes-20** | 8 vessel seqs (4-fold CV, 152 fr.) | `0.549 -> 0.771` | `0.851` | `0.862` | `0.859` | `0.771` | **`0.862`** |
| **TrackVes-60** | 8 vessel seqs (4-fold CV, 427 fr.) | `0.580 -> 0.719` | `0.786` | `0.855` | `0.855` | `0.655` | **`0.856`** |
| **TrackVes-Full** | 8 full videos (31,591 video fr.) | — | `0.680` | **`0.816`** | `0.754` | `0.287` | `0.813` |
| **EndoVis 2017** | 22 robotic instruments (9 videos) | `0.412 -> 0.680` | `0.848` | `0.876` | `0.897` | `0.353` | **`0.917`** (`17` off) |
| **SurgT** | 20 deforming surface patches | `0.012 -> 0.276` | `0.472` | `0.505` | `0.479` | **`0.654`** | **`0.654`** |
| **Chessboard-11** | 11 out-of-domain planar seqs | `0.060 -> 0.826` | `0.821` | `0.826` | `0.822` | `0.484` | **`0.826`** |
| **Cholec80-40** | 40 external 1 fps clips (2,360 fr.) | `0.286 -> 0.442` | — | `0.641` | `0.441` | — | **`0.632`** (`0.642` 1-Eng.) |
| **4-Set Macro-Mean** | 48 primary units (`Mean ± SD`) | `0.638 ± 0.249` | `0.748 ± 0.185` | `0.767 ± 0.176` | `0.764 ± 0.193` | `0.565 ± 0.184` | **`0.814 ± 0.114`** |

Across all 48 primary test units, isolating Verified TbR-VLM rescue against VLM-muted dual-memory engines yields a statistically significant paired improvement (`15 wins, 5 losses, Wilcoxon p = 0.028`; 60-frame horizon: `16 wins, 4 losses, p = 0.0097`; 33-case clustered: `p = 0.016`), recovers `100% (13/13)` of clinician-reviewed physical re-entries, and reduces absent-frame false boxes by `33.3% (32/48)` with zero added visible severe errors.

---

## Repository Structure

```text
TbR-VLM-Surgical-Tracking/
├── scripts/                      # Training, one-shot TbR, hybrid inference, baselines & stats
│   ├── train_lora.py             # Fixed-epoch QLoRA domain adapter training (4-bit NF4)
│   ├── vlmtrack.py               # Qwen2.5-VL inference, TbR view synthesis &ellipse box mapping
│   ├── tracker2.py               # Single-engine hybrid tracker & search-region TbR engine
│   ├── run_unified_v2_all.py     # Unified dual-memory + verified VLM evaluation across all cohorts
│   ├── eval_units.py             # Standardized single-box continuous-frame benchmark loader
│   ├── run_deep.py               # Official checkpoints for SAM 2.1, DAM4SAM, SAMURAI, OSTrack, STARK, etc.
│   ├── run_classical.py          # Classical OpenCV baselines (CSRT, KCF, MIL, DaSiamRPN, NanoTrack, VitTrack)
│   ├── analyze.py                # Paired bootstrap CIs, Holm-Wilcoxon tests & summary compilation
│   ├── pooled_stats.py           # 48-unit & 33-case clustered significance tests
│   ├── make_multimetric_table.py # AUC, SR_0.50, SR_0.75, P10 tail floor & Table XIII generator
│   └── fig_*.py                  # Exact vector figure generators (Figs. 2-5)
├── experiments/
│   ├── systematic_opt/           # Verified dual-memory consensus, physical-absence gate & tight-mask TbR
│   └── endovis_25d/              # First-frame reference affinity & absence-region helpers
├── chessboard_benchmark/         # Ground-truth box annotations for all 11 Chessboard sequences
└── results_summary/              # Pre-computed summary JSONs for instant statistical & table audit
```

---

## Environment & Dataset Configuration

1. Install Python dependencies (tested on Python 3.11+, CUDA 12.8, PyTorch 2.6+/2.11, RTX 5090 Laptop 24 GB):
   ```bash
   pip install -r requirements.txt
   ```

2. Configure dataset root environment variables:
   ```bash
   export TRACKVES_DIR=/path/to/TrackVes
   export ENDOVIS_DIR=/path/to/endovis2017
   export SURGT_DIR=/path/to/ProcessedMono/SurgT
   export RIGID15_DIR=/path/to/EndoVis2015_Rigid_Training
   export CHESS_IMG_DIR=/path/to/Chess_Box_1_8
   export CHESS_GT_DIR=/path/to/Chess_Box_Mask
   ```

---

## Reproducing Training, Evaluation, and Statistical Analyses

```bash
# 1. Build sequence-disjoint adapter training sets & train QLoRA domain adapters
python scripts/build_train_sets.py
python scripts/build_cv_adapter_sets.py
python scripts/train_lora.py --domain tissue --fold all
python scripts/train_lora.py --domain instrument --fold all

# 2. Run official deep/foundation and classical baselines on identical evaluation units
python scripts/run_deep.py
python scripts/run_classical.py
python scripts/run_engine_conf.py

# 3. Run standalone TbR-VLM and unified dual-memory + verified VLM tracker across all benchmarks
python scripts/run_v2.py
python scripts/run_unified_v2_all.py
python experiments/systematic_opt/eval_cholec80_ext_v2.py

# 4. Reproduce all statistical tests, multi-metric summaries, LaTeX macros, and figures
python scripts/analyze_dev.py
python scripts/analyze.py
python scripts/pooled_stats.py
python scripts/make_multimetric_table.py
python scripts/fig_tbr_views.py
python scripts/fig_motion.py
python scripts/fig_qual.py
python scripts/fig_synthesis.py
```

---

## License

Released under the [MIT License](LICENSE).
