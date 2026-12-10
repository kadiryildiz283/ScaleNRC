# Manuscript & Supplementary Information (Online Resource 1)

This directory mirrors the compiled manuscript and reproducibility artifacts for:

> **ScaleNRC: Multiplicative Residual Calibration for Real-Time Monocular 3D Speed Estimation**  
> Kadir Yıldız and Ersan Okatan  
> Submitted to *Journal of Real-Time Image Processing* (Springer Nature)

## Contents

- `main.pdf` — 12-page double-column (`[iicol]`) manuscript.
- `ESM_1.pdf` — Online Resource 1 (Supplementary Information: verbatim Phase-1 VLM prompt, Algorithm S1, complete physical/Kalman/ZUPT constants, 24 physics-normalized features with zero-speed $\varepsilon$-guards, Tables S1–S10, and Figures S1–S5).
- `figures/` — Vector PDF figures (`Fig1.pdf`–`Fig6.pdf`) and `Fig1.png` preview.
- `metrics/` — Auto-generated LaTeX metric macros (`metrics_macros.tex`, `revision_macros.tex`) and the exact reproducible leakage-aware 5-fold / 7-location group CV manifest (`fold_manifest.json`).

## Reproducing Paper Tables & Figures

1. Train and evaluate the leakage-aware 5-regime arena, 7-location BrnoCompSpeed LOLO, Official Split C, learning curves, extra baselines, Rel-Loss Additive, and Zero-Shot Rig LODO:
   ```bash
   python training/run_jrtip_revision_nrc.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/jrtip_rev_nrc_results.json
   OMP_NUM_THREADS=4 python training/run_extra_arena_baselines.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/extra_arena_baselines.json
   python training/run_final_audit_exps.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/final_audit_exps.json
   ```
2. Export all LaTeX macros and regenerate every vector figure (`Fig1`–`Fig6`, `ESM_Fig1`–`ESM_Fig5`):
   ```bash
   python benchmarks/consolidate_and_export_macros.py --exp-dir paper_experiments/jrtip_v2 --paper-dir paper/jrtip
   ```
