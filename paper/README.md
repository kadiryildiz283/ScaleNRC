# Manuscript & Supplementary Information (Online Resource 1)

This directory mirrors the compiled manuscript and reproducibility artifacts for:

> **ScaleNRC: Multiplicative Residual Calibration for Real-Time Monocular 3D Speed Estimation**  
> Kadir Yıldız and Ersan Okatan  
> Submitted to *Journal of Real-Time Image Processing* (Springer Nature)

## Contents

- `main.pdf` — 11-page double-column (`[iicol]`) manuscript strictly within JRTIP's 12-page submission limit (5 figures, 6 tables, 41 references, 209-word Abstract).
- `ESM_1.pdf` — Unified Online Resource 1 (10 pages: verbatim camera setup prompt, Algorithm S1, 3D engine equations Eqs. S1–S6, physical/Kalman/ZUPT constants Table S1, 24-D feature definitions, extended Tables S2–S11 including all 13 models' 5-fold CV, 7-bridge cluster-bootstrap 95% CIs, metric depth baselines and Apple Depth Pro audit, fold manifest, ForeSpeed deduplication, true end-to-end RPi 5 1080p video + composed ORT percentiles, 5.0 FPS cadence-fix OOF audit, and Figures S1–S7).
- `figures/` — Vector PDF figures (`Fig1.pdf`–`Fig5.pdf`) and PNG previews (`Fig1.png`, `Fig3.png`, `Fig4.png`, `Fig5.png`).
- `metrics/` — Auto-generated LaTeX metric macros (`metrics_macros.tex`, `revision_macros.tex`), reproducible 5-fold / 7-bridge group CV manifest (`fold_manifest.json`), 7-bridge cluster-bootstrap CI audit (`brno_cluster_bootstrap_ci.json`), five-regime additive LODO comparison (`b2_additive_lodo.json`), 1-thread latency and 5.0 FPS audit (`b3_b4_latency_5fps_audit.json`), 4–60 FPS cadence-fix OOF audit (`b4_cadence_fix.json`), true end-to-end RPi 5 1080p MP4 benchmark (`rt_bench_rpi5_true_e2e.json`), Apple Depth Pro audit (`depth_pro_sanity_audit.json`), and Ryzen APU PPT power telemetry (`rt_bench_ryzen_ppt_power.json`).

## Reproducing Paper Tables & Figures

1. Train and evaluate the 5-regime arena, 7-bridge BrnoCompSpeed LOLO, Official Split C, learning curves, extra baselines, relative-loss additive, five-regime additive LODO, and cluster-bootstrap CIs:
   ```bash
   python training/run_jrtip_revision_nrc.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/jrtip_rev_nrc_results.json
   OMP_NUM_THREADS=4 python training/run_extra_arena_baselines.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/extra_arena_baselines.json
   python training/run_final_audit_exps.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/final_audit_exps.json
   python training/run_b2_additive_lodo.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/b2_additive_lodo.json
   OMP_NUM_THREADS=8 python training/run_brno_cluster_bootstrap.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/brno_cluster_bootstrap_ci.json
   ```
2. Export LaTeX macros and regenerate every vector figure (`Fig1`–`Fig5`, `ESM_Fig1`–`ESM_Fig7`):
   ```bash
   python benchmarks/consolidate_and_export_macros.py --exp-dir paper_experiments/jrtip_v2 --paper-dir paper/jrtip
   python benchmarks/generate_figures.py --exp-dir paper_experiments/jrtip_v2 --out-dir paper/jrtip/figures
   ```
