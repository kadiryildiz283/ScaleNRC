# Manuscript & Supplementary Materials (*Electronics*, MDPI)

This directory mirrors the compiled manuscript, Supplementary Materials, figures, and reproducibility JSON logs for:

> **ScaleNRC: Multiplicative Residual Calibration for Real-Time Monocular 3D Speed Estimation Across Velocity Scales and Edge Platforms**  
> Kadir Yıldız and Ersan Okatan  
> Prepared for submission to *Electronics* (MDPI)

## Contents

- `main.pdf` — 27-page manuscript formatted in the official MDPI LaTeX class (`Definitions/mdpi.cls`; 9 vector figures, 10 tables, Algorithm 1, 49 references, 189-word Abstract).
- `supplementary.pdf` — Unified Supplementary Materials (8 pages: Section S1 verbatim camera setup prompt and Algorithm S1; Section S2 complete 3D engine equations Eqs. S1–S6, physical/Kalman/ZUPT constants Table S1, and 24-D feature definitions; Section S3 extended Tables S2–S10 including all 13 models' 5-fold CV, 7-bridge cluster-bootstrap 95% CIs, Apple Depth Pro sanity audit, reproducible fold manifest, ForeSpeed deduplication accounting, extended runtime percentiles and 4.0/5.0 FPS audits, and Figures S1–S3).
- `figures/` — Vector PDF figures (`Fig1.pdf`–`Fig5.pdf`) and PNG previews (`Fig1.png`, `Fig3.png`, `Fig4.png`, `Fig5.png`).
- `metrics/` — Auto-generated LaTeX metric macros (`metrics_macros.tex`, `revision_macros.tex`), reproducible 5-fold / 7-bridge group CV manifest (`fold_manifest.json`), ForeSpeed constant-baseline and GM-3/GM-5 audit (`arena_forespeed_audit.json`), track-level uncertainty calibration audit (`uncertainty_calibration_audit.json`), 7-bridge cluster-bootstrap CI audit (`brno_cluster_bootstrap_ci.json`), five-regime additive LODO comparison (`b2_additive_lodo.json`), 1-thread latency and 5.0 FPS audit (`b3_b4_latency_5fps_audit.json`), 4.0 FPS pure-Rust audit (`b4_4fps_rust_audit.json`), 4–60 FPS cadence-fix OOF audit (`b4_cadence_fix.json`), true end-to-end RPi 5 1080p MP4 benchmark (`rt_bench_rpi5_true_e2e.json`), Apple Depth Pro audit (`depth_pro_sanity_audit.json`), and Ryzen APU PPT power telemetry (`rt_bench_ryzen_ppt_power.json`).

## Reproducing Paper Tables & Figures

1. Train and evaluate the 5-regime arena, 7-bridge BrnoCompSpeed LOLO, Official Split C, learning curves, extra baselines, relative-loss additive, five-regime additive LODO, cadence fix, and cluster-bootstrap CIs:
   ```bash
   python training/run_jrtip_revision_nrc.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/jrtip_rev_nrc_results.json
   OMP_NUM_THREADS=4 python training/run_extra_arena_baselines.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/extra_arena_baselines.json
   python training/run_final_audit_exps.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/final_audit_exps.json
   python training/run_b2_additive_lodo.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/b2_additive_lodo.json
   OMP_NUM_THREADS=8 python training/run_brno_cluster_bootstrap.py --data-dir <DATA_DIR> --out-json paper_experiments/jrtip_v2/brno_cluster_bootstrap_ci.json
   ```
2. Export LaTeX macros and regenerate every vector figure (`Fig1`–`Fig5`, `ESM_Fig1`–`ESM_Fig7`):
   ```bash
   python benchmarks/consolidate_and_export_macros.py --exp-dir paper_experiments/jrtip_v2 --paper-dir paper/mdpi_electronics
   python benchmarks/generate_figures.py --exp-dir paper_experiments/jrtip_v2 --out-dir paper/mdpi_electronics/figures
   ```
