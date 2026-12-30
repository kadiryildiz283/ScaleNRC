# ScaleNRC: Multiplicative Residual Calibration for Real-Time Monocular 3D Speed Estimation Across Velocity Scales and Edge Platforms

[![Paper](https://img.shields.io/badge/Manuscript-Electronics%20(MDPI)-0072B2.svg)](paper/main.pdf)
[![Supplementary](https://img.shields.io/badge/Supplementary-Materials%20(PDF)-009E73.svg)](paper/supplementary.pdf)
[![Engine](https://img.shields.io/badge/Engine-Pure%20Rust%20(tract--onnx)-DEA584.svg)](rust_engine/)
[![CI](https://github.com/kadiryildiz283/ScaleNRC/actions/workflows/ci.yml/badge.svg)](https://github.com/kadiryildiz283/ScaleNRC/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

Official source code, pure-Rust inference engine, compact pre-trained ONNX models, group-wise cross-validation manifests, empirical benchmark logs, and open-source benchtop linear-rail hardware (CAD, ESP32 firmware, and telemetry CSVs) for:

> **ScaleNRC: Multiplicative Residual Calibration for Real-Time Monocular 3D Speed Estimation Across Velocity Scales and Edge Platforms**  
> **Kadir Yıldız** and **Ersan Okatan**  
> *Burdur Mehmet Akif Ersoy University, Türkiye* — Prepared for submission to *Electronics* (MDPI)

![ScaleNRC System Overview](paper/figures/Fig1.png)

---

## Overview

Estimating metric target speed from a single fixed camera supports traffic monitoring, forensic video analysis, and non-contact laboratory metrology, yet physics-based monocular 3D pipelines retain systematic biases tied to camera viewpoint, range quantization, and ground-contact localization. Learned residuals reduce this bias, but additive velocity offsets fail across velocity scales and need not vanish at rest, while cross-viewpoint transfer, track-level uncertainty calibration under Kalman autocorrelation, and low-frame-rate edge execution are rarely audited together.

**ScaleNRC** integrates four components into a CPU-executable monocular 3D sensing system:

- **Bounded Multiplicative Residual Calibration (`ScaleNRC`, 460.5 KB ONNX):** Maps 24 tracker observables $\Pi_k \in \mathbb{R}^{24}$ (17 dimensionless ratios + 7 SI-referenced log-scale descriptors with deterministic ONNX input clamps and $+\varepsilon$ guards) through a 3-block Pre-LayerNorm Residual MLP to a bounded log-speed ratio $v_{\mathrm{nrc}} = v_{\mathrm{raw}} \exp(s_{\max}\tanh(g(\Pi_k)/s_{\max}))$, guaranteeing non-negative velocity, exact zero-speed invariance ($v_{\mathrm{raw}} = 0 \Rightarrow v_{\mathrm{nrc}} = 0$), and relative-error training across five sensing regimes (six test subsets from a `5–70 mm/s` benchtop rail to `144 km/h` highways), regularized by a label-free synthetic identity prior.
- **Pure-Rust x86 Engine (`scalenrc_engine` via `tract-onnx`) + Standard ONNX Export:** Runs `YOLO26n/s` + `SORT`, heteroscedastic Contact-Point Estimation (`CPE`, 303.6 KB), dual-depth fusion ($\chi^2 \le 9$), adaptive Kalman filtering + ZUPT, `ScaleNRC`, and a heuristic selective uncertainty gate with zero C++ ML runtime dependency on x86 (`0.27 ms/frame` downstream of detection; `14.0 µs/frame` for `ScaleNRC`), while standard ONNX weights also execute via ONNX Runtime on physical ARM64 Raspberry Pi 5 (`4.30 FPS` true end-to-end on real 1080p MP4 at `5.70 W` PMIC).
- **Optional One-Shot Camera Setup (off-loop):** Evaluates coarse camera priors once per installation when calibration is unavailable (`AutoScale`, pure-Rust `GeoCalib`, parallel-track `MotionVP`, and `SGPE`).
- **Physical-Unit Group Evaluation:** Every cross-validation split groups strictly by physical unit (video/vehicle on `VS13`, 14 independent physical passes on `ForeSpeed`, recording session on `UTFPR`, all 7 physical highway bridges / 21 synchronized views kept together on `BrnoCompSpeed` with 7-bridge cluster-bootstrap 95% CIs, and 6 unseen natural-wood passes held out on the benchtop rail).

---

## Key Empirical Results

### 1. Five-Fold Cross-Validation Across Six Test Subsets from Five Sensing Regimes (MAPE, %)

| Calibration Model | VS13 | ForeSpeed | UTFPR | Brno | Rail | Wood | GM-3 (-FS) | GM-5 (-FS) | GM-6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Constant mean (48.32 km/h, ForeSpeed only)* | — | *1.06* | — | — | — | — | — | — | — |
| *Constant median (48.28 km/h, ForeSpeed only)* | — | *1.01* | — | — | — | — | — | — | — |
| Raw physics (no calibration) | 3.21 | 34.47 | 10.63 | 1.71 | 7.09 | 1.00 | 3.88 | 3.33 | 4.92 |
| Per-dataset scale factor | 3.29 | 38.81 | 25.86 | **1.28** | 8.08 | 7.42 | 4.77 | 5.79 | 7.95 |
| Log-GBDT (250 trees, 910.8 KB, 1,665 µs) | 2.37 | 3.39 | 4.14 | 1.56 | 7.88 | 3.68 | 2.48 | 3.38 | 3.38 |
| Additive, absolute loss | 1.75 | 2.33 | 3.29 | 1.60 | 8.99 | 5.03 | 2.10 | 3.34 | 3.15 |
| Additive, relative loss | 2.67 | 5.11 | 3.73 | 2.53 | 5.82 | 1.58 | 2.93 | 2.97 | 3.25 |
| Plain Log-MLP | 1.90 | 2.66 | 3.35 | 1.91 | 8.92 | 0.70 | 2.30 | 2.38 | 2.43 |
| ScaleNRC Micro ($d=32$, 45.3 KB) | 2.27 | 3.27 | 3.54 | 1.56 | **2.93** | 0.67 | 2.32 | **1.90** | 2.08 |
| ScaleNRC, no prior ($d=128$) | 1.73 | **2.19** | 3.33 | 1.47 | 7.54 | **0.47** | **2.04** | 1.98 | **2.01** |
| ScaleNRC, base prior ($d=128$) | 1.69 | 2.49 | **3.26** | 1.78 | 6.45 | 0.53 | 2.14 | 2.02 | 2.09 |
| **ScaleNRC, wide prior (default, 460.5 KB)** | **1.67** | 3.17 | 3.28 | 1.78 | 6.72 | 0.56 | 2.13 | 2.05 | 2.21 |

*Excluding narrow-band ForeSpeed (`29–31 mph`), `GM-5 (-FS)` drops from `3.33%` (raw physics) to `2.05%` for wide-prior `ScaleNRC` (`1.90%` Micro), whereas equal-capacity absolute-loss additive (`3.34%`) and `Log-GBDT` (`3.38%`) fail to improve over raw physics. On stationary inputs ($v_{\mathrm{raw}}=0$), relative-loss additive retains `2.4 mm/s` mean (`4.2 mm/s` max) drift while `ScaleNRC` outputs exactly zero. Full audit: [`paper/metrics/arena_forespeed_audit.json`](paper/metrics/arena_forespeed_audit.json).*

### 2. Leave-One-Dataset-Out (LODO) Transfer (MAE; km/h except Rail in mm/s)

| Held-Out Dataset | Raw | Add. (abs.) | Add. (rel.) | ScaleNRC (base) | ScaleNRC (wide) | In-domain (wide) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Benchtop rail (20 passes, mm/s) | 1.01 | 11.64 | 1.04 | **1.00** | 1.33 | 0.62 *(14 passes)* |
| VS13 roadside | 2.12 | 18.81 | 16.07 | 19.87 | 19.19 | 1.01 `[0.91, 1.12]` |
| ForeSpeed CCTV | 16.67 | 16.39 | 15.67 | **13.35** | 15.33 | 1.53 |
| UTFPR urban | 4.48 | **4.17** | 4.65 | 4.33 | 4.36 | 1.34 `[1.22, 1.46]` |
| BrnoCompSpeed (7 bridges) | 1.31 *(1.37 gated)* | **1.05** `[0.78, 1.40]` | 4.45 `[3.54, 5.31]` | 10.46 | 1.07\* `[0.86, 1.27]` | 1.43 `[1.06, 1.69]` |

*\*Exploratory transfer finding: the `140 m` wide identity prior was widened post-hoc after observing the `45 m` base-prior failure (`10.46 km/h`), using zero highway speed labels. Only wide-prior `ScaleNRC` avoids both cross-scale rail collapse (`11.64 mm/s` for Add. abs.) and unseen highway collapse (`4.45 km/h` for Add. rel.) while preserving exact zero-speed output. On unseen roadside `VS13`, all models fail under elevated-to-roadside shift and require ~50 labeled passes to beat raw physics (vs. ~5 passes/camera on elevated views). Logs: [`paper/metrics/b2_additive_lodo.json`](paper/metrics/b2_additive_lodo.json), [`paper/metrics/brno_cluster_bootstrap_ci.json`](paper/metrics/brno_cluster_bootstrap_ci.json).*

### 3. BrnoCompSpeed Split C (`session4–6`) Context

| Method | Camera Geometry | MAE (km/h) | MedAE | P95 | Recall / Prec. (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Sochor et al. (2019), as reported in Macko et al. (2025) | Auto-estimated from traffic | 1.10 | 0.97 | 2.22 | 83.3 / 90.7 |
| Liu, Kang & Gao (*Electronics* 2026, all sessions) | Auto dual-VP + lane markings | 1.79 | — | — | — |
| Liu et al. (GeoP2M-Speed, *Electronics* 2026) | Auto 3D DETR + scene map | 1.23 | 0.98 | 2.25 | 92.5 / 90.4 |
| Macko et al. (2025) — Nano INT8 / Small FP32 | Auto highway 3D-box | **0.71** / 0.77 | **0.55** / 0.59 | **1.77** / 2.01 | 84.0 / 92.5 rec. |
| Ours — Raw physics (uncalibrated) | Auto-estimated | 11.20 | 7.16 | 31.70 | — |
| Ours — Raw physics / Exploratory LODO (wide) | Known ground plane (0 CPE) | 1.33 / 1.11 | 1.11 / 0.95 | 3.13 / 2.60 | 97.6 / 89.0 |
| Ours — Official Split C / 6-bridge LOLO | Known ground plane (0 CPE) | 1.81 / 0.93 | 1.46 / 0.71 | 4.82 / 2.47 | 97.6 / 89.0 |
| Ours — Adapted ($K = 5$ / $K = 50$ passes/cam) | Known ground plane (0 CPE) | 0.77 / 0.55 | 0.58 / 0.46 | — | 97.6 / 89.0 |

### 4. Track Uncertainty Calibration, Low-Cadence (4–5 FPS) Audits & Multi-Platform Runtime

- **Track Uncertainty Calibration ([`paper/metrics/uncertainty_calibration_audit.json`](paper/metrics/uncertainty_calibration_audit.json)):** On calibrated VS13 (`N = 400` tracks, median 77 frames), Kalman autocorrelation ($\rho_1 = 0.989$, $N_{\mathrm{eff}} = 1.0$) causes naive $\hat{\sigma}_{\mathrm{iid}}$ to undercover (`23.5%` $1\sigma$), whereas moving-block bootstrap (`B = 500`) restores `55.2% / 81.0%` ($1\sigma/2\sigma$) and $N_{\mathrm{eff}}$-adjusted MAD yields `89.8% / 97.2%`. Heuristic score $-C$ strongly ranks approximate camera priors ($\rho_{\mathrm{s}} = +0.291$ VLM, $+0.405$ generic $70^\circ$), while $\hat{\sigma}_{N_{\mathrm{eff}}}/\hat{v}$ ranks calibrated VS13 OOF tracks (`1.01 → 0.84 km/h` at 50% coverage).
- **Low-Cadence 4.0–5.0 FPS Audits & 4–60 FPS Fix ([`paper/metrics/b4_cadence_fix.json`](paper/metrics/b4_cadence_fix.json), [`paper/metrics/b4_4fps_rust_audit.json`](paper/metrics/b4_4fps_rust_audit.json)):** Default `10–60 FPS` `ScaleNRC` breaks down at `5.0 FPS` (`14.87 km/h` OOF vs. `7.00` raw) and `4.0 FPS` (`9.99 km/h` MAE / `5.72` MedAE vs. `1.97` raw MedAE across 26 clips). Extending the label-free prior to `4–60 FPS` nearly halves 5-FPS MedAE (`8.00 → 4.28 km/h`), and cadence-augmented training resolves collapse (`5.24 km/h` MAE, `2.02` MedAE) with zero native-rate regression (`VS13 = 1.03`, `GM-6 = 2.09%`, `Brno LODO = 0.91 km/h`).

| Platform & Execution Regime | Detector | Threads | FPS | P50 / P95 (ms) | Mem (GB) | Power (W) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **(A) Pure-Rust `tract-onnx`, real 1080p MP4 — 1-thread zero-buffering single-frame latency** | | | | | | |
| Ryzen AI 9 HX 370 (Rust seq.) | YOLO26n / s | 1 | 3.95 / 3.26 | 253.1 / 254.0 — 307.2 / 315.4 | 0.97 / 1.97 | — |
| **(B) Pure-Rust `tract-onnx`, real 1080p MP4 — buffered frame-parallel `rayon` throughput** | | | | | | |
| Ryzen AI 9 HX 370 (Rust buf.-par.) | YOLO26n | 4 / 24 | 16.8 / **35.1** | 52.9 / 79.7 — 28.2 / 30.1 | 1.92 / 2.54 | 15.3 / 15.0 (PPT) |
| Ryzen AI 9 HX 370 (Rust buf.-par.) | YOLO26s | 4 / 24 | 7.9 / 15.51 | 127.5 / 130.1 — 64.5 / 64.9 | 2.10 / 3.14 | 17.0 / 17.1 (PPT) |
| **(C) Physical Raspberry Pi 5 ARM64 — true end-to-end real 1080p MP4 (ORT + C `libswscale`, not pure Rust)** | | | | | | |
| **Raspberry Pi 5 (ORT real MP4, 480 fr.)** | **YOLO26n** | **4** | **4.30** | **227.1 / 274.8** | **0.16** | **5.70 (PMIC)** |
| **(D) Composed single-frame stages (ONNX Runtime; random $640\times 640$ detector + separate decode & 3D)** | | | | | | |
| Raspberry Pi 5 ARM64 (ORT FP32 / INT8) | YOLO26n | 4 | 5.33 / 5.09 | 188.2 / 221.7 — 196.2 / 215.3 | 0.14 / 0.15 | 5.65 / 5.64 (PMIC) |
| Raspberry Pi 5 ARM64 (ORT FP32) | YOLO26s | 4 | 1.91 | 522.8 / 569.4 | 0.23 | 6.31 (PMIC) |
| Ryzen AI 9 HX 370 (ORT CPU) | YOLO26n | 4 / 24 | 28.3 / 33.1 | 34.9 / 38.7 — 29.1 / 35.3 | 0.34 | 15.1 / 15.0 (PPT) |
| Core Ultra 9 285K (ORT CPU) | YOLO26n | 4 | 28.5 | 34.8 / 45.6 | 1.75 | — |
| NVIDIA RTX 5090 (CUDA FP32) | YOLO26n / s | GPU | 116.7 / **118.7** | 8.2 / 11.2 — **8.1 / 11.0** | 1.75 / 1.62 | 131 / 122 |

*On physical Raspberry Pi 5 (`paper/metrics/rt_bench_rpi5_true_e2e.json`), `4.30 FPS` misses `90.8%` of `5.0 FPS` (`200 ms`) deadlines versus `17.7%` of `4.0 FPS` (`250 ms`) deadlines, sustaining `~4 FPS` real 1080p MP4 execution (`19%` slower than `5.33 FPS` composed staging due to 4-core CPU decode/inference contention).*

---

## Repository Structure

```text
ScaleNRC/
├── rust_engine/              # Pure-Rust 3D kinematics, dual-depth Kalman & tract-onnx inference crate
│   ├── Cargo.toml            # Crate `scalenrc_engine` (56/56 unit tests passing)
│   ├── src/                  # Core modules: tracker/nrc, cpe, geometry/{autoscale,geocalib,sgpe}, pipeline, bins
│   └── models/active/        # Compact pre-trained ONNX models (< 0.9 MB total: ScaleNRC, Micro, CPE, SGPE)
├── training/                 # PyTorch ScaleNRC & CPE training, 7-bridge CV, cluster bootstrap, B2/B4 audits
├── benchmarks/               # Metric-depth, x86/CUDA, Raspberry Pi 5 ARM64, VLM stress-test & figure/macro scripts
├── hardware_rig/             # Level-1 benchtop rail (5–70 mm/s): FreeCAD STEP/STL/3MF, ESP32 firmware & telemetry CSVs
├── paper/                    # MDPI Electronics manuscript (main.pdf, 27p), supplementary.pdf (8p), figures & JSONs
├── CITATION.cff              # Machine-readable academic citation metadata
└── LICENSE                   # AGPL-3.0-or-later
```

---

## Quickstart

### 1. Build and Verify the Pure-Rust Engine

Requires Rust (`>= 1.85`, 2024 edition) and `ffmpeg` on `PATH` for video decoding:

```bash
cd rust_engine
cargo test --lib          # Runs all 56 unit & ONNX scale-invariance tests (~1s)
cargo build --release     # Builds CLI binaries: scalenrc_engine, batch_runner, brno_eval, utfpr_eval, measure
```

> **Note on Vision Backbones:** All compact core models (`nrc_universal_v6.onnx`, `nrc_micro_v6.onnx`, `cpe_v2.onnx`, `sgpe_v1/v2.onnx`) are included directly in `rust_engine/models/active/`. See [`rust_engine/models/MANIFEST.md`](rust_engine/models/MANIFEST.md) to export `yolo26n.onnx` / `yolo26s.onnx` and optional `geocalib_fields.onnx` into `rust_engine/models/active/vision/`.

### 2. Reproduce Training & Paper Benchmarks

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r training/requirements.txt

# 1. Five-regime 5-fold CV, 7-bridge BrnoCompSpeed LOLO, Official Split C, learning curves & risk-coverage
python training/run_jrtip_revision_nrc.py \
  --data-dir <PATH_TO_PROCESSED_DATA> \
  --out-json results/jrtip_rev_nrc_results.json

# 2. Extra baselines: Per-Dataset Scale Factor, Log-GBDT (250 trees), Plain Log-MLP
OMP_NUM_THREADS=4 python training/run_extra_arena_baselines.py \
  --data-dir <PATH_TO_PROCESSED_DATA> \
  --out-json results/extra_arena_baselines.json

# 3. Relative-loss additive NRC, zero-speed drift probe, rail LODO & unified UTFPR OOF
python training/run_final_audit_exps.py \
  --data-dir <PATH_TO_PROCESSED_DATA> \
  --out-json results/final_audit_exps.json

# 4. Five-regime LODO comparison of absolute- and relative-loss additive networks vs. ScaleNRC
python training/run_b2_additive_lodo.py \
  --data-dir <PATH_TO_PROCESSED_DATA> \
  --out-json results/b2_additive_lodo.json

# 5. Seven-bridge cluster-bootstrap 95% CIs on BrnoCompSpeed
OMP_NUM_THREADS=8 python training/run_brno_cluster_bootstrap.py \
  --data-dir <PATH_TO_PROCESSED_DATA> \
  --out-json results/brno_cluster_bootstrap_ci.json

# 6. Raspberry Pi 5 ARM64 + PMIC power benchmarks (run directly on RPi 5)
python benchmarks/run_rpi5_arm64_bench.py \
  --models-dir rust_engine/models/active \
  --video <1080P_MP4_CLIP> \
  --out-json results/rt_bench_rpi5_arm64.json
python benchmarks/run_rpi5_true_e2e_bench.py \
  --models-dir rust_engine/models/active \
  --video-dir <VS13_CLIPS_DIR> \
  --out-json results/rt_bench_rpi5_true_e2e.json
```

Exact 5-fold and 7-bridge fold assignments are published in [`paper/metrics/fold_manifest.json`](paper/metrics/fold_manifest.json).

---

## Public Datasets

Raw third-party video archives are **not** redistributed in this repository; please obtain them from their respective authors:

- **VS13 (Roadside, 400 passes, 13 vehicles, 30–105 km/h):** Đukanović et al., TELFOR 2022 ([DOI: 10.1109/TELFOR56187.2022.9983773](https://doi.org/10.1109/TELFOR56187.2022.9983773))
- **ForeSpeed (Residential CCTV, 14 physical passes across 5 camera families, 29–31 mph):** Iuliani et al., *J. Imaging* 2026 ([DOI: 10.3390/jimaging12100488](https://doi.org/10.3390/jimaging12100488))
- **UTFPR / Luvizon (3-lane urban, cars + motorcycles, 16.4–73.2 km/h):** Luvizon et al., *IEEE T-ITS* 2017 ([DOI: 10.1109/TITS.2016.2606369](https://doi.org/10.1109/TITS.2016.2606369))
- **BrnoCompSpeed (7 physical bridges / 21 synchronized views, 21,039 radar-verified observations, 40.1–144.0 km/h):** Sochor et al., *IEEE T-ITS* 2019 ([DOI: 10.1109/TITS.2018.2825609](https://doi.org/10.1109/TITS.2018.2825609))
- **Benchtop ESP32 Linear Rail (5–70 mm/s, 14 training/CV + 6 held-out wood passes):** Full FreeCAD STEP/STL/3MF parts, ESP32 PlatformIO firmware, and processed telemetry CSVs are included in [`hardware_rig/`](hardware_rig/); raw multi-GB rail MP4 video recordings (>250 MB) are archived separately and available from the corresponding author upon request (and provided to editors/reviewers during manuscript review).

---

## Citation

If you use `ScaleNRC`, the pure-Rust kinematics engine, or the benchtop linear rail in your research, please cite:

```bibtex
@article{yildiz2026scalenrc,
  author  = {Y{\i}ld{\i}z, Kadir and Okatan, Ersan},
  title   = {{ScaleNRC}: Multiplicative Residual Calibration for Real-Time Monocular {3D} Speed Estimation Across Velocity Scales and Edge Platforms},
  journal = {Electronics},
  year    = {2026},
  note    = {Prepared for submission to Electronics (MDPI); code at https://github.com/kadiryildiz283/ScaleNRC}
}
```

## License

This project is released under the **GNU Affero General Public License v3.0 (`AGPL-3.0-or-later`)** — see [`LICENSE`](LICENSE) for full terms.
