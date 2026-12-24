# ScaleNRC: Multiplicative Residual Calibration for Real-Time Monocular 3D Speed Estimation

[![Paper](https://img.shields.io/badge/Manuscript-JRTIP%20(Springer%20Nature)-0072B2.svg)](paper/main.pdf)
[![Online Resource](https://img.shields.io/badge/Supplementary-Online%20Resource%201-009E73.svg)](paper/ESM_1.pdf)
[![Engine](https://img.shields.io/badge/Engine-Pure%20Rust%20(tract--onnx)-DEA584.svg)](rust_engine/)
[![CI](https://github.com/kadiryildiz283/ScaleNRC/actions/workflows/ci.yml/badge.svg)](https://github.com/kadiryildiz283/ScaleNRC/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

Official source code, pure-Rust inference engine, compact pre-trained ONNX models, group-wise cross-validation manifests, and open-source benchtop linear-rail hardware (CAD, ESP32 firmware, and telemetry CSVs) for:

> **ScaleNRC: Multiplicative Residual Calibration for Real-Time Monocular 3D Speed Estimation**  
> **Kadir Yıldız** and **Ersan Okatan**  
> *Burdur Mehmet Akif Ersoy University, Türkiye* — Submitted to *Journal of Real-Time Image Processing* (Springer Nature)

![ScaleNRC System Overview](paper/figures/Fig1.png)

---

## Overview

Measuring metric speed from a single fixed camera supports traffic monitoring, forensic video analysis, and non-contact laboratory metrology, yet physics-based monocular 3D pipelines retain systematic viewpoint-, range-, and contact-point-dependent bias. Learned residual corrections can remove much of this bias, but additive offsets break down across speed scales and need not vanish at rest, while transfer behavior across unseen scales and viewpoints is rarely tested.

**ScaleNRC** addresses these questions with a focused system architecture:

- **Multiplicative Residual Calibration (`ScaleNRC`, 460.5 KB ONNX):** Maps 24 tracker observables $\Pi_k \in \mathbb{R}^{24}$ (17 dimensionless ratios + 7 SI-referenced log-scale descriptors with deterministic ONNX input clamps and $+\varepsilon$ guards) through a 3-block Pre-LayerNorm Residual MLP to a bounded log-speed ratio $v_{\mathrm{nrc}} = v_{\mathrm{raw}} \exp(s_{\max}\tanh(g(\Pi_k)/s_{\max}))$, guaranteeing non-negative output, exact zero-speed invariance ($v_{\mathrm{raw}} = 0 \Rightarrow v_{\mathrm{nrc}} = 0$), and relative-error training across millimeter-scale rail motion (`5–70 mm/s`) to highway traffic (`40.1–144.0 km/h`).
- **Pure-Rust CPU Engine (`scalenrc_engine` via `tract-onnx`):** Runs `YOLO26n/s` + `SORT`, heteroscedastic Contact-Point Estimation (`CPE`, 303.6 KB), dual-depth fusion ($\chi^2 \le 9$), adaptive Kalman filtering + ZUPT, `ScaleNRC`, and a selective uncertainty gate with zero C++ ML runtime dependency and zero GPU or VLM calls in the per-frame loop (`0.27 ms/frame` downstream of detection on x86; `14.0 µs/frame` for `ScaleNRC`).
- **Optional One-Shot Camera Setup (off-loop):** Estimates coarse camera priors once per installation when calibration is unavailable (`AutoScale`, pure-Rust `GeoCalib`, parallel-track `MotionVP`, and `SGPE`).
- **Physical-Unit Group Evaluation:** Every cross-validation split groups strictly by physical unit (video/vehicle on `VS13`, 14 independent passes on `ForeSpeed`, recording session on `UTFPR`, all 7 physical highway bridges / 21 synchronized views kept together on `BrnoCompSpeed` with 7-bridge cluster-bootstrap 95% CIs, and 6 unseen natural-wood passes held out on the benchtop rail).

---

## Key Empirical Results

### 1. Five-Fold Cross-Validation Across Five Regimes (MAPE, %)

| Calibration Model | VS13 | ForeSpeed | UTFPR | Brno | Rail | Rail, wood | GM-4 | GM-6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw physics (no calibration) | 3.21 | 34.47 | 10.63 | 1.71 | 7.09 | 1.00 | 6.70 | 4.92 |
| Per-dataset scale factor | 3.29 | 38.81 | 25.86 | **1.28** | 8.08 | 7.42 | 8.06 | 7.95 |
| Log-GBDT (250 trees, 910.8 KB, 1,665 µs) | 2.37 | 3.39 | 4.14 | 1.56 | 7.88 | 3.68 | 2.68 | 3.38 |
| Additive, absolute loss | 1.75 | 2.33 | 3.29 | 1.60 | 8.99 | 5.03 | 2.15 | 3.15 |
| Additive, relative loss | 2.67 | 5.11 | 3.73 | 2.53 | 5.82 | 1.58 | 3.37 | 3.25 |
| Plain Log-MLP | 1.90 | 2.66 | 3.35 | 1.91 | 8.92 | 0.70 | 2.38 | 2.43 |
| ScaleNRC Micro ($d=32$, 45.3 KB) | 2.27 | 3.27 | 3.54 | 1.56 | **2.93** | 0.67 | 2.53 | 2.08 |
| ScaleNRC, no prior ($d=128$) | 1.73 | **2.19** | 3.33 | 1.47 | 7.54 | **0.47** | **2.08** | **2.01** |
| ScaleNRC, base prior ($d=128$) | 1.69 | 2.49 | **3.26** | 1.78 | 6.45 | 0.53 | 2.22 | 2.09 |
| **ScaleNRC, wide prior (default, 460.5 KB)** | **1.67** | 3.17 | 3.28 | 1.78 | 6.72 | 0.56 | 2.36 | 2.21 |

*GM-4: geometric-mean MAPE over the 4 vehicle datasets; GM-6: over all 6 columns. Complete MAE values for all 13 models appear in Online Resource 1 (`paper/ESM_1.pdf`, Table S2). On stationary inputs ($v_{\mathrm{raw}}=0$), relative-loss additive retains 2.4 mm/s mean (4.2 mm/s max) drift whereas `ScaleNRC` outputs exactly zero.*

### 2. Leave-One-Dataset-Out (LODO) Transfer (MAE; km/h except Rail in mm/s)

| Held-Out Dataset | Raw | Add. (abs.) | Add. (rel.) | ScaleNRC (base) | ScaleNRC (wide) | In-domain (wide) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Benchtop rail (20 passes, mm/s) | 1.01 | 11.64 | 1.04 | **1.00** | 1.33 | 0.62 *(14 passes)* |
| VS13 roadside | 2.12 | 18.81 | 16.07 | 19.87 | 19.19 | 1.01 |
| ForeSpeed CCTV | 16.67 | 16.39 | 15.67 | **13.35** | 15.33 | 1.53 |
| UTFPR urban | 4.48 | **4.17** | 4.65 | 4.33 | 4.36 | 1.34 |
| BrnoCompSpeed (7 bridges) | 1.31 *(1.37 gated)* | **1.05** | 4.45 | 10.46 | 1.07 | 1.43 |

*Only `ScaleNRC` (wide prior) avoids both cross-scale rail blow-up (`11.64 mm/s` for Add. abs.) and unseen highway blow-up (`4.45 km/h` for Add. rel.), while preserving exact zero-speed output. On unseen roadside `VS13`, all models fail under elevated-to-roadside shift and require ~50 labeled passes to improve on raw physics (vs. ~5 passes/camera on elevated highways). Full B2 LODO logs: [`paper/metrics/b2_additive_lodo.json`](paper/metrics/b2_additive_lodo.json).*

### 3. BrnoCompSpeed Split C (`session4–6`) Comparison

| Method | Camera Geometry | MAE (km/h) | MedAE | P95 | Recall / Prec. (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Sochor et al. (2019), as reported in Macko et al. (2025) | Auto-estimated from traffic | 1.10 | 0.97 | 2.22 | 83.3 / 90.7 |
| Macko et al. (JRTIP 2025) — Nano INT8, $640\times 360$ | Auto-estimated from traffic | **0.71** | **0.55** | **1.77** | 84.0 / 91.6 |
| Macko et al. (JRTIP 2025) — Small FP32, $640\times 360$ | Auto-estimated from traffic | 0.77 | 0.59 | 2.01 | 92.5 / 93.4 |
| Ours — Raw physics (uncalibrated) | Auto-estimated | 11.20 | 7.16 | 31.70 | — |
| Ours — Raw physics (zero neural CPE) | Known ground plane | 1.33 | 1.11 | 3.13 | 97.6 / 89.0 |
| Ours — LODO wide prior (0 Brno labels) | Known ground plane | 1.11 | 0.95 | 2.60 | 97.6 / 89.0 |
| Ours — Official Split C (4 training bridges) | Known ground plane | 1.81 | 1.46 | 4.82 | 97.6 / 89.0 |
| Ours — LOLO (6 other bridges) | Known ground plane | 0.93 | 0.71 | 2.47 | 97.6 / 89.0 |
| Ours — Adapted ($K = 5$ / $K = 50$ passes/cam) | Known ground plane | 0.77 / 0.55 | 0.58 / 0.46 | — | 97.6 / 89.0 |

*Bridge-level cluster-bootstrap 95% CIs across all 7 physical bridges (`paper/metrics/brno_cluster_bootstrap_ci.json`): raw `[0.93, 1.68]` (gated `[0.93, 1.80]`), `ScaleNRC` wide LODO `[0.86, 1.27]` (paired diff vs. raw `[-0.58, -0.05]`), `ScaleNRC` 7-bridge LOLO `[0.79, 1.43]`.*

### 4. Multi-Platform 1080p Runtime, Real RPi 5 MP4 Execution & 4–60 FPS Cadence Fix

| Platform & Protocol | Detector | Threads | FPS | P50 / P95 (ms) | Memory (GB) | Power (W) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Complete Program, Real 1080p MP4 Wall Clock (real decode, preprocessing, detection, tracking & 3D/ScaleNRC)** | | | | | | |
| Ryzen AI 9 HX 370 (Pure Rust, sequential) | YOLO26n / s | 1 | 3.95 / 3.26 | 253.1 / 254.0 — 307.2 / 315.4 | 0.97 / 1.97 | — |
| Ryzen AI 9 HX 370 (Pure Rust, `rayon` parallel) | YOLO26n | 4 / 24 | 16.8 / **35.1** | 52.9 / 79.7 — 28.2 / 30.1 | 1.92 / 2.54 | 15.3 / 15.0 (PPT) |
| Ryzen AI 9 HX 370 (Pure Rust, `rayon` parallel) | YOLO26s | 4 / 24 | 7.9 / 15.51 | 127.5 / 130.1 — 64.5 / 64.9 | 2.10 / 3.14 | 17.0 / 17.1 (PPT) |
| **Raspberry Pi 5 ARM64 (ORT real 1080p MP4, 480 fr.)** | **YOLO26n** | **4** | **4.30** | **227.1 / 274.8** | **0.16** | **5.70 (PMIC)** |
| **Composed Stages, Single Frame (ONNX Runtime; random $640\times 640$ detector + separate decode & 3D)** | | | | | | |
| Raspberry Pi 5 ARM64 (ORT FP32 / INT8) | YOLO26n | 4 | 5.33 / 5.09 | 188.2 / 221.7 — 196.2 / 215.3 | 0.14 / 0.15 | 5.65 / 5.64 (PMIC) |
| Raspberry Pi 5 ARM64 (ORT FP32) | YOLO26s | 4 | 1.91 | 522.8 / 569.4 | 0.23 | 6.31 (PMIC) |
| Ryzen AI 9 HX 370 (ORT CPU) | YOLO26n | 4 / 24 | 28.3 / 33.1 | 34.9 / 38.7 — 29.1 / 35.3 | 0.34 | 15.1 / 15.0 (PPT) |
| Core Ultra 9 285K (ORT CPU) | YOLO26n | 4 | 28.5 | 34.8 / 45.6 | 1.75 | — |
| NVIDIA RTX 5090 (CUDA FP32) | YOLO26n / s | GPU | 116.7 / **118.7** | 8.2 / 11.2 — **8.1 / 11.0** | 1.75 / 1.62 | 131 / 122 |

*True end-to-end RPi 5 video profiling (`paper/metrics/rt_bench_rpi5_true_e2e.json`):* Decoding 480 real 1080p frames (304 vehicle detections, FFmpeg C `libswscale` `3.40 ms`, normalization `5.27 ms`, `YOLO26n` `222.1 ms`, downstream `CPE+SGPE+ScaleNRC` `0.68 ms`) sustains **4.30 FPS** at **5.70 W** PMIC (`0.16 GB` RSS), 19% below composed timing (`5.33 FPS`) due to 4-core CPU decode/inference contention.

*5.0 FPS low-cadence breakdown & 4–60 FPS fix (`paper/metrics/b4_cadence_fix.json`, strict 5-fold OOF across 44 real 5.0 FPS VS13 passes spanning 30–101 km/h):* Default `10–60 FPS` `ScaleNRC` collapses at `5.0 FPS` (`14.87 km/h` MAE, MedAE `8.00` vs. `7.00 km/h` raw; `≤75 km/h` `5.74` vs. `2.28` raw). Extending the **label-free identity prior** to `4–60 FPS` (zero 5-FPS labels) nearly halves 5-FPS MedAE (`8.00 → 4.28 km/h`; `≤75 km/h` `5.74 → 3.52`). Adding training-fold `5.0 FPS` tracks under the `4–60 FPS` prior eliminates the breakdown completely and **outperforms raw physics even at 5.0 FPS** (**`5.24 km/h` MAE**, MedAE **`2.02 km/h`**; `≤75 km/h` MedAE `1.71` vs. `1.83` raw) with zero native regression (native `VS13 = 1.03 km/h`, `GM-6 = 2.09%`, `Brno LODO = 0.91 km/h`).

---

## Repository Structure

```text
ScaleNRC/
├── rust_engine/              # Pure-Rust 3D kinematics, dual-depth Kalman & tract-onnx inference crate
│   ├── Cargo.toml            # Crate `scalenrc_engine` (56/56 unit tests passing)
│   ├── src/                  # Core modules: tracker/nrc, cpe, geometry/{autoscale,geocalib,sgpe}, pipeline, bins
│   └── models/active/        # Compact pre-trained ONNX models (< 0.9 MB total: ScaleNRC, Micro, CPE, SGPE)
├── training/                 # PyTorch ScaleNRC & CPE training, 7-bridge CV, cluster bootstrap, B2 additive LODO
├── benchmarks/               # Metric-depth, x86/CUDA, Raspberry Pi 5 ARM64, VLM stress-test & figure/macro scripts
├── hardware_rig/             # Level-1 benchtop rail (5–70 mm/s): FreeCAD STEP/STL/3MF, ESP32 firmware & telemetry CSVs
├── paper/                    # Manuscript PDF (11p <= 12p JRTIP limit), Online Resource 1 (ESM_1.pdf, 10p), figures & JSONs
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

# 6. Raspberry Pi 5 ARM64 + PMIC power benchmark (run directly on RPi 5)
python benchmarks/run_rpi5_arm64_bench.py \
  --models-dir rust_engine/models/active \
  --video <1080P_MP4_CLIP> \
  --out-json results/rt_bench_rpi5_arm64.json
```

Exact 5-fold and 7-bridge fold assignments are published in [`paper/metrics/fold_manifest.json`](paper/metrics/fold_manifest.json).

---

## Public Datasets

Raw third-party video archives are **not** redistributed in this repository; please obtain them from their respective authors:

- **VS13 (Roadside, 400 passes, 13 vehicles, 30–105 km/h):** Đukanović et al., TELFOR 2022 ([DOI: 10.1109/TELFOR56187.2022.9983773](https://doi.org/10.1109/TELFOR56187.2022.9983773))
- **ForeSpeed (Residential CCTV, 14 physical passes across 5 camera families, 29–31 mph):** Iuliani et al., *J. Imaging* 2026 ([DOI: 10.3390/jimaging12100488](https://doi.org/10.3390/jimaging12100488))
- **UTFPR / Luvizon (3-lane urban, cars + motorcycles, 16.4–73.2 km/h):** Luvizon et al., *IEEE T-ITS* 2017 ([DOI: 10.1109/TITS.2016.2606369](https://doi.org/10.1109/TITS.2016.2606369))
- **BrnoCompSpeed (7 physical bridges / 21 synchronized views, 21,039 radar-verified observations, 40.1–144.0 km/h):** Sochor et al., *IEEE T-ITS* 2019 ([DOI: 10.1109/TITS.2018.2825609](https://doi.org/10.1109/TITS.2018.2825609))
- **Benchtop ESP32 Linear Rail (5–70 mm/s, 14 training/CV + 6 held-out wood passes):** Full FreeCAD STEP/STL/3MF parts, ESP32 PlatformIO firmware, and processed telemetry CSVs are included in [`hardware_rig/`](hardware_rig/); raw multi-GB rail video captures are available from the corresponding author upon request.

---

## Citation

If you use `ScaleNRC`, the pure-Rust kinematics engine, or the benchtop linear rail in your research, please cite:

```bibtex
@article{yildiz2026scalenrc,
  author  = {Y{\i}ld{\i}z, Kadir and Okatan, Ersan},
  title   = {{ScaleNRC}: Multiplicative Residual Calibration for Real-Time Monocular {3D} Speed Estimation},
  journal = {Journal of Real-Time Image Processing},
  year    = {2026},
  note    = {Submitted manuscript; code at https://github.com/kadiryildiz283/ScaleNRC}
}
```

## License

This project is released under the **GNU Affero General Public License v3.0 (`AGPL-3.0-or-later`)** — see [`LICENSE`](LICENSE) for full terms.
