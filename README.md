# ScaleNRC: Multiplicative Residual Calibration for Real-Time Monocular 3D Speed Estimation

[![Paper](https://img.shields.io/badge/Manuscript-JRTIP%20(Springer%20Nature)-0072B2.svg)](paper/main.pdf)
[![Online Resource](https://img.shields.io/badge/Supplementary-Online%20Resource%201-009E73.svg)](paper/ESM_1.pdf)
[![Engine](https://img.shields.io/badge/Engine-Pure%20Rust%20(tract--onnx)-DEA584.svg)](rust_engine/)
[![CI](https://github.com/kadiryildiz283/ScaleNRC/actions/workflows/ci.yml/badge.svg)](https://github.com/kadiryildiz283/ScaleNRC/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

Official code, pure-Rust inference engine, pre-trained compact ONNX weights, leakage-aware evaluation benchmarks, and open-source benchtop metrology rig (CAD + ESP32 firmware + Level-1 telemetry CSVs) for:

> **ScaleNRC: Multiplicative Residual Calibration for Real-Time Monocular 3D Speed Estimation**  
> **Kadir Yıldız** and **Ersan Okatan**  
> *Burdur Mehmet Akif Ersoy University, Türkiye* — Submitted to *Journal of Real-Time Image Processing* (Springer Nature)

![ScaleNRC Two-Phase Real-Time Architecture](paper/figures/Fig1.png)

---

## Overview

Monocular 3D speed estimation across heterogeneous sensing regimes—from benchtop linear rails (`5–70 mm/s`) and single-pass roadside video to wide-angle residential CCTV and multi-lane highways (`40–144 km/h`)—suffers from cross-scale additive breakdown, perspective depth noise, and manual camera calibration overhead.

**ScaleNRC** addresses these gaps through a clean two-phase architecture:

- **Multiplicative Velocity-Scale Calibration (`ScaleNRC`, 460.5 KB ONNX):** Maps 24 physics-normalized features $\Pi_k \in \mathbb{R}^{24}$ (17 strictly dimensionless ratios + 7 unit-referenced log-scale descriptors with explicit ONNX input clamps and $+\varepsilon$ guards) through a 3-block Pre-LayerNorm Residual MLP to a bounded log-speed residual $v_{\mathrm{nrc}} = v_{\mathrm{raw}} \exp(s_{\max}\tanh(\tilde{s}(\Pi_k)/s_{\max}))$, enforcing strict positivity, exact zero-speed invariance ($v_{\mathrm{raw}} = 0 \Rightarrow \Delta\hat{v} = 0$), and uniform relative gradients across an **$8{,}000\times$ velocity span** (`5 mm/s` to `144 km/h`).
- **Zero-C++-Dependency Pure-Rust Engine (`scalenrc_engine` via `tract-onnx`):** Runs `YOLO26n/s` + class-partitioned `SORT`, heteroscedastic Contact-Point Estimation (`CPE`, 303.6 KB), calibrated ground-plane vs. $\chi^2$-gated dual-depth fusion, adaptive-$R$ Kalman filtering + ZUPT, and selective uncertainty abstention natively in Rust—with **zero VLM calls and zero GPU in the real-time loop** (`0.27 ms/frame` pure-Rust 3D core on x86; `0.34 ms/frame` `ORT ARM64` 3D core on Raspberry Pi 5).
- **Optional One-Shot Phase-1 Bootstrapping ($t=0$, off-loop):** Combines deterministic local VLM visual-anchor grounding (`AutoScale`), GPU-less pure-Rust perspective-field calibration (`GeoCalib`), closed-form parallel-track vanishing points (`MotionVP`), and horizon refinement (`SGPE`).
- **Leakage-Aware Evaluation (No Validation-Fold Peeking):** All cross-validation splits group strictly by physical unit (video/vehicle on `VS13`, 14 independent physical passes on `ForeSpeed`, recording session on `UTFPR`, all 7 physical highway bridges / 21 synchronized views kept together on `BrnoCompSpeed` with 7-bridge cluster-bootstrap 95% CIs, and unseen wood background holdout + zero-shot rail LODO on the ESP32 rail).

---

## Key Empirical Results

### 1. Cross-Scale 5-Regime Model Arena (5-Fold Group CV Without Peeking + Unseen Wood)

| Residual Calibration Model | VS13 OOF (km/h) | ForeSpeed (km/h) | UTFPR OOF (km/h) | Brno 7-Loc (km/h) | Rig OOF (mm/s, MAPE) | Wood Holdout (MAPE) | 5-Reg. / 6-Met. GeoMean (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw 3D Physics (No NRC) | 2.12 (3.21%) | 16.67 (34.47%) | 4.48 (10.63%) | 1.37 (1.71%) | 1.23 (7.09%) | 1.00% | 6.77 / 4.92 |
| Global Mult. Bias (1 param.) | 2.64 (3.87%) | 18.29 (37.82%) | 5.17 (12.02%) | 2.88 (3.56%) | 1.59 (9.11%) | 1.78% | 8.94 / 6.83 |
| Per-Domain Mult. Bias (5 params.) | 2.21 (3.29%) | 18.77 (38.81%) | 11.87 (25.86%) | **1.01** (**1.28%**) | 2.21 (8.08%) | 7.42% | 8.06 / 7.95 |
| Log-Linear Ridge (24 Feat.) | 3.49 (5.06%) | 13.43 (27.87%) | 5.95 (13.33%) | 4.72 (6.00%) | 2.53 (8.23%) | 9.64% | 9.85 / 9.82 |
| Log-Ridge Poly-2 (24 Feat.) | 6.07 (8.07%) | 10.65 (22.08%) | 3.39 (8.24%) | 5.36 (6.41%) | 1.78 (7.96%) | 1.97% | 9.44 / 7.27 |
| Log-GBDT (250 trees, 910.8 KB, 1,665 µs) | 1.51 (2.37%) | 1.63 (3.39%) | 1.77 (4.14%) | 1.25 (1.56%) | 1.19 (7.88%) | 3.68% | 3.33 / 3.38 |
| Additive Physics NRC ($\Delta v$ in m/s) | 1.06 (1.75%) | 1.12 (2.33%) | 1.34 (3.29%) | 1.28 (1.60%) | 1.56 (8.99%) | 5.03% | 2.87 / 3.15 |
| Rel-Loss Additive NRC ($\|\Delta v\|/v$, $d=128$) | 1.74 (2.67%) | 2.47 (5.11%) | 1.58 (3.73%) | 2.02 (2.53%) | 0.93 (5.82%) | 1.58% | 3.76 / 3.25 |
| Plain Log-MLP (3-L ReLU, no LN/skip/tanh) | 1.17 (1.90%) | 1.29 (2.66%) | 1.37 (3.35%) | 1.53 (1.91%) | 1.28 (8.92%) | 0.70% | 3.11 / 2.43 |
| **Log-Micro-ResMLP** ($d=32$, 45.3 KB) | 1.47 (2.27%) | 1.58 (3.27%) | 1.47 (3.54%) | 1.23 (1.56%) | **0.53** (**2.93%**) | 0.67% | **2.61** / 2.08 |
| ScaleNRC (No Identity Prior, $d=128$) | 1.05 (1.73%) | **1.06** (**2.19%**) | 1.36 (3.33%) | 1.18 (1.47%) | 0.87 (7.54%) | **0.47%** | 2.69 / **2.01** |
| ScaleNRC (Base Prior, $d=128$, 460.5 KB) | 1.03 (1.69%) | 1.20 (2.49%) | **1.33** (**3.26%**) | 1.43 (1.78%) | 0.57 (6.45%) | 0.53% | 2.75 / 2.09 |
| **ScaleNRC (Wide Prior, $d=128$, 460.5 KB)** | **1.01** (**1.67%**) | 1.53 (3.17%) | 1.34 (3.28%) | 1.43 (1.78%) | 0.62 (6.72%) | 0.56% | 2.90 / 2.21 |

*Zero-speed invariance & cross-scale transfer:* At $v_{\mathrm{raw}}=0$, `Rel-Loss Additive NRC` retains **2.4 mm/s** mean (4.2 mm/s max) phantom drift whereas `ScaleNRC` enforces exact zero output. Under **Zero-Shot Rig LODO** (trained exclusively on the 4 vehicle regimes with zero rail frames), `ScaleNRC` transfers across $8{,}000\times$ at **1.00 mm/s** (Base prior; 5.25% MAPE, Wood **0.99%**) and **1.33 mm/s** (Wide prior; Wood **1.65%**) vs. **1.01 mm/s** raw physics and **1.72 mm/s** (Wood 4.23%) for `Rel-Loss Additive`.

### 2. BrnoCompSpeed Highway Benchmark (7 Physical Bridges / 21 Synchronized Views, Split C)

| Method / Protocol | Supervision / Scope | MAE (km/h) | MedAE (km/h) | P95 AE | Recall / Prec. (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Auto-Calibrated / Calibration-Free Protocols** | | | | | |
| Macko et al. (JRTIP 2025) — Nano INT8 | Auto-VP + 3D-box (highway-only) | **0.71** | **0.55** | — | 84.0 / 91.6 |
| Macko et al. (JRTIP 2025) — Small FP32 | Auto-VP + 3D-box (highway-only) | 0.81 | 0.58 | **2.01** | 92.2 / 91.0 |
| Sochor et al. (IEEE T-ITS 2019) | Auto-VP + 3D-box (highway-only) | 1.10 | 0.97 | 2.22 | 83.3 / 90.7 |
| Su et al. (2026) — Keypoint Flow | Calib.-Free ($K=0$) | 9.7% / 7.6% rel. | — | — | — |
| Ours — Calib.-Free Unsup. (Split C, $K=0$) | $K=0$ (0 labels) | 11.20 | 7.16 | 31.70 | — |
| **Calibrated Ground-Plane Protocols (Zero Neural CPE)** | | | | | |
| Ours — Calibrated Raw Physics (All 7 / Split C) | $K=0$ (0 labels) | 1.31 / 1.33 | 1.04 / 1.11 | 3.26 / 3.13 | **97.6** / 89.0 |
| **Ours — Wide-Prior LODO Zero-Label (All 7 / Split C)** | **0 Brno labels** | **1.07 / 1.11** | **0.90 / 0.95** | **2.57 / 2.60** | **97.6** / 89.0 |
| Ours — Official Split C (`s0–3 → s4–6`) | 4 → 3 unseen bridges | 1.81 | 1.46 | 4.82 | **97.6** / 89.0 |
| **Ours — Strict 7-Loc LOLO (All 7 / Split C)** | Unseen bridges (0 CPE) | **1.07 / 0.93** | **0.86 / 0.71** | **2.82 / 2.47** | **97.6** / 89.0 |
| **Ours — 7-Loc LOLO at 92.2% / 84.0% Recall Parity** | Unseen bridges (selective) | **0.89 / 0.90** | **0.68 / 0.68** | — | 92.2 / 84.0 |
| **Ours — Split C Few-Shot ($K=5$ / $K=50$ per cam)** | 5 / 50 passes per camera | **0.77 / 0.55** | **0.58 / 0.46** | — | **97.6** / 89.0 |
| **Ours — Split C Few-Shot $K=5$ at 84.0% Recall Parity** | 5 passes per camera | **0.64** | **0.48** | — | 84.0 |

*7-bridge cluster-bootstrap 95% CIs (resampling the 7 physical highway bridges):* Raw Physics (`1.31` full / `1.37` `age>=4`): `[0.93, 1.68]` / `[0.93, 1.80]`; Wide-Prior LODO (`1.07`): **`[0.86, 1.27]`** (paired difference vs. raw **`[-0.58, -0.05]` km/h**, entirely below zero); Strict 7-Loc LOLO (`1.07`): `[0.79, 1.43]`. Complete 12-model CIs are archived in [`paper/metrics/brno_cluster_bootstrap_ci.json`](paper/metrics/brno_cluster_bootstrap_ci.json).

### 3. Multi-Platform End-to-End 1080p Real-Time Profiling

| Runtime / Hardware Profile | Detector | E2E FPS | P50 / P95 / P99 (ms) | Miss@30 (%) | RSS (GB) | Power (W) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ORT ARM64 (Raspberry Pi 5, 4× Cortex-A76)**$^\star$ | **YOLO26n** | **5.33** | 188.2 / 221.7 / 280.1 | 100.0 | **0.14** | **5.65** (live PMIC) |
| ORT ARM64 (Raspberry Pi 5, 4× Cortex-A76)$^\star$ | YOLO26s | 1.91 | 522.8 / 569.4 / 606.8 | 100.0 | 0.23 | 6.31 (live PMIC) |
| Pure Rust (`tract-onnx`, Ryzen AI 9 HX 370, 4-thr.)$^\ddagger$ | YOLO26n | 16.8 | 52.9 / 79.7 / — | — | 1.92 | 15.3$^\dagger$ (live PPT) |
| **Pure Rust (`tract-onnx`, Ryzen AI 9 HX 370, 24-thr.)**$^\ddagger$ | **YOLO26n** | **35.1** | 28.2 / 30.1 / — | — | 2.54 | 15.0$^\dagger$ (live PPT) |
| ORT CPU (Ryzen AI 9 HX 370, 4-thr. / 24-thr.) | YOLO26n | 28.3 / 33.1 | 34.9 / 38.7 — 29.1 / 35.3 | 100.0 / 15.0 | 0.34 | 15.1 / 15.0$^\dagger$ (live PPT) |
| **ORT CUDA (NVIDIA RTX 5090, FP32)** | **YOLO26s / n** | **118.7 / 116.7** | **8.1 / 11.0 / 12.4** | **0.0** | 1.62 / 1.75 | 122 / 131 (live) |

*$^\star$Raspberry Pi 5 steady-state sum of `ORT ARM64` detector + median 1080p decode (`P50 = 7.6 ms`, `P95 = 37.2 ms`, excluding startup) + `0.34 ms` 3D core (`2.75 W` idle PMIC; INT8 `5.09 FPS @ 5.64 W`). $^\ddagger$Pure Rust uses frame-parallel `rayon::par_iter`, so `P50/P95` report clip-averaged ms/frame (`0%` clips `> 33.3 ms` at 24-thr. `YOLO26n`), whereas per-frame `Miss@30` applies to single-frame ORT/CUDA. $^\dagger$Ryzen APU package PPT (`3.3 W` quiesced idle; `15–17 W` STAPM cap, not wall power). Downstream 3D kinematics + ScaleNRC core takes **0.27 ms/frame** in pure Rust on x86 (`ScaleNRC = 14.0 µs`, `Dual-Depth+Kalman = 0.30 µs`) and **0.34 ms/frame** via `ORT ARM64` on Raspberry Pi 5.*

---

## Repository Structure

```text
ScaleNRC/
├── rust_engine/              # Pure-Rust 3D kinematics, dual-depth Kalman & tract-onnx inference crate
│   ├── Cargo.toml            # Crate `scalenrc_engine` (56/56 unit tests passing)
│   ├── src/                  # Core modules: tracker/nrc, cpe, geometry/{autoscale,geocalib,sgpe}, pipeline, bins
│   └── models/active/        # Compact pre-trained ONNX models (< 0.9 MB total: ScaleNRC, Micro, CPE, SGPE)
├── training/                 # PyTorch ScaleNRC & CPE training, 7-loc CV, cluster bootstrap, Rel-Loss & Rig LODO
├── benchmarks/               # Metric-depth, x86/CUDA, Raspberry Pi 5 ARM64, VLM stress-test & figure/macro scripts
├── hardware_rig/             # Level-1 benchtop rail (5–70 mm/s): FreeCAD STEP/STL/3MF, ESP32 firmware & 30 pass CSVs
├── paper/                    # Manuscript PDF (12p), Online Resource 1 (ESM_1.pdf), figures & audit/fold JSONs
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

### 2. Reproduce Leakage-Aware Training & Paper Benchmarks

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r training/requirements.txt

# 1. Full 5-regime arena, 7-location BrnoCompSpeed LOLO, Official Split C, learning curves & risk-coverage
python training/run_jrtip_revision_nrc.py \
  --data-dir <PATH_TO_PROCESSED_DATA> \
  --out-json results/jrtip_rev_nrc_results.json

# 2. Extra strong baselines: Per-Domain Mult. Bias, Log-GBDT (250 trees), Plain Log-MLP
OMP_NUM_THREADS=4 python training/run_extra_arena_baselines.py \
  --data-dir <PATH_TO_PROCESSED_DATA> \
  --out-json results/extra_arena_baselines.json

# 3. Relative-Loss Additive NRC, zero-speed drift probe, Zero-Shot Rig LODO & unified UTFPR OOF
python training/run_final_audit_exps.py \
  --data-dir <PATH_TO_PROCESSED_DATA> \
  --out-json results/final_audit_exps.json

# 4. 7-bridge cluster-bootstrap 95% CIs across all 12 BrnoCompSpeed models (Table 1, Table 4 & Table S6)
OMP_NUM_THREADS=8 python training/run_brno_cluster_bootstrap.py \
  --data-dir <PATH_TO_PROCESSED_DATA> \
  --out-json results/brno_cluster_bootstrap_ci.json

# 5. Raspberry Pi 5 ARM64 + live PMIC power benchmark (run directly on RPi 5)
python benchmarks/run_rpi5_arm64_bench.py \
  --models-dir rust_engine/models/active \
  --video <1080P_MP4_CLIP> \
  --out-json results/rt_bench_rpi5_arm64.json
```

Exact leakage-aware 5-fold and 7-location fold assignments are published in [`paper/metrics/fold_manifest.json`](paper/metrics/fold_manifest.json).

---

## Public Datasets

Raw third-party video archives are **not** redistributed in this repository; please obtain them from their respective authors:

- **VS13 (Roadside, 400 passes, 13 vehicles):** Đukanović et al., TELFOR 2022 ([DOI: 10.1109/TELFOR56187.2022.9983773](https://doi.org/10.1109/TELFOR56187.2022.9983773))
- **ForeSpeed (Residential CCTV, 14 physical passes across 5 camera families):** Iuliani et al., *J. Imaging* 2026 ([DOI: 10.3390/jimaging12100488](https://doi.org/10.3390/jimaging12100488))
- **UTFPR / Luvizon (3-lane urban, cars + motorcycles):** Luvizon et al., *IEEE T-ITS* 2017 ([DOI: 10.1109/TITS.2016.2606369](https://doi.org/10.1109/TITS.2016.2606369))
- **BrnoCompSpeed (7 physical bridges / 21 synchronized views, 21,039 radar-verified view observations):** Sochor et al., *IEEE T-ITS* 2019 ([DOI: 10.1109/TITS.2018.2825609](https://doi.org/10.1109/TITS.2018.2825609))
- **Level-1 ESP32 Benchtop Rail (`5–70 mm/s`):** Full FreeCAD STEP/STL/3MF parts, ESP32 PlatformIO firmware, and processed telemetry CSVs for all 30 validation passes are included in [`hardware_rig/`](hardware_rig/) (`hardware_rig/data/`); raw multi-GB Level-1 rail video captures are available from the corresponding author upon request.

---

## Citation

If you use `ScaleNRC`, the pure-Rust kinematics engine, or the benchtop metrology rig in your research, please cite:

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
