#!/usr/bin/env python3
"""Comprehensive JRTIP Revision NRC & Statistical Evaluation Suite.

Executes strictly leak-free experiments addressing all reviewer criteria:
  1. Expanded Wide-Envelope Identity Prior (Z in [0.1, 140]m, v in [3mm/s, 45m/s],
     10..60 FPS) vs. Baseline Prior (Z <= 45m, v <= 35m/s) for Zero-Shot Safety
     across all 4 LODO holdout benchmarks (Brno, UTFPR, ForeSpeed, VS13) + 5-Domain OOF.
  2. Target-Camera Few-Shot Calibration Learning Curves (K in {0, 5, 10, 25, 50, 100, Full})
     across VS13, UTFPR (unseen sunny day), and BrnoCompSpeed Official Split C
     (both cross-session and target-camera adaptation, averaged over 5 random seeds).
  3. Zero-Brno-Supervision Upstream CPE_V1 Session-OOF NRC on BrnoCompSpeed
     (proving zero upstream CPE feature-extractor leakage).
  4. Official BrnoCompSpeed Split C (session4, session5, session6 — 9 cameras)
     reporting Sochor et al. metrics (Mean, Median, P95, RMSE, MAPE, Signed Mean/Median)
     for Unsupervised Zero-Prior, Calibrated Raw (CPE_V1 & CPE v2), Official Split C
     Supervised (train session0-3 -> test session4-6), and 5-Fold Session-OOF.
  5. ForeSpeed 14-Physical-Pass Aggregated Statistics & Effect Sizes (Cohen's d,
     rank-biserial r, bootstrap 95% CIs) across all benchmarks.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train_universal_nrc as tr  # noqa: E402

SPLIT_C_LOCS = {"session4", "session5", "session6"}
SPLIT_C_VIEWS = {
    "session4_center",
    "session4_left",
    "session4_right",
    "session5_center",
    "session5_left",
    "session5_right",
    "session6_center",
    "session6_left",
    "session6_right",
}


def generate_wide_identity_prior(n_samples: int = 8000, seed: int = 1042) -> list[dict[str, Any]]:
    """Physics-derived wide-envelope clean-physics identity prior (ZERO target-label leakage).

    Extends the original prior box (Z <= 45m, v <= 35m/s, 15..60 FPS) to cover the full
    monocular ground-plane envelope: Z in [0.10, 140.0]m, v in [3mm/s, 45m/s] (162 km/h),
    cadences 10..60 FPS (including 12.5 FPS highway subsampling), distant boxes bw >= 0.012,
    and realistic far-field Kalman uncertainties (sigma_Z/Z up to 0.18, innov/Z up to 0.12).
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n_samples):
        z = float(np.exp(rng.uniform(math.log(0.10), math.log(140.0))))
        v = float(np.exp(rng.uniform(math.log(0.003), math.log(45.0))))
        x_g = float(rng.uniform(-0.55, 0.55) * z)
        dt = float(
            rng.choice([1.0 / 60.0, 1.0 / 30.0, 1.0 / 25.0, 1.0 / 15.0, 1.0 / 12.5, 1.0 / 10.0])
        )
        img_w = float(rng.choice([478.0, 1280.0, 1920.0, 2160.0]))
        f_px = img_w * float(rng.uniform(0.45, 2.20))
        ang = float(rng.uniform(-math.pi, math.pi))
        pix_v = (v / z) * f_px * float(rng.uniform(0.15, 1.0))
        du_dt = pix_v * math.cos(ang)
        dv_dt = pix_v * math.sin(ang) * float(rng.uniform(0.15, 0.85))
        sigma_pos = z * float(np.exp(rng.uniform(math.log(1e-4), math.log(0.18))))
        bw = float(np.exp(rng.uniform(math.log(0.012), math.log(0.35))))
        aspect = float(rng.uniform(0.40, 3.40))
        bh = float(np.clip(bw * aspect, 0.012, 0.55))
        bottom_y = float(rng.uniform(0.25, 0.92))
        conf = float(rng.uniform(0.45, 0.99))
        innov = z * float(np.exp(rng.uniform(math.log(1e-4), math.log(0.12))))
        heading = float(rng.uniform(0.0, 12.0))
        age = float(rng.integers(4, 26))
        rows.append(
            {
                "video": f"wide_prior::{i // 40}",
                "domain": "prior",
                "vehicle_model": "prior",
                "group_pass": f"wide_prior::{i // 40}",
                "camera_family": "Prior",
                "x": [
                    x_g,
                    z,
                    v,
                    du_dt,
                    dv_dt,
                    sigma_pos,
                    bw,
                    bh,
                    bottom_y,
                    conf,
                    innov,
                    heading,
                    age,
                    dt,
                ],
                "v_real": v,
            }
        )
    return rows


def effect_sizes(err_base: np.ndarray, err_model: np.ndarray) -> dict[str, Any]:
    """Compute paired effect sizes: mean/median reduction, Cohen's d_z, rank-biserial r, 95% CI."""
    diff = err_model - err_base  # negative = improvement
    n = len(diff)
    if n == 0:
        return {}
    mean_d = float(np.mean(diff))
    med_d = float(np.median(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    cohens_dz = float(-mean_d / sd_d) if sd_d > 1e-12 else 0.0

    # Exact rank-biserial correlation r = (W_neg - W_pos) / (W_pos + W_neg)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) > 0:
        abs_d = np.abs(nz)
        order = np.argsort(abs_d)
        ranks = np.empty(len(nz), dtype=np.float64)
        i = 0
        while i < len(nz):
            j = i
            while j + 1 < len(nz) and abs_d[order[j + 1]] == abs_d[order[i]]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        w_imp = float(np.sum(ranks[nz < 0]))
        w_deg = float(np.sum(ranks[nz > 0]))
        rank_biserial = float((w_imp - w_deg) / max(w_imp + w_deg, 1e-12))
    else:
        rank_biserial = 0.0

    rng = np.random.default_rng(42)
    idx = rng.integers(0, n, size=(2000, n))
    bd = np.mean(diff[idx], axis=1)
    ci95 = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]

    pval = None
    with contextlib.suppress(ImportError, ValueError):
        from scipy.stats import wilcoxon

        if len(nz) >= 6:
            _, pval = wilcoxon(nz, alternative="two-sided")
            pval = float(pval)

    return {
        "n": int(n),
        "base_mae": float(np.mean(err_base)),
        "model_mae": float(np.mean(err_model)),
        "mean_delta": mean_d,
        "mean_delta_ci95": ci95,
        "median_delta": med_d,
        "pct_reduction": float((1.0 - np.mean(err_model) / max(np.mean(err_base), 1e-9)) * 100.0),
        "pct_improved": float(np.mean(diff < 0.0) * 100.0),
        "cohens_dz": cohens_dz,
        "rank_biserial_r": rank_biserial,
        "wilcoxon_p": pval,
    }


def detailed_track_metrics(
    rows: list[dict[str, Any]],
    pred_dv: np.ndarray,
    pred_w: np.ndarray,
    unit_scale: float = 3.6,
) -> dict[str, Any]:
    """Compute official Sochor et al. metrics (Mean/Med/P95 AE + Signed Mean/Med Error)."""
    by_vid: dict[str, list[tuple[float, float, float, float]]] = {}
    for i, r in enumerate(rows):
        v_raw = r["x"][2]
        v_real = r["v_real"]
        v_nrc = max(v_raw + float(pred_dv[i]), 0.0)
        w = max(float(pred_w[i]), 1e-3)
        by_vid.setdefault(r["video"], []).append((v_raw, v_nrc, v_real, w))

    raw_signed, nrc_signed, raw_abs, nrc_abs, raw_ape, nrc_ape = [], [], [], [], [], []
    for _vid, items in sorted(by_vid.items()):
        arr = np.array(items, dtype=np.float64)
        gt = arr[0, 2] * unit_scale
        rv = float(np.median(arr[:, 0])) * unit_scale
        nv = tr.weighted_median(arr[:, 1], arr[:, 3]) * unit_scale
        rs = rv - gt
        ns = nv - gt
        raw_signed.append(rs)
        nrc_signed.append(ns)
        raw_abs.append(abs(rs))
        nrc_abs.append(abs(ns))
        raw_ape.append(abs(rs) / max(gt, 1e-6) * 100.0)
        nrc_ape.append(abs(ns) / max(gt, 1e-6) * 100.0)

    ra = np.array(raw_abs)
    na = np.array(nrc_abs)
    rs = np.array(raw_signed)
    ns = np.array(nrc_signed)
    rp = np.array(raw_ape)
    np_ = np.array(nrc_ape)

    return {
        "n_tracks": len(na),
        "raw": {
            "mae": float(np.mean(ra)),
            "median_ae": float(np.median(ra)),
            "p95_ae": float(np.percentile(ra, 95)),
            "rmse": float(np.sqrt(np.mean(ra * ra))),
            "mape_pct": float(np.mean(rp)),
            "signed_mean": float(np.mean(rs)),
            "signed_median": float(np.median(rs)),
            "pct_within_3kmh": float(np.mean(ra <= 3.0) * 100.0),
        },
        "nrc": {
            "mae": float(np.mean(na)),
            "median_ae": float(np.median(na)),
            "p95_ae": float(np.percentile(na, 95)),
            "rmse": float(np.sqrt(np.mean(na * na))),
            "mape_pct": float(np.mean(np_)),
            "signed_mean": float(np.mean(ns)),
            "signed_median": float(np.median(ns)),
            "pct_within_3kmh": float(np.mean(na <= 3.0) * 100.0),
        },
        "effect": effect_sizes(ra, na),
    }


def train_and_eval_subset(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 4096,
    seed: int = 42,
    hidden_dim: int = 128,
    prior_weight_scale: float = 1.0,
) -> tuple[tr.UniversalPhysicsNRC, np.ndarray, np.ndarray]:
    """Train UniversalPhysicsNRC on train_rows and predict on test_rows."""
    x_tr = np.array([r["x"] for r in train_rows], dtype=np.float32)
    vr_tr = np.array([r["v_real"] for r in train_rows], dtype=np.float32)
    w_tr = tr.compute_sample_weights(train_rows)
    p_tr = np.array([r["domain"] == "prior" for r in train_rows], dtype=bool)
    if prior_weight_scale != 1.0:
        w_tr = np.where(p_tr, w_tr * prior_weight_scale, w_tr)

    model = tr.train_single_model(
        x_tr,
        vr_tr,
        w_tr,
        p_tr,
        None,
        None,
        None,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        hidden_dim=hidden_dim,
    )
    x_te = np.array([r["x"] for r in test_rows], dtype=np.float32)
    dv, w = tr.predict_torch_model(model, x_te, device)
    return model, dv, w


def run_5fold_oof(
    real_rows: list[dict[str, Any]],
    prior_rows: list[dict[str, Any]],
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 4096,
    seed: int = 42,
    hidden_dim: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Strict 5-fold leak-free group CV on real_rows + synthetic prior_rows.

    Held-out folds are NEVER passed to training (x_val=None, fixed cosine-annealing
    budget, zero early-stopping peeking). All 3 synchronized views of each BrnoCompSpeed
    physical highway location (session0..session6) share one group_pass and fold.
    """
    all_rows = real_rows + prior_rows
    folds = tr.assign_leak_free_group_folds(all_rows, n_folds=5)
    # Hard invariant: no BrnoCompSpeed physical location may span multiple folds
    loc_folds: dict[str, set[int]] = {}
    for r, fl in zip(all_rows, folds, strict=True):
        if r["domain"] == "brno":
            loc_folds.setdefault(r["group_pass"], set()).add(int(fl))
    for loc, fset in loc_folds.items():
        if len(fset) != 1:
            raise AssertionError(f"Brno physical location {loc} leaked across folds {fset}")

    x_all = np.array([r["x"] for r in all_rows], dtype=np.float32)
    vr_all = np.array([r["v_real"] for r in all_rows], dtype=np.float32)
    w_all = tr.compute_sample_weights(all_rows)
    p_all = np.array([r["domain"] == "prior" for r in all_rows], dtype=bool)

    oof_dv = np.zeros(len(all_rows), dtype=np.float32)
    oof_w = np.ones(len(all_rows), dtype=np.float32)
    for k in range(5):
        va_m = folds == k
        tr_m = ~va_m
        m = tr.train_single_model(
            x_all[tr_m],
            vr_all[tr_m],
            w_all[tr_m],
            p_all[tr_m],
            None,
            None,
            None,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed + k,
            hidden_dim=hidden_dim,
        )
        dv_k, w_k = tr.predict_torch_model(m, x_all[va_m], device)
        oof_dv[va_m] = dv_k
        oof_w[va_m] = w_k

    n_real = len(real_rows)
    eval_rep = tr.evaluate_predictions(
        real_rows, oof_dv[:n_real], oof_w[:n_real], include_bootstrap=True
    )
    return oof_dv[:n_real], oof_w[:n_real], folds[:n_real], eval_rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument(
        "--brno-csv",
        type=str,
        default="datasets/processed/v2_with_brno/brno_v3_nrc.csv",
        help="Relative path under --data-dir for calibrated BrnoCompSpeed NRC dataset.",
    )
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[JRTIP-Rev] Device = {device} ({dev_name})", flush=True)

    dd = args.data_dir
    veh_rows, _ = tr.load_vehicle_dataset(
        dd / "paper_experiments/jrtip_v2/master_nrc_cpe2_vs13_fs.csv"
    )
    utfpr_rows, _ = tr.load_utfpr_dataset(dd / "datasets/processed/v2_with_brno/utfpr_nrc_cpe2.csv")
    brno_v2_rows, _ = tr.load_brno_dataset(dd / args.brno_csv)
    brno_v1_rows, _ = tr.load_brno_dataset(
        dd / "datasets/processed/v2_with_brno/brno_nrc_cpe_v1.csv"
    )
    rig_rows, wood_rows, _, _ = tr.load_rig_datasets(dd / "output/orijinal_rust_mimari")

    vs13_rows = [r for r in veh_rows if r["domain"] == "vs13"]
    fs_rows = [r for r in veh_rows if r["domain"] == "forespeed"]
    print(
        f"[Loaded] VS13={len(vs13_rows)}, ForeSpeed={len(fs_rows)}, UTFPR={len(utfpr_rows)}, "
        f"Rig={len(rig_rows)}, Wood={len(wood_rows)}, "
        f"BrnoCal={len(brno_v2_rows)} ({args.brno_csv}), BrnoV1={len(brno_v1_rows)}",
        flush=True,
    )

    base_prior = tr.generate_identity_prior(n_samples=2500, seed=42)
    wide_prior = generate_wide_identity_prior(n_samples=8000, seed=1042)
    results: dict[str, Any] = {"device": str(device)}

    # =========================================================================
    # EXP 1: Expanded Wide-Envelope Identity Prior vs. Baseline Prior (M1a)
    # =========================================================================
    print(
        "\n=== [EXP 1] LODO Zero-Shot Safety: Baseline Prior vs. Wide-Envelope Prior ===",
        flush=True,
    )
    exp1: dict[str, Any] = {"baseline_prior": {}, "wide_prior": {}, "wide_prior_5domain_oof": {}}
    domains_map = {
        "brno": brno_v2_rows,
        "utfpr": utfpr_rows,
        "forespeed": fs_rows,
        "vs13": vs13_rows,
    }
    wide_lodo_brno_dv = np.zeros(len(brno_v2_rows), dtype=np.float32)
    wide_lodo_brno_w = np.ones(len(brno_v2_rows), dtype=np.float32)
    for pname, prows in [("baseline_prior", base_prior), ("wide_prior", wide_prior)]:
        for holdout_dom, te_rows in domains_map.items():
            tr_rows = list(rig_rows) + list(prows)
            for dname, drows in domains_map.items():
                if dname != holdout_dom:
                    tr_rows.extend(drows)
            _, dv, w = train_and_eval_subset(
                tr_rows,
                te_rows,
                device,
                epochs=args.epochs,
                batch_size=4096,
                seed=42,
                hidden_dim=128,
            )
            m = detailed_track_metrics(te_rows, dv, w, unit_scale=3.6)
            exp1[pname][holdout_dom] = m
            if pname == "wide_prior" and holdout_dom == "brno":
                wide_lodo_brno_dv = dv.copy()
                wide_lodo_brno_w = w.copy()
                sc_i = [i for i, r in enumerate(brno_v2_rows) if r["group_pass"] in SPLIT_C_LOCS]
                sc_r = [brno_v2_rows[i] for i in sc_i]
                exp1["wide_prior"]["brno_split_c"] = detailed_track_metrics(
                    sc_r, dv[sc_i], w[sc_i], unit_scale=3.6
                )
            print(
                f"  [{pname:14s}] LODO -> {holdout_dom:9s}: Raw={m['raw']['mae']:5.2f} -> "
                f"ZeroShot NRC={m['nrc']['mae']:5.2f} "
                f"(Med={m['nrc']['median_ae']:5.2f}, P95={m['nrc']['p95_ae']:5.2f})",
                flush=True,
            )

    # Full 5-Domain 5-Fold OOF with Wide Prior + Wood Holdout
    print("  [EXP 1b] Full 5-Domain 5-Fold OOF (7-Loc Brno, x_val=None)...", flush=True)
    real_5dom = vs13_rows + fs_rows + utfpr_rows + brno_v2_rows + rig_rows
    oof_dv_w, oof_w_w, folds_5dom, rep_w = run_5fold_oof(
        real_5dom, wide_prior, device, epochs=args.epochs, batch_size=4096, seed=42, hidden_dim=128
    )
    # Wood holdout with wide prior full model
    _, wood_dv_w, wood_w_w = train_and_eval_subset(
        real_5dom + wide_prior,
        wood_rows,
        device,
        epochs=args.epochs,
        batch_size=4096,
        seed=42,
        hidden_dim=128,
    )
    wood_m_w = detailed_track_metrics(wood_rows, wood_dv_w, wood_w_w, unit_scale=1000.0)
    exp1["wide_prior_5domain_oof"] = {
        "vs13": rep_w.get("vs13", {}),
        "forespeed": rep_w.get("forespeed", {}),
        "utfpr": rep_w.get("utfpr", {}),
        "brno": rep_w.get("brno", {}),
        "rig": rep_w.get("rig", {}),
        "wood_holdout": wood_m_w,
    }
    print(
        f"  [Wide-Prior 5-Dom OOF] VS13={rep_w['vs13']['nrc_mae']:.2f}, "
        f"UTFPR={rep_w['utfpr']['nrc_mae']:.2f}, "
        f"Brno={rep_w['brno']['nrc_mae']:.2f} (Med={rep_w['brno']['nrc_median_ae']:.2f}), "
        f"Rig={rep_w['rig']['nrc_mae']:.2f}mm/s ({rep_w['rig']['nrc_mape_pct']:.2f}%), "
        f"Wood={wood_m_w['nrc']['mae']:.2f}mm/s ({wood_m_w['nrc']['mape_pct']:.2f}%)",
        flush=True,
    )
    results["exp1_identity_prior"] = exp1

    # =========================================================================
    # EXP 3: Zero-Brno-Supervision Upstream CPE_V1 Session-OOF NRC (M2)
    # =========================================================================
    print("\n=== [EXP 3] Zero-Brno-Supervision Upstream CPE_V1 Session-OOF on Brno ===", flush=True)
    real_5dom_cpev1 = vs13_rows + fs_rows + utfpr_rows + brno_v1_rows + rig_rows
    oof_dv_v1, oof_w_v1, _, rep_v1 = run_5fold_oof(
        real_5dom_cpev1,
        wide_prior,
        device,
        epochs=args.epochs,
        batch_size=4096,
        seed=42,
        hidden_dim=128,
    )
    # Extract Brno slice inside real_5dom_cpev1
    b_start = len(vs13_rows) + len(fs_rows) + len(utfpr_rows)
    b_end = b_start + len(brno_v1_rows)
    brno_v1_all_det = detailed_track_metrics(
        brno_v1_rows, oof_dv_v1[b_start:b_end], oof_w_v1[b_start:b_end], 3.6
    )

    # Split C slice of CPE_V1 OOF (3 physical locations = 9 camera views)
    sc_idx_v1 = [i for i, r in enumerate(brno_v1_rows) if r["group_pass"] in SPLIT_C_LOCS]
    brno_v1_sc_rows = [brno_v1_rows[i] for i in sc_idx_v1]
    brno_v1_sc_det = detailed_track_metrics(
        brno_v1_sc_rows,
        oof_dv_v1[b_start:b_end][sc_idx_v1],
        oof_w_v1[b_start:b_end][sc_idx_v1],
        3.6,
    )
    print(
        f"  [CPE_V1 Zero-Brno-Sup Brno OOF] All 21: Raw={brno_v1_all_det['raw']['mae']:.2f} -> "
        f"OOF NRC={brno_v1_all_det['nrc']['mae']:.2f} "
        f"(Med={brno_v1_all_det['nrc']['median_ae']:.2f}, "
        f"P95={brno_v1_all_det['nrc']['p95_ae']:.2f}) | "
        f"Split C: Raw={brno_v1_sc_det['raw']['mae']:.2f} -> "
        f"OOF NRC={brno_v1_sc_det['nrc']['mae']:.2f} "
        f"(Med={brno_v1_sc_det['nrc']['median_ae']:.2f})",
        flush=True,
    )
    results["exp3_cpe_v1_brno_leakfree"] = {
        "all_21_sessions": brno_v1_all_det,
        "split_c_9_sessions": brno_v1_sc_det,
        "summary_5dom": {
            k: {"nrc_mae": v["nrc_mae"], "nrc_mape_pct": v["nrc_mape_pct"]}
            for k, v in rep_v1.items()
        },
    }

    # =========================================================================
    # EXP 4: Official BrnoCompSpeed Split C (session4, 5, 6 — 9 cameras) (M5)
    # =========================================================================
    print("\n=== [EXP 4] Official BrnoCompSpeed Split C (session4-6, 9 cameras) ===", flush=True)
    # 4a. Unsupervised Zero-Prior (GeoCalib + MotionVP) directly from brno_matches_zeroprior.csv
    zp_all_err, zp_all_signed, zp_sc_err, zp_sc_signed = [], [], [], []
    with (dd / "datasets/processed/v2_with_brno/brno_matches_zeroprior.csv").open() as f:
        for row in csv.DictReader(f):
            gt = float(row["gt_speed_kmh"])
            pred = float(row["raw_speed_kmh"])
            s_err = pred - gt
            zp_all_err.append(abs(s_err))
            zp_all_signed.append(s_err)
            if row["session"] in SPLIT_C_VIEWS:
                zp_sc_err.append(abs(s_err))
                zp_sc_signed.append(s_err)

    def _arr_stats(ae: list[float], se: list[float]) -> dict[str, Any]:
        a = np.array(ae)
        s = np.array(se)
        return {
            "n_tracks": len(a),
            "mae": float(np.mean(a)),
            "median_ae": float(np.median(a)),
            "p95_ae": float(np.percentile(a, 95)),
            "rmse": float(np.sqrt(np.mean(a * a))),
            "signed_mean": float(np.mean(s)),
            "signed_median": float(np.median(s)),
            "pct_within_3kmh": float(np.mean(a <= 3.0) * 100.0),
        }

    # 4b. Official Split C Supervised: Train on locs 0-3 -> Test locs 4-6 (9 views)
    brno_v2_tr_sc = [r for r in brno_v2_rows if r["group_pass"] not in SPLIT_C_LOCS]
    brno_v2_te_sc = [r for r in brno_v2_rows if r["group_pass"] in SPLIT_C_LOCS]
    brno_v1_tr_sc = [r for r in brno_v1_rows if r["group_pass"] not in SPLIT_C_LOCS]
    brno_v1_te_sc = [r for r in brno_v1_rows if r["group_pass"] in SPLIT_C_LOCS]

    _, dv_sc_v2, w_sc_v2 = train_and_eval_subset(
        vs13_rows + fs_rows + utfpr_rows + rig_rows + wide_prior + brno_v2_tr_sc,
        brno_v2_te_sc,
        device,
        epochs=args.epochs,
        batch_size=4096,
        seed=42,
        hidden_dim=128,
    )
    sc_v2_official = detailed_track_metrics(brno_v2_te_sc, dv_sc_v2, w_sc_v2, 3.6)

    _, dv_sc_v1, w_sc_v1 = train_and_eval_subset(
        vs13_rows + fs_rows + utfpr_rows + rig_rows + wide_prior + brno_v1_tr_sc,
        brno_v1_te_sc,
        device,
        epochs=args.epochs,
        batch_size=4096,
        seed=42,
        hidden_dim=128,
    )
    sc_v1_official = detailed_track_metrics(brno_v1_te_sc, dv_sc_v1, w_sc_v1, 3.6)

    # 4c. Strict 5-Fold 7-Location Group-CV restricted to Split C (wide prior, x_val=None)
    b2_start = len(vs13_rows) + len(fs_rows) + len(utfpr_rows)
    b2_end = b2_start + len(brno_v2_rows)
    sc_idx_v2 = [i for i, r in enumerate(brno_v2_rows) if r["group_pass"] in SPLIT_C_LOCS]
    sc_v2_5fold = detailed_track_metrics(
        brno_v2_te_sc,
        oof_dv_w[b2_start:b2_end][sc_idx_v2],
        oof_w_w[b2_start:b2_end][sc_idx_v2],
        3.6,
    )

    # 4d. Strict 7-Location Leave-One-Location-Out (7-LOLO) on BrnoCompSpeed
    # Holds out all 3 synchronized views (left/center/right) of each highway bridge together!
    print("  [EXP 4d] Strict 7-Location LOLO (all 3 bridge views held out together)...", flush=True)
    all_brno_locs = sorted({r["group_pass"] for r in brno_v2_rows})
    if len(all_brno_locs) != 7:
        raise AssertionError(f"Expected 7 Brno physical locations, got {all_brno_locs}")
    lolo_dv = np.zeros(len(brno_v2_rows), dtype=np.float32)
    lolo_w = np.ones(len(brno_v2_rows), dtype=np.float32)
    other_4dom_w = vs13_rows + fs_rows + utfpr_rows + rig_rows + wide_prior
    for li, loc in enumerate(all_brno_locs):
        te_idx = [i for i, r in enumerate(brno_v2_rows) if r["group_pass"] == loc]
        tr_b = [r for r in brno_v2_rows if r["group_pass"] != loc]
        te_b = [brno_v2_rows[i] for i in te_idx]
        _, dv_l, w_l = train_and_eval_subset(
            other_4dom_w + tr_b,
            te_b,
            device,
            epochs=args.epochs,
            batch_size=4096,
            seed=42 + li,
            hidden_dim=128,
        )
        lolo_dv[te_idx] = dv_l
        lolo_w[te_idx] = w_l
    lolo_all21 = detailed_track_metrics(brno_v2_rows, lolo_dv, lolo_w, 3.6)
    lolo_split_c = detailed_track_metrics(brno_v2_te_sc, lolo_dv[sc_idx_v2], lolo_w[sc_idx_v2], 3.6)

    exp4 = {
        "zero_prior_unsupervised_all21": _arr_stats(zp_all_err, zp_all_signed),
        "zero_prior_unsupervised_split_c": _arr_stats(zp_sc_err, zp_sc_signed),
        "official_split_c_train0to3_cpe_v1": sc_v1_official,
        "official_split_c_train0to3_cpe_v2": sc_v2_official,
        "five_fold_oof_on_split_c_cpe_v2": sc_v2_5fold,
        "seven_location_lolo_all21": lolo_all21,
        "seven_location_lolo_split_c": lolo_split_c,
    }
    print(
        f"  [7-Loc LOLO] All 7 locs (21 views): Raw={lolo_all21['raw']['mae']:.2f} -> "
        f"NRC={lolo_all21['nrc']['mae']:.2f} (Med={lolo_all21['nrc']['median_ae']:.2f}, "
        f"P95={lolo_all21['nrc']['p95_ae']:.2f}) | Split C (3 locs): "
        f"NRC={lolo_split_c['nrc']['mae']:.2f} (Med={lolo_split_c['nrc']['median_ae']:.2f}, "
        f"P95={lolo_split_c['nrc']['p95_ae']:.2f})",
        flush=True,
    )
    zp_sc = exp4["zero_prior_unsupervised_split_c"]
    print(
        f"  [Split C] Zero-Prior Unsup: MAE={zp_sc['mae']:.2f}, "
        f"Med={zp_sc['median_ae']:.2f}, P95={zp_sc['p95_ae']:.2f}",
        flush=True,
    )
    print(
        f"  [Split C] Train s0-3->s4-6 (CPE_V1): Raw={sc_v1_official['raw']['mae']:.2f} -> "
        f"NRC={sc_v1_official['nrc']['mae']:.2f} "
        f"(Med={sc_v1_official['nrc']['median_ae']:.2f}, "
        f"P95={sc_v1_official['nrc']['p95_ae']:.2f})",
        flush=True,
    )
    print(
        f"  [Split C] Train s0-3->s4-6 (CPE v2): Raw={sc_v2_official['raw']['mae']:.2f} -> "
        f"NRC={sc_v2_official['nrc']['mae']:.2f} "
        f"(Med={sc_v2_official['nrc']['median_ae']:.2f}, "
        f"P95={sc_v2_official['nrc']['p95_ae']:.2f})",
        flush=True,
    )
    print(
        f"  [Split C] 5-Fold OOF (CPE v2):       Raw={sc_v2_5fold['raw']['mae']:.2f} -> "
        f"NRC={sc_v2_5fold['nrc']['mae']:.2f} "
        f"(Med={sc_v2_5fold['nrc']['median_ae']:.2f}, P95={sc_v2_5fold['nrc']['p95_ae']:.2f})",
        flush=True,
    )
    results["exp4_brno_split_c"] = exp4

    # =========================================================================
    # EXP 2: Few-Shot Target-Camera Calibration Learning Curves (M1b & Q3)
    # =========================================================================
    print(
        "\n=== [EXP 2] Few-Shot Target-Camera Learning Curves (K passes, 3 seeds) ===", flush=True
    )
    seeds = [42, 43, 44]
    exp2: dict[str, Any] = {}

    # Helper to group rows by video/track ID
    def _group_by_vid(rlist: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        g: dict[str, list[dict[str, Any]]] = {}
        for r in rlist:
            g.setdefault(r["video"], []).append(r)
        return g

    # 2a. VS13 Learning Curve (fixed 80-video unseen test set, sample K from 320 train videos)
    vs_by_v = _group_by_vid(vs13_rows)
    all_vs_vids = sorted(vs_by_v.keys())
    vs_test_vids = [v for i, v in enumerate(all_vs_vids) if i % 5 == 0]  # 80 videos
    vs_pool_vids = [v for i, v in enumerate(all_vs_vids) if i % 5 != 0]  # 320 videos
    vs_te_rows = [r for v in vs_test_vids for r in vs_by_v[v]]
    vs_base_other = fs_rows + utfpr_rows + brno_v2_rows + rig_rows + wide_prior

    exp2["vs13"] = {}
    for k_shots in (0, 5, 10, 25, 50, 100, 320):
        maes, meds = [], []
        run_seeds = [42] if k_shots in (0, 320) else seeds
        for sd in run_seeds:
            rng = np.random.default_rng(sd)
            chosen = (
                list(rng.choice(vs_pool_vids, size=min(k_shots, len(vs_pool_vids)), replace=False))
                if k_shots > 0
                else []
            )
            k_rows = [r for v in chosen for r in vs_by_v[v]]
            _, dv, w = train_and_eval_subset(
                vs_base_other + k_rows,
                vs_te_rows,
                device,
                epochs=60,
                batch_size=4096,
                seed=sd,
                hidden_dim=128,
            )
            m = detailed_track_metrics(vs_te_rows, dv, w, 3.6)
            maes.append(m["nrc"]["mae"])
            meds.append(m["nrc"]["median_ae"])
        exp2["vs13"][str(k_shots)] = {
            "k": k_shots,
            "raw_mae": m["raw"]["mae"],
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes)),
            "med_mean": float(np.mean(meds)),
            "med_std": float(np.std(meds)),
        }
        print(
            f"  [VS13 LC] K={k_shots:3d}: MAE={np.mean(maes):.2f} ± {np.std(maes):.2f} "
            f"(Raw={m['raw']['mae']:.2f})",
            flush=True,
        )

    # 2b. UTFPR Learning Curve (Test on unseen sunny subset02; sample K tracks from subset01)
    ut_s1 = _group_by_vid([r for r in utfpr_rows if "subset01" in r["group_pass"]])
    ut_s2_rows = [r for r in utfpr_rows if "subset02" in r["group_pass"]]
    ut_pool_vids = sorted(ut_s1.keys())
    ut_base_other = vs13_rows + fs_rows + brno_v2_rows + rig_rows + wide_prior

    exp2["utfpr_cross_day"] = {}
    for k_shots in (0, 5, 10, 25, 50, 100, len(ut_pool_vids)):
        maes, meds = [], []
        run_seeds = [42] if k_shots in (0, len(ut_pool_vids)) else seeds
        for sd in run_seeds:
            rng = np.random.default_rng(sd)
            chosen = (
                list(rng.choice(ut_pool_vids, size=min(k_shots, len(ut_pool_vids)), replace=False))
                if k_shots > 0
                else []
            )
            k_rows = [r for v in chosen for r in ut_s1[v]]
            _, dv, w = train_and_eval_subset(
                ut_base_other + k_rows,
                ut_s2_rows,
                device,
                epochs=60,
                batch_size=4096,
                seed=sd,
                hidden_dim=128,
            )
            m = detailed_track_metrics(ut_s2_rows, dv, w, 3.6)
            maes.append(m["nrc"]["mae"])
            meds.append(m["nrc"]["median_ae"])
        exp2["utfpr_cross_day"][str(k_shots)] = {
            "k": k_shots,
            "raw_mae": m["raw"]["mae"],
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes)),
            "med_mean": float(np.mean(meds)),
            "med_std": float(np.std(meds)),
        }
        print(
            f"  [UTFPR Cross-Day LC] K={k_shots:3d}: MAE={np.mean(maes):.2f} ± "
            f"{np.std(maes):.2f} (Raw={m['raw']['mae']:.2f})",
            flush=True,
        )

    # 2c. BrnoCompSpeed Per-Camera Few-Shot Calibration (Split C: first K vs remaining vehicles)
    # Simulates deploying an unseen highway camera and calibrating with K radar-checked passes.
    brno_base_other = vs13_rows + fs_rows + utfpr_rows + rig_rows + wide_prior
    sc_sessions_sorted = sorted(SPLIT_C_VIEWS)
    # Reserve last 50% of tracks per Split C camera view as strictly unseen test;
    # sample K tracks per camera view from first 50% (strict temporal split).
    brno_cam_pool: dict[str, list[str]] = {}
    brno_cam_test_rows: list[dict[str, Any]] = []
    brno_by_v = _group_by_vid(brno_v2_te_sc)
    for sess in sc_sessions_sorted:
        vids = sorted([v for v in brno_by_v if brno_by_v[v][0].get("camera_view", "") == sess])
        half = len(vids) // 2
        brno_cam_pool[sess] = vids[:half]
        for v in vids[half:]:
            brno_cam_test_rows.extend(brno_by_v[v])

    exp2["brno_split_c_per_camera"] = {}
    fewshot_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k_per_cam in (0, 5, 10, 25, 50, 100):
        maes, meds = [], []
        run_seeds = [42] if k_per_cam == 0 else [42, 43, 44]
        for sd in run_seeds:
            rng = np.random.default_rng(sd)
            k_rows = []
            if k_per_cam > 0:
                for sess in sc_sessions_sorted:
                    pool = brno_cam_pool[sess]
                    chosen = list(rng.choice(pool, size=min(k_per_cam, len(pool)), replace=False))
                    for v in chosen:
                        k_rows.extend(brno_by_v[v])
            _, dv, w = train_and_eval_subset(
                brno_base_other + k_rows,
                brno_cam_test_rows,
                device,
                epochs=60,
                batch_size=4096,
                seed=sd,
                hidden_dim=128,
            )
            if sd == 42 and k_per_cam in (5, 50):
                fewshot_preds[str(k_per_cam)] = (dv.copy(), w.copy())
            m = detailed_track_metrics(brno_cam_test_rows, dv, w, 3.6)
            maes.append(m["nrc"]["mae"])
            meds.append(m["nrc"]["median_ae"])
        exp2["brno_split_c_per_camera"][str(k_per_cam)] = {
            "k_per_camera": k_per_cam,
            "raw_mae": m["raw"]["mae"],
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes)),
            "med_mean": float(np.mean(meds)),
            "med_std": float(np.std(meds)),
        }
        print(
            f"  [Brno Split-C Per-Cam LC] K={k_per_cam:3d}/cam: "
            f"MAE={np.mean(maes):.2f} ± {np.std(maes):.2f}, "
            f"Med={np.mean(meds):.2f} (Raw={m['raw']['mae']:.2f})",
            flush=True,
        )
    results["exp2_learning_curves"] = exp2

    # =========================================================================
    # EXP 5: ForeSpeed 14-Physical-Pass Aggregated Stats & Full Effect Sizes
    # =========================================================================
    print(
        "\n=== [EXP 5] ForeSpeed 14-Physical-Pass Stats & Effect Sizes (All 5 Benchmarks) ===",
        flush=True,
    )
    # Extract strict 5-fold OOF predictions from real_5dom (wide_prior run) per domain
    offsets = {}
    pos = 0
    for dname, dlist in [
        ("vs13", vs13_rows),
        ("forespeed", fs_rows),
        ("utfpr", utfpr_rows),
        ("brno", brno_v2_rows),
        ("rig", rig_rows),
    ]:
        offsets[dname] = (pos, pos + len(dlist))
        pos += len(dlist)

    exp5: dict[str, Any] = {}
    for dname, dlist in [
        ("vs13", vs13_rows),
        ("forespeed", fs_rows),
        ("utfpr", utfpr_rows),
        ("brno", brno_v2_rows),
        ("rig", rig_rows),
    ]:
        s, e = offsets[dname]
        u = 1000.0 if dname == "rig" else 3.6
        exp5[dname] = detailed_track_metrics(dlist, oof_dv_w[s:e], oof_w_w[s:e], unit_scale=u)

    # ForeSpeed strictly aggregated to the 14 independent physical passes (T1P1..T2P8)
    fs_s, fs_e = offsets["forespeed"]
    fs_dv = oof_dv_w[fs_s:fs_e]
    fs_w = oof_w_w[fs_s:fs_e]
    by_pass_vid: dict[str, dict[str, list[tuple[float, float, float, float]]]] = {}
    for i, r in enumerate(fs_rows):
        p_id = r["group_pass"]
        v_raw = r["x"][2]
        v_real = r["v_real"]
        v_nrc = max(v_raw + float(fs_dv[i]), 0.0)
        w = max(float(fs_w[i]), 1e-3)
        by_pass_vid.setdefault(p_id, {}).setdefault(r["video"], []).append(
            (v_raw, v_nrc, v_real, w)
        )

    p_raw_ae, p_nrc_ae, p_const_ae = [], [], []
    pass_details = {}
    for pid, vmap in sorted(by_pass_vid.items()):
        v_raw_errs, v_nrc_errs, gts = [], [], []
        for _v, items in vmap.items():
            arr = np.array(items, dtype=np.float64)
            gt = arr[0, 2] * 3.6
            rv = float(np.median(arr[:, 0])) * 3.6
            nv = tr.weighted_median(arr[:, 1], arr[:, 3]) * 3.6
            v_raw_errs.append(abs(rv - gt))
            v_nrc_errs.append(abs(nv - gt))
            gts.append(gt)
        gt_p = float(np.mean(gts))
        p_raw_ae.append(float(np.mean(v_raw_errs)))
        p_nrc_ae.append(float(np.mean(v_nrc_errs)))
        p_const_ae.append(abs(48.28 - gt_p))
        pass_details[pid] = {
            "n_streams": len(vmap),
            "gt_kmh": round(gt_p, 2),
            "raw_mae": round(float(np.mean(v_raw_errs)), 3),
            "nrc_mae": round(float(np.mean(v_nrc_errs)), 3),
        }
    exp5["forespeed_14_physical_passes"] = {
        "n_passes": len(p_nrc_ae),
        "effect": effect_sizes(np.array(p_raw_ae), np.array(p_nrc_ae)),
        "constant_48_28_mae": float(np.mean(p_const_ae)),
        "passes": pass_details,
    }
    print(
        f"  [ForeSpeed N=14 Physical Passes] Raw={np.mean(p_raw_ae):.2f} -> "
        f"NRC={np.mean(p_nrc_ae):.2f} km/h | "
        f"Cohen d_z={exp5['forespeed_14_physical_passes']['effect']['cohens_dz']:.2f}, "
        f"r={exp5['forespeed_14_physical_passes']['effect']['rank_biserial_r']:.2f}, "
        f"p={exp5['forespeed_14_physical_passes']['effect']['wilcoxon_p']}",
        flush=True,
    )
    results["exp5_effect_sizes"] = exp5

    # Export per-video 5-fold OOF predictions for VS13 & ForeSpeed (for Table 3 subset parity)
    def _per_video_summary(
        rlist: list[dict[str, Any]], dv_arr: np.ndarray, w_arr: np.ndarray
    ) -> dict[str, Any]:
        by_v: dict[str, list[tuple[float, float, float, float]]] = {}
        for i, r in enumerate(rlist):
            vr = r["x"][2]
            vn = max(vr + float(dv_arr[i]), 0.0)
            by_v.setdefault(r["video"], []).append(
                (vr, vn, r["v_real"], max(float(w_arr[i]), 1e-3))
            )
        out_v: dict[str, Any] = {}
        for v, items in sorted(by_v.items()):
            arr = np.array(items, dtype=np.float64)
            gt = float(arr[0, 2] * 3.6)
            rv = float(np.median(arr[:, 0]) * 3.6)
            nv = float(tr.weighted_median(arr[:, 1], arr[:, 3]) * 3.6)
            out_v[v] = {"gt_kmh": gt, "raw_kmh": rv, "nrc_kmh": nv}
        return out_v

    # =========================================================================
    # EXP 6: Full 5-Regime Model Arena + Wide-Prior Row (P3)
    # =========================================================================
    print(
        "\n=== [EXP 6] Full 5-Regime Model Arena (VS13, ForeSpeed, UTFPR, Brno v3, Rig + Wood) ===",
        flush=True,
    )
    all_base_rows = real_5dom + base_prior
    folds_base = tr.assign_leak_free_group_folds(all_base_rows, n_folds=5)
    arena = tr.run_model_arena(
        all_base_rows,
        wood_rows,
        folds_base,
        device=device,
        epochs=args.epochs,
        batch_size=4096,
        seed=42,
        hidden_dim=128,
    )
    # Full Base-Prior d=128 OOF + Wood
    oof_dv_b, oof_w_b, _, rep_b = run_5fold_oof(
        real_5dom, base_prior, device, epochs=args.epochs, batch_size=4096, seed=42, hidden_dim=128
    )
    _, wood_dv_b, wood_w_b = train_and_eval_subset(
        real_5dom + base_prior,
        wood_rows,
        device,
        epochs=args.epochs,
        batch_size=4096,
        seed=42,
        hidden_dim=128,
    )
    wood_b_eval = tr.evaluate_predictions(
        wood_rows, wood_dv_b, wood_w_b, include_bootstrap=False
    ).get("rig", {})
    arena["univ_nrc_base_prior_128d"] = {
        "oof_5fold": rep_b,
        "rig_holdout_wood": wood_b_eval,
    }
    # Full Wide-Prior d=128 OOF + Wood (reusing exp1b exact OOF predictions)
    wood_w_eval = tr.evaluate_predictions(
        wood_rows, wood_dv_w, wood_w_w, include_bootstrap=False
    ).get("rig", {})
    arena["univ_nrc_wide_prior_128d"] = {
        "oof_5fold": rep_w,
        "rig_holdout_wood": wood_w_eval,
    }

    # Compute 5-Regime GeoMean MAPE (VS13, ForeSpeed, UTFPR, Brno, Rig) & 6-col incl. Wood
    arena_summary: dict[str, Any] = {}
    for mname, mobj in arena.items():
        oof = mobj.get("oof_5fold", {})
        wd = mobj.get("rig_holdout_wood", {})
        use_raw = mname == "raw_physics"
        mk_mae = "raw_mae" if use_raw else "nrc_mae"
        mk_med = "raw_median_ae" if use_raw else "nrc_median_ae"
        mk_mape = "raw_mape_pct" if use_raw else "nrc_mape_pct"
        dom_mapes = []
        row_s: dict[str, Any] = {}
        for dk in ("vs13", "forespeed", "utfpr", "brno", "rig"):
            dobj = oof.get(dk, {})
            mae_v = float(dobj.get(mk_mae, float("nan")))
            med_v = float(dobj.get(mk_med, float("nan")))
            mape_v = float(dobj.get(mk_mape, float("nan")))
            row_s[f"{dk}_mae"] = mae_v
            row_s[f"{dk}_med"] = med_v
            row_s[f"{dk}_mape_pct"] = mape_v
            dom_mapes.append(max(mape_v, 1e-6))
        wd_mae = float(wd.get(mk_mae, float("nan")))
        wd_mape = float(wd.get(mk_mape, float("nan")))
        row_s["wood_mae"] = wd_mae
        row_s["wood_mape_pct"] = wd_mape
        row_s["geomean_5regime_mape_pct"] = float(np.exp(np.mean(np.log(dom_mapes))))
        row_s["geomean_6col_with_wood_mape_pct"] = float(
            np.exp(np.mean(np.log([*dom_mapes, max(wd_mape, 1e-06)])))
        )
        arena_summary[mname] = row_s
        print(
            f"  [Arena {mname:26s}] VS13={row_s['vs13_mae']:5.2f} | "
            f"FS={row_s['forespeed_mae']:4.2f} | UTFPR={row_s['utfpr_mae']:4.2f} | "
            f"Brno={row_s['brno_mae']:4.2f} (Med={row_s['brno_med']:4.2f}) | "
            f"Rig={row_s['rig_mae']:4.2f}mm/s ({row_s['rig_mape_pct']:5.2f}%) | "
            f"Wood={row_s['wood_mape_pct']:4.2f}% | "
            f"Geo5={row_s['geomean_5regime_mape_pct']:5.2f}% | "
            f"Geo6={row_s['geomean_6col_with_wood_mape_pct']:5.2f}%",
            flush=True,
        )
    results["exp6_full_5regime_arena"] = {"summary": arena_summary, "raw": arena}

    # Save exact per-video OOF predictions for VS13 & ForeSpeed (both Base-Prior and Wide-Prior)
    vs_s, vs_e = offsets["vs13"]
    results["oof_per_video_vs13_fs"] = {
        "wide_prior": {
            "vs13": _per_video_summary(vs13_rows, oof_dv_w[vs_s:vs_e], oof_w_w[vs_s:vs_e]),
            "forespeed": _per_video_summary(fs_rows, oof_dv_w[fs_s:fs_e], oof_w_w[fs_s:fs_e]),
        },
        "base_prior": {
            "vs13": _per_video_summary(vs13_rows, oof_dv_b[vs_s:vs_e], oof_w_b[vs_s:vs_e]),
            "forespeed": _per_video_summary(fs_rows, oof_dv_b[fs_s:fs_e], oof_w_b[fs_s:fs_e]),
        },
    }

    # =========================================================================
    # EXP 7: Brno v3 Selective-Rejection Risk-Coverage Curve (Wide & Base OOF)
    # =========================================================================
    def _risk_coverage_curve(
        rlist: list[dict[str, Any]], dv_arr: np.ndarray, w_arr: np.ndarray
    ) -> dict[str, Any]:
        by_v: dict[str, list[tuple[float, float, float, float]]] = {}
        for i, r in enumerate(rlist):
            vr = r["x"][2]
            vn = max(vr + float(dv_arr[i]), 0.0)
            by_v.setdefault(r["video"], []).append(
                (vr, vn, r["v_real"], max(float(w_arr[i]), 1e-3))
            )
        tracks = []
        for _v, items in sorted(by_v.items()):
            arr = np.array(items, dtype=np.float64)
            gt = float(arr[0, 2] * 3.6)
            nv = float(tr.weighted_median(arr[:, 1], arr[:, 3]) * 3.6)
            mean_w = float(np.mean(arr[:, 3]))
            tracks.append((mean_w, abs(nv - gt)))
        tracks.sort(key=lambda x: x[0], reverse=True)
        errs = np.array([x[1] for x in tracks], dtype=np.float64)
        n_tot = len(errs)
        curve = {}
        # Include standard coverage points + exact Macko FP32 (92.2% GT = 94.46% of 97.61%)
        # and Macko INT8 (84.0% GT = 86.06% of 97.61%) recall-matched points!
        cov_points = [
            ("100", 100.0),
            ("95", 95.0),
            ("94.46_macko_fp32_rec92_2", 94.46),
            ("90", 90.0),
            ("86.06_macko_int8_rec84_0", 86.06),
            ("85", 85.0),
            ("80", 80.0),
            ("70", 70.0),
        ]
        for key_c, cov in cov_points:
            k = max(1, round(n_tot * cov / 100.0))
            sub = errs[:k]
            curve[key_c] = {
                "coverage_pct": float(100.0 * k / n_tot),
                "n_kept": int(k),
                "mae_kmh": float(np.mean(sub)),
                "median_ae_kmh": float(np.median(sub)),
                "p95_ae_kmh": float(np.percentile(sub, 95)),
            }
        # AURC normalized (mean MAE across coverages 10%..100%)
        grid = [float(np.mean(errs[: max(1, round(n_tot * c / 100.0))])) for c in range(10, 101, 5)]
        return {"n_tracks": n_tot, "aurc": float(np.mean(grid)), "points": curve}

    b_s, b_e = offsets["brno"]
    sc_lodo_dv = wide_lodo_brno_dv[sc_idx_v2]
    sc_lodo_w = wide_lodo_brno_w[sc_idx_v2]
    sc_lolo_dv = lolo_dv[sc_idx_v2]
    sc_lolo_w = lolo_w[sc_idx_v2]
    sc_oof_dv = oof_dv_w[b_s:b_e][sc_idx_v2]
    sc_oof_w = oof_w_w[b_s:b_e][sc_idx_v2]
    results["exp7_brno_v3_risk_coverage"] = {
        "wide_prior_oof": _risk_coverage_curve(brno_v2_rows, oof_dv_w[b_s:b_e], oof_w_w[b_s:b_e]),
        "base_prior_oof": _risk_coverage_curve(brno_v2_rows, oof_dv_b[b_s:b_e], oof_w_b[b_s:b_e]),
        "seven_loc_lolo_all21": _risk_coverage_curve(brno_v2_rows, lolo_dv, lolo_w),
        "split_c_wide_lodo_zero_shot": _risk_coverage_curve(brno_v2_te_sc, sc_lodo_dv, sc_lodo_w),
        "split_c_seven_loc_lolo": _risk_coverage_curve(brno_v2_te_sc, sc_lolo_dv, sc_lolo_w),
        "split_c_5fold_7loc_oof": _risk_coverage_curve(brno_v2_te_sc, sc_oof_dv, sc_oof_w),
        "split_c_fewshot_k5": _risk_coverage_curve(
            brno_cam_test_rows, fewshot_preds["5"][0], fewshot_preds["5"][1]
        ),
        "split_c_fewshot_k50": _risk_coverage_curve(
            brno_cam_test_rows, fewshot_preds["50"][0], fewshot_preds["50"][1]
        ),
    }
    rc_w = results["exp7_brno_v3_risk_coverage"]["wide_prior_oof"]["points"]
    rc_sc = results["exp7_brno_v3_risk_coverage"]["split_c_wide_lodo_zero_shot"]["points"]
    rc_lo = results["exp7_brno_v3_risk_coverage"]["split_c_seven_loc_lolo"]["points"]
    print(
        f"  [Brno v3 Risk-Coverage Wide OOF] 100%={rc_w['100']['mae_kmh']:.2f} -> "
        f"80%={rc_w['80']['mae_kmh']:.2f} km/h (Med={rc_w['80']['median_ae_kmh']:.2f})",
        flush=True,
    )
    print(
        f"  [Split C Recall-Matched LODO] 97.6%={rc_sc['100']['mae_kmh']:.2f} | "
        f"92.2%={rc_sc['94.46_macko_fp32_rec92_2']['mae_kmh']:.2f} | "
        f"84.0%={rc_sc['86.06_macko_int8_rec84_0']['mae_kmh']:.2f} "
        f"(Med={rc_sc['86.06_macko_int8_rec84_0']['median_ae_kmh']:.2f})",
        flush=True,
    )
    print(
        f"  [Split C Recall-Matched 7-LOLO] 97.6%={rc_lo['100']['mae_kmh']:.2f} | "
        f"92.2%={rc_lo['94.46_macko_fp32_rec92_2']['mae_kmh']:.2f} | "
        f"84.0%={rc_lo['86.06_macko_int8_rec84_0']['mae_kmh']:.2f} "
        f"(Med={rc_lo['86.06_macko_int8_rec84_0']['median_ae_kmh']:.2f})",
        flush=True,
    )

    # =========================================================================
    # EXP 8: Explicit Reproducible Fold Manifest (Physical-Unit Grouping Proof)
    # =========================================================================
    manifest_folds: dict[str, dict[str, Any]] = {}
    for dom in ("vs13", "forespeed", "utfpr", "brno", "rig"):
        per_f: dict[str, dict[str, Any]] = {}
        for k in range(5):
            sub_r = [
                r
                for r, fl in zip(real_5dom, folds_5dom[: len(real_5dom)], strict=True)
                if r["domain"] == dom and int(fl) == k
            ]
            grps = sorted({r["group_pass"] for r in sub_r})
            vids = sorted({r["video"] for r in sub_r})
            entry: dict[str, Any] = {
                "n_groups": len(grps),
                "n_tracks": len(vids),
                "n_frames": len(sub_r),
            }
            if dom in ("brno", "utfpr", "forespeed"):
                entry["groups"] = grps
            if dom == "brno":
                entry["camera_views"] = sorted({r.get("camera_view", "") for r in sub_r})
            per_f[f"fold_{k}"] = entry
        manifest_folds[dom] = per_f
    results["exp8_fold_manifest"] = {
        "checkpoint_selection": "none (x_val=None, fixed cosine-annealing budget, zero peeking)",
        "brno_grouping": "7 physical highway locations (all 3 views left/center/right together)",
        "folds_5dom": manifest_folds,
    }

    results["elapsed_sec"] = round(time.time() - t0, 2)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"\n[DONE] Saved JRTIP revision NRC suite -> {args.out_json} ({results['elapsed_sec']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
