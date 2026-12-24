#!/usr/bin/env python3
"""B2 Audit: LODO comparison of Additive (abs. & rel. loss) vs. ScaleNRC across five regimes.

Evaluates whether the multiplicative residual parameterization outperforms equal-capacity
additive residual networks (trained with absolute loss or normalized relative loss) under
leave-one-dataset-out transfer across all five sensing regimes:
  1. Benchtop rail (14 black/slow + 6 unseen wood passes, in mm/s)
  2. VS13 roadside (400 passes, km/h)
  3. ForeSpeed residential CCTV (92 gated streams / 14 passes, km/h)
  4. UTFPR multi-lane urban (854 passes, km/h)
  5. BrnoCompSpeed highway (7 physical bridges, 21 views, 20,553 tracks, km/h + 7-bridge cluster CI)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_final_audit_exps as fa  # noqa: E402
import run_jrtip_revision_nrc as rev  # noqa: E402
import train_universal_nrc as tr  # noqa: E402


def brno_cluster_ci(
    rows: list[dict[str, Any]],
    pred_dv: np.ndarray,
    pred_w: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    by_vid: dict[str, tuple[str, list[tuple[float, float, float, float]]]] = {}
    for i, r in enumerate(rows):
        v_raw = float(r["x"][2])
        v_real = float(r["v_real"])
        v_pred = max(v_raw + float(pred_dv[i]), 0.0)
        w = max(float(pred_w[i]), 1e-3)
        vid = r["video"]
        if vid not in by_vid:
            by_vid[vid] = (r["group_pass"], [])
        by_vid[vid][1].append((v_raw, v_pred, v_real, w))

    by_loc_abs: dict[str, list[float]] = {}
    by_loc_raw: dict[str, list[float]] = {}
    all_abs: list[float] = []
    for _vid, (loc, items) in sorted(by_vid.items()):
        arr = np.array(items, dtype=np.float64)
        gt = arr[0, 2] * 3.6
        rv = float(np.median(arr[:, 0])) * 3.6
        pv = float(tr.weighted_median(arr[:, 1], arr[:, 3])) * 3.6
        ae = abs(pv - gt)
        all_abs.append(ae)
        by_loc_abs.setdefault(loc, []).append(ae)
        by_loc_raw.setdefault(loc, []).append(abs(rv - gt))

    locs = sorted(by_loc_abs.keys())
    ns = np.array([len(by_loc_abs[loc]) for loc in locs], dtype=np.float64)
    loc_maes = np.array([float(np.mean(by_loc_abs[loc])) for loc in locs], dtype=np.float64)
    loc_raw = np.array([float(np.mean(by_loc_raw[loc])) for loc in locs], dtype=np.float64)
    loc_diffs = loc_maes - loc_raw
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(locs), size=(n_boot, len(locs)))
    boot_mae = (ns[idx] * loc_maes[idx]).sum(axis=1) / ns[idx].sum(axis=1)
    boot_diff = (ns[idx] * loc_diffs[idx]).sum(axis=1) / ns[idx].sum(axis=1)
    return {
        "mae": float(np.mean(all_abs)),
        "median_ae": float(np.median(all_abs)),
        "cluster_ci95": [float(np.percentile(boot_mae, 2.5)), float(np.percentile(boot_mae, 97.5))],
        "diff_vs_raw_ci95": [
            float(np.percentile(boot_diff, 2.5)),
            float(np.percentile(boot_diff, 97.5)),
        ],
    }


def eval_domain(
    rows: list[dict[str, Any]],
    pred_dv: np.ndarray,
    pred_w: np.ndarray,
    scale: float,
) -> dict[str, Any]:
    m = rev.detailed_track_metrics(rows, pred_dv, pred_w, scale)
    return {
        "n_tracks": int(m["n_tracks"]),
        "raw_mae": float(m["raw"]["mae"]),
        "raw_mape_pct": float(m["raw"]["mape_pct"]),
        "mae": float(m["nrc"]["mae"]),
        "median_ae": float(m["nrc"]["median_ae"]),
        "mape_pct": float(m["nrc"]["mape_pct"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument(
        "--brno-csv",
        type=str,
        default="datasets/processed/v2_with_brno/brno_v3_nrc.csv",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[B2-Additive-LODO] device={device} epochs={args.epochs}", flush=True)

    dd = args.data_dir
    veh_rows, _ = tr.load_vehicle_dataset(
        dd / "paper_experiments/jrtip_v2/master_nrc_cpe2_vs13_fs.csv"
    )
    vs13_rows = [r for r in veh_rows if r["domain"] == "vs13"]
    fs_rows = [r for r in veh_rows if r["domain"] == "forespeed"]
    utfpr_rows, _ = tr.load_utfpr_dataset(dd / "datasets/processed/v2_with_brno/utfpr_nrc_cpe2.csv")
    brno_rows, _ = tr.load_brno_dataset(dd / args.brno_csv)
    rig_rows, wood_rows, _, _ = tr.load_rig_datasets(dd / "output/orijinal_rust_mimari")

    wide_prior = rev.generate_wide_identity_prior(n_samples=8000, seed=1042)
    wide_prior_rig = rev.generate_wide_identity_prior(n_samples=4000, seed=1042)

    domains: list[tuple[str, list[dict[str, Any]], float, list[dict[str, Any]]]] = [
        ("rail_all", rig_rows + wood_rows, 1000.0, vs13_rows + fs_rows + utfpr_rows + brno_rows),
        ("vs13", vs13_rows, 3.6, fs_rows + utfpr_rows + brno_rows + rig_rows),
        ("forespeed", fs_rows, 3.6, vs13_rows + utfpr_rows + brno_rows + rig_rows),
        ("utfpr", utfpr_rows, 3.6, vs13_rows + fs_rows + brno_rows + rig_rows),
        ("brno", brno_rows, 3.6, list(rig_rows) + utfpr_rows + fs_rows + vs13_rows),
    ]

    results: dict[str, Any] = {
        "meta": {"device": str(device), "epochs": args.epochs},
        "additive_abs_lodo": {},
        "additive_rel_lodo": {},
    }

    for dom_name, te_rows, scale, tr_real in domains:
        prior = wide_prior_rig if dom_name == "rail_all" else wide_prior
        tr_all = tr_real + prior
        x_tr = np.stack([r["x"] for r in tr_all]).astype(np.float32)
        vr_tr = np.array([r["v_real"] for r in tr_all], dtype=np.float32)
        p_tr = np.array([r["domain"] == "prior" for r in tr_all], dtype=bool)
        w_tr = tr.compute_sample_weights(tr_all)
        x_te = np.stack([r["x"] for r in te_rows]).astype(np.float32)

        # 1. Absolute-loss additive NRC (identical ResMLP capacity & training rows)
        m_abs = tr.train_additive_baseline(
            x_tr,
            vr_tr,
            w_tr,
            device=device,
            epochs=min(args.epochs, 80),
            batch_size=4096,
            seed=42,
        )
        dv_abs, w_abs = tr.predict_torch_model(m_abs, x_te, device)
        r_abs = eval_domain(te_rows, dv_abs, w_abs, scale)
        if dom_name == "rail_all":
            n_blk = len(rig_rows)
            r_abs["black_slow"] = eval_domain(rig_rows, dv_abs[:n_blk], w_abs[:n_blk], 1000.0)
            r_abs["wood"] = eval_domain(wood_rows, dv_abs[n_blk:], w_abs[n_blk:], 1000.0)
        if dom_name == "brno":
            r_abs["cluster"] = brno_cluster_ci(te_rows, dv_abs, w_abs)
        results["additive_abs_lodo"][dom_name] = r_abs

        # 2. Relative-loss additive NRC (with wide identity prior)
        m_rel = fa.train_rel_additive(
            x_tr,
            vr_tr,
            w_tr,
            p_tr,
            device=device,
            epochs=args.epochs,
            seed=42,
        )
        dv_rel, w_rel = tr.predict_torch_model(m_rel, x_te, device)
        r_rel = eval_domain(te_rows, dv_rel, w_rel, scale)
        if dom_name == "rail_all":
            n_blk = len(rig_rows)
            r_rel["black_slow"] = eval_domain(rig_rows, dv_rel[:n_blk], w_rel[:n_blk], 1000.0)
            r_rel["wood"] = eval_domain(wood_rows, dv_rel[n_blk:], w_rel[n_blk:], 1000.0)
        if dom_name == "brno":
            r_rel["cluster"] = brno_cluster_ci(te_rows, dv_rel, w_rel)
        results["additive_rel_lodo"][dom_name] = r_rel

        unit = "mm/s" if scale == 1000.0 else "km/h"
        print(
            f"  [{dom_name:9s}] raw={r_abs['raw_mae']:6.2f} | "
            f"add_abs={r_abs['mae']:6.2f} ({r_abs['mape_pct']:5.2f}%) | "
            f"add_rel={r_rel['mae']:6.2f} ({r_rel['mape_pct']:5.2f}%) {unit}",
            flush=True,
        )

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Saved] {args.out_json} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
