#!/usr/bin/env python3
"""7-Bridge Cluster-Bootstrap 95% CIs on BrnoCompSpeed across all Table 1 & Table 4 models.

Reproduces the exact zero-peeking (x_val=None) 5-fold 7-physical-bridge CV predictions
(plus 7-bridge Wide-Prior LODO and strict 7-bridge LOLO) and computes nonparametric
cluster-bootstrap 95% confidence intervals by resampling the 7 physical highway bridges
(session0..session6, each containing all 3 synchronized camera views) with replacement.

This eliminates the pseudo-replication artifact of track-level bootstrapping over 20,553
correlated multi-view observations.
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

import run_extra_arena_baselines as ext  # noqa: E402
import run_final_audit_exps as fa  # noqa: E402
import run_jrtip_revision_nrc as rev  # noqa: E402
import train_universal_nrc as tr  # noqa: E402


def brno_cluster_bootstrap(
    brno_rows: list[dict[str, Any]],
    pred_dv: np.ndarray,
    pred_w: np.ndarray,
    use_raw: bool = False,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute track-level MAE, per-bridge MAE, and 7-bridge cluster-bootstrap 95% CI."""
    by_vid: dict[str, tuple[str, list[tuple[float, float, float, float]]]] = {}
    for i, r in enumerate(brno_rows):
        v_raw = float(r["x"][2])
        v_real = float(r["v_real"])
        v_pred = v_raw if use_raw else max(v_raw + float(pred_dv[i]), 0.0)
        w = 1.0 if use_raw else max(float(pred_w[i]), 1e-3)
        vid = r["video"]
        if vid not in by_vid:
            by_vid[vid] = (r["group_pass"], [])
        by_vid[vid][1].append((v_raw, v_pred, v_real, w))

    by_loc_abs: dict[str, list[float]] = {}
    by_loc_raw_abs: dict[str, list[float]] = {}
    all_abs: list[float] = []
    for _vid, (loc, items) in sorted(by_vid.items()):
        arr = np.array(items, dtype=np.float64)
        gt = arr[0, 2] * 3.6
        rv = float(np.median(arr[:, 0])) * 3.6
        pv = rv if use_raw else float(tr.weighted_median(arr[:, 1], arr[:, 3])) * 3.6
        ae = abs(pv - gt)
        rae = abs(rv - gt)
        all_abs.append(ae)
        by_loc_abs.setdefault(loc, []).append(ae)
        by_loc_raw_abs.setdefault(loc, []).append(rae)

    locs = sorted(by_loc_abs.keys())
    if len(locs) != 7:
        raise AssertionError(f"Expected 7 physical Brno bridges, got {locs}")

    ns = np.array([len(by_loc_abs[loc]) for loc in locs], dtype=np.float64)
    loc_maes = np.array([float(np.mean(by_loc_abs[loc])) for loc in locs], dtype=np.float64)
    loc_raw_maes = np.array([float(np.mean(by_loc_raw_abs[loc])) for loc in locs], dtype=np.float64)
    loc_diffs = loc_maes - loc_raw_maes  # negative = better than raw

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(locs), size=(n_boot, len(locs)))
    boot_mae = (ns[idx] * loc_maes[idx]).sum(axis=1) / ns[idx].sum(axis=1)
    boot_diff = (ns[idx] * loc_diffs[idx]).sum(axis=1) / ns[idx].sum(axis=1)

    # Also compute 10,000-resample stability check
    rng10 = np.random.default_rng(seed + 1000)
    idx10 = rng10.integers(0, len(locs), size=(10000, len(locs)))
    boot_mae_10k = (ns[idx10] * loc_maes[idx10]).sum(axis=1) / ns[idx10].sum(axis=1)

    # Track-level CI for side-by-side comparison
    all_arr = np.array(all_abs, dtype=np.float64)
    t_idx = rng.integers(0, len(all_arr), size=(n_boot, len(all_arr)))
    track_boot = np.mean(all_arr[t_idx], axis=1)

    return {
        "n_tracks": int(len(all_abs)),
        "n_bridges": len(locs),
        "mae": float(np.mean(all_arr)),
        "median_ae": float(np.median(all_arr)),
        "cluster_ci95": [float(np.percentile(boot_mae, 2.5)), float(np.percentile(boot_mae, 97.5))],
        "cluster_ci95_10k": [
            float(np.percentile(boot_mae_10k, 2.5)),
            float(np.percentile(boot_mae_10k, 97.5)),
        ],
        "cluster_diff_vs_raw_ci95": [
            float(np.percentile(boot_diff, 2.5)),
            float(np.percentile(boot_diff, 97.5)),
        ],
        "track_ci95": [
            float(np.percentile(track_boot, 2.5)),
            float(np.percentile(track_boot, 97.5)),
        ],
        "per_bridge_mae": {
            loc: {"n_tracks": int(n), "mae": round(float(m), 4)}
            for loc, n, m in zip(locs, ns, loc_maes, strict=True)
        },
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
    ap.add_argument("--only-lodo", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BrnoClusterCI] Device = {device}", flush=True)

    dd = args.data_dir
    veh_rows, _ = tr.load_vehicle_dataset(
        dd / "paper_experiments/jrtip_v2/master_nrc_cpe2_vs13_fs.csv"
    )
    vs13_rows = [r for r in veh_rows if r["domain"] == "vs13"]
    fs_rows = [r for r in veh_rows if r["domain"] == "forespeed"]
    utfpr_rows, _ = tr.load_utfpr_dataset(dd / "datasets/processed/v2_with_brno/utfpr_nrc_cpe2.csv")
    brno_rows, _ = tr.load_brno_dataset(dd / args.brno_csv)
    rig_rows, _, _, _ = tr.load_rig_datasets(dd / "output/orijinal_rust_mimari")

    base_prior = tr.generate_identity_prior(n_samples=2500, seed=42)
    wide_prior = rev.generate_wide_identity_prior(n_samples=8000, seed=1042)

    real_5dom = vs13_rows + fs_rows + utfpr_rows + brno_rows + rig_rows
    b_start = len(vs13_rows) + len(fs_rows) + len(utfpr_rows)
    b_end = b_start + len(brno_rows)

    all_base = real_5dom + base_prior
    folds_base = tr.assign_leak_free_group_folds(all_base, n_folds=5)
    x_base = np.array([r["x"] for r in all_base], dtype=np.float32)
    vr_base = np.array([r["v_real"] for r in all_base], dtype=np.float32)
    w_base = tr.compute_sample_weights(all_base)
    p_base = np.array([r["domain"] == "prior" for r in all_base], dtype=bool)

    results: dict[str, Any] = {"device": str(device), "models": {}}

    def _record(name: str, dv_brno: np.ndarray, w_brno: np.ndarray, use_raw: bool = False) -> None:
        res = brno_cluster_bootstrap(brno_rows, dv_brno, w_brno, use_raw=use_raw)
        results["models"][name] = res
        results["elapsed_sec"] = round(time.time() - t0, 1)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        lo, hi = res["cluster_ci95"]
        lo10, hi10 = res["cluster_ci95_10k"]
        tlo, thi = res["track_ci95"]
        print(
            f"  [{name:26s}] MAE={res['mae']:.2f} | "
            f"7-Bridge CI=[{lo:.2f}, {hi:.2f}] (10k:[{lo10:.2f}, {hi10:.2f}]) | "
            f"Track CI=[{tlo:.2f}, {thi:.2f}]",
            flush=True,
        )

    if args.only_lodo:
        existing = json.loads(args.out_json.read_text(encoding="utf-8"))
        # Exact row order matching run_jrtip_revision_nrc.py EXP 1
        tr_lodo_exact = list(rig_rows) + list(wide_prior) + utfpr_rows + fs_rows + vs13_rows
        _, lodo_dv, lodo_w = rev.train_and_eval_subset(
            tr_lodo_exact,
            brno_rows,
            device,
            epochs=args.epochs,
            batch_size=4096,
            seed=42,
            hidden_dim=128,
        )
        res = brno_cluster_bootstrap(brno_rows, lodo_dv, lodo_w)
        existing["models"]["wide_prior_lodo_all7"] = res
        args.out_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        lo, hi = res["cluster_ci95"]
        print(
            f"  [wide_prior_lodo_all7 (exact)] MAE={res['mae']:.2f} | "
            f"7-Bridge CI=[{lo:.2f}, {hi:.2f}]"
        )
        return

    # 1. Raw Physics
    _record(
        "raw_physics",
        np.zeros(len(brno_rows), dtype=np.float32),
        np.ones(len(brno_rows), dtype=np.float32),
        use_raw=True,
    )

    # 2. Per-Domain Mult. Bias
    pd_dv = np.zeros(len(all_base), dtype=np.float32)
    pd_w = np.ones(len(all_base), dtype=np.float32)
    for k in range(5):
        vm = folds_base == k
        tm = ~vm
        tr_r = [r for r, m in zip(all_base, tm, strict=True) if m]
        va_r = [r for r, m in zip(all_base, vm, strict=True) if m]
        dv_k, w_k = ext.fit_predict_per_domain_bias(tr_r, w_base[tm], va_r)
        pd_dv[vm], pd_w[vm] = dv_k, w_k
    _record("per_domain_mult_bias", pd_dv[b_start:b_end], pd_w[b_start:b_end])

    # 3. Additive NRC (m/s)
    add_dv = np.zeros(len(all_base), dtype=np.float32)
    add_w = np.ones(len(all_base), dtype=np.float32)
    for k in range(5):
        vm = folds_base == k
        tm = ~vm
        m = tr.train_additive_baseline(
            x_base[tm],
            vr_base[tm],
            w_base[tm],
            device=device,
            epochs=min(args.epochs, 80),
            batch_size=4096,
            seed=42 + 600 + k,
        )
        dv_k, w_k = tr.predict_torch_model(m, x_base[vm], device)
        add_dv[vm], add_w[vm] = dv_k, w_k
    _record("additive_nrc", add_dv[b_start:b_end], add_w[b_start:b_end])

    # 5. Rel-Loss Additive NRC
    ra_dv = np.zeros(len(all_base), dtype=np.float32)
    ra_w = np.ones(len(all_base), dtype=np.float32)
    for k in range(5):
        vm = folds_base == k
        tm = ~vm
        m = fa.train_rel_additive(
            x_base[tm],
            vr_base[tm],
            w_base[tm],
            p_base[tm],
            device=device,
            epochs=args.epochs,
            seed=42 + k,
        )
        dv_k, w_k = tr.predict_torch_model(m, x_base[vm], device)
        ra_dv[vm], ra_w[vm] = dv_k, w_k
    _record("rel_loss_additive_nrc", ra_dv[b_start:b_end], ra_w[b_start:b_end])

    # 6. Plain Log-MLP
    pm_dv = np.zeros(len(all_base), dtype=np.float32)
    pm_w = np.ones(len(all_base), dtype=np.float32)
    for k in range(5):
        vm = folds_base == k
        tm = ~vm
        m = ext.train_plain_log_mlp(
            x_base[tm], vr_base[tm], w_base[tm], device=device, epochs=args.epochs, seed=42 + k
        )
        dv_k, w_k = tr.predict_torch_model(m, x_base[vm], device)
        pm_dv[vm], pm_w[vm] = dv_k, w_k
    _record("plain_log_mlp", pm_dv[b_start:b_end], pm_w[b_start:b_end])

    # 7. Log-Micro-ResMLP (d=32, 2 blocks)
    mi_dv = np.zeros(len(all_base), dtype=np.float32)
    mi_w = np.ones(len(all_base), dtype=np.float32)
    for k in range(5):
        vm = folds_base == k
        tm = ~vm
        m = tr.train_single_model(
            x_base[tm],
            vr_base[tm],
            w_base[tm],
            p_base[tm],
            None,
            None,
            None,
            device=device,
            epochs=args.epochs,
            batch_size=4096,
            seed=42 + 700 + k,
            hidden_dim=32,
            num_blocks=2,
        )
        dv_k, w_k = tr.predict_torch_model(m, x_base[vm], device)
        mi_dv[vm], mi_w[vm] = dv_k, w_k
    _record("micro_resmlp_17kb", mi_dv[b_start:b_end], mi_w[b_start:b_end])

    # 8. ScaleNRC No-Prior (d=128)
    np_dv = np.zeros(len(all_base), dtype=np.float32)
    np_w = np.ones(len(all_base), dtype=np.float32)
    non_prior_mask = ~p_base
    for k in range(5):
        vm = folds_base == k
        tm = (~vm) & non_prior_mask
        tr_r = [r for r, m_i in zip(all_base, tm, strict=True) if m_i]
        m = tr.train_single_model(
            x_base[tm],
            vr_base[tm],
            tr.compute_sample_weights(tr_r),
            p_base[tm],
            None,
            None,
            None,
            device=device,
            epochs=args.epochs,
            batch_size=4096,
            seed=42 + 800 + k,
            hidden_dim=128,
        )
        dv_k, w_k = tr.predict_torch_model(m, x_base[vm], device)
        np_dv[vm], np_w[vm] = dv_k, w_k
    _record("univ_nrc_no_prior", np_dv[b_start:b_end], np_w[b_start:b_end])

    # 9. ScaleNRC Base Prior (d=128)
    oof_dv_b, oof_w_b, _, _ = rev.run_5fold_oof(
        real_5dom, base_prior, device, epochs=args.epochs, batch_size=4096, seed=42, hidden_dim=128
    )
    _record("univ_nrc_base_prior_128d", oof_dv_b[b_start:b_end], oof_w_b[b_start:b_end])

    # 10. ScaleNRC Wide Prior (d=128)
    oof_dv_w, oof_w_w, _, _ = rev.run_5fold_oof(
        real_5dom, wide_prior, device, epochs=args.epochs, batch_size=4096, seed=42, hidden_dim=128
    )
    _record("univ_nrc_wide_prior_128d", oof_dv_w[b_start:b_end], oof_w_w[b_start:b_end])

    # 11. Table 4: Wide-Prior LODO (0 Brno labels, all 7 bridges; exact EXP 1 row order)
    tr_lodo_exact = list(rig_rows) + list(wide_prior) + utfpr_rows + fs_rows + vs13_rows
    tr_lodo = vs13_rows + fs_rows + utfpr_rows + rig_rows + wide_prior
    _, lodo_dv, lodo_w = rev.train_and_eval_subset(
        tr_lodo_exact,
        brno_rows,
        device,
        epochs=args.epochs,
        batch_size=4096,
        seed=42,
        hidden_dim=128,
    )
    _record("wide_prior_lodo_all7", lodo_dv, lodo_w)

    # 12. Table 4: Strict 7-Bridge LOLO (all 7 bridges)
    all_brno_locs = sorted({r["group_pass"] for r in brno_rows})
    lolo_dv = np.zeros(len(brno_rows), dtype=np.float32)
    lolo_w = np.ones(len(brno_rows), dtype=np.float32)
    for li, loc in enumerate(all_brno_locs):
        te_idx = [i for i, r in enumerate(brno_rows) if r["group_pass"] == loc]
        tr_b = [r for r in brno_rows if r["group_pass"] != loc]
        te_b = [brno_rows[i] for i in te_idx]
        _, dv_l, w_l = rev.train_and_eval_subset(
            tr_lodo + tr_b,
            te_b,
            device,
            epochs=args.epochs,
            batch_size=4096,
            seed=42 + li,
            hidden_dim=128,
        )
        lolo_dv[te_idx], lolo_w[te_idx] = dv_l, w_l
    _record("seven_loc_lolo_all7", lolo_dv, lolo_w)

    # 12. Log-GBDT (250 trees, CPU — run last after fast GPU models)
    gb_dv = np.zeros(len(all_base), dtype=np.float32)
    gb_w = np.ones(len(all_base), dtype=np.float32)
    for k in range(5):
        vm = folds_base == k
        tm = ~vm
        dv_k, w_k, _ = ext.fit_predict_log_gbdt(
            x_base[tm], vr_base[tm], w_base[tm], x_base[vm], 42 + k
        )
        gb_dv[vm], gb_w[vm] = dv_k, w_k
    _record("log_gbdt", gb_dv[b_start:b_end], gb_w[b_start:b_end])

    results["elapsed_sec"] = round(time.time() - t0, 1)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[DONE] Saved -> {args.out_json} ({results['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
