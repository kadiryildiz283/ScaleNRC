#!/usr/bin/env python3
"""Fast additive arena benchmark for Review #4:
Adds three strong cross-scale baselines on the EXACT SAME zero-peeking (x_val=None)
5-fold 7-location Brno group CV splits + held-out wood background:
  1. Per-Domain Multiplicative Bias (one fitted scale factor exp(b_d) per regime)
  2. Log-GBDT (sklearn HistGradientBoostingRegressor on the exact 24 invariants in
     log-speed space), plus empirical serialized model size (KB) and CPU inference latency
  3. Plain Log-MLP (3-layer standard MLP in log-speed space WITHOUT residual skips,
     LayerNorm, or bounded tanh gate)

Also merges exact 95% bootstrap CIs and saves merged results cleanly into
``--out-json`` without re-running EXP 1..5.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train_universal_nrc as tr  # noqa: E402


class PlainLogMLP(nn.Module):
    """Standard 3-layer MLP in log-speed space (no residual skips, LayerNorm, or tanh bound)."""

    def __init__(self, in_dim: int = 24, hidden_dim: int = 128) -> None:
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(1, in_dim))
        self.register_buffer("feat_std", torch.ones(1, in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def set_norm_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feat_mean.copy_(torch.tensor(mean, dtype=torch.float32).view(1, -1))
        self.feat_std.copy_(torch.tensor(np.maximum(std, 1e-4), dtype=torch.float32).view(1, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats, v_pos, sig, age = tr.extract_physics_features_torch(x)
        z = (feats - self.feat_mean) / self.feat_std
        s_hat = torch.clamp(self.net(z), -1.65, 1.65)
        dv = v_pos * (torch.exp(s_hat) - 1.0)
        w = torch.clamp(torch.clamp(age / 10.0, 0.1, 1.5) / (sig + 0.02), 0.05, 50.0)
        return torch.cat([dv, w], dim=1)


def fit_predict_per_domain_bias(
    rows_train: list[dict[str, Any]],
    w_train: np.ndarray,
    rows_eval: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one weighted multiplicative scalar exp(b_d) per regime (fallback = global b0)."""
    x_tr = np.array([r["x"] for r in rows_train], dtype=np.float32)
    vr_tr = np.array([r["v_real"] for r in rows_train], dtype=np.float32)
    y_tr = np.clip(np.log(vr_tr / np.maximum(x_tr[:, 2], 1e-3)), -1.60, 1.60).astype(np.float64)
    wt = np.maximum(w_train.astype(np.float64), 1e-6)
    b_global = float(np.clip(np.sum(wt * y_tr) / np.sum(wt), -1.65, 1.65))

    b_by_dom: dict[str, float] = {}
    for dom in ("vs13", "forespeed", "utfpr", "brno", "rig"):
        idx = [i for i, r in enumerate(rows_train) if r["domain"] == dom]
        if idx:
            w_d = wt[idx]
            b_by_dom[dom] = float(np.clip(np.sum(w_d * y_tr[idx]) / np.sum(w_d), -1.65, 1.65))

    x_ev = np.array([r["x"] for r in rows_eval], dtype=np.float32)
    with torch.no_grad():
        _, _, sig_ev, age_ev = tr.extract_physics_features_torch(
            torch.tensor(x_ev, dtype=torch.float32)
        )
        w_ev = np.clip(
            np.clip(age_ev.numpy().ravel() / 10.0, 0.1, 1.5) / (sig_ev.numpy().ravel() + 0.02),
            0.05,
            50.0,
        )
    s_hat = np.array([b_by_dom.get(r["domain"], b_global) for r in rows_eval], dtype=np.float64)
    v_pos = np.clip(x_ev[:, 2].astype(np.float64), 0.0, 100.0)
    dv = v_pos * (np.exp(s_hat) - 1.0)
    return dv.astype(np.float32), w_ev.astype(np.float32)


def fit_predict_log_gbdt(
    x_train: np.ndarray,
    v_real_train: np.ndarray,
    w_train: np.ndarray,
    x_eval: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, HistGradientBoostingRegressor]:
    """Strong tabular HistGradientBoostingRegressor on the exact 24 invariants in log space."""
    with torch.no_grad():
        f_tr, _, _, _ = tr.extract_physics_features_torch(
            torch.tensor(x_train, dtype=torch.float32)
        )
        f_ev, _, sig_ev, age_ev = tr.extract_physics_features_torch(
            torch.tensor(x_eval, dtype=torch.float32)
        )
        ftr_np = f_tr.numpy().astype(np.float32)
        fev_np = f_ev.numpy().astype(np.float32)
        w_ev = np.clip(
            np.clip(age_ev.numpy().ravel() / 10.0, 0.1, 1.5) / (sig_ev.numpy().ravel() + 0.02),
            0.05,
            50.0,
        )
    y_tr = np.clip(np.log(v_real_train / np.maximum(x_train[:, 2], 1e-3)), -1.60, 1.60).astype(
        np.float32
    )
    gb = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=250,
        max_leaf_nodes=31,
        learning_rate=0.06,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    gb.fit(ftr_np, y_tr, sample_weight=np.maximum(w_train.astype(np.float64), 1e-6))
    s_hat = np.clip(gb.predict(fev_np), -1.65, 1.65)
    v_pos = np.clip(x_eval[:, 2].astype(np.float64), 0.0, 100.0)
    dv = v_pos * (np.exp(s_hat) - 1.0)
    return dv.astype(np.float32), w_ev.astype(np.float32), gb


def train_plain_log_mlp(
    x_train: np.ndarray,
    v_real_train: np.ndarray,
    w_train: np.ndarray,
    device: torch.device,
    epochs: int = 90,
    batch_size: int = 4096,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> PlainLogMLP:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PlainLogMLP(in_dim=24, hidden_dim=128).to(device)
    with torch.no_grad():
        f_tr, _, _, _ = tr.extract_physics_features_torch(
            torch.tensor(x_train, dtype=torch.float32)
        )
        f_np = f_tr.numpy()
        model.set_norm_stats(f_np.mean(axis=0), f_np.std(axis=0))

    s_tgt = np.clip(np.log(v_real_train / np.maximum(x_train[:, 2], 1e-3)), -1.60, 1.60).astype(
        np.float32
    )
    ds_x = torch.tensor(x_train, dtype=torch.float32, device=device)
    ds_s = torch.tensor(s_tgt, dtype=torch.float32, device=device).unsqueeze(1)
    ds_w = torch.tensor(w_train, dtype=torch.float32, device=device).unsqueeze(1)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = len(x_train)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bx, bs, bw = ds_x[idx], ds_s[idx], ds_w[idx]
            opt.zero_grad(set_to_none=True)
            feats, _, _, _ = tr.extract_physics_features_torch(bx)
            z = (feats - model.feat_mean) / model.feat_std
            s_hat = torch.clamp(model.net(z), -1.65, 1.65)
            err = s_hat - bs
            huber = F.smooth_l1_loss(s_hat, bs, beta=0.025, reduction="none")
            loss = (bw * (huber + 0.35 * torch.abs(err))).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def summarize_arena_entry(mobj: dict[str, Any]) -> dict[str, Any]:
    oof = mobj.get("oof_5fold", {})
    wd = mobj.get("rig_holdout_wood", {})
    dom_mapes = []
    row_s: dict[str, Any] = {}
    for dk in ("vs13", "forespeed", "utfpr", "brno", "rig"):
        dobj = oof.get(dk, {})
        mae_v = float(dobj.get("nrc_mae", float("nan")))
        med_v = float(dobj.get("nrc_median_ae", float("nan")))
        mape_v = float(dobj.get("nrc_mape_pct", float("nan")))
        ci_v = dobj.get("nrc_ci95", {}).get("mae_ci95", [None, None])
        row_s[f"{dk}_mae"] = mae_v
        row_s[f"{dk}_med"] = med_v
        row_s[f"{dk}_mape_pct"] = mape_v
        row_s[f"{dk}_ci95"] = ci_v
        dom_mapes.append(max(mape_v, 1e-6))
    wd_mae = float(wd.get("nrc_mae", float("nan")))
    wd_mape = float(wd.get("nrc_mape_pct", float("nan")))
    row_s["wood_mae"] = wd_mae
    row_s["wood_mape_pct"] = wd_mape
    row_s["geomean_5regime_mape_pct"] = float(np.exp(np.mean(np.log(dom_mapes))))
    row_s["geomean_6col_with_wood_mape_pct"] = float(
        np.exp(np.mean(np.log([*dom_mapes, max(wd_mape, 1e-6)])))
    )
    return row_s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=90)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ExtraArena] Device = {device}", flush=True)

    dd = args.data_dir
    veh_rows, _ = tr.load_vehicle_dataset(
        dd / "paper_experiments/jrtip_v2/master_nrc_cpe2_vs13_fs.csv"
    )
    vs13_rows = [r for r in veh_rows if r["domain"] == "vs13"]
    fs_rows = [r for r in veh_rows if r["domain"] == "forespeed"]
    utfpr_rows, _ = tr.load_utfpr_dataset(dd / "datasets/processed/v2_with_brno/utfpr_nrc_cpe2.csv")
    rig_rows, wood_rows, _, _ = tr.load_rig_datasets(dd / "output/orijinal_rust_mimari")
    brno_rows, _ = tr.load_brno_dataset(dd / "datasets/processed/v2_with_brno/brno_v3_nrc.csv")
    base_prior = tr.generate_identity_prior(n_samples=2500, seed=42)

    real_5dom = vs13_rows + fs_rows + utfpr_rows + brno_rows + rig_rows
    all_rows = real_5dom + base_prior
    folds = tr.assign_leak_free_group_folds(all_rows, n_folds=5)

    x_all = np.array([r["x"] for r in all_rows], dtype=np.float32)
    vr_all = np.array([r["v_real"] for r in all_rows], dtype=np.float32)
    w_all = tr.compute_sample_weights(all_rows)
    x_wood = np.array([r["x"] for r in wood_rows], dtype=np.float32)

    out_raw: dict[str, Any] = {}
    out_sum: dict[str, Any] = {}

    # 1. Per-Domain Multiplicative Bias
    print("  [1/3] Running Per-Domain Multiplicative Bias...", flush=True)
    pd_dv = np.zeros(len(all_rows), dtype=np.float32)
    pd_w = np.ones(len(all_rows), dtype=np.float32)
    for k in range(5):
        vm = folds == k
        tm = ~vm
        tr_r = [r for r, m in zip(all_rows, tm, strict=True) if m]
        va_r = [r for r, m in zip(all_rows, vm, strict=True) if m]
        dv_k, w_k = fit_predict_per_domain_bias(tr_r, w_all[tm], va_r)
        pd_dv[vm] = dv_k
        pd_w[vm] = w_k
    wdv, ww = fit_predict_per_domain_bias(all_rows, w_all, wood_rows)
    out_raw["per_domain_mult_bias"] = {
        "oof_5fold": tr.evaluate_predictions(all_rows, pd_dv, pd_w, include_bootstrap=True),
        "rig_holdout_wood": tr.evaluate_predictions(
            wood_rows, wdv, ww, include_bootstrap=False
        ).get("rig", {}),
    }

    # 2. Log-GBDT (HistGradientBoostingRegressor on 24 invariants)
    print("  [2/3] Running Log-GBDT (HistGradientBoosting, 250 trees)...", flush=True)
    gb_dv = np.zeros(len(all_rows), dtype=np.float32)
    gb_w = np.ones(len(all_rows), dtype=np.float32)
    for k in range(5):
        vm = folds == k
        tm = ~vm
        dv_k, w_k, _ = fit_predict_log_gbdt(x_all[tm], vr_all[tm], w_all[tm], x_all[vm], 42 + k)
        gb_dv[vm] = dv_k
        gb_w[vm] = w_k
    wdv, ww, gb_full = fit_predict_log_gbdt(x_all, vr_all, w_all, x_wood, 42)
    # Measure serialized size & single-sample CPU latency
    raw_pkl = pickle.dumps(gb_full)
    gz_pkl = gzip.compress(raw_pkl)
    with torch.no_grad():
        f_one, _, _, _ = tr.extract_physics_features_torch(
            torch.tensor(x_wood[:1], dtype=torch.float32)
        )
        f_one_np = f_one.numpy().astype(np.float32)
    for _ in range(20):
        _ = gb_full.predict(f_one_np)
    t_lat = []
    for _ in range(200):
        ts = time.perf_counter()
        _ = gb_full.predict(f_one_np)
        t_lat.append((time.perf_counter() - ts) * 1e6)
    out_raw["log_gbdt"] = {
        "oof_5fold": tr.evaluate_predictions(all_rows, gb_dv, gb_w, include_bootstrap=True),
        "rig_holdout_wood": tr.evaluate_predictions(
            wood_rows, wdv, ww, include_bootstrap=False
        ).get("rig", {}),
        "meta": {
            "pickle_kb": round(len(raw_pkl) / 1024.0, 1),
            "gzip_kb": round(len(gz_pkl) / 1024.0, 1),
            "single_sample_us_median": round(float(np.median(t_lat)), 1),
        },
    }

    # 3. Plain Log-MLP (no residual skips, no LayerNorm, no bounded tanh gate)
    print("  [3/3] Running Plain Log-MLP (3-layer ReLU, x_val=None)...", flush=True)
    pl_dv = np.zeros(len(all_rows), dtype=np.float32)
    pl_w = np.ones(len(all_rows), dtype=np.float32)
    for k in range(5):
        vm = folds == k
        tm = ~vm
        m_pl = train_plain_log_mlp(
            x_all[tm], vr_all[tm], w_all[tm], device=device, epochs=args.epochs, seed=42 + k
        )
        dv_k, w_k = tr.predict_torch_model(m_pl, x_all[vm], device)
        pl_dv[vm] = dv_k
        pl_w[vm] = w_k
    m_pl_full = train_plain_log_mlp(
        x_all, vr_all, w_all, device=device, epochs=args.epochs, seed=42
    )
    wdv, ww = tr.predict_torch_model(m_pl_full, x_wood, device)
    out_raw["plain_log_mlp"] = {
        "oof_5fold": tr.evaluate_predictions(all_rows, pl_dv, pl_w, include_bootstrap=True),
        "rig_holdout_wood": tr.evaluate_predictions(
            wood_rows, wdv, ww, include_bootstrap=False
        ).get("rig", {}),
    }

    for k, mobj in out_raw.items():
        s = summarize_arena_entry(mobj)
        out_sum[k] = s
        print(
            f"  [{k:22s}] VS13={s['vs13_mae']:.2f} | FS={s['forespeed_mae']:.2f} | "
            f"UTFPR={s['utfpr_mae']:.2f} | Brno={s['brno_mae']:.2f} | "
            f"Rig={s['rig_mae']:.2f} ({s['rig_mape_pct']:.2f}%) | Wood={s['wood_mape_pct']:.2f}% | "
            f"Geo5={s['geomean_5regime_mape_pct']:.2f}% | "
            f"Geo6={s['geomean_6col_with_wood_mape_pct']:.2f}%",
            flush=True,
        )

    res = {"summary": out_sum, "raw": out_raw, "elapsed_sec": round(time.time() - t0, 1)}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[DONE] Extra baselines saved -> {args.out_json} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
