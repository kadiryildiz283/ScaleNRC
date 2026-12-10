#!/usr/bin/env python3
"""Final JRTIP Audit Experiments (Zero-Peeking x_val=None, 7-Location Brno Grouping):
1. Relative-Loss Additive NRC: 3-block Pre-LN ResMLP (d=128) predicting additive dv (m/s)
   trained with normalized relative Huber+L1 loss |(v_raw + dv - v_real) / max(v_raw, 1e-3)|
   plus exact zero-speed drift probe (v_raw = 0.0 -> |dv(0)|).
2. Zero-Shot Cross-Scale Rig LODO: Train Wide-Prior ScaleNRC, Base-Prior ScaleNRC, and
   Rel-Loss Additive NRC on the 4 vehicle regimes ONLY (VS13 + ForeSpeed + UTFPR + Brno;
   ZERO ESP32 rail frames) and evaluate zero-shot on 5-70 mm/s benchtop rail (Black + Wood).
3. Exact pooled UTFPR 5-Session Joint OOF (Wide Prior) effect sizes (Cohen's dz, rank-biserial r,
   Wilcoxon p, exact MAE reduction %) so Section 5.5, Table 1, Table 4, and Fig S3 share one
   mathematically consistent source of truth.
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
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import train_universal_nrc as tr  # noqa: E402


class RelativeLossAdditiveNRC(nn.Module):
    """Same 3-block Pre-LN ResMLP (d=128) as ScaleNRC, but additive output head dv (m/s)."""

    def __init__(self, in_dim: int = 24, hidden_dim: int = 128, n_blocks: int = 3) -> None:
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(1, in_dim))
        self.register_buffer("feat_std", torch.ones(1, in_dim))
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(n_blocks)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.dv_head = nn.Linear(hidden_dim, 1)
        self.conf_head = nn.Linear(hidden_dim, 1)

    def set_norm_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feat_mean.copy_(torch.tensor(mean, dtype=torch.float32).view(1, -1))
        self.feat_std.copy_(torch.tensor(np.maximum(std, 1e-4), dtype=torch.float32).view(1, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats, _v_pos, sig, age = tr.extract_physics_features_torch(x)
        z = (feats - self.feat_mean) / self.feat_std
        h = self.in_proj(z)
        for blk in self.blocks:
            h = h + blk(h)
        h = self.out_norm(h)
        dv = 15.0 * torch.tanh(self.dv_head(h) / 15.0)
        base_w = torch.clamp(torch.clamp(age / 10.0, 0.1, 1.5) / (sig + 0.02), 0.05, 50.0)
        w = base_w * torch.exp(torch.clamp(self.conf_head(h), -1.5, 1.5))
        return torch.cat([dv, w], dim=1)


def train_rel_additive(
    x_train: np.ndarray,
    v_real_train: np.ndarray,
    w_train: np.ndarray,
    is_prior: np.ndarray,
    device: torch.device,
    epochs: int = 90,
    batch_size: int = 4096,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> RelativeLossAdditiveNRC:
    """Train additive head using normalized relative Huber+L1 loss |(v_raw + dv - v_real)/v_raw|."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = RelativeLossAdditiveNRC(in_dim=24, hidden_dim=128, n_blocks=3).to(device)
    with torch.no_grad():
        f_tr, _, _, _ = tr.extract_physics_features_torch(
            torch.tensor(x_train, dtype=torch.float32)
        )
        f_np = f_tr.numpy()
        model.set_norm_stats(f_np.mean(axis=0), f_np.std(axis=0))

    ds_x = torch.tensor(x_train, dtype=torch.float32, device=device)
    ds_vr = torch.tensor(v_real_train, dtype=torch.float32, device=device).unsqueeze(1)
    ds_w = torch.tensor(w_train, dtype=torch.float32, device=device).unsqueeze(1)
    ds_p = torch.tensor(is_prior.astype(np.float32), dtype=torch.float32, device=device).unsqueeze(
        1
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = len(x_train)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bx, bvr, bw, bp = ds_x[idx], ds_vr[idx], ds_w[idx], ds_p[idx]
            opt.zero_grad(set_to_none=True)
            out = model(bx)
            dv = out[:, 0:1]
            v_raw = torch.clamp(bx[:, 2:3], min=1e-3)
            rel_err = (v_raw + dv - bvr) / v_raw
            rel_err_clamped = torch.clamp(rel_err, -4.0, 4.0)
            huber = F.smooth_l1_loss(
                rel_err_clamped, torch.zeros_like(rel_err_clamped), beta=0.025, reduction="none"
            )
            data_loss = (bw * (huber + 0.35 * torch.abs(rel_err_clamped))).mean()
            prior_loss = (bp * (dv / v_raw) ** 2).mean()
            shrink_loss = ((1.0 - bp) * (dv / v_raw) ** 2).mean()
            loss = data_loss + 0.25 * prior_loss + 0.003 * shrink_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def generate_wide_identity_prior(n_samples: int = 4000, seed: int = 42) -> list[dict[str, Any]]:
    """Exact same wide-envelope zero-label synthetic identity prior used in EXP1/EXP6."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n_samples):
        z = float(np.exp(rng.uniform(np.log(0.1), np.log(140.0))))
        v_mps = float(np.exp(rng.uniform(np.log(0.003), np.log(45.0))))
        fps = float(rng.uniform(10.0, 60.0))
        dt = 1.0 / fps
        x_lat = float(rng.uniform(-0.45, 0.45) * z)
        bw_n = float(np.clip(rng.uniform(0.02, 0.40), 0.015, 0.55))
        ar = float(rng.uniform(0.65, 2.3))
        bh_n = float(np.clip(bw_n / ar, 0.015, 0.65))
        vc_n = float(rng.uniform(0.28, 0.92))
        sig_z = float(rng.uniform(0.005, 0.08) * z)
        innov = float(rng.uniform(0.002, 0.05) * z)
        du = float(rng.uniform(-350.0, 350.0))
        dv_px = float(rng.uniform(-120.0, 120.0))
        conf = float(rng.uniform(0.65, 0.97))
        dpsi = float(rng.uniform(0.0, 12.0))
        age = float(rng.uniform(6.0, 45.0))
        x_vec = [x_lat, z, v_mps, du, dv_px, sig_z, bw_n, bh_n, vc_n, conf, innov, dpsi, age, dt]
        rows.append(
            {
                "domain": "prior",
                "group": f"prior_{i // 50}",
                "video": f"prior_{i // 50}",
                "x": x_vec,
                "v_real": v_mps,
                "is_prior": True,
            }
        )
    return rows


def summarize_arena_entry(mobj: dict[str, Any]) -> dict[str, Any]:
    oof = mobj.get("oof_5fold", {})
    wd = mobj.get("rig_holdout_wood", {})
    dom_mapes = []
    row_s: dict[str, Any] = {}
    for dk in ("vs13", "forespeed", "utfpr", "brno", "rig"):
        dobj = oof.get(dk, {})
        row_s[f"{dk}_mae"] = float(dobj.get("nrc_mae", float("nan")))
        row_s[f"{dk}_med"] = float(dobj.get("nrc_median_ae", float("nan")))
        row_s[f"{dk}_mape_pct"] = float(dobj.get("nrc_mape_pct", float("nan")))
        row_s[f"{dk}_ci95"] = dobj.get("nrc_ci95", {}).get("mae_ci95", [None, None])
        dom_mapes.append(max(row_s[f"{dk}_mape_pct"], 1e-6))
    row_s["wood_mae"] = float(wd.get("nrc_mae", float("nan")))
    row_s["wood_mape_pct"] = float(wd.get("nrc_mape_pct", float("nan")))
    row_s["geomean_5regime_mape_pct"] = float(np.exp(np.mean(np.log(dom_mapes))))
    row_s["geomean_6col_with_wood_mape_pct"] = float(
        np.exp(np.mean(np.log([*dom_mapes, max(row_s["wood_mape_pct"], 1e-6)])))
    )
    return row_s


def paired_effect(raw_err: np.ndarray, nrc_err: np.ndarray) -> dict[str, float]:
    from scipy.stats import wilcoxon

    diff = raw_err - nrc_err
    dz = float(np.mean(diff) / max(float(np.std(diff, ddof=1)), 1e-9))
    pos = int(np.sum(diff > 1e-9))
    neg = int(np.sum(diff < -1e-9))
    rank_r = float((pos - neg) / max(pos + neg, 1))
    _, pval = wilcoxon(raw_err, nrc_err)
    return {
        "n": len(raw_err),
        "raw_mae": float(np.mean(raw_err)),
        "nrc_mae": float(np.mean(nrc_err)),
        "mae_reduction_pct": float(100.0 * (1.0 - np.mean(nrc_err) / max(np.mean(raw_err), 1e-9))),
        "pct_tracks_improved": float(100.0 * np.mean(nrc_err < raw_err)),
        "cohens_dz": dz,
        "rank_biserial_r": rank_r,
        "wilcoxon_p": float(pval),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=90)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[FinalAuditExps] Device = {device}", flush=True)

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
    wide_prior = generate_wide_identity_prior(n_samples=4000, seed=42)

    real_5dom = vs13_rows + fs_rows + utfpr_rows + brno_rows + rig_rows
    all_rows = real_5dom + base_prior
    folds = tr.assign_leak_free_group_folds(all_rows, n_folds=5)

    x_all = np.array([r["x"] for r in all_rows], dtype=np.float32)
    vr_all = np.array([r["v_real"] for r in all_rows], dtype=np.float32)
    w_all = tr.compute_sample_weights(all_rows)
    p_all = np.array([r["domain"] == "prior" for r in all_rows], dtype=bool)
    x_wood = np.array([r["x"] for r in wood_rows], dtype=np.float32)

    # 1. Relative-Loss Additive NRC (5-fold zero-peeking CV + Wood + Zero-Speed Drift)
    print("  [1/3] Running Relative-Loss Additive NRC (5-fold + Wood + Zero-Speed)...", flush=True)
    ra_dv = np.zeros(len(all_rows), dtype=np.float32)
    ra_w = np.ones(len(all_rows), dtype=np.float32)
    for k in range(5):
        vm = folds == k
        tm = ~vm
        m_ra = train_rel_additive(
            x_all[tm],
            vr_all[tm],
            w_all[tm],
            p_all[tm],
            device=device,
            epochs=args.epochs,
            seed=42 + k,
        )
        dv_k, w_k = tr.predict_torch_model(m_ra, x_all[vm], device)
        ra_dv[vm] = dv_k
        ra_w[vm] = w_k
    m_ra_full = train_rel_additive(
        x_all, vr_all, w_all, p_all, device=device, epochs=args.epochs, seed=42
    )
    wdv, ww = tr.predict_torch_model(m_ra_full, x_wood, device)

    # Zero-speed invariance probe (v_raw = 0.0 across 50 realistic camera observations)
    z_probe = np.array([r["x"] for r in rig_rows[:25] + vs13_rows[:25]], dtype=np.float32)
    z_probe[:, 2] = 0.0
    z_dv, _ = tr.predict_torch_model(m_ra_full, z_probe, device)
    zero_speed_drift = {
        "mean_abs_dv_mps": float(np.mean(np.abs(z_dv))),
        "max_abs_dv_mps": float(np.max(np.abs(z_dv))),
        "mean_abs_dv_mm_s": float(np.mean(np.abs(z_dv)) * 1000.0),
        "max_abs_dv_mm_s": float(np.max(np.abs(z_dv)) * 1000.0),
        "pct_negative_at_zero": float(100.0 * np.mean(z_dv < 0.0)),
    }
    rel_add_raw = {
        "oof_5fold": tr.evaluate_predictions(all_rows, ra_dv, ra_w, include_bootstrap=True),
        "rig_holdout_wood": tr.evaluate_predictions(
            wood_rows, wdv, ww, include_bootstrap=False
        ).get("rig", {}),
        "zero_speed_probe": zero_speed_drift,
    }
    rel_add_sum = summarize_arena_entry(rel_add_raw)
    print(
        f"    [Rel-Loss Additive] VS13={rel_add_sum['vs13_mae']:.2f} | "
        f"FS={rel_add_sum['forespeed_mae']:.2f} | "
        f"UTFPR={rel_add_sum['utfpr_mae']:.2f} | Brno={rel_add_sum['brno_mae']:.2f} | "
        f"Rig={rel_add_sum['rig_mae']:.2f} ({rel_add_sum['rig_mape_pct']:.2f}%) | "
        f"Wood={rel_add_sum['wood_mape_pct']:.2f}% | "
        f"Geo5={rel_add_sum['geomean_5regime_mape_pct']:.2f}% | "
        f"Geo6={rel_add_sum['geomean_6col_with_wood_mape_pct']:.2f}% | "
        f"ZeroSpeedDrift={zero_speed_drift['mean_abs_dv_mm_s']:.1f} mm/s "
        f"(max {zero_speed_drift['max_abs_dv_mm_s']:.1f} mm/s)",
        flush=True,
    )

    # 2. Zero-Shot Cross-Scale Rig LODO (Train ONLY on 4 vehicle regimes -> test on unseen mm/s Rig)
    print("  [2/3] Running Zero-Shot Cross-Scale Rig LODO (0 Rig frames)...", flush=True)
    veh_4dom = vs13_rows + fs_rows + utfpr_rows + brno_rows
    rig_all_eval = rig_rows + wood_rows
    x_rig_tr = np.array([r["x"] for r in rig_rows], dtype=np.float32)
    x_rig_all = np.array([r["x"] for r in rig_all_eval], dtype=np.float32)

    rig_lodo_out: dict[str, Any] = {}
    for tag, prior_rows, kind in [
        ("scale_nrc_wide_prior", wide_prior, "mult"),
        ("scale_nrc_base_prior", base_prior, "mult"),
        ("rel_loss_additive_wide", wide_prior, "rel_add"),
    ]:
        tr_rows = veh_4dom + prior_rows
        x_tr = np.array([r["x"] for r in tr_rows], dtype=np.float32)
        vr_tr = np.array([r["v_real"] for r in tr_rows], dtype=np.float32)
        w_tr = tr.compute_sample_weights(tr_rows)
        p_tr = np.array([r["domain"] == "prior" for r in tr_rows], dtype=bool)
        if kind == "mult":
            m = tr.train_single_model(
                x_tr,
                vr_tr,
                w_tr,
                p_tr,
                None,
                None,
                None,
                device=device,
                hidden_dim=128,
                batch_size=4096,
                epochs=args.epochs,
                seed=42,
            )
        else:
            m = train_rel_additive(
                x_tr, vr_tr, w_tr, p_tr, device=device, epochs=args.epochs, seed=42
            )
        dv_blk, w_blk = tr.predict_torch_model(m, x_rig_tr, device)
        dv_wd, w_wd = tr.predict_torch_model(m, x_wood, device)
        dv_all, w_all_r = tr.predict_torch_model(m, x_rig_all, device)
        ev_blk = tr.evaluate_predictions(rig_rows, dv_blk, w_blk, include_bootstrap=False)["rig"]
        ev_wd = tr.evaluate_predictions(wood_rows, dv_wd, w_wd, include_bootstrap=False)["rig"]
        ev_all = tr.evaluate_predictions(rig_all_eval, dv_all, w_all_r, include_bootstrap=False)[
            "rig"
        ]
        rig_lodo_out[tag] = {"rig_black_slow": ev_blk, "rig_wood": ev_wd, "rig_combined": ev_all}
        print(
            f"    [Rig LODO {tag:24s}] Raw={ev_all['raw_mae']:.2f} "
            f"({ev_all['raw_mape_pct']:.2f}%) -> "
            f"ZeroShot={ev_all['nrc_mae']:.2f} mm/s ({ev_all['nrc_mape_pct']:.2f}%) | "
            f"Wood={ev_wd['nrc_mae']:.2f} ({ev_wd['nrc_mape_pct']:.2f}%)",
            flush=True,
        )

    # 3. Exact UTFPR 5-Session Joint OOF (Wide Prior) paired effect sizes (B1 reconciliation)
    print("  [3/3] Computing exact UTFPR Joint OOF (Wide Prior) paired effect sizes...", flush=True)
    all_wide = real_5dom + wide_prior
    folds_w = tr.assign_leak_free_group_folds(all_wide, n_folds=5)
    xw = np.array([r["x"] for r in all_wide], dtype=np.float32)
    vrw = np.array([r["v_real"] for r in all_wide], dtype=np.float32)
    ww_all = tr.compute_sample_weights(all_wide)
    pw_all = np.array([r["domain"] == "prior" for r in all_wide], dtype=bool)
    ut_dv = np.zeros(len(all_wide), dtype=np.float32)
    ut_w = np.ones(len(all_wide), dtype=np.float32)
    for k in range(5):
        vm = folds_w == k
        tm = ~vm
        m_w = tr.train_single_model(
            xw[tm],
            vrw[tm],
            ww_all[tm],
            pw_all[tm],
            None,
            None,
            None,
            device=device,
            hidden_dim=128,
            batch_size=4096,
            epochs=args.epochs,
            seed=42 + k,
        )
        dv_k, w_k = tr.predict_torch_model(m_w, xw[vm], device)
        ut_dv[vm] = dv_k
        ut_w[vm] = w_k

    # Per-track UTFPR paired errors (exact track aggregation matching evaluate_predictions)
    by_trk: dict[str, list[tuple[float, float, float, float]]] = {}
    for row, dv_i, w_i in zip(all_wide, ut_dv, ut_w, strict=True):
        if row["domain"] == "utfpr":
            v_raw_kmh = float(row["x"][2]) * 3.6
            v_nrc_kmh = max(0.0, float(row["x"][2]) + float(dv_i)) * 3.6
            v_gt_kmh = float(row["v_real"]) * 3.6
            by_trk.setdefault(row["video"], []).append((v_raw_kmh, v_nrc_kmh, v_gt_kmh, float(w_i)))
    raw_errs, nrc_errs = [], []
    for items in by_trk.values():
        arr = np.array(items, dtype=np.float64)
        gt = arr[0, 2]
        v_raw_m = float(np.median(arr[:, 0]))
        order = np.argsort(arr[:, 1])
        ws = arr[order, 3]
        cs = np.cumsum(ws)
        idx = int(np.searchsorted(cs, 0.5 * cs[-1]))
        v_nrc_m = float(arr[order[min(idx, len(order) - 1)], 1])
        raw_errs.append(abs(v_raw_m - gt))
        nrc_errs.append(abs(v_nrc_m - gt))
    ut_eff = paired_effect(np.array(raw_errs), np.array(nrc_errs))
    ut_eval_blk = tr.evaluate_predictions(all_wide, ut_dv, ut_w, include_bootstrap=True)["utfpr"]
    print(
        f"    [UTFPR Wide Joint OOF] N={ut_eff['n']} | Raw={ut_eff['raw_mae']:.2f} -> "
        f"NRC={ut_eff['nrc_mae']:.2f} km/h (-{ut_eff['mae_reduction_pct']:.1f}%, "
        f"dz={ut_eff['cohens_dz']:.2f}, r={ut_eff['rank_biserial_r']:.2f}, "
        f"p={ut_eff['wilcoxon_p']:.2e}, improved={ut_eff['pct_tracks_improved']:.1f}%)",
        flush=True,
    )

    out = {
        "rel_loss_additive_nrc": {"summary": rel_add_sum, "raw": rel_add_raw},
        "rig_lodo_zero_shot": rig_lodo_out,
        "utfpr_wide_joint_oof": {"effect": ut_eff, "eval": ut_eval_blk},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved -> {args.out_json} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
