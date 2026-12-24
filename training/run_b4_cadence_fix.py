#!/usr/bin/env python3
"""B4-Fix: Solving 5.0 FPS Low-Cadence Breakdown via 4-60 FPS Identity Prior & Cadence Augmentation.

Evaluates three strictly out-of-fold (video-grouped 5-fold CV, zero peeking) regimes on REAL
5.0 FPS Rust-engine telemetry across 65 stratified VS13 clips (5 per car across all 13 cars)
alongside full native 5-regime & BrnoCompSpeed LODO parity checks:
  1. Raw 3D physics at 5.0 FPS
  2. Default ScaleNRC (10-60 FPS wide prior, native training only) -> out-of-envelope collapse
  3. Zero-label Cadence-Extended Prior (4-60 FPS synthetic identity prior, ZERO real 5-FPS labels)
  4. Cadence-Augmented ScaleNRC (4-60 FPS prior + other 4 folds' 5-FPS tracks, strict 5-fold OOF)
"""

from __future__ import annotations

import argparse
import csv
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

import run_jrtip_revision_nrc as rev  # noqa: E402
import train_universal_nrc as tr  # noqa: E402


def generate_cadence_wide_identity_prior(
    n_samples: int = 10000,
    fps_min: float = 4.0,
    fps_max: float = 60.0,
    seed: int = 1042,
) -> list[dict[str, Any]]:
    """Label-free synthetic clean-physics identity prior spanning Z in [0.1,140]m, 4-60 FPS."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    # Dedicate 35% of synthetic prior samples to low-cadence 4-12 FPS edge envelope
    n_low = int(n_samples * 0.35)
    for i in range(n_samples):
        if i < n_low:
            fps = float(10.0 ** rng.uniform(np.log10(fps_min), np.log10(12.0)))
            z = float(10.0 ** rng.uniform(np.log10(1.5), np.log10(90.0)))
            v_real = float(10.0 ** rng.uniform(np.log10(2.0), np.log10(40.0)))
        else:
            fps = float(10.0 ** rng.uniform(np.log10(fps_min), np.log10(fps_max)))
            z = float(10.0 ** rng.uniform(np.log10(0.1), np.log10(140.0)))
            v_real = float(10.0 ** rng.uniform(np.log10(0.003), np.log10(45.0)))
        dt = 1.0 / fps
        x_g = float(rng.uniform(-0.8, 0.8) * z)
        v_raw = v_real
        bw = float(np.clip(rng.uniform(0.015, 0.40), 0.01, 0.65))
        bh = float(np.clip(bw * rng.uniform(0.45, 1.5), 0.01, 0.70))
        bot_y = float(rng.uniform(0.25, 0.92))
        sigma = float(z * rng.uniform(0.004, 0.12))
        innov = float(z * rng.uniform(0.002, 0.08))
        du_dt = float(rng.uniform(-450.0, 450.0))
        dv_dt = float(rng.uniform(-180.0, 180.0))
        conf = float(rng.uniform(0.50, 0.96))
        head = float(rng.uniform(0.0, 12.0))
        age = float(rng.uniform(4.0, 25.0))
        x = np.array(
            [x_g, z, v_raw, du_dt, dv_dt, sigma, bw, bh, bot_y, conf, innov, head, age, dt],
            dtype=np.float32,
        )
        rows.append({
            "domain": "prior",
            "video": f"prior_{i}",
            "group_pass": f"prior_{i}",
            "x": x,
            "v_real": v_real,
        })
    return rows


def load_5fps_csv(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                v_raw = float(r["v_raw"])
                v_real = float(r["v_real"])
                z = float(r["Z_ground"])
                sigma = float(r["sigma_position"])
                innov = float(r["kalman_innovation"])
                conf = float(r["yolo_conf"])
                age = float(r["track_age"])
                dt = float(r["window_dt"])
                if not (v_raw > 1e-3 and v_real > 1e-3 and z > 0.1 and age >= 4.0):
                    continue
                if conf < 0.30:
                    continue
                x = np.array(
                    [
                        float(r["X_ground"]), z, v_raw,
                        float(r["du_dt"]), float(r["dv_dt"]), sigma,
                        float(r["bbox_width"]), float(r["bbox_height"]), float(r["bottom_y"]),
                        conf, innov, float(r["heading_change"]), age, dt,
                    ],
                    dtype=np.float32,
                )
                vid = r["video_name"]
                rows.append({
                    "domain": "vs13_5fps",
                    "video": vid,
                    "group_pass": vid,
                    "x": x,
                    "v_real": v_real,
                })
            except (KeyError, ValueError):
                continue
    return rows


def fold_assignment_map(rows: list[dict[str, Any]], k: int = 5) -> dict[str, int]:
    groups = sorted({r["group_pass"] for r in rows})
    return {g: i % k for i, g in enumerate(groups)}


def eval_5fps_subsets(
    rows_5fps: list[dict[str, Any]],
    pred_dv: np.ndarray,
    pred_w: np.ndarray,
    sub26_vids: set[str],
) -> dict[str, Any]:
    m_all = rev.detailed_track_metrics(rows_5fps, pred_dv, pred_w, 3.6)
    idx_le75 = [i for i, r in enumerate(rows_5fps) if r["v_real"] * 3.6 <= 75.5]
    rows_le75 = [rows_5fps[i] for i in idx_le75]
    m_le75 = (
        rev.detailed_track_metrics(rows_le75, pred_dv[idx_le75], pred_w[idx_le75], 3.6)
        if rows_le75
        else None
    )
    return {
        "all_5fps": {
            "n_tracks": int(m_all["n_tracks"]),
            "raw_mae": round(float(m_all["raw"]["mae"]), 3),
            "raw_med": round(float(m_all["raw"]["median_ae"]), 3),
            "raw_mape": round(float(m_all["raw"]["mape_pct"]), 3),
            "nrc_mae": round(float(m_all["nrc"]["mae"]), 3),
            "nrc_med": round(float(m_all["nrc"]["median_ae"]), 3),
            "nrc_mape": round(float(m_all["nrc"]["mape_pct"]), 3),
        },
        "le_75_kmh": (
            {
                "n_tracks": int(m_le75["n_tracks"]),
                "raw_mae": round(float(m_le75["raw"]["mae"]), 3),
                "raw_med": round(float(m_le75["raw"]["median_ae"]), 3),
                "nrc_mae": round(float(m_le75["nrc"]["mae"]), 3),
                "nrc_med": round(float(m_le75["nrc"]["median_ae"]), 3),
                "nrc_mape": round(float(m_le75["nrc"]["mape_pct"]), 3),
            }
            if m_le75
            else None
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--csv-5fps", type=Path, required=True)
    ap.add_argument("--sub26-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=90)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[B4-Cadence-Fix] device={device} epochs={args.epochs}", flush=True)

    dd = args.data_dir
    veh_rows, _ = tr.load_vehicle_dataset(
        dd / "paper_experiments/jrtip_v2/master_nrc_cpe2_vs13_fs.csv"
    )
    vs13_rows = [r for r in veh_rows if r["domain"] == "vs13"]
    fs_rows = [r for r in veh_rows if r["domain"] == "forespeed"]
    utfpr_rows, _ = tr.load_utfpr_dataset(dd / "datasets/processed/v2_with_brno/utfpr_nrc_cpe2.csv")
    brno_rows, _ = tr.load_brno_dataset(dd / "datasets/processed/v2_with_brno/brno_v3_nrc.csv")
    rig_rows, wood_rows, _, _ = tr.load_rig_datasets(dd / "output/orijinal_rust_mimari")
    rows_5fps = load_5fps_csv(args.csv_5fps)

    sub26_vids: set[str] = set()
    if args.sub26_json and args.sub26_json.exists():
        sub26_vids = set(json.loads(args.sub26_json.read_text(encoding="utf-8")))
    n_vids5 = len({r["video"] for r in rows_5fps})
    n_ov = len({r["video"] for r in rows_5fps if r["video"] in sub26_vids})
    print(
        f"  Loaded 5-FPS CSV: {len(rows_5fps)} frames across {n_vids5} videos (sub26: {n_ov})",
        flush=True,
    )

    # Exact video-grouped 5-fold split synchronized across VS13 native AND VS13 5-FPS!
    vs_fmap = fold_assignment_map(vs13_rows, 5)
    fs_fmap = fold_assignment_map(fs_rows, 5)
    ut_fmap = fold_assignment_map(utfpr_rows, 5)
    br_fmap = fold_assignment_map(brno_rows, 5)
    rg_fmap = fold_assignment_map(rig_rows, 5)

    # Ensure every 5-FPS video inherits the exact fold of its native VS13 video
    for r in rows_5fps:
        if r["video"] not in vs_fmap:
            vs_fmap[r["video"]] = hash(r["video"]) % 5

    prior_10_60 = rev.generate_wide_identity_prior(n_samples=8000, seed=1042)
    prior_4_60 = generate_cadence_wide_identity_prior(
        n_samples=10000, fps_min=4.0, fps_max=60.0, seed=1042
    )

    modes = [
        ("default_wide_10_60", prior_10_60, False),
        ("zero_label_prior_4_60", prior_4_60, False),
        ("cadence_aug_4_60", prior_4_60, True),
    ]

    out: dict[str, Any] = {"meta": {"device": str(device), "epochs": args.epochs}}

    for mode_name, prior_rows, use_5fps_train in modes:
        n5 = len(rows_5fps)
        n_vs = len(vs13_rows)
        n_ut = len(utfpr_rows)
        n_br = len(brno_rows)
        n_fs = len(fs_rows)
        n_rg = len(rig_rows)
        oof_5_dv, oof_5_w = np.zeros(n5, np.float32), np.ones(n5, np.float32)
        oof_vs_dv, oof_vs_w = np.zeros(n_vs, np.float32), np.ones(n_vs, np.float32)
        oof_fs_dv, oof_fs_w = np.zeros(n_fs, np.float32), np.ones(n_fs, np.float32)
        oof_ut_dv, oof_ut_w = np.zeros(n_ut, np.float32), np.ones(n_ut, np.float32)
        oof_br_dv, oof_br_w = np.zeros(n_br, np.float32), np.ones(n_br, np.float32)
        oof_rg_dv, oof_rg_w = np.zeros(n_rg, np.float32), np.ones(n_rg, np.float32)
        wood_preds = []

        for f in range(5):
            tr_real = (
                [r for r in vs13_rows if vs_fmap[r["group_pass"]] != f]
                + [r for r in fs_rows if fs_fmap[r["group_pass"]] != f]
                + [r for r in utfpr_rows if ut_fmap[r["group_pass"]] != f]
                + [r for r in brno_rows if br_fmap[r["group_pass"]] != f]
                + [r for r in rig_rows if rg_fmap[r["group_pass"]] != f]
            )
            if use_5fps_train:
                tr_5 = [r for r in rows_5fps if vs_fmap[r["video"]] != f]
                # Tag as vs13_5fps so compute_sample_weights balances it properly
                tr_real = tr_real + tr_5

            tr_all = tr_real + prior_rows
            x_tr = np.stack([r["x"] for r in tr_all]).astype(np.float32)
            vr_tr = np.array([r["v_real"] for r in tr_all], dtype=np.float32)
            p_tr = np.array([r["domain"] == "prior" for r in tr_all], dtype=bool)
            w_tr = tr.compute_sample_weights(tr_all)
            if use_5fps_train:
                idx5 = [i for i, r in enumerate(tr_all) if r["domain"] == "vs13_5fps"]
                if idx5:
                    # Give low-FPS training tracks a balanced ~10% share of total weight
                    other_sum = float(np.sum(w_tr)) - float(np.sum(w_tr[idx5]))
                    w_tr[idx5] = (0.10 * other_sum) / max(len(idx5), 1)
                    w_tr = w_tr * (len(w_tr) / max(float(np.sum(w_tr)), 1e-8))

            model = tr.train_single_model(
                x_tr,
                vr_tr,
                w_tr,
                p_tr,
                None,
                None,
                None,
                device=device,
                hidden_dim=128,
                epochs=args.epochs,
                batch_size=4096,
                seed=42 + f,
            )

            def _pred(
                all_r: list[dict[str, Any]],
                fmap: dict[str, int],
                key: str,
                out_dv: np.ndarray,
                out_w: np.ndarray,
                fold_idx: int = f,
                mdl: Any = model,
            ) -> None:
                idx = [i for i, r in enumerate(all_r) if fmap[r[key]] == fold_idx]
                if not idx:
                    return
                x_te = np.stack([all_r[i]["x"] for i in idx]).astype(np.float32)
                dv, ww = tr.predict_torch_model(mdl, x_te, device)
                out_dv[idx] = dv
                out_w[idx] = ww

            _pred(rows_5fps, vs_fmap, "video", oof_5_dv, oof_5_w)
            _pred(vs13_rows, vs_fmap, "group_pass", oof_vs_dv, oof_vs_w)
            _pred(fs_rows, fs_fmap, "group_pass", oof_fs_dv, oof_fs_w)
            _pred(utfpr_rows, ut_fmap, "group_pass", oof_ut_dv, oof_ut_w)
            _pred(brno_rows, br_fmap, "group_pass", oof_br_dv, oof_br_w)
            _pred(rig_rows, rg_fmap, "group_pass", oof_rg_dv, oof_rg_w)

            x_wd = np.stack([r["x"] for r in wood_rows]).astype(np.float32)
            wdv, ww = tr.predict_torch_model(model, x_wd, device)
            wood_preds.append((wdv, ww))

        wd_dv = np.mean([p[0] for p in wood_preds], axis=0)
        wd_w = np.mean([p[1] for p in wood_preds], axis=0)

        m5 = eval_5fps_subsets(rows_5fps, oof_5_dv, oof_5_w, sub26_vids)
        m_vs = rev.detailed_track_metrics(vs13_rows, oof_vs_dv, oof_vs_w, 3.6)["nrc"]
        m_fs = rev.detailed_track_metrics(fs_rows, oof_fs_dv, oof_fs_w, 3.6)["nrc"]
        m_ut = rev.detailed_track_metrics(utfpr_rows, oof_ut_dv, oof_ut_w, 3.6)["nrc"]
        m_br = rev.detailed_track_metrics(brno_rows, oof_br_dv, oof_br_w, 3.6)["nrc"]
        m_rg = rev.detailed_track_metrics(rig_rows, oof_rg_dv, oof_rg_w, 1000.0)["nrc"]
        m_wd = rev.detailed_track_metrics(wood_rows, wd_dv, wd_w, 1000.0)["nrc"]
        gm6 = float(
            np.exp(
                np.mean(
                    np.log([
                        m_vs["mape_pct"], m_fs["mape_pct"], m_ut["mape_pct"],
                        m_br["mape_pct"], m_rg["mape_pct"], m_wd["mape_pct"],
                    ])
                )
            )
        )

        # Also check Brno LODO under the 4-60 prior!
        brno_lodo_mae = None
        if mode_name != "default_wide_10_60":
            tr_lodo_real = list(rig_rows) + utfpr_rows + fs_rows + vs13_rows
            if use_5fps_train:
                tr_lodo_real = tr_lodo_real + rows_5fps
            tr_lodo_all = tr_lodo_real + prior_rows
            x_l = np.stack([r["x"] for r in tr_lodo_all]).astype(np.float32)
            vr_l = np.array([r["v_real"] for r in tr_lodo_all], dtype=np.float32)
            p_l = np.array([r["domain"] == "prior" for r in tr_lodo_all], dtype=bool)
            w_l = tr.compute_sample_weights(tr_lodo_all)
            m_lodo = tr.train_single_model(
                x_l,
                vr_l,
                w_l,
                p_l,
                None,
                None,
                None,
                device=device,
                hidden_dim=128,
                epochs=args.epochs,
                batch_size=4096,
                seed=42,
            )
            x_br_te = np.stack([r["x"] for r in brno_rows]).astype(np.float32)
            bdv, bw = tr.predict_torch_model(m_lodo, x_br_te, device)
            br_m = rev.detailed_track_metrics(brno_rows, bdv, bw, 3.6)["nrc"]["mae"]
            brno_lodo_mae = round(float(br_m), 3)

        out[mode_name] = {
            "fps5_oof": m5,
            "native_5fold": {
                "vs13_mae": round(float(m_vs["mae"]), 3),
                "vs13_mape": round(float(m_vs["mape_pct"]), 3),
                "fs_mae": round(float(m_fs["mae"]), 3),
                "ut_mae": round(float(m_ut["mae"]), 3),
                "brno_mae": round(float(m_br["mae"]), 3),
                "rig_mae": round(float(m_rg["mae"]), 3),
                "wood_mape": round(float(m_wd["mape_pct"]), 3),
                "gm6_mape": round(gm6, 3),
            },
            "brno_lodo_mae": brno_lodo_mae,
        }
        a5 = m5["all_5fps"]
        l75 = m5["le_75_kmh"]
        print(
            f"  [{mode_name:22s}] 5FPS(n={a5['n_tracks']}) "
            f"raw={a5['raw_mae']:.2f}->{a5['nrc_mae']:.2f} km/h "
            f"(<=75 {l75['raw_mae']:.2f}->{l75['nrc_mae']:.2f}) | "
            f"VS13={m_vs['mae']:.2f} | GM6={gm6:.2f}% | BrnoLODO={brno_lodo_mae}",
            flush=True,
        )

    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved -> {args.out_json} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
