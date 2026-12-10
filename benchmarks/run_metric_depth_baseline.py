#!/usr/bin/env python3
"""JRTIP Revision Experiment B (M8): Zero-Shot Metric Monocular Depth Foundation Model Baselines.

Evaluates state-of-the-art zero-shot metric monocular depth models on identical YOLO26s tracks
across stratified VS13 (24 passes, all 13 vehicles, 33-103 km/h) and ForeSpeed (15 streams,
all 5 CCTV cameras; 39 videos total):
  1. Depth Anything V2 Metric Outdoor Base
     (`depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf`)
  2. Apple Depth Pro (`apple/DepthPro-hf`, zero-shot metric depth + single-image focal length)

Reports:
  - 3D speed MAE, MedAE, RMSE, MAPE, P95 AE (both with calibrated HFOV and zero-prior HFOV)
  - Real GPU inference latency (ms/frame, FPS), P95 latency, peak VRAM (MB)
  - Real CPU inference latency (ms/frame, FPS) on a 10-frame probe
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Use writable local HF cache (avoids root-owned Docker HF cache permissions)
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / "hf_cache"))
# Avoid broken system torchvision CUDA-version mismatch when loading pure-PyTorch depth models
sys.modules["torchvision"] = None

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # noqa: E402


def estimate_track_speed_from_3d(
    pts_t: list[tuple[float, float, float, float]],
) -> float | None:
    """Robust pairwise median 3D speed estimator (km/h) over sampled (t, X, Y, Z) points.

    Uses all pairs with dt in [0.08, 3.5]s to suppress frame-to-frame depth jitter identically to
    a constant-velocity track fit without introducing dataset-specific hyperparameters or
    dropping high-speed vehicles when metric-depth models overestimate absolute scale.
    """
    if len(pts_t) < 3:
        return None
    speeds = []
    n = len(pts_t)
    for i in range(n):
        t1, x1, y1, z1 = pts_t[i]
        for j in range(i + 1, n):
            t2, x2, y2, z2 = pts_t[j]
            dt = t2 - t1
            if dt < 0.08 or dt > 3.5:
                continue
            dist = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)
            v_kmh = (dist / dt) * 3.6
            if 0.5 <= v_kmh <= 600.0 and math.isfinite(v_kmh):
                speeds.append(v_kmh)
    if not speeds:
        return None
    return float(np.median(speeds))


def sample_vehicle_depth(depth_m: np.ndarray, bbox_960: list[float]) -> float | None:
    """Sample robust median metric depth (m) inside the central 50% of the YOLO bounding box
    to avoid background sky/road bleed along box borders."""
    h, w = depth_m.shape[:2]
    x1, y1, x2, y2 = bbox_960
    sx, sy = w / 960.0, h / 540.0
    ix1, iy1, ix2, iy2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
    bw, bh = ix2 - ix1, iy2 - iy1
    cx1 = max(0, round(ix1 + 0.25 * bw))
    cx2 = min(w, round(ix2 - 0.25 * bw))
    cy1 = max(0, round(iy1 + 0.25 * bh))
    cy2 = min(h, round(iy2 - 0.20 * bh))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    patch = depth_m[cy1:cy2, cx1:cx2]
    valid = patch[np.isfinite(patch) & (patch > 0.5) & (patch < 150.0)]
    if valid.size < 4:
        return None
    return float(np.median(valid))


def backproject(
    u: float, v: float, z: float, w: float, h: float, fx: float
) -> tuple[float, float, float]:
    cx, cy = w * 0.5, h * 0.5
    x = (u - cx) * z / fx
    y = (v - cy) * z / fx
    return x, y, z


def run_model_benchmark(
    model_id: str,
    manifest: dict[str, Any],
    frames_dir: Path,
    device: torch.device,
    use_fp16: bool = True,
) -> dict[str, Any]:
    print(f"\n=== [MetricDepth] Loading {model_id} on {device} (fp16={use_fp16}) ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None

    t_load0 = time.perf_counter()
    is_depth_pro = "depthpro" in model_id.lower() or "depth_pro" in model_id.lower()
    processor = (
        None if is_depth_pro else AutoImageProcessor.from_pretrained(model_id, use_fast=False)
    )
    dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
    model = (
        AutoModelForDepthEstimation.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    )
    load_sec = time.perf_counter() - t_load0
    print(f"  Loaded in {load_sec:.1f}s (is_depth_pro={is_depth_pro})", flush=True)

    def _prep_image(pil_img: Image.Image) -> dict[str, torch.Tensor]:
        if is_depth_pro:
            # Exact Apple DepthProImageProcessor transform:
            # Resize(1536,1536, BILINEAR), /255, (x-0.5)/0.5
            r = pil_img.resize((1536, 1536), Image.Resampling.BILINEAR)
            arr = (np.asarray(r, dtype=np.float32) / 255.0 - 0.5) / 0.5
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            return {"pixel_values": t}
        assert processor is not None
        return dict(processor(images=pil_img, return_tensors="pt"))

    gpu_ms_list: list[float] = []
    out_domains: dict[str, Any] = {}

    for dom in ("vs13", "forespeed"):
        vids = manifest[dom]
        abs_errs_cal, ape_cal = [], []
        abs_errs_zp, ape_zp = [], []
        pred_hfovs = []
        per_vid = []

        for vi, item in enumerate(vids):
            gt = float(item["gt_kmh"])
            true_hfov = float(item["true_hfov_deg"])
            fx_cal = (960.0 * 0.5) / math.tan(math.radians(true_hfov * 0.5))
            fx_fixed65 = (960.0 * 0.5) / math.tan(math.radians(65.0 * 0.5))

            pts_cal, pts_zp = [], []
            vid_hfovs = []
            for fmeta in item["frames"]:
                img = Image.open(frames_dir / fmeta["file"]).convert("RGB")
                inputs = _prep_image(img)
                inputs = {
                    k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device))
                    for k, v in inputs.items()
                }

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    outputs = model(**inputs)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                gpu_ms_list.append((time.perf_counter() - t0) * 1000.0)

                if is_depth_pro:
                    # Exact Apple DepthProImageProcessor.post_process_depth_estimation math
                    raw_d = outputs.predicted_depth[0].detach().float()
                    fov_val = float(outputs.field_of_view[0].detach().float().cpu().item())
                    fx_pred = 0.5 * 960.0 / math.tan(0.5 * math.radians(fov_val))
                    vid_hfovs.append(fov_val)
                    # Zero-prior metric depth (using DepthPro's predicted focal length)
                    d_zp = raw_d * (960.0 / fx_pred)
                    d_zp = torch.nn.functional.interpolate(
                        d_zp.unsqueeze(0).unsqueeze(1),
                        size=(540, 960),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    depth_zp_m = (1.0 / torch.clamp(d_zp, min=1e-4, max=1e4)).cpu().numpy()
                    # Calibrated-HFOV metric depth (using true camera focal length)
                    d_cal = raw_d * (960.0 / fx_cal)
                    d_cal = torch.nn.functional.interpolate(
                        d_cal.unsqueeze(0).unsqueeze(1),
                        size=(540, 960),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    depth_cal_m = (1.0 / torch.clamp(d_cal, min=1e-4, max=1e4)).cpu().numpy()
                elif processor is not None and hasattr(processor, "post_process_depth_estimation"):
                    pp = processor.post_process_depth_estimation(
                        outputs, target_sizes=[(540, 960)]
                    )[0]
                    depth_cal_m = pp["predicted_depth"].detach().float().cpu().numpy()
                    depth_zp_m = depth_cal_m
                    fx_pred = None
                else:
                    pred = outputs.predicted_depth
                    pred_up = torch.nn.functional.interpolate(
                        pred.unsqueeze(1), size=(540, 960), mode="bilinear", align_corners=False
                    )[0, 0]
                    depth_cal_m = pred_up.detach().float().cpu().numpy()
                    depth_zp_m = depth_cal_m
                    fx_pred = None

                z_cal = sample_vehicle_depth(depth_cal_m, fmeta["bbox_960"])
                z_zp = sample_vehicle_depth(depth_zp_m, fmeta["bbox_960"])
                bx = fmeta["bbox_960"]
                u_c = 0.5 * (bx[0] + bx[2])
                v_c = 0.5 * (bx[1] + bx[3])
                t_s = float(fmeta["t"])
                if z_cal is not None:
                    pts_cal.append((t_s, *backproject(u_c, v_c, z_cal, 960.0, 540.0, fx_cal)))
                if z_zp is not None:
                    fx_z = fx_pred if fx_pred is not None else fx_fixed65
                    pts_zp.append((t_s, *backproject(u_c, v_c, z_zp, 960.0, 540.0, fx_z)))

            v_cal = estimate_track_speed_from_3d(pts_cal)
            v_zp = estimate_track_speed_from_3d(pts_zp)
            if v_cal is not None:
                ae = abs(v_cal - gt)
                abs_errs_cal.append(ae)
                ape_cal.append(ae / max(gt, 1e-6) * 100.0)
            if v_zp is not None:
                ae = abs(v_zp - gt)
                abs_errs_zp.append(ae)
                ape_zp.append(ae / max(gt, 1e-6) * 100.0)
            if vid_hfovs:
                pred_hfovs.append(float(np.median(vid_hfovs)))
            per_vid.append(
                {
                    "video": item["video"],
                    "gt_kmh": gt,
                    "pred_cal_kmh": round(v_cal, 2) if v_cal is not None else None,
                    "pred_zp_kmh": round(v_zp, 2) if v_zp is not None else None,
                    "pred_hfov_deg": round(float(np.median(vid_hfovs)), 2) if vid_hfovs else None,
                }
            )
            if (vi + 1) % 10 == 0 or (vi + 1) == len(vids):
                print(f"  [{dom}] {vi + 1}/{len(vids)} done", flush=True)

        def _sum(ae_l: list[float], ap_l: list[float]) -> dict[str, Any]:
            if not ae_l:
                return {"n": 0}
            a = np.array(ae_l)
            p = np.array(ap_l)
            return {
                "n": len(a),
                "mae_kmh": float(np.mean(a)),
                "median_ae_kmh": float(np.median(a)),
                "rmse_kmh": float(np.sqrt(np.mean(a * a))),
                "p95_ae_kmh": float(np.percentile(a, 95)),
                "mape_pct": float(np.mean(p)),
            }

        out_domains[dom] = {
            "calibrated_hfov": _sum(abs_errs_cal, ape_cal),
            "zero_prior_hfov": _sum(abs_errs_zp, ape_zp),
            "predicted_hfov_mean_deg": float(np.mean(pred_hfovs)) if pred_hfovs else None,
            "predicted_hfov_std_deg": float(np.std(pred_hfovs)) if pred_hfovs else None,
            "per_video": per_vid,
        }
        cal_s = out_domains[dom]["calibrated_hfov"]
        zp_s = out_domains[dom]["zero_prior_hfov"]
        print(
            f"  ==> [{model_id}] {dom}: CalHFOV MAE={cal_s.get('mae_kmh', -1):.2f} "
            f"(Med={cal_s.get('median_ae_kmh', -1):.2f}, "
            f"MAPE={cal_s.get('mape_pct', -1):.2f}%) | "
            f"ZeroPrior MAE={zp_s.get('mae_kmh', -1):.2f}",
            flush=True,
        )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0.0
    )

    # Measure CPU inference speed on 3 frames so CPU-vs-GPU cost is empirically reported
    cpu_ms_list = []
    try:
        model_cpu = model.float().cpu().eval()
        sample_img = Image.open(frames_dir / manifest["vs13"][0]["frames"][0]["file"]).convert(
            "RGB"
        )
        for _ in range(3):
            inp_c = _prep_image(sample_img)
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model_cpu(**inp_c)
            cpu_ms_list.append((time.perf_counter() - t0) * 1000.0)
        del model_cpu
    except Exception as e:
        print(f"  [CPU bench skipped: {e}]", flush=True)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    g = np.array(gpu_ms_list[5:] if len(gpu_ms_list) > 5 else gpu_ms_list)
    return {
        "model_id": model_id,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "gpu_latency_mean_ms": float(np.mean(g)),
        "gpu_latency_p95_ms": float(np.percentile(g, 95)),
        "gpu_fps": float(1000.0 / max(np.mean(g), 1e-6)),
        "cpu_latency_mean_ms": float(np.mean(cpu_ms_list)) if cpu_ms_list else None,
        "cpu_fps": float(1000.0 / max(np.mean(cpu_ms_list), 1e-6)) if cpu_ms_list else None,
        "domains": out_domains,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads((args.pack_dir / "manifest.json").read_text(encoding="utf-8"))
    frames_dir = args.pack_dir / "frames"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = [
        "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
        "apple/DepthPro-hf",
    ]
    res: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "models": {},
    }
    for mid in models:
        try:
            res["models"][mid] = run_model_benchmark(
                mid, manifest, frames_dir, device, use_fp16=True
            )
        except Exception as e:
            print(f"  [ERROR on {mid}]: {e}", flush=True)
            res["models"][mid] = {"error": str(e)}

    # Compute exact common-intersection summaries across all evaluated models (P2 parity)
    common: dict[str, Any] = {}
    ok_models = [mid for mid in models if "domains" in res["models"].get(mid, {})]
    if ok_models:
        for dom in ("vs13", "forespeed"):
            vmaps = {
                mid: {x["video"]: x for x in res["models"][mid]["domains"][dom]["per_video"]}
                for mid in ok_models
            }
            all_vids = [x["video"] for x in manifest[dom]]
            common_cal = [
                v
                for v in all_vids
                if all(vmaps[mid][v]["pred_cal_kmh"] is not None for mid in ok_models)
            ]
            common_zp = [
                v
                for v in all_vids
                if all(vmaps[mid][v]["pred_zp_kmh"] is not None for mid in ok_models)
            ]
            common_both = [v for v in common_cal if v in set(common_zp)]

            def _stats(
                vm: dict[str, dict[str, Any]], mid: str, vids: list[str], key: str
            ) -> dict[str, Any]:
                if not vids:
                    return {"n": 0}
                ae = np.array(
                    [abs(vm[mid][v][key] - vm[mid][v]["gt_kmh"]) for v in vids],
                    dtype=np.float64,
                )
                ap = np.array(
                    [
                        abs(vm[mid][v][key] - vm[mid][v]["gt_kmh"])
                        / max(vm[mid][v]["gt_kmh"], 1e-6)
                        * 100.0
                        for v in vids
                    ],
                    dtype=np.float64,
                )
                return {
                    "n": len(ae),
                    "mae_kmh": float(np.mean(ae)),
                    "median_ae_kmh": float(np.median(ae)),
                    "rmse_kmh": float(np.sqrt(np.mean(ae * ae))),
                    "p95_ae_kmh": float(np.percentile(ae, 95)),
                    "mape_pct": float(np.mean(ap)),
                }

            common[dom] = {
                "total_videos": len(all_vids),
                "common_videos": common_both,
                "n_common": len(common_both),
                "per_model": {
                    mid: {
                        "calibrated_hfov": _stats(vmaps, mid, common_both, "pred_cal_kmh"),
                        "zero_prior_hfov": _stats(vmaps, mid, common_both, "pred_zp_kmh"),
                    }
                    for mid in ok_models
                },
            }
            print(
                f"\n  [Common Intersection {dom}: n={len(common_both)}/{len(all_vids)}]", flush=True
            )
            for mid in ok_models:
                c = common[dom]["per_model"][mid]["calibrated_hfov"]
                z = common[dom]["per_model"][mid]["zero_prior_hfov"]
                print(
                    f"    {mid:55s} | Cal MAE={c.get('mae_kmh', -1):6.2f} "
                    f"(Med={c.get('median_ae_kmh', -1):5.2f}, MAPE={c.get('mape_pct', -1):5.1f}%) "
                    f"| ZP MAE={z.get('mae_kmh', -1):6.2f} (Med={z.get('median_ae_kmh', -1):5.2f})",
                    flush=True,
                )
    res["common_intersection"] = common

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[DONE] Metric depth baselines saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
