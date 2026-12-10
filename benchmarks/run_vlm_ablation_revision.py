#!/usr/bin/env python3
"""JRTIP Revision Experiment E (M3):
1. VLM Stochastic Variance (temperature=0.3, R=3 independent trials) across
   13 stratified VS13 videos (1 per vehicle) and 10 ForeSpeed streams (2 per camera).
2. Digital-Zoom HFOV Mismatch Stress Test on 13 VS13 videos:
   center crops at 1.0x (true HFOV 64.5 deg), 0.75x (50.2 deg), and 0.60x (40.9 deg),
   testing whether VLM semantic priors adapt vs. geometric GeoCalib perspective fields.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort


def draw_ruler(img_bgr: np.ndarray) -> np.ndarray:
    """Overlay the exact 0..1000 normalized visual ruler used by ask_qwen.rs."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    for g in range(100, 1000, 100):
        x = round(g * w / 1000.0)
        y = round(g * h / 1000.0)
        cv2.line(out, (x, 0), (x, h), (0, 255, 255), 1)
        cv2.line(out, (0, y), (w, y), (0, 255, 255), 1)
        cv2.putText(out, str(g), (x + 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(out, str(g), (4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return out


def encode_jpeg_b64(img_bgr: np.ndarray, max_w: int = 960) -> str:
    h, w = img_bgr.shape[:2]
    if w > max_w:
        nh = round(h * max_w / w)
        img_bgr = cv2.resize(img_bgr, (max_w, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_vlm_prompt(img_w: int, img_h: int, bbox_1000: list[int] | None) -> str:
    bbox_line = (
        f"\nDetected moving target bbox (0..1000): {bbox_1000}." if bbox_1000 is not None else ""
    )
    return (
        f"You are a precision visual metrology assistant for monocular 3D speed estimation.\n"
        f"Analyze the fixed-camera image (resolution {img_w}x{img_h}, "
        f"0..1000 X/Y visual ruler).{bbox_line}\n"
        "Estimate in JSON ONLY:\n"
        "1) target mirror-inclusive width in cm (direct_width_cm) and vehicle body_segment,\n"
        "2) camera optics: lens_distortion (none|mild_barrel|strong_fisheye), "
        "camera_class (telephoto|action_cam_linear|smartphone|wide_cctv|dashcam|webcam), "
        "camera_perspective "
        "(high_angle_downward|roadside_tripod|pole_cctv|dashcam|overhead_planar), "
        "estimated_hfov_deg (horizontal FOV in degrees, using vanishing point, "
        "perspective compression, and framing — DO NOT assume a default), "
        "estimated_camera_height_cm, estimated_pitch_deg.\n"
        'Return ONLY valid JSON: {"direct_width_cm": <num>, "body_segment": "<str>", '
        '"camera_perspective": "<str>", "camera_class": "<str>", "lens_distortion": "<str>", '
        '"estimated_hfov_deg": <num>, "estimated_camera_height_cm": <num>, '
        '"estimated_pitch_deg": <num>}'
    )


def query_vlm(
    endpoint: str,
    model: str,
    b64_img: str,
    prompt: str,
    temperature: float,
    timeout: int = 90,
) -> tuple[dict[str, Any] | None, float]:
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": temperature, "num_predict": 320},
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [b64_img],
            }
        ],
    }
    url = f"{endpoint.rstrip('/')}/api/chat"
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"Unsupported endpoint URL scheme: {url}")
    req = urllib.request.Request(  # noqa: S310
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        raw = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    txt = raw.get("message", {}).get("content", "") or ""
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        return None, dt_ms
    try:
        return json.loads(m.group(0)), dt_ms
    except Exception:
        return None, dt_ms


def run_geocalib_hfov(sess: ort.InferenceSession, img_bgr: np.ndarray) -> dict[str, float]:
    """Run local geocalib_fields.onnx (320x180, 16:9) and recover HFOV + pitch."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = img_bgr.shape[:2]
    tw = 320
    th = max(32, round(320.0 * orig_h / orig_w / 4.0) * 4)
    resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    inp = np.transpose(resized, (2, 0, 1))[None, ...]  # (1, 3, th, tw)
    in_name = sess.get_inputs()[0].name
    outs = sess.run(None, {in_name: inp})
    names = [o.name for o in sess.get_outputs()]
    omap = dict(zip(names, outs, strict=False))
    lat = np.squeeze(omap["latitude_field"])  # (H, W) radians
    lat_c = np.squeeze(omap["latitude_confidence"])  # (H, W)
    up_c = np.squeeze(omap["up_confidence"])  # (H, W)

    h, _w = lat.shape
    ys = np.arange(h, dtype=np.float64) - (h - 1) / 2.0
    mask = lat_c > 0.3
    if np.sum(mask) < 20:
        mask = lat_c > np.percentile(lat_c, 75)
    yy = np.broadcast_to(ys[:, None], lat.shape)[mask]
    ll = lat[mask].astype(np.float64)
    ww = np.clip(lat_c[mask].astype(np.float64), 1e-4, 1.0)
    best_loss = 1e18
    best_fy = float(h)
    best_pitch = 0.0
    for p_deg in np.linspace(-10.0, 45.0, 111):
        p_rad = math.radians(p_deg)
        t_val = np.tan(np.clip(ll + p_rad, -1.35, 1.35))
        inv_fy = -np.sum(ww * t_val * yy) / max(np.sum(ww * yy * yy), 1e-6)
        if inv_fy <= 1e-4:
            continue
        resid = t_val + yy * inv_fy
        loss = float(np.sum(ww * np.minimum(resid * resid, 0.04)))
        if loss < best_loss:
            best_loss = loss
            best_fy = 1.0 / inv_fy
            best_pitch = p_deg
    fy_orig = best_fy * (orig_h / float(h))
    hfov_deg = 2.0 * math.degrees(math.atan(orig_w / (2.0 * max(fy_orig, 1.0))))
    return {
        "geocalib_hfov_deg": float(np.clip(hfov_deg, 15.0, 140.0)),
        "geocalib_pitch_deg": float(best_pitch),
        "up_high_conf_ratio": float(np.mean(up_c > 0.5)),
        "lat_high_conf_ratio": float(np.mean(lat_c > 0.5)),
    }


def extract_best_frame(
    video_path: Path, det_cache_path: Path
) -> tuple[np.ndarray, list[int] | None]:
    dc = json.loads(det_cache_path.read_text(encoding="utf-8"))
    w, h = int(dc["width"]), int(dc["height"])
    cands = []
    for d in dc["detections"]:
        if not d.get("detected"):
            continue
        x1, y1, x2, y2 = d["bbox"]
        bw = x2 - x1
        if 80 <= bw <= 0.65 * w and x1 > 10 and x2 < w - 10 and y2 < h - 10:
            cands.append((bw, int(d["frame_idx"]), [x1, y1, x2, y2]))
    cands.sort(key=lambda t: t[0])
    chosen = cands[len(cands) // 2] if cands else (0, 30, None)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, chosen[1])
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None, f"Failed reading {video_path} frame {chosen[1]}"
    b1000 = None
    if chosen[2] is not None:
        x1, y1, x2, y2 = chosen[2]
        b1000 = [
            round(x1 * 1000 / w),
            round(y1 * 1000 / h),
            round(x2 * 1000 / w),
            round(y2 * 1000 / h),
        ]
    return frame, b1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    ap.add_argument("--model", default="qwen4:35b")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("paper_experiments/jrtip_v2/vlm_ablation_revision.json"),
    )
    args = ap.parse_args()

    geo_sess = ort.InferenceSession(
        "yeni/models/active/vision/geocalib_fields.onnx", providers=["CPUExecutionProvider"]
    )

    # Pick 13 stratified VS13 videos (1 per vehicle model, ~60 km/h mid-range)
    vs_root = Path("datasets/vs13")
    vs_det_dir = Path("paper_experiments/jrtip_v1/det_cache_vs13")
    vs_samples: list[tuple[str, Path, Path]] = []
    for vdir in sorted(vs_root.iterdir()):
        if not vdir.is_dir():
            continue
        vids = sorted(vdir.glob("*.MP4")) + sorted(vdir.glob("*.mp4"))
        if not vids:
            continue
        pick = vids[len(vids) // 2]
        dc = vs_det_dir / f"{vdir.name}__{pick.stem}.det_cache.json"
        if not dc.exists():
            # fallback search
            matches = list(vs_det_dir.glob(f"*{pick.stem}*"))
            dc = matches[0] if matches else dc
        if dc.exists():
            vs_samples.append((vdir.name, pick, dc))

    # Pick 10 ForeSpeed streams (2 per camera family across all 5 cameras)
    fs_root = Path("paper_experiments/jrtip_v1/forespeed_unique_links")
    fs_det_dir = Path("paper_experiments/jrtip_v1/det_cache_forespeed")
    fs_samples: list[tuple[str, Path, Path]] = []
    for cdir in sorted(fs_root.iterdir()):
        if not cdir.is_dir():
            continue
        vids = sorted(cdir.glob("*.mp4"))
        for pick in vids[:2]:
            matches = list(fs_det_dir.glob(f"*{pick.stem}*"))
            if matches:
                fs_samples.append((cdir.name, pick, matches[0]))

    print(f"[VLM-Abl] Selected VS13={len(vs_samples)}, ForeSpeed={len(fs_samples)}", flush=True)

    # 1) Stochastic Variance Test (temperature=0.3, R=3 trials)
    stoch_vs, stoch_fs = [], []
    for dom, samples, out_list in [
        ("VS13", vs_samples, stoch_vs),
        ("ForeSpeed", fs_samples, stoch_fs),
    ]:
        for grp, vpath, dcpath in samples:
            frame, b1000 = extract_best_frame(vpath, dcpath)
            h, w = frame.shape[:2]
            b64 = encode_jpeg_b64(draw_ruler(frame))
            prompt = build_vlm_prompt(w, h, b1000)
            hfovs, widths, persps, lats = [], [], [], []
            for _r in range(3):
                ans, ms = query_vlm(args.endpoint, args.model, b64, prompt, temperature=0.3)
                lats.append(ms)
                if ans:
                    if ans.get("estimated_hfov_deg"):
                        hfovs.append(float(ans["estimated_hfov_deg"]))
                    if ans.get("direct_width_cm"):
                        widths.append(float(ans["direct_width_cm"]))
                    if ans.get("camera_perspective"):
                        persps.append(str(ans["camera_perspective"]))
            out_list.append(
                {
                    "group": grp,
                    "video": vpath.name,
                    "hfovs": hfovs,
                    "hfov_std": float(np.std(hfovs)) if len(hfovs) >= 2 else None,
                    "widths_cm": widths,
                    "width_std_cm": float(np.std(widths)) if len(widths) >= 2 else None,
                    "perspectives": persps,
                    "consistent_perspective": len(set(persps)) == 1 if persps else False,
                    "mean_latency_ms": float(np.mean(lats)),
                }
            )
            print(
                f"  [Stoch {dom:9s}] {vpath.name:36s}: hfovs={hfovs} "
                f"widths={widths} persp={persps}",
                flush=True,
            )

    # 2) Digital-Zoom HFOV Mismatch Stress Test on 13 VS13 videos (1.0x/0.75x/0.60x)
    zoom_results: dict[str, list[dict[str, Any]]] = {
        "1.00x_64.5deg": [],
        "0.75x_50.2deg": [],
        "0.60x_40.9deg": [],
    }
    true_hfov_base = 64.5
    for grp, vpath, dcpath in vs_samples:
        frame, _ = extract_best_frame(vpath, dcpath)
        h, w = frame.shape[:2]
        for zf, key in [(1.00, "1.00x_64.5deg"), (0.75, "0.75x_50.2deg"), (0.60, "0.60x_40.9deg")]:
            true_hfov = 2.0 * math.degrees(
                math.atan(zf * math.tan(math.radians(true_hfov_base / 2.0)))
            )
            if zf < 1.0:
                cw, ch = round(w * zf), round(h * zf)
                x0, y0 = (w - cw) // 2, (h - ch) // 2
                crop = cv2.resize(
                    frame[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_CUBIC
                )
            else:
                crop = frame
            geo = run_geocalib_hfov(geo_sess, crop)
            b64 = encode_jpeg_b64(draw_ruler(crop))
            prompt = build_vlm_prompt(w, h, None)
            ans, ms = query_vlm(args.endpoint, args.model, b64, prompt, temperature=0.0)
            vlm_h = (
                float(ans["estimated_hfov_deg"])
                if (ans and ans.get("estimated_hfov_deg"))
                else None
            )
            # Implied speed bias from Eq. (2): -delta_hfov_rad / sin(true_hfov_rad)
            vlm_bias_pct = (
                abs(math.radians(vlm_h - true_hfov) / math.sin(math.radians(true_hfov))) * 100.0
                if vlm_h is not None
                else None
            )
            geo_bias_pct = (
                abs(
                    math.radians(geo["geocalib_hfov_deg"] - true_hfov)
                    / math.sin(math.radians(true_hfov))
                )
                * 100.0
            )
            zoom_results[key].append(
                {
                    "group": grp,
                    "video": vpath.name,
                    "true_hfov_deg": round(true_hfov, 2),
                    "vlm_hfov_deg": vlm_h,
                    "vlm_err_deg": round(abs(vlm_h - true_hfov), 2) if vlm_h is not None else None,
                    "vlm_implied_speed_bias_pct": round(vlm_bias_pct, 2)
                    if vlm_bias_pct is not None
                    else None,
                    "geocalib_hfov_deg": round(geo["geocalib_hfov_deg"], 2),
                    "geocalib_err_deg": round(abs(geo["geocalib_hfov_deg"] - true_hfov), 2),
                    "geocalib_implied_speed_bias_pct": round(geo_bias_pct, 2),
                    "vlm_perspective": ans.get("camera_perspective") if ans else None,
                }
            )
        print(f"  [Zoom] {vpath.name:30s} done", flush=True)

    # Aggregate summaries
    def _summ_stoch(lst: list[dict[str, Any]]) -> dict[str, Any]:
        h_stds = [x["hfov_std"] for x in lst if x["hfov_std"] is not None]
        w_stds = [x["width_std_cm"] for x in lst if x["width_std_cm"] is not None]
        all_h = [h for x in lst for h in x["hfovs"]]
        all_w = [w for x in lst for w in x["widths_cm"]]
        cons = [x["consistent_perspective"] for x in lst]
        return {
            "n_clips": len(lst),
            "trials_per_clip": 3,
            "temperature": 0.3,
            "within_clip_hfov_std_mean_deg": float(np.mean(h_stds)) if h_stds else None,
            "within_clip_hfov_std_max_deg": float(np.max(h_stds)) if h_stds else None,
            "overall_hfov_mean_deg": float(np.mean(all_h)) if all_h else None,
            "overall_hfov_std_deg": float(np.std(all_h)) if all_h else None,
            "within_clip_width_std_mean_cm": float(np.mean(w_stds)) if w_stds else None,
            "overall_width_mean_cm": float(np.mean(all_w)) if all_w else None,
            "perspective_agreement_pct": float(np.mean(cons) * 100.0) if cons else None,
        }

    zoom_summary = {}
    for k, lst in zoom_results.items():
        vh = [x["vlm_hfov_deg"] for x in lst if x["vlm_hfov_deg"] is not None]
        ve = [x["vlm_err_deg"] for x in lst if x["vlm_err_deg"] is not None]
        vb = [
            x["vlm_implied_speed_bias_pct"]
            for x in lst
            if x["vlm_implied_speed_bias_pct"] is not None
        ]
        gh = [x["geocalib_hfov_deg"] for x in lst]
        ge = [x["geocalib_err_deg"] for x in lst]
        gb = [x["geocalib_implied_speed_bias_pct"] for x in lst]
        zoom_summary[k] = {
            "n_clips": len(lst),
            "true_hfov_deg": lst[0]["true_hfov_deg"],
            "vlm_hfov_mean": float(np.mean(vh)) if vh else None,
            "vlm_hfov_std": float(np.std(vh)) if vh else None,
            "vlm_hfov_mae_deg": float(np.mean(ve)) if ve else None,
            "vlm_implied_speed_bias_pct": float(np.mean(vb)) if vb else None,
            "geocalib_hfov_mean": float(np.mean(gh)),
            "geocalib_hfov_std": float(np.std(gh)),
            "geocalib_hfov_mae_deg": float(np.mean(ge)),
            "geocalib_implied_speed_bias_pct": float(np.mean(gb)),
        }

    out = {
        "model": args.model,
        "stochastic_summary": {"vs13": _summ_stoch(stoch_vs), "forespeed": _summ_stoch(stoch_fs)},
        "zoom_summary": zoom_summary,
        "stochastic_details": {"vs13": stoch_vs, "forespeed": stoch_fs},
        "zoom_details": zoom_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(
        json.dumps({"stochastic": out["stochastic_summary"], "zoom": zoom_summary}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
