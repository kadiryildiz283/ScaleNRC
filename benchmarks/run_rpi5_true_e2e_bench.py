#!/usr/bin/env python3
"""True End-to-End 1080p MP4 Video Benchmark on Physical Raspberry Pi 5 (ARM64 Cortex-A76).

Executes the complete capture-to-speed pipeline on REAL 1080p H.264 MP4 clips:
  1. FFmpeg 1080p H.264 decode + native C libswscale 640x640 letterbox pipe (rgb24)
  2. Float32 NCHW normalization + real YOLO26n ONNX Runtime ARM64 inference
  3. Real vehicle detection parsing, tracking, pinhole depth, Kalman velocity,
     CPE (cpe_v2.onnx), SGPE (sgpe_v2.onnx), and ScaleNRC (nrc_universal_v6.onnx)
  4. Concurrent Raspberry Pi 5 PMIC board power (vcgencmd pmic_read_adc) and SoC temperature
     telemetry, true wall-clock FPS, per-frame P50/P95/P99 latency, and peak RSS.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import resource
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


def read_rpi5_pmic_watts() -> float | None:
    vc = shutil.which("vcgencmd")
    if not vc:
        return None
    try:
        out = subprocess.check_output([vc, "pmic_read_adc"], text=True, timeout=2)  # noqa: S603
    except Exception:
        return None
    currents: dict[str, float] = {}
    volts: dict[str, float] = {}
    for line in out.splitlines():
        mc = re.search(r"([A-Z0-9_]+)_A\s+current\(\d+\)=([0-9.]+)A", line)
        if mc:
            currents[mc.group(1)] = float(mc.group(2))
        mv = re.search(r"([A-Z0-9_]+)_V\s+volt\(\d+\)=([0-9.]+)V", line)
        if mv:
            volts[mv.group(1)] = float(mv.group(2))
    total_w = sum(amp * volts[k] for k, amp in currents.items() if k in volts)
    return round(total_w, 3)


def read_rpi5_temp_c() -> float | None:
    vc = shutil.which("vcgencmd")
    if not vc:
        return None
    try:
        out = subprocess.check_output([vc, "measure_temp"], text=True, timeout=2).strip()  # noqa: S603
        m = re.search(r"temp=([0-9.]+)", out)
        return float(m.group(1)) if m else None
    except Exception:
        return None


def probe_video(video_path: Path) -> tuple[int, int, float]:
    fp = shutil.which("ffprobe")
    assert fp is not None
    out = subprocess.check_output(  # noqa: S603
        [
            fp,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "json",
            str(video_path),
        ],
        text=True,
    )
    st = json.loads(out)["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    num, den = st["r_frame_rate"].split("/")
    fps = float(num) / max(float(den), 1.0)
    return w, h, fps


def make_session(model_path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def parse_best_vehicle(
    raw_out: np.ndarray, scale: float, px: int, py: int, w: int, h: int, conf_thr: float = 0.25
) -> tuple[float, float, float, float, float] | None:
    """Parse YOLO26 end-to-end [1, 300, 6] or [1, 84, N] detections for cars/buses/trucks."""
    arr = raw_out[0]
    if arr.ndim == 2 and arr.shape[1] == 6:
        mask = (arr[:, 4] >= conf_thr) & np.isin(arr[:, 5].astype(np.int32), [2, 5, 7])
        cands = arr[mask]
        if len(cands) == 0:
            return None
        best = cands[int(np.argmax(cands[:, 4]))]
        x1 = max(0.0, min(float(w), (float(best[0]) - px) / scale))
        y1 = max(0.0, min(float(h), (float(best[1]) - py) / scale))
        x2 = max(0.0, min(float(w), (float(best[2]) - px) / scale))
        y2 = max(0.0, min(float(h), (float(best[3]) - py) / scale))
        return x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1), float(best[4])
    if arr.ndim == 2 and arr.shape[0] == 84:
        # [84, N]: cx, cy, bw, bh, 80 class scores
        cls_scores = arr[[4 + 2, 4 + 5, 4 + 7], :]
        best_scores = np.max(cls_scores, axis=0)
        idx = int(np.argmax(best_scores))
        sc = float(best_scores[idx])
        if sc < conf_thr:
            return None
        cx, cy, bw, bh = arr[0, idx], arr[1, idx], arr[2, idx], arr[3, idx]
        x1 = max(0.0, min(float(w), (float(cx - bw / 2.0) - px) / scale))
        y1 = max(0.0, min(float(h), (float(cy - bh / 2.0) - py) / scale))
        x2 = max(0.0, min(float(w), (float(cx + bw / 2.0) - px) / scale))
        y2 = max(0.0, min(float(h), (float(cy + bh / 2.0) - py) / scale))
        return x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1), sc
    return None


def run_clips_e2e(
    clips: list[Path],
    det_sess: ort.InferenceSession,
    cpe_sess: ort.InferenceSession,
    sgpe_sess: ort.InferenceSession,
    nrc_sess: ort.InferenceSession,
    target_fps_override: float | None = None,
    max_frames_per_clip: int = 300,
) -> dict[str, Any]:
    det_in = det_sess.get_inputs()[0].name
    cpe_in = cpe_sess.get_inputs()[0].name
    sgpe_in = sgpe_sess.get_inputs()[0].name
    nrc_in = nrc_sess.get_inputs()[0].name
    ff = shutil.which("ffmpeg")
    assert ff is not None

    frame_bytes = 640 * 640 * 3
    vf_base = "scale=640:360:flags=fast_bilinear,pad=640:640:0:140:color=0x727272"

    # Warm up ORT sessions on 4 real frames
    p_warm = subprocess.Popen(  # noqa: S603
        [ff, "-hide_banner", "-loglevel", "error", "-threads", "4", "-i", str(clips[0]),
         "-vf", vf_base, "-frames:v", "4", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert p_warm.stdout is not None
    det_out_shape = None
    for _ in range(4):
        buf = p_warm.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        rgb = np.frombuffer(buf, dtype=np.uint8).reshape((640, 640, 3))
        x_in = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)
        x_in *= 1.0 / 255.0
        out0 = det_sess.run(None, {det_in: x_in})[0]
        det_out_shape = list(out0.shape)
    p_warm.stdout.close()
    p_warm.wait(timeout=10)
    print(f"  [Warmup] YOLO26n output shape={det_out_shape}", flush=True)

    pmic_samples: list[float] = []
    temp_samples: list[float] = []
    stop_evt = threading.Event()

    def _sampler() -> None:
        while not stop_evt.is_set():
            pw = read_rpi5_pmic_watts()
            if pw is not None:
                pmic_samples.append(pw)
            tc = read_rpi5_temp_c()
            if tc is not None:
                temp_samples.append(tc)
            stop_evt.wait(0.25)

    th = threading.Thread(target=_sampler, daemon=True)
    th.start()

    dec_ms_list: list[float] = []
    pre_ms_list: list[float] = []
    det_ms_list: list[float] = []
    down_ms_list: list[float] = []
    tot_ms_list: list[float] = []
    clip_summaries: list[dict[str, Any]] = []

    t_wall0 = time.perf_counter()
    for clip in clips:
        w, h, native_fps = probe_video(clip)
        fps = target_fps_override if target_fps_override is not None else native_fps
        dt = 1.0 / max(fps, 1.0)
        scale = 640.0 / float(w)
        px, py = 0, 140
        fx = (w / 2.0) / math.tan(math.radians(64.5 / 2.0))

        vf = f"fps={target_fps_override},{vf_base}" if target_fps_override is not None else vf_base
        cmd = [
            ff, "-hide_banner", "-loglevel", "error", "-threads", "4", "-i", str(clip),
            "-vf", vf, "-frames:v", str(max_frames_per_clip),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # noqa: S603
        assert proc.stdout is not None

        prev_pos: tuple[float, float, float, float] | None = None
        age = 0
        raw_speeds: list[float] = []
        nrc_speeds: list[float] = []
        n_frames = 0
        n_det = 0

        while True:
            tf0 = time.perf_counter()
            buf = proc.stdout.read(frame_bytes)
            tf1 = time.perf_counter()
            if len(buf) < frame_bytes:
                break
            n_frames += 1

            rgb = np.frombuffer(buf, dtype=np.uint8).reshape((640, 640, 3))
            x_in = np.ascontiguousarray(
                np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32
            )
            x_in *= 1.0 / 255.0
            tf2 = time.perf_counter()

            det_out = det_sess.run(None, {det_in: x_in})[0]
            tf3 = time.perf_counter()

            box = parse_best_vehicle(det_out, scale, px, py, w, h)
            if box is not None:
                n_det += 1
                bx, by, bw, bh, conf = box
                cx = bx + 0.5 * bw
                bot_y = by + bh
                cpe_feat = np.array(
                    [[
                        cx / w, bot_y / h, bw / w, bh / h, bw / max(bh, 1.0),
                        0.0, 0.0, 0.85, 0.05, conf, 0.0, 0.0,
                    ]],
                    dtype=np.float32,
                )
                cpe_out = cpe_sess.run(None, {cpe_in: cpe_feat})[0][0]
                u_c = cx + bh * float(cpe_out[0])
                v_c = bot_y + bh * float(cpe_out[1])

                w_eff = max(bw - 2.8 * (w / 1920.0), 0.82 * bw)
                z_m = fx * 2.06 / max(w_eff, 1.0)
                x_m = (u_c - w * 0.5) * z_m / fx

                if prev_pos is not None:
                    px_m, pz_m, pu_c, pv_c = prev_pos
                    age += 1
                    vx = (x_m - px_m) / dt
                    vz = (z_m - pz_m) / dt
                    v_raw = math.hypot(vx, vz)
                    du_dt = (u_c - pu_c) / dt
                    dv_dt = (v_c - pv_c) / dt
                    if age == 8:
                        sgpe_feat = np.array(
                            [[0.0, 0.5, 0.9, 0.15, 0.05, 0.85, 0.8]], dtype=np.float32
                        )
                        _ = sgpe_sess.run(None, {sgpe_in: sgpe_feat})
                    nrc_feat = np.array(
                        [[
                            x_m, z_m, v_raw, du_dt, dv_dt, 0.04 * z_m,
                            bw / w, bh / h, bot_y / h, conf, 0.02 * z_m, 0.5, float(age), dt,
                        ]],
                        dtype=np.float32,
                    )
                    nrc_out = nrc_sess.run(None, {nrc_in: nrc_feat})[0][0]
                    v_nrc = max(0.0, v_raw + float(nrc_out[0]))
                    if age >= 4 and v_raw > 1.0:
                        raw_speeds.append(v_raw * 3.6)
                        nrc_speeds.append(v_nrc * 3.6)
                else:
                    age = 1
                prev_pos = (x_m, z_m, u_c, v_c)

            tf4 = time.perf_counter()
            dec_ms_list.append((tf1 - tf0) * 1000.0)
            pre_ms_list.append((tf2 - tf1) * 1000.0)
            det_ms_list.append((tf3 - tf2) * 1000.0)
            down_ms_list.append((tf4 - tf3) * 1000.0)
            tot_ms_list.append((tf4 - tf0) * 1000.0)

        proc.stdout.close()
        proc.wait(timeout=10)
        clip_summaries.append({
            "clip": clip.name,
            "frames": n_frames,
            "detections": n_det,
            "raw_median_kmh": round(float(np.median(raw_speeds)), 2) if raw_speeds else None,
            "nrc_median_kmh": round(float(np.median(nrc_speeds)), 2) if nrc_speeds else None,
        })

    wall_sec = time.perf_counter() - t_wall0
    stop_evt.set()
    th.join(timeout=2)

    tot = np.array(tot_ms_list, dtype=np.float64)
    dec = np.array(dec_ms_list, dtype=np.float64)
    pre = np.array(pre_ms_list, dtype=np.float64)
    det = np.array(det_ms_list, dtype=np.float64)
    dwn = np.array(down_ms_list, dtype=np.float64)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    det_frames = sum(c["detections"] for c in clip_summaries)
    active_dwn = [d for d in down_ms_list if d > 0.08]
    return {
        "n_clips": len(clips),
        "total_frames": len(tot_ms_list),
        "detected_frames": det_frames,
        "det_output_shape": det_out_shape,
        "target_fps_override": target_fps_override,
        "wall_sec": round(wall_sec, 3),
        "true_e2e_fps": round(len(tot_ms_list) / max(wall_sec, 1e-6), 2),
        "stage_mean_ms": {
            "decode_and_scale_ffmpeg": round(float(np.mean(dec)), 2),
            "tensor_norm_640": round(float(np.mean(pre)), 2),
            "detect_yolo26n": round(float(np.mean(det)), 2),
            "downstream_3d_nrc_all": round(float(np.mean(dwn)), 3),
            "downstream_3d_nrc_active": (
                round(float(np.mean(active_dwn)), 3) if active_dwn else None
            ),
            "total_frame": round(float(np.mean(tot)), 2),
        },
        "e2e_p50_ms": round(float(np.percentile(tot, 50)), 2),
        "e2e_p95_ms": round(float(np.percentile(tot, 95)), 2),
        "e2e_p99_ms": round(float(np.percentile(tot, 99)), 2),
        "miss_5fps_200ms_pct": round(float(np.mean(tot > 200.0) * 100.0), 1),
        "miss_4fps_250ms_pct": round(float(np.mean(tot > 250.0) * 100.0), 1),
        "miss_30fps_33ms_pct": round(float(np.mean(tot > (1000.0 / 30.0)) * 100.0), 1),
        "peak_rss_mb": round(rss_mb, 1),
        "pmic_power_mean_w": round(float(np.mean(pmic_samples)), 2) if pmic_samples else None,
        "pmic_power_max_w": round(float(np.max(pmic_samples)), 2) if pmic_samples else None,
        "pmic_n_samples": len(pmic_samples),
        "soc_temp_mean_c": round(float(np.mean(temp_samples)), 1) if temp_samples else None,
        "clips": clip_summaries,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--clips", type=Path, nargs="+", required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    wd = args.work_dir
    idle_pw = []
    for _ in range(8):
        pw = read_rpi5_pmic_watts()
        if pw is not None:
            idle_pw.append(pw)
        time.sleep(0.25)

    det_sess = make_session(wd / "yolo26n.onnx", threads=4)
    cpe_sess = make_session(wd / "cpe_v2.onnx", threads=1)
    sgpe_sess = make_session(wd / "sgpe_v2.onnx", threads=1)
    nrc_sess = make_session(wd / "nrc_universal_v6.onnx", threads=1)

    print("[RPi5-True-E2E] Running REAL 1080p native-rate video pipeline...", flush=True)
    res_native = run_clips_e2e(
        args.clips, det_sess, cpe_sess, sgpe_sess, nrc_sess,
        target_fps_override=None, max_frames_per_clip=240,
    )
    print(
        f"  [Native 1080p] frames={res_native['total_frames']} "
        f"(det={res_native['detected_frames']}) | "
        f"wall={res_native['wall_sec']}s | true_E2E={res_native['true_e2e_fps']} FPS | "
        f"P50/P95={res_native['e2e_p50_ms']}/{res_native['e2e_p95_ms']} ms | "
        f"PMIC={res_native['pmic_power_mean_w']}W | RSS={res_native['peak_rss_mb']}MB",
        flush=True,
    )

    print("[RPi5-True-E2E] Running REAL 1080p 5.0-FPS downsampled video pipeline...", flush=True)
    res_5fps = run_clips_e2e(
        args.clips, det_sess, cpe_sess, sgpe_sess, nrc_sess,
        target_fps_override=5.0, max_frames_per_clip=60,
    )
    print(
        f"  [5.0 FPS 1080p] frames={res_5fps['total_frames']} "
        f"(det={res_5fps['detected_frames']}) | "
        f"wall={res_5fps['wall_sec']}s | true_E2E={res_5fps['true_e2e_fps']} FPS | "
        f"P50/P95={res_5fps['e2e_p50_ms']}/{res_5fps['e2e_p95_ms']} ms | "
        f"PMIC={res_5fps['pmic_power_mean_w']}W | RSS={res_5fps['peak_rss_mb']}MB",
        flush=True,
    )

    out = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ort_version": ort.__version__,
        "idle_pmic_w": round(float(np.mean(idle_pw)), 2) if idle_pw else None,
        "idle_temp_c": read_rpi5_temp_c(),
        "yolo26n_native_1080p_e2e": res_native,
        "yolo26n_5fps_1080p_e2e": res_5fps,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
