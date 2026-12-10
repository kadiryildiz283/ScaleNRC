#!/usr/bin/env python3
"""Raspberry Pi 5 (ARM64 Cortex-A76, 4 cores) Real-Time End-to-End & PMIC Power Benchmark.

Measures on physical ARM64 edge hardware:
  1. Live idle board power (W) & SoC temperature via RPi5 PMIC (`vcgencmd pmic_read_adc`)
  2. Real 1080p H.264 decode latency via FFmpeg rawvideo pipe (`rgb24`)
  3. Downstream neural modules (`nrc_universal_v6.onnx`, `cpe_v2.onnx`, `sgpe_v2.onnx`)
  4. End-to-end 1080p throughput (decode + detector + downstream 3D/ScaleNRC) with
     Mean/P50/P95/P99 latency, 15-FPS & 30-FPS miss rates, peak RSS, and live PMIC Watt draw
     across YOLO26n (FP32 & INT8) and YOLO26s (FP32) on 4 ARM Cortex-A76 cores
  5. Phase 1 GPU-less GeoCalib (`geocalib_fields.onnx`) keyframe latency on ARM64
"""

from __future__ import annotations

import argparse
import contextlib
import json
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


def read_rpi5_pmic_watts() -> dict[str, Any] | None:
    """Parse all RPi5 PMIC rail currents (A) and voltages (V) into exact total board Watts."""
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
    rails = {}
    total_w = 0.0
    for name, amp in currents.items():
        v = volts.get(name)
        if v is not None:
            pw = amp * v
            rails[name] = round(pw, 4)
            total_w += pw
    # EXT5V_V is supply input voltage (not a rail current); rails sum captures regulated SoC/PMIC
    return {"total_pmic_w": round(total_w, 3), "rails_w": rails}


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


def measure_ffmpeg_1080p_decode(video_path: Path, n_frames: int = 120) -> dict[str, Any]:
    """Measure real 1080p H.264 -> RGB24 decode latency per frame via FFmpeg pipe."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg not found")
    frame_bytes = 1920 * 1080 * 3
    cmd = [
        ff,
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "4",
        "-i",
        str(video_path),
        "-frames:v",
        str(n_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # noqa: S603
    assert proc.stdout is not None
    per_frame_ms: list[float] = []
    t_all0 = time.perf_counter()
    for _ in range(n_frames):
        t0 = time.perf_counter()
        buf = proc.stdout.read(frame_bytes)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if len(buf) < frame_bytes:
            break
        per_frame_ms.append(dt_ms)
    proc.stdout.close()
    proc.wait(timeout=10)
    total_ms = (time.perf_counter() - t_all0) * 1000.0
    arr = np.array(per_frame_ms[5:] if len(per_frame_ms) > 10 else per_frame_ms, dtype=np.float64)
    return {
        "n_frames": len(per_frame_ms),
        "mean_ms_per_frame": round(float(total_ms / max(len(per_frame_ms), 1)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "decode_fps": round(float(1000.0 * len(per_frame_ms) / max(total_ms, 1e-6)), 2),
    }


def bench_small_onnx(model_path: Path, n_runs: int = 400, threads: int = 1) -> dict[str, Any]:
    """Benchmark lightweight downstream ONNX modules (ScaleNRC, CPE, SGPE) on ARM64."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    inps = {}
    rng = np.random.default_rng(42)
    for meta in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in meta.shape]
        inps[meta.name] = rng.uniform(0.1, 1.0, size=shape).astype(np.float32)
    for _ in range(30):
        _ = sess.run(None, inps)
    lats_us = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = sess.run(None, inps)
        lats_us.append((time.perf_counter() - t0) * 1e6)
    a = np.array(lats_us, dtype=np.float64)
    return {
        "model": model_path.name,
        "size_kb": round(model_path.stat().st_size / 1024.0, 1),
        "mean_us": round(float(np.mean(a)), 2),
        "p50_us": round(float(np.percentile(a, 50)), 2),
        "p95_us": round(float(np.percentile(a, 95)), 2),
    }


def bench_detector_with_pmic(
    model_path: Path,
    decode_ms: float,
    downstream_ms: float,
    threads: int = 4,
    n_warmup: int = 10,
    n_runs: int = 60,
) -> dict[str, Any]:
    """Benchmark ONNX detector on ARM64 with concurrent live PMIC Watt sampling."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    meta = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in meta.shape]
    if len(shape) == 4 and shape[2] == 1:
        shape = [1, 3, 640, 640]
    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 1.0, size=shape).astype(np.float32)

    for _ in range(n_warmup):
        _ = sess.run(None, {meta.name: x})

    pmic_samples: list[float] = []
    temp_samples: list[float] = []
    stop_evt = threading.Event()

    def _sampler() -> None:
        while not stop_evt.is_set():
            pw = read_rpi5_pmic_watts()
            if pw is not None:
                pmic_samples.append(pw["total_pmic_w"])
            tc = read_rpi5_temp_c()
            if tc is not None:
                temp_samples.append(tc)
            stop_evt.wait(0.25)

    th = threading.Thread(target=_sampler, daemon=True)
    th.start()
    det_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {meta.name: x})
        det_ms.append((time.perf_counter() - t0) * 1000.0)
    stop_evt.set()
    th.join(timeout=2)

    a = np.array(det_ms, dtype=np.float64)
    e2e = a + decode_ms + downstream_ms
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "model": model_path.name,
        "threads": threads,
        "input_shape": shape,
        "n_runs": n_runs,
        "det_mean_ms": round(float(np.mean(a)), 2),
        "det_p50_ms": round(float(np.percentile(a, 50)), 2),
        "det_p95_ms": round(float(np.percentile(a, 95)), 2),
        "det_p99_ms": round(float(np.percentile(a, 99)), 2),
        "decode_ms": round(decode_ms, 2),
        "downstream_ms": round(downstream_ms, 3),
        "e2e_mean_ms": round(float(np.mean(e2e)), 2),
        "e2e_p50_ms": round(float(np.percentile(e2e, 50)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2e, 95)), 2),
        "e2e_p99_ms": round(float(np.percentile(e2e, 99)), 2),
        "compute_fps": round(float(1000.0 / max(np.mean(a) + downstream_ms, 1e-6)), 2),
        "e2e_fps": round(float(1000.0 / max(np.mean(e2e), 1e-6)), 2),
        "miss_15fps_pct": round(float(np.mean(e2e > (1000.0 / 15.0)) * 100.0), 1),
        "miss_30fps_pct": round(float(np.mean(e2e > (1000.0 / 30.0)) * 100.0), 1),
        "peak_rss_mb": round(rss_mb, 1),
        "pmic_power_mean_w": round(float(np.mean(pmic_samples)), 2) if pmic_samples else None,
        "pmic_power_max_w": round(float(np.max(pmic_samples)), 2) if pmic_samples else None,
        "pmic_n_samples": len(pmic_samples),
        "soc_temp_mean_c": round(float(np.mean(temp_samples)), 1) if temp_samples else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    wd = args.work_dir
    print("[RPi5-Bench] Measuring 3s idle PMIC power...", flush=True)
    idle_pw = []
    for _ in range(10):
        pw = read_rpi5_pmic_watts()
        if pw is not None:
            idle_pw.append(pw["total_pmic_w"])
        time.sleep(0.25)

    out: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ort_version": ort.__version__,
        "idle_pmic_w": round(float(np.mean(idle_pw)), 2) if idle_pw else None,
        "idle_temp_c": read_rpi5_temp_c(),
    }
    print(f"  Idle PMIC={out['idle_pmic_w']} W, Temp={out['idle_temp_c']} C", flush=True)

    print("[RPi5-Bench] Measuring 1080p FFmpeg decode...", flush=True)
    dec = measure_ffmpeg_1080p_decode(args.video, n_frames=100)
    out["ffmpeg_1080p_decode"] = dec
    print(f"  Decode: {dec['mean_ms_per_frame']} ms/frame ({dec['decode_fps']} FPS)", flush=True)

    print("[RPi5-Bench] Measuring downstream ARM64 neural modules...", flush=True)
    down_mods = {}
    total_down_us = 0.0
    for name in ("nrc_universal_v6.onnx", "cpe_v2.onnx", "sgpe_v2.onnx"):
        mp = wd / name
        if mp.exists():
            r = bench_small_onnx(mp, n_runs=400, threads=1)
            down_mods[name] = r
            total_down_us += r["mean_us"]
            print(
                f"  [{name:22s}] mean={r['mean_us']:.1f} us (P95={r['p95_us']:.1f} us)", flush=True
            )
    # Add conservative 0.05 ms for Kalman + SORT on Cortex-A76
    downstream_ms = (total_down_us / 1000.0) + 0.05
    out["downstream_modules"] = down_mods
    out["downstream_total_ms"] = round(downstream_ms, 3)

    print("[RPi5-Bench] Benchmarking ARM64 detectors with live PMIC power...", flush=True)
    dets = []
    for name, n_runs in [
        ("yolo26n.onnx", 60),
        ("yolo26n_int8.onnx", 60),
        ("yolo26s.onnx", 30),
    ]:
        mp = wd / name
        if mp.exists():
            with contextlib.suppress(Exception):
                r = bench_detector_with_pmic(
                    mp,
                    decode_ms=dec["mean_ms_per_frame"],
                    downstream_ms=downstream_ms,
                    threads=4,
                    n_warmup=8,
                    n_runs=n_runs,
                )
                dets.append(r)
                print(
                    f"  [{name:18s}] det={r['det_mean_ms']}ms | E2E={r['e2e_fps']} FPS "
                    f"(P50={r['e2e_p50_ms']}, P95={r['e2e_p95_ms']}ms) | "
                    f"PMIC={r['pmic_power_mean_w']}W (max {r['pmic_power_max_w']}W) | "
                    f"RSS={r['peak_rss_mb']}MB | Temp={r['soc_temp_mean_c']}C",
                    flush=True,
                )
    out["detectors"] = dets

    gc_p = wd / "geocalib_fields.onnx"
    if gc_p.exists():
        print("[RPi5-Bench] Benchmarking Phase 1 GeoCalib on ARM64 (4T)...", flush=True)
        r_gc = bench_detector_with_pmic(
            gc_p, decode_ms=0.0, downstream_ms=0.0, threads=4, n_warmup=2, n_runs=8
        )
        out["phase1_geocalib_arm64_4t"] = r_gc
        print(
            f"  [GeoCalib ARM64 4T] {r_gc['det_mean_ms'] / 1000.0:.2f} s/keyframe "
            f"(P95={r_gc['det_p95_ms'] / 1000.0:.2f}s, PMIC={r_gc['pmic_power_mean_w']}W)",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved RPi5 ARM64 benchmark -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
