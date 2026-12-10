# Pre-Trained ONNX Models Manifest

All compact core models (`< 0.9 MB` combined) are tracked directly in Git under `rust_engine/models/active/` so the pure-Rust `tract-onnx` kinematics and residual calibration engine runs out of the box without Python or GPU dependencies.

## Included Models (Tracked in Git under `rust_engine/models/active/`)

| Relative Path | Role | Size | Runtime Latency (CPU / RPi5) |
| :--- | :--- | :---: | :---: |
| `active/nrc/nrc_universal_v6.onnx` | **ScaleNRC** ($d=128$, 3-block Pre-LN ResMLP, 24 invariants) | 460.5 KB | 14.0 µs (x86) / 192.1 µs (ARM64) |
| `active/nrc/nrc_micro_v6.onnx` | **Log-Micro-ResMLP** ($d=32$, 2-block compact Pareto variant) | 45.3 KB | < 5 µs (x86) |
| `active/cpe/cpe_v2.onnx` | Heteroscedastic **Contact-Point Estimator** (12-D descriptor) | 303.6 KB | 67.7 µs (ARM64) |
| `active/cpe/cpe_micro_v2.onnx` | Compact Contact-Point Estimator | 16.5 KB | — |
| `active/sgpe/sgpe_v1.onnx` | **SGPE** Stage-1 frame quality scorer (14 features) | 36.3 KB | — |
| `active/sgpe/sgpe_v2.onnx` | **SGPE** Stage-2 horizon pitch refiner (7 summaries) | 14.3 KB | 33.6 µs (ARM64) |

## External Vision Backbones (Download / Export Locally)

To keep the repository lightweight and fast to clone, large upstream vision backbones are **not** committed to Git. Place them in `rust_engine/models/active/vision/` before running end-to-end video inference:

1. **YOLO26n / YOLO26s** (`yolo26n.onnx` ~9.6 MB, `yolo26s.onnx` ~37 MB):
   Export from Ultralytics (`ultralytics >= 8.4`):
   ```bash
   yolo export model=yolo26n.pt format=onnx opset=17 imgsz=640 simplify=True
   yolo export model=yolo26s.pt format=onnx opset=17 imgsz=640 simplify=True
   ```
2. **GeoCalib Perspective Fields** (`geocalib_fields.onnx` ~113 MB, optional Phase-1 GPU-less orientation/focal solver):
   Export from the official [GeoCalib](https://github.com/cvg/GeoCalib) repository (Veicht et al., ECCV 2024) at `640×640` / `320×576` ONNX opset 17.
3. **Optional Phase-1 Local VLM** (off-loop $t=0$ camera bootstrap only; zero calls during Phase-2 real-time execution):
   Serve `Qwen/Qwen3.8-27B` or `Qwen/Qwen4-35B-A3B` locally via Ollama or vLLM and point `rust_engine/src/helper/config.json` to your local endpoint (`http://127.0.0.1:11434`).
