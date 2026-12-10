# Level-1 Benchtop Metrology Linear Rail (5–70 mm/s)

This directory contains the open-source mechanical CAD files (`cad/`), ESP32 stepper firmware (`firmware/`), and processed optical telemetry CSVs (`data/`) for the Level-1 benchtop validation rig described in the manuscript.

## Mechanical Parts (`cad/`)

All parts were parametrically modeled in FreeCAD with `+0.2 mm` 3D-printing clearance tolerances and exported in `.step`, `.stl`, and `.3mf` formats:

1. **Linear Carriage (`linear_carriage.*`)**
   - Footprint: `104 × 76 × 32 mm`
   - Dual `Ø12 mm` hardened linear shafts at `70.0 mm` center-to-center spacing (`4× LM12UU` linear bearings)
   - `T8` lead-screw pass-through (`Ø11 mm`) + brass flange nut pocket (`4× M3`, `16 mm` PCD)
   - Spherical cradle (`7.5 mm` depth) for seating the `Ø185 mm` calibration sphere + `4× M4` accessory holes

2. **Calibration Sphere (`calibration_sphere_185mm.*`)**
   - Outer diameter: `Ø185.0 mm` (matches the engine's `0.185 m` physical target reference)
   - Hollow `3.5 mm` wall shell with a `40 mm` flat seating base for support-free printing and stable carriage lock

3. **Motor End Mount (`motor_end_mount.*`)**
   - Base: `120 × 85 × 10 mm`; `SK12` shaft-clamp mounting (`70.0 mm` spacing, `4× M5`)
   - Integrated vertical `NEMA 17` stepper bracket (shaft centerline `Z = 33 mm`, `Ø23 mm` pilot bore, `31 × 31 mm` `4× M3` bolt pattern)

4. **Idler End Mount (`idler_end_mount.*`)**
   - Base: `120 × 50 × 10 mm`; `SK12` clamp holes (`70.0 mm` spacing) + `608ZZ` lead-screw bearing seat (`Ø22.2 × 7.5 mm`)

## Recommended Slicer Settings

| Parameter | Carriage & End Mounts | Calibration Sphere (`185 mm`) |
| :--- | :--- | :--- |
| **Material** | PETG (recommended) or PLA | PLA or PETG |
| **Infill** | 30–35% (Gyroid / Grid) | 10–15% (Gyroid / Lightning) |
| **Perimeters / Walls** | 4 walls | 2–3 walls |
| **Layer Height** | 0.20 mm | 0.20–0.28 mm |
| **Supports** | Optional (Tree Support) | None (flat base) |

## ESP32 Firmware (`firmware/`)

Built with PlatformIO (`Arduino` framework + `AccelStepper` driving a `TMC2208` microstepping driver at `400 steps/mm`):
- Validated linear operating band: **5.0–70.0 mm/s** (`452.4 ± 0.13 mm`, `0.028%` relative SD stroke repeatability across `20–70 mm/s`).
- Documented hardware timer ceiling: above `80 mm/s`, open-loop `AccelStepper` tick rates saturate at `73.26 ± 0.62 mm/s` (explicitly excluded from linearity evaluation and documented in Fig. 3a of the manuscript).

```bash
cd firmware
pio run -t upload
pio device monitor -b 115200
```

## Processed Level-1 Telemetry Data (`data/`)

To support direct reproducibility of Level-1 benchtop metrology without redistributing raw multi-gigabyte video captures, `data/` provides 30 processed optical-telemetry passes:
- `data/passes/black_bg_20_70mms/` (14 matte-black linear passes covering `20–70 mm/s`)
- `data/passes/slow_5_7mms/` (2 ultra-low-speed passes covering `5.0–7.5 mm/s`)
- `data/passes/wood_bg_holdout_20_70mms/` (14 held-out natural-wood background passes covering `20–70 mm/s`)
- `data/rig_audit_summary.json` (CAD-plateau, stroke-repeatability, and `80–120 mm/s` saturation audit summary)
