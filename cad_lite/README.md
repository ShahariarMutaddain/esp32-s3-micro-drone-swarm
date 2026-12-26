# Lighter Skeletonized Chassis Option (`cad_lite/`)

Drop-in **ultra-lightweight chassis options** for **both** variants — original chassis files in `models/` remain completely untouched.

## Mass Savings (Solid CAD Volume × PLA 1.24 g/cm³)
| Variant | Original Chassis | Lighter Option | Saved | Change | Interferences | Watertight STLs |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **Non-CAM (Standard)** | 16.68 g (13.45 cm³) | **8.86 g (7.15 cm³)** | **−7.82 g** | **−46.9%** | **0** (113 solids) | Yes |
| **CAM (`OV2640`)** | 16.72 g (13.48 cm³) | **8.96 g (7.23 cm³)** | **−7.75 g** | **−46.4%** | **0** (68 solids) | Yes |

*Total drone modeled AUW drops from `59.78 g -> ~51.96 g` (non-CAM) and `62.32 g -> ~54.57 g` (CAM).*

| Non-CAM Lite Chassis (Iso) | Non-CAM Lite Chassis (Top) | CAM Lite Chassis (Iso) | Full CAM Lite Assembly |
| :---: | :---: | :---: | :---: |
| ![Non-CAM Lite Iso](../images/chassis_lite_iso.png) | ![Non-CAM Lite Top](../images/chassis_lite_top.png) | ![CAM Lite Iso](../images/chassis_cam_lite_iso.png) | ![CAM Lite Assembly](../images/cam_drone_lite_iso.png) |

## Files in `cad_lite/`
| File | Description |
| --- | --- |
| `step/chassis_lite.step.zip` | Zipped CAD STEP of the lighter non-CAM chassis (drop-in replacement for standard `chassis.step`). |
| `step/chassis_cam_lite.step.zip` | Zipped CAD STEP of the lighter CAM chassis (drop-in replacement for `chassis_cam.step`). |
| `step/esp32_drone_assembly_lite.step.zip` | Full non-CAM drone assembly mounted on `chassis_lite`. |
| `step/esp32_s3_cam_drone_assembly_lite.step.zip` | Full CAM drone assembly mounted on `chassis_cam_lite`. |
| `stl_print_mm/chassis_lite_print_mm.stl` | Millimeter-scale watertight STL ready for 3D-printer slicing (non-CAM). |
| `stl_print_mm/chassis_cam_lite_print_mm.stl` | Millimeter-scale watertight STL ready for 3D-printer slicing (CAM). |
| `stl_sim_m/chassis_lite.stl` | Meter-scale watertight STL for Gazebo/ROS/MuJoCo (non-CAM). |
| `stl_sim_m/chassis_cam_lite.stl` | Meter-scale watertight STL for Gazebo/ROS/MuJoCo (CAM). |
| `build_lite_chassis.py` | Parametric build123d generator script that creates both lite options without modifying originals. |
| `lite_chassis_stats.json` | Machine-readable exact CAD volumes, PLA masses, and percent reductions. |

## What Was Lightened (While Keeping Drop-In Fit)
- **Deck thickness**: `2.5 mm -> 1.6 mm` (top surface `Z = 2.5 mm` stays fixed so all mounts match exactly)
- **Motor arms**: `6.8 mm -> 5.0 mm` wide | underside T-rib `2.8×2.2 mm -> 1.8×1.5 mm`
- **720 motor pods**: `Ø10.6 mm -> Ø9.4 mm` OD (`1.11 mm` wall around exact `Ø7.18 mm` bore)
- **Landing legs & feet**: slender tapered legs, `Ø2.4 mm` foot pads, identical `GROUND_Z`
- **Skeletonized deck pockets**: center MPU6050 window, wide front/rear bays, lateral windows, tail window, nose flank windows, and **under-BD135 cooling/airflow vents**
- **Windowed 1S LiPo brackets**: `1.15 mm` wall thickness with side window cutouts turning solid slabs into 2-post brackets

## 3D Printing Notes (FDM)
Because the lighter frame uses `1.6 mm` decks and `1.11 mm` motor-pod walls, slice with a **`0.4 mm` nozzle, 3 perimeters/walls (solid arm/pod walls), `0.16–0.20 mm` layer height**, and add minimal tree/snug supports under the floating battery cradle bottom deck edge (`Z = 0.9 mm`). Print a quick test of one pod fit against your 720 motor before printing a full fleet.
