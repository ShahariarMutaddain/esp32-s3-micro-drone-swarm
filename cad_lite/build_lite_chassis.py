#!/usr/bin/env python3
"""
Build TRUE ultra-lightweight skeletonized chassis options for BOTH variants
(preserving the original chassis.step / chassis_cam.step completely untouched!):

  - Standard (non-CAM) lite:
      step/chassis_lite.step, meshes/chassis_lite.stl, step/esp32_drone_assembly_lite.step
  - CAM (OV2640) lite:
      step/chassis_cam_lite.step, meshes/chassis_cam_lite.stl, step/esp32_s3_cam_drone_assembly_lite.step

Weight-reduction strategy (keeps EVERY component mount datum identical so all parts fit drop-in!):
  - Deck thickness: 2.5 mm -> 1.6 mm (top surface Z=2.5 mm stays FIXED; bottom lifts to Z=0.9 mm!)
  - Arm width: 6.8 mm -> 5.0 mm | underside rib: 2.8x2.2 mm -> 1.8x1.5 mm
  - 720 motor pod OD: 10.6 mm -> 9.4 mm (1.11 mm wall around Ø7.18 mm bore — crisp 2-3 perimeters!)
  - Slimmed tapered landing legs + 2.4 mm foot pads (exact GROUND_Z preserved!)
  - Skeletonized spine deck windows (center MPU window, lateral windows, wide front/rear bays,
    tail window, nose flank windows, under-BD135 airflow cooling vents!)
  - Windowed 1S LiPo cradle walls (1.1 mm thick 2-post brackets, exact retention lips preserved!)
"""

import json
import math
import sys
from pathlib import Path

from build123d import (
    Axis,
    BuildPart,
    BuildSketch,
    Circle,
    Color,
    Compound,
    Locations,
    Mode,
    Plane,
    Polygon,
    Pos,
    Rectangle,
    RectangleRounded,
    Shape,
    export_step,
    export_stl,
    extrude,
    loft,
)

BASE_DIR = Path("/home/adam/workspace/esp32_s3_drone")
sys.path.insert(0, str(BASE_DIR))

import build_drone as bd
import build_cam_drone as bcd

STEP_DIR = BASE_DIR / "step"
MESH_DIR = BASE_DIR / "meshes"
PLA_G_PER_CM3 = 1.24

# Lite structural parameters (all component top datums match originals EXACTLY!)
LITE_DECK_TOP = bd.DECK_TOP          # 2.5 mm (UNCHANGED so BD135, MPU6050, towers sit at exact Z!)
LITE_DECK_T = 1.6                    # Down from 2.5 mm (-36% deck thickness!)
LITE_DECK_Z0 = LITE_DECK_TOP - LITE_DECK_T  # 0.9 mm
LITE_ARM_W = 5.0                     # Down from 6.8 mm
LITE_RIB_W = 1.8                     # Down from 2.8 mm
LITE_RIB_H = 1.5                     # Down from 2.2 mm
LITE_POD_OD = 9.4                    # Down from 10.6 mm (1.11 mm wall around Ø7.18 mm!)
LITE_BAT_WALL_T = 1.15               # Down from 1.5 mm


def build_skeleton_chassis(is_cam: bool = False) -> Shape:
    spine_w = 30.8 if is_cam else bd.SPINE_W

    with BuildPart() as p:
        # --- 1. Thin rounded spine deck (top Z=2.5 mm fixed) ---
        with BuildSketch(Plane.XY.offset(LITE_DECK_Z0)):
            RectangleRounded(bd.SPINE_L, spine_w, radius=4.0)
        extrude(amount=LITE_DECK_T)

        # --- 2. Slim bare-BD135 TO-126 wing shelves ---
        for ch, (mx, my) in bd.MOSFET_POSITIONS.items():
            inner_y = 12.5 if is_cam else 12.0
            with BuildSketch(Plane.XY.offset(LITE_DECK_Z0)):
                shelf_y_center = (math.copysign(inner_y, my) + math.copysign(24.6, my)) / 2.0
                shelf_h = abs(24.6 - inner_y)
                with Locations((mx, shelf_y_center)):
                    RectangleRounded(bd.MOS_L + 2.6, shelf_h, radius=2.0)
            extrude(amount=LITE_DECK_T)

        # --- 3. Slim X-arms + slender underside T-ribs ---
        for key, (mx, my, _spin) in bd.MOTOR_POSITIONS.items():
            sx = math.copysign(22.0, mx)
            sy = math.copysign(10.5, my)
            dx, dy = mx - sx, my - sy
            length = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(dy, dx))
            with BuildSketch(Plane.XY.offset(LITE_DECK_Z0)):
                with Locations(((sx + mx) / 2.0, (sy + my) / 2.0)):
                    RectangleRounded(length + LITE_ARM_W * 0.35, LITE_ARM_W, radius=LITE_ARM_W * 0.35, rotation=ang)
            extrude(amount=LITE_DECK_T)

            t_start = 0.16
            rx1 = sx + (mx - sx) * t_start
            ry1 = sy + (my - sy) * t_start
            rlen = math.hypot(mx - rx1, my - ry1)
            with BuildSketch(Plane.XY.offset(LITE_DECK_Z0 - LITE_RIB_H)):
                with Locations(((rx1 + mx) / 2.0, (ry1 + my) / 2.0)):
                    RectangleRounded(rlen, LITE_RIB_W, radius=LITE_RIB_W * 0.4, rotation=ang)
            extrude(amount=LITE_RIB_H + 0.08)

        # --- 4. Slender diagonal bridge ribs (BD135 shelf -> arm root) ---
        for ch, (mx, my) in bd.MOSFET_POSITIONS.items():
            p1 = (math.copysign(17.6, mx), math.copysign(22.8, my))
            p2 = (math.copysign(26.2, mx), math.copysign(18.0, my))
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            with BuildSketch(Plane.XY.offset(LITE_DECK_Z0)):
                with Locations(((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)):
                    RectangleRounded(math.hypot(dx, dy) + 1.2, 2.2, radius=0.9,
                                     rotation=math.degrees(math.atan2(dy, dx)))
            extrude(amount=LITE_DECK_T)

        # --- 5. Slimmer Ø9.4 mm 720 motor pods (exact bore height!) ---
        for key, (mx, my, _spin) in bd.MOTOR_POSITIONS.items():
            with BuildSketch(Plane.XY.offset(bd.POD_Z_BOT)):
                with Locations((mx, my)):
                    Circle(LITE_POD_OD / 2.0)
            extrude(amount=bd.POD_Z_TOP - bd.POD_Z_BOT)

        # --- 6. Slimmed tapered landing legs & foot pads (exact GROUND_Z!) ---
        for key, (mx, my, _spin) in bd.MOTOR_POSITIONS.items():
            rad_out = math.atan2(my, mx)
            leg_ang = rad_out + (math.radians(38) if mx * my > 0 else math.radians(-38))
            top_x = mx + math.cos(leg_ang) * (LITE_POD_OD / 2.0 - 0.55)
            top_y = my + math.sin(leg_ang) * (LITE_POD_OD / 2.0 - 0.55)
            bot_x = mx + math.cos(leg_ang) * (LITE_POD_OD / 2.0 + 1.6)
            bot_y = my + math.sin(leg_ang) * (LITE_POD_OD / 2.0 + 1.6)
            with BuildSketch(Plane.XY.offset(bd.POD_Z_BOT + 3.0)) as leg_top:
                with Locations((top_x, top_y)):
                    RectangleRounded(2.2, 2.2, radius=0.65, rotation=math.degrees(leg_ang))
            with BuildSketch(Plane.XY.offset(bd.GROUND_Z + 1.4)) as leg_bot:
                with Locations((bot_x, bot_y)):
                    Circle(1.55)
            loft([leg_top.sketch, leg_bot.sketch])
            with BuildSketch(Plane.XY.offset(bd.GROUND_Z)):
                with Locations((bot_x, bot_y)):
                    Circle(2.4)
            extrude(amount=1.5)

        # --- 7. Bore Ø7.18 mm motor pockets, pinch slits & wire-egress slots ---
        for key, (mx, my, _spin) in bd.MOTOR_POSITIONS.items():
            with BuildSketch(Plane.XY.offset(bd.POD_Z_BOT - 1.0)):
                with Locations((mx, my)):
                    Circle(bd.POD_ID / 2.0)
            extrude(amount=(bd.POD_Z_TOP - bd.POD_Z_BOT) + 2.0, mode=Mode.SUBTRACT)

            ang = math.degrees(math.atan2(my, mx))
            rad = math.radians(ang)
            cx = mx + math.cos(rad) * (LITE_POD_OD / 2.0)
            cy = my + math.sin(rad) * (LITE_POD_OD / 2.0)
            with BuildSketch(Plane.XY.offset(bd.POD_Z_BOT - 0.5)):
                with Locations((cx, cy)):
                    Rectangle(LITE_POD_OD * 0.55, bd.POD_SLIT_W, rotation=ang)
            extrude(amount=(bd.POD_Z_TOP - bd.POD_Z_BOT) + 1.0, mode=Mode.SUBTRACT)

            rad_in = math.radians(ang + 180.0)
            wx = mx + math.cos(rad_in) * (LITE_POD_OD / 2.0 - 0.45)
            wy = my + math.sin(rad_in) * (LITE_POD_OD / 2.0 - 0.45)
            with BuildSketch(Plane.XY.offset(bd.POD_Z_BOT - 0.5)):
                with Locations((wx, wy)):
                    Rectangle(3.6, 2.8, rotation=ang + 180.0)
            extrude(amount=4.5, mode=Mode.SUBTRACT)

        # --- 8. Lightweight windowed 1S LiPo battery cradle (exact bay clearance!) ---
        inner_y = bd.BAT_W / 2.0 + bd.BAT_CRADLE_CLEAR
        wall_y_mid = inner_y + LITE_BAT_WALL_T / 2.0
        cradle_top = LITE_DECK_Z0 + 0.15
        cradle_h = cradle_top - bd.BAT_LIP_Z_BOT
        for side in (-1, 1):
            for bx in (-14.5, 14.5):
                with BuildSketch(Plane.XY.offset(bd.BAT_LIP_Z_BOT)):
                    with Locations((bx, side * wall_y_mid)):
                        RectangleRounded(9.6, LITE_BAT_WALL_T, radius=0.35)
                extrude(amount=cradle_h)
                # Window cutout right through side bracket wall (leaves two crisp vertical posts!)
                with BuildSketch(Plane.XY.offset(bd.BAT_LIP_Z_BOT + bd.BAT_LIP_T + 1.1)):
                    with Locations((bx, side * wall_y_mid)):
                        RectangleRounded(5.4, LITE_BAT_WALL_T + 1.2, radius=0.7)
                extrude(amount=cradle_h - bd.BAT_LIP_T - 2.3, mode=Mode.SUBTRACT)
                # Bottom retention lip pointing inward
                lip_w = 2.4
                lip_y_mid = side * (inner_y - lip_w / 2.0 + LITE_BAT_WALL_T)
                with BuildSketch(Plane.XY.offset(bd.BAT_LIP_Z_BOT)):
                    with Locations((bx, lip_y_mid)):
                        RectangleRounded(9.6, lip_w + LITE_BAT_WALL_T, radius=0.35)
                extrude(amount=bd.BAT_LIP_T)

            # Slender front end-stop tabs (+X side)
            with BuildSketch(Plane.XY.offset(bd.BAT_LIP_Z_BOT)):
                with Locations((bd.BAT_L / 2.0 + bd.BAT_CRADLE_CLEAR + 0.65, side * 7.5)):
                    RectangleRounded(1.3, 4.2, radius=0.35)
            extrude(amount=cradle_h)

        # --- 9. Skeletonized deck cutouts (removes excessive infill!) ---
        def cut_deck(cx, cy, lx, ly, rad=1.4):
            with BuildSketch(Plane.XY.offset(LITE_DECK_Z0 - 0.5)) as _sk:
                with Locations((cx, cy)):
                    RectangleRounded(lx, ly, radius=min(rad, lx * 0.45, ly * 0.45))
            extrude(to_extrude=_sk.sketch, amount=LITE_DECK_T + 1.0, mode=Mode.SUBTRACT)

        # Front orientation arrow cutout
        with BuildSketch(Plane.XY.offset(LITE_DECK_Z0 - 0.5)):
            with Locations((28.0, 0.0)):
                Polygon([(2.6, 0.0), (-1.4, 2.3), (-1.4, -2.3)])
        extrude(amount=LITE_DECK_T + 1.0, mode=Mode.SUBTRACT)

        # Center window under MPU6050 (clear of ±7.75, ±5.4 bosses & pads)
        cut_deck(0.0, 0.0, 10.6, 8.6, rad=2.0)

        # Side lateral windows (clear of strap slots at y=±12.6)
        for side in (-1, 1):
            cut_deck(0.0, side * 8.6, 8.0, 2.8, rad=1.0)
            cut_deck(0.0, side * 12.6, 9.6, 1.8, rad=0.6)  # velcro strap slot

        # Wide skeletonized front & rear deck bays
        for cx in (-18.4, 18.4):
            cut_deck(cx, 0.0, 11.2, 16.4, rad=2.4)

        # Rear tail window & front nose flank windows
        cut_deck(-28.4, 0.0, 4.4, 13.6, rad=1.5)
        for side in (-1, 1):
            cut_deck(27.8, side * 7.2, 3.8, 6.2, rad=1.3)

        # Under-BD135 cooling & weight-relief vent slot (keeps M3 tab hole & all 3 nubs 100% solid!)
        for ch, (mx, my) in bd.MOSFET_POSITIONS.items():
            lead_sign = 1.0 if mx > 0 else -1.0
            cut_deck(mx + lead_sign * 2.5, my, 4.4, 4.2, rad=1.2)

        # --- 10. Exact MPU6050 standoffs (2 M3 bosses + 2 rear pads at Z=2.5->4.5 mm) ---
        for hx in (-bd.IMU_HOLE_SPAN / 2.0, +bd.IMU_HOLE_SPAN / 2.0):
            with BuildSketch(Plane.XY.offset(LITE_DECK_TOP)):
                with Locations((hx, bd.IMU_HOLE_Y)):
                    Circle(2.5)
            extrude(amount=bd.IMU_STANDOFF_H)
            with BuildSketch(Plane.XY.offset(LITE_DECK_Z0 - 0.3)):
                with Locations((hx, bd.IMU_HOLE_Y)):
                    Circle(1.25)
            extrude(amount=LITE_DECK_T + bd.IMU_STANDOFF_H + 0.6, mode=Mode.SUBTRACT)
            with BuildSketch(Plane.XY.offset(LITE_DECK_TOP)):
                with Locations((hx, -bd.IMU_HOLE_Y)):
                    Circle(1.9)
            extrude(amount=bd.IMU_STANDOFF_H)

        # --- 11. Exact bare BD135 TO-126 M3 bolt-down holes & retention nubs ---
        for ch, (mx, my) in bd.MOSFET_POSITIONS.items():
            lead_sign = 1.0 if mx > 0 else -1.0
            hx = mx + lead_sign * bd.BD_HOLE_OFFSET
            with BuildSketch(Plane.XY.offset(LITE_DECK_Z0 - 0.3)):
                with Locations((hx, my)):
                    Circle(1.3)
            extrude(amount=LITE_DECK_T + 0.6, mode=Mode.SUBTRACT)

            nub_h = 1.4
            back_dx = -lead_sign * (bd.MOS_L / 2.0 + 0.75)
            with BuildSketch(Plane.XY.offset(LITE_DECK_TOP)):
                with Locations((mx + back_dx, my)):
                    RectangleRounded(1.0, 4.0, radius=0.35)
            extrude(amount=nub_h)
            for dy in (-bd.MOS_W / 2.0 - 0.75, +bd.MOS_W / 2.0 + 0.75):
                with BuildSketch(Plane.XY.offset(LITE_DECK_TOP)):
                    with Locations((mx, my + dy)):
                        RectangleRounded(4.4, 1.0, radius=0.35)
                extrude(amount=nub_h)

        # --- 12. Exact corner snap-in cradle towers (matches standard OR CAM PCB!) ---
        if is_cam:
            tower_xs = (-24.6, +24.6)
            col_y = 14.2
            lip_y = 15.1
            z_bot = bcd.CAM_Z_BOT
            pcb_t = bcd.CAM_PCB_T
            z_top = bcd.CAM_Z_TOP
            barb_y = 13.7
        else:
            tower_xs = (-30.0, +29.5)
            col_y = 12.6
            lip_y = 13.6
            z_bot = bd.ESP_Z_BOT
            pcb_t = bd.ESP_T
            z_top = bd.ESP_Z_TOP
            barb_y = 12.4

        for tx in tower_xs:
            for side in (-1, 1):
                with BuildSketch(Plane.XY.offset(LITE_DECK_TOP)):
                    with Locations((tx, side * col_y)):
                        RectangleRounded(2.4, 2.8, radius=0.45)
                extrude(amount=z_bot - LITE_DECK_TOP)
                with BuildSketch(Plane.XY.offset(z_bot - 0.1)):
                    with Locations((tx, side * lip_y)):
                        RectangleRounded(2.4, 1.2, radius=0.35)
                extrude(amount=pcb_t + 0.75)
                with BuildSketch(Plane.XY.offset(z_top + 0.18)):
                    with Locations((tx, side * barb_y)):
                        RectangleRounded(2.0, 1.6, radius=0.3)
                extrude(amount=0.8)

    solids = p.part.solids()
    assert len(solids) == 1, f"Skeleton chassis ({'CAM' if is_cam else 'STD'}) split into {len(solids)} solids!"
    return p.part


def build_lite_assembly(lite_chassis: Shape, is_cam: bool = False) -> Compound:
    lite_chassis.label = "chassis_cam_lite" if is_cam else "chassis_lite"
    lite_chassis.color = Color(0.14, 0.28, 0.30) if is_cam else Color(0.20, 0.24, 0.28)
    parts = [lite_chassis]
    if is_cam:
        m = bcd.build_esp32_s3_cam_module().moved(Pos(0.0, 0.0, bcd.CAM_Z_BOT))
        m.label = "esp32_s3_cam_module"
        parts.append(m)
    else:
        m = bd.build_esp32_s3().moved(Pos(0.0, 0.0, bd.ESP_Z_BOT))
        m.label = "esp32_s3_devkit"
        parts.append(m)
    mpu = bd.build_mpu6050().moved(Pos(0.0, 0.0, bd.IMU_Z_BOT))
    mpu.label = "mpu6050_gy521"
    bat_z = (bd.BAT_Z_BOT + bd.BAT_Z_TOP) / 2.0
    bat = bd.build_lipo_battery().moved(Pos(0.0, 0.0, bat_z))
    bat.label = "lipo_battery_1s"
    parts.extend([mpu, bat])
    for ch, (mx, my) in bd.MOSFET_POSITIONS.items():
        yaw = 0.0 if mx > 0 else 180.0
        bjt = bd.build_mosfet_channel(f"bd135_{ch}")
        if yaw != 0.0:
            bjt = bjt.rotate(Axis.Z, yaw)
        bjt = bjt.moved(Pos(mx, my, bd.MOS_Z_BOT))
        bjt.label = f"bd135_{ch}"
        parts.append(bjt)
    for key, (mx, my, spin) in bd.MOTOR_POSITIONS.items():
        mot = bd.build_motor_8520(f"motor_{key}_{spin}", spin).moved(Pos(mx, my, bd.MOTOR_Z_BOT))
        rgba = (0.95, 0.42, 0.08, 1.0) if key.startswith("f") else (0.10, 0.72, 0.78, 1.0)
        prop = bd.build_propeller(f"prop_{key}_{spin}", spin, rgba).moved(Pos(mx, my, bd.PROP_Z_MID))
        parts.extend([mot, prop])
    return Compound(label="esp32_s3_cam_drone_lite" if is_cam else "esp32_drone_lite", children=parts)


def main():
    print("Building original vs ultra-light skeletonized chassis for BOTH variants...")
    std_orig = bd.build_chassis()
    cam_orig = bcd.build_chassis_cam()
    std_lite = build_skeleton_chassis(is_cam=False)
    cam_lite = build_skeleton_chassis(is_cam=True)

    def report(label, orig, lite):
        v0, v1 = float(orig.volume) / 1000.0, float(lite.volume) / 1000.0
        m0, m1 = v0 * PLA_G_PER_CM3, v1 * PLA_G_PER_CM3
        saved, pct = m0 - m1, 100.0 * (m0 - m1) / m0
        print(f"  {label:10s}: {v0:.3f} -> {v1:.3f} cm^3 | {m0:.2f} g -> {m1:.2f} g | SAVED {saved:.2f} g (-{pct:.1f}%) | solids={len(lite.solids())}")
        return {"orig_vol_cm3": round(v0, 3), "lite_vol_cm3": round(v1, 3),
                "orig_mass_g": round(m0, 2), "lite_mass_g": round(m1, 2),
                "saved_g": round(saved, 2), "saved_pct": round(pct, 1)}

    stats = {
        "standard": report("STANDARD", std_orig, std_lite),
        "cam":      report("CAM", cam_orig, cam_lite),
    }

    export_step(std_lite, str(STEP_DIR / "chassis_lite.step"))
    export_step(cam_lite, str(STEP_DIR / "chassis_cam_lite.step"))
    export_stl(std_lite.scale(0.001), str(MESH_DIR / "chassis_lite.stl"), tolerance=0.05, angular_tolerance=0.2)
    export_stl(cam_lite.scale(0.001), str(MESH_DIR / "chassis_cam_lite.stl"), tolerance=0.05, angular_tolerance=0.2)
    # Also mm-scale STLs ready to slice directly on a 3D printer!
    export_stl(std_lite, str(MESH_DIR / "chassis_lite_print_mm.stl"), tolerance=0.05, angular_tolerance=0.2)
    export_stl(cam_lite, str(MESH_DIR / "chassis_cam_lite_print_mm.stl"), tolerance=0.05, angular_tolerance=0.2)

    export_step(build_lite_assembly(std_lite, is_cam=False), str(STEP_DIR / "esp32_drone_assembly_lite.step"))
    export_step(build_lite_assembly(cam_lite, is_cam=True), str(STEP_DIR / "esp32_s3_cam_drone_assembly_lite.step"))
    (BASE_DIR / "lite_chassis_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("Done! Originals preserved completely untouched.")


if __name__ == "__main__":
    main()
