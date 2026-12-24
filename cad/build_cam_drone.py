#!/usr/bin/env python3
"""
Parametric CAD generator for the ESP32-S3 N16R8 CAM Drone Variant.

Reuses the verified 720 (7x20mm) motors, matched CW/CCW 55mm props,
standalone bare BD135 (TO-126) transistors, 1S 600mAh LiPo, and GY-521 MPU6050
from build_drone.py, replacing the ESP32-S3-DevKitC-1 with a compact
ESP32-S3 N16R8 CAM board (51.0 x 28.0 mm) + forward-facing OV2640 camera lens.

Outputs:
  step/esp32_s3_cam_module.step
  step/chassis_cam.step
  step/esp32_s3_cam_drone_assembly.step
  meshes/esp32_s3_cam_module.stl  (meters)
  meshes/chassis_cam.stl          (meters)
  cam_cad_metadata.json
"""

import json
import math
from pathlib import Path

import numpy as np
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
    Rot,
    export_step,
    extrude,
    loft,
)

import build_drone as bd

OUT_DIR = bd.OUT_DIR
STEP_DIR = bd.STEP_DIR
MESH_DIR = bd.MESH_DIR

# ESP32-S3 N16R8 CAM module dimensions (51.0 x 28.0 x 1.6 mm PCB + forward OV2640 camera)
CAM_PCB_L = 51.0
CAM_PCB_W = 28.0
CAM_PCB_T = 1.6
CAM_Z_BOT = 10.5
CAM_Z_TOP = CAM_Z_BOT + CAM_PCB_T  # 12.1 mm
CAM_HDR_SPACING = 22.86            # 0.9" row spacing (fits over MPU6050 cleanly!)

# Camera optical axis (relative to esp32_s3_cam_module local origin Z=0 at PCB bottom)
CAM_LENS_LOCAL = (CAM_PCB_L / 2.0 + 7.2, 0.0, CAM_PCB_T + 3.4)  # (+32.7, 0.0, +5.0 mm)


def build_chassis_cam():
    """
    Build the CAM-variant chassis (identical arms, Ø7.18mm 720 motor pods,
    bare BD135 TO-126 pockets + M3 holes, battery cradle, and MPU6050 standoffs)
    with corner towers positioned cleanly for the 51.0 x 28.0 mm ESP32-S3-CAM board.
    """
    with BuildPart() as p:
        # Central spine deck (slightly wider to support 28mm CAM PCB cleanly)
        with BuildSketch(Plane.XY.offset(bd.DECK_Z0)):
            RectangleRounded(bd.SPINE_L, 30.8, radius=4.0)
        extrude(amount=bd.DECK_T)

        # 4 Slim Bare-BD135 wing shelves
        for ch, (mx, my) in bd.MOSFET_POSITIONS.items():
            with BuildSketch(Plane.XY.offset(bd.DECK_Z0)):
                shelf_y_center = (math.copysign(12.5, my) + math.copysign(24.8, my)) / 2.0
                shelf_h = abs(24.8 - 12.5)
                with Locations((mx, shelf_y_center)):
                    RectangleRounded(bd.MOS_L + 3.2, shelf_h, radius=2.2)
            extrude(amount=bd.DECK_T)

        # 4 Motor arms + underside T-ribs
        for key, (mx, my, _spin) in bd.MOTOR_POSITIONS.items():
            sx = math.copysign(22.0, mx)
            sy = math.copysign(10.5, my)
            with BuildSketch(Plane.XY.offset(bd.DECK_Z0)):
                dx, dy = mx - sx, my - sy
                length = math.hypot(dx, dy)
                ang = math.degrees(math.atan2(dy, dx))
                with Locations(((sx + mx) / 2.0, (sy + my) / 2.0)):
                    RectangleRounded(length + bd.ARM_WIDTH * 0.4, bd.ARM_WIDTH, radius=bd.ARM_WIDTH * 0.35, rotation=ang)
            extrude(amount=bd.DECK_T)

            t_start = 0.16
            rx1 = sx + (mx - sx) * t_start
            ry1 = sy + (my - sy) * t_start
            with BuildSketch(Plane.XY.offset(bd.DECK_Z0 - bd.ARM_RIB_H)):
                dx, dy = mx - rx1, my - ry1
                length = math.hypot(dx, dy)
                ang = math.degrees(math.atan2(dy, dx))
                with Locations(((rx1 + mx) / 2.0, (ry1 + my) / 2.0)):
                    RectangleRounded(length, bd.ARM_RIB_W, radius=bd.ARM_RIB_W * 0.4, rotation=ang)
            extrude(amount=bd.ARM_RIB_H + 0.05)

        # 4 Diagonal bridge ribs from BD135 shelf to arm root
        for ch, (mx, my) in bd.MOSFET_POSITIONS.items():
            p1 = (math.copysign(17.8, mx), math.copysign(23.0, my))
            p2 = (math.copysign(26.5, mx), math.copysign(18.0, my))
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            length = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(dy, dx))
            with BuildSketch(Plane.XY.offset(bd.DECK_Z0)):
                with Locations(((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)):
                    RectangleRounded(length + 1.5, 3.0, radius=1.2, rotation=ang)
            extrude(amount=bd.DECK_T)

        # 4 Motor pod outer cylinders (Ø10.6 mm for 720 7x20mm cans)
        for key, (mx, my, _spin) in bd.MOTOR_POSITIONS.items():
            with BuildSketch(Plane.XY.offset(bd.POD_Z_BOT)):
                with Locations((mx, my)):
                    Circle(bd.POD_OD / 2.0)
            extrude(amount=bd.POD_Z_TOP - bd.POD_Z_BOT)

        # 4 Integrated landing legs & feet
        for key, (mx, my, _spin) in bd.MOTOR_POSITIONS.items():
            rad_out = math.atan2(my, mx)
            leg_ang = rad_out + (math.radians(38) if mx * my > 0 else math.radians(-38))
            top_x = mx + math.cos(leg_ang) * (bd.POD_OD / 2.0 - 0.65)
            top_y = my + math.sin(leg_ang) * (bd.POD_OD / 2.0 - 0.65)
            bot_x = mx + math.cos(leg_ang) * (bd.POD_OD / 2.0 + 1.8)
            bot_y = my + math.sin(leg_ang) * (bd.POD_OD / 2.0 + 1.8)
            with BuildSketch(Plane.XY.offset(bd.POD_Z_BOT + 3.2)) as leg_top:
                with Locations((top_x, top_y)):
                    RectangleRounded(2.8, 2.8, radius=0.8, rotation=math.degrees(leg_ang))
            with BuildSketch(Plane.XY.offset(bd.GROUND_Z + 1.6)) as leg_bot:
                with Locations((bot_x, bot_y)):
                    Circle(2.0)
            loft([leg_top.sketch, leg_bot.sketch])
            with BuildSketch(Plane.XY.offset(bd.GROUND_Z)):
                with Locations((bot_x, bot_y)):
                    Circle(2.9)
            extrude(amount=1.8)

        # Bore Ø7.18mm motor pockets, pinch slits & wire-egress slots
        for key, (mx, my, _spin) in bd.MOTOR_POSITIONS.items():
            with BuildSketch(Plane.XY.offset(bd.POD_Z_BOT - 1.0)):
                with Locations((mx, my)):
                    Circle(bd.POD_ID / 2.0)
            extrude(amount=(bd.POD_Z_TOP - bd.POD_Z_BOT) + 2.0, mode=Mode.SUBTRACT)

            ang = math.degrees(math.atan2(my, mx))
            rad = math.radians(ang)
            cx = mx + math.cos(rad) * (bd.POD_OD / 2.0)
            cy = my + math.sin(rad) * (bd.POD_OD / 2.0)
            with BuildSketch(Plane.XY.offset(bd.POD_Z_BOT - 0.5)):
                with Locations((cx, cy)):
                    Rectangle(bd.POD_OD * 0.55, bd.POD_SLIT_W, rotation=ang)
            extrude(amount=(bd.POD_Z_TOP - bd.POD_Z_BOT) + 1.0, mode=Mode.SUBTRACT)

            ang_in = ang + 180.0
            rad_in = math.radians(ang_in)
            wx = mx + math.cos(rad_in) * (bd.POD_OD / 2.0 - 0.5)
            wy = my + math.sin(rad_in) * (bd.POD_OD / 2.0 - 0.5)
            with BuildSketch(Plane.XY.offset(bd.POD_Z_BOT - 0.5)):
                with Locations((wx, wy)):
                    Rectangle(4.0, 2.8, rotation=ang_in)
            extrude(amount=4.5, mode=Mode.SUBTRACT)

        # Under-chassis 1S LiPo battery cradle
        inner_y = bd.BAT_W / 2.0 + bd.BAT_CRADLE_CLEAR
        wall_y_mid = inner_y + bd.BAT_WALL_T / 2.0
        cradle_h = abs(bd.BAT_LIP_Z_BOT)
        for side in (-1, 1):
            for bx in (-14.5, 14.5):
                with BuildSketch(Plane.XY.offset(bd.BAT_LIP_Z_BOT)):
                    with Locations((bx, side * wall_y_mid)):
                        RectangleRounded(11.0, bd.BAT_WALL_T, radius=0.4)
                extrude(amount=cradle_h)
                lip_w = 2.8
                lip_y_mid = side * (inner_y - lip_w / 2.0 + bd.BAT_WALL_T)
                with BuildSketch(Plane.XY.offset(bd.BAT_LIP_Z_BOT)):
                    with Locations((bx, lip_y_mid)):
                        RectangleRounded(11.0, lip_w + bd.BAT_WALL_T, radius=0.4)
                extrude(amount=bd.BAT_LIP_T)
            with BuildSketch(Plane.XY.offset(bd.BAT_LIP_Z_BOT)):
                with Locations((bd.BAT_L / 2.0 + bd.BAT_CRADLE_CLEAR + 0.8, side * 7.5)):
                    RectangleRounded(1.6, 5.5, radius=0.4)
            extrude(amount=cradle_h)

        # Front arrow + strap slots + lightening cutouts
        with BuildSketch(Plane.XY.offset(bd.DECK_Z0 - 0.5)):
            with Locations((28.0, 0.0)):
                Polygon([(2.6, 0.0), (-1.4, 2.3), (-1.4, -2.3)])
        extrude(amount=bd.DECK_T + 1.0, mode=Mode.SUBTRACT)
        for side in (-1, 1):
            with BuildSketch(Plane.XY.offset(bd.DECK_Z0 - 0.5)):
                with Locations((0.0, side * 12.6)):
                    RectangleRounded(10.0, 1.8, radius=0.6)
            extrude(amount=bd.DECK_T + 1.0, mode=Mode.SUBTRACT)
        for cx in (-17.5, 17.5):
            with BuildSketch(Plane.XY.offset(bd.DECK_Z0 - 0.5)):
                with Locations((cx, 0.0)):
                    RectangleRounded(7.5, 12.0, radius=2.0)
            extrude(amount=bd.DECK_T + 1.0, mode=Mode.SUBTRACT)

        # MPU6050 standoffs
        for hx in (-bd.IMU_HOLE_SPAN / 2.0, +bd.IMU_HOLE_SPAN / 2.0):
            with BuildSketch(Plane.XY.offset(bd.DECK_TOP)):
                with Locations((hx, bd.IMU_HOLE_Y)):
                    Circle(2.7)
            extrude(amount=bd.IMU_STANDOFF_H)
            with BuildSketch(Plane.XY.offset(bd.DECK_Z0 - 0.2)):
                with Locations((hx, bd.IMU_HOLE_Y)):
                    Circle(1.25)
            extrude(amount=bd.DECK_T + bd.IMU_STANDOFF_H + 0.5, mode=Mode.SUBTRACT)
            with BuildSketch(Plane.XY.offset(bd.DECK_TOP)):
                with Locations((hx, -bd.IMU_HOLE_Y)):
                    Circle(2.0)
            extrude(amount=bd.IMU_STANDOFF_H)

        # 4 Bare BD135 pockets + M3 holes
        for ch, (mx, my) in bd.MOSFET_POSITIONS.items():
            lead_sign = 1.0 if mx > 0 else -1.0
            hx = mx + lead_sign * bd.BD_HOLE_OFFSET
            with BuildSketch(Plane.XY.offset(bd.DECK_Z0 - 0.2)):
                with Locations((hx, my)):
                    Circle(1.3)
            extrude(amount=bd.DECK_T + 0.4, mode=Mode.SUBTRACT)
            nub_h = 1.5
            back_dx = -lead_sign * (bd.MOS_L / 2.0 + 0.75)
            with BuildSketch(Plane.XY.offset(bd.DECK_TOP)):
                with Locations((mx + back_dx, my)):
                    RectangleRounded(1.0, 4.2, radius=0.35)
            extrude(amount=nub_h)
            for dy in (-bd.MOS_W / 2.0 - 0.75, +bd.MOS_W / 2.0 + 0.75):
                with BuildSketch(Plane.XY.offset(bd.DECK_TOP)):
                    with Locations((mx, my + dy)):
                        RectangleRounded(4.6, 1.0, radius=0.35)
                extrude(amount=nub_h)

        # 4 Corner snap-in cradle towers sized for 51.0 x 28.0 mm ESP32-S3-CAM board
        # (Clear of BD135 inner edges at Y=±15.6 mm, leaving OV2640 nose wide open!)
        cam_tower_xs = (-24.0, +23.5)
        for tx in cam_tower_xs:
            for side in (-1, 1):
                with BuildSketch(Plane.XY.offset(bd.DECK_TOP)):
                    with Locations((tx, side * 13.7)):
                        RectangleRounded(2.6, 2.8, radius=0.45)
                extrude(amount=CAM_Z_BOT - bd.DECK_TOP)
                # Outer lip at Y = +-14.8 mm (0.2 mm clear of 28mm PCB edge at +-14.0)
                with BuildSketch(Plane.XY.offset(CAM_Z_BOT - 0.1)):
                    with Locations((tx, side * 14.6)):
                        RectangleRounded(2.6, 0.9, radius=0.3)
                extrude(amount=CAM_PCB_T + 0.8)
                # Upper snap barb
                with BuildSketch(Plane.XY.offset(CAM_Z_TOP + 0.18)):
                    with Locations((tx, side * 13.85)):
                        RectangleRounded(2.2, 0.65, radius=0.2)
                extrude(amount=0.42)

        # Front/rear corner axial stops leaving camera & USB-C wide open
        for side in (-1, 1):
            with BuildSketch(Plane.XY.offset(CAM_Z_BOT - 0.8)):
                with Locations((CAM_PCB_L / 2.0 + 0.85, side * 12.6)):
                    RectangleRounded(1.1, 2.2, radius=0.3)
            extrude(amount=CAM_PCB_T + 0.9)
            with BuildSketch(Plane.XY.offset(CAM_Z_BOT - 0.8)):
                with Locations((-CAM_PCB_L / 2.0 - 0.85, side * 12.6)):
                    RectangleRounded(1.1, 2.2, radius=0.3)
            extrude(amount=CAM_PCB_T + 0.9)
            with BuildSketch(Plane.XY.offset(CAM_Z_BOT - 0.8)):
                with Locations((25.0, side * 13.2)):
                    RectangleRounded(3.0, 1.4, radius=0.3)
            extrude(amount=0.78)
            with BuildSketch(Plane.XY.offset(CAM_Z_BOT - 0.8)):
                with Locations((-25.2, side * 13.2)):
                    RectangleRounded(3.0, 1.4, radius=0.3)
            extrude(amount=0.78)

    return p.part


def build_esp32_s3_cam_module():
    """
    ESP32-S3 N16R8 CAM Development Board with forward-looking OV2640 2MP camera:
    - 51.0 x 28.0 x 1.6 mm matte navy PCB
    - ESP32-S3-WROOM-1-N16R8 RF shield + meander antenna
    - Forward-mounted OV2640 sensor housing + Ø7.4 mm lens barrel + glass optic facing +X
    - Amber FPC flex ribbon cable
    - Silver microSD card slot on top rear
    - Dual/single USB-C port at rear + white flash LED next to camera
    - Trimmed dual pin headers (22.86 mm spacing, straddling MPU6050)
    Local frame: centered at PCB X=0, Y=0, bottom face Z=0.
    """
    parts = []
    # Main PCB (51.0 x 28.0 x 1.6 mm)
    with BuildPart() as pcb:
        with BuildSketch(Plane.XY):
            RectangleRounded(CAM_PCB_L, CAM_PCB_W, radius=1.2)
        extrude(amount=CAM_PCB_T)
    parts.append(bd.make_colored(pcb.part, "cam_pcb", (0.09, 0.14, 0.22, 1.0)))

    # ESP32-S3-WROOM-1-N16R8 module centered slightly aft
    with BuildPart() as shield:
        with BuildSketch(Plane.XY.offset(CAM_PCB_T)):
            with Locations((-2.0, 0.0)):
                RectangleRounded(18.0, 18.0, radius=0.4)
        extrude(amount=2.8)
    parts.append(bd.make_colored(shield.part, "cam_rf_shield", (0.76, 0.78, 0.81, 1.0)))

    # Gold PCB antenna strip right beside shield (rear-side overhang area)
    with BuildPart() as ant:
        with BuildSketch(Plane.XY.offset(CAM_PCB_T)):
            with Locations((10.0, 0.0)):
                Rectangle(5.2, 15.6)
        extrude(amount=0.2)
    parts.append(bd.make_colored(ant.part, "cam_antenna", (0.86, 0.68, 0.22, 1.0)))

    # Silver microSD card slot on rear top
    with BuildPart() as sd:
        with BuildSketch(Plane.XY.offset(CAM_PCB_T)):
            with Locations((-18.2, -5.6)):
                RectangleRounded(13.0, 13.0, radius=0.4)
        extrude(amount=1.8)
    parts.append(bd.make_colored(sd.part, "cam_microsd", (0.72, 0.74, 0.78, 1.0)))

    # USB-C port at rear edge (-X)
    with BuildPart() as usbc:
        with BuildSketch(Plane.XY.offset(CAM_PCB_T)):
            with Locations((-CAM_PCB_L / 2.0 + 3.2, 6.2)):
                RectangleRounded(7.4, 8.9, radius=0.6)
        extrude(amount=3.1)
    parts.append(bd.make_colored(usbc.part, "cam_usbc", (0.74, 0.76, 0.80, 1.0)))

    # FPC ribbon cable carrying camera signal forward to nose OV2640 module
    with BuildPart() as fpc:
        with BuildSketch(Plane.XY.offset(CAM_PCB_T)):
            with Locations((19.5, 0.0)):
                Rectangle(12.2, 8.0)
        extrude(amount=0.4)
    parts.append(bd.make_colored(fpc.part, "cam_fpc_ribbon", (0.88, 0.56, 0.14, 1.0)))

    # White flash LED near front edge
    with BuildPart() as flash:
        with BuildSketch(Plane.XY.offset(CAM_PCB_T)):
            with Locations((22.5, 8.2)):
                RectangleRounded(3.0, 3.0, radius=0.3)
        extrude(amount=1.0)
    parts.append(bd.make_colored(flash.part, "cam_flash_led", (0.98, 0.96, 0.84, 1.0)))

    # Forward-facing OV2640 Camera Sensor Housing (+X nose, unobstructed 66° FOV)
    cam_base_x = CAM_PCB_L / 2.0 + 1.0  # 26.5 mm
    with BuildPart() as housing:
        with BuildSketch(Plane.XY.offset(CAM_PCB_T - 0.6)):
            with Locations((cam_base_x + 2.0, 0.0)):
                RectangleRounded(4.6, 8.8, radius=0.4)
        extrude(amount=8.2)
    parts.append(bd.make_colored(housing.part, "cam_ov2640_housing", (0.12, 0.12, 0.15, 1.0)))

    # Lens barrel extending along +X (centered at Y=0, Z = CAM_PCB_T + 3.4 = 5.0 mm)
    lens_z = CAM_PCB_T + 3.4
    barrel_x0 = cam_base_x + 4.3  # 30.8 mm
    barrel_len = 3.2
    with BuildPart() as barrel:
        with BuildSketch(Plane.YZ.offset(barrel_x0)):
            with Locations((0.0, lens_z)):
                Circle(3.7)
        extrude(amount=barrel_len)
    parts.append(bd.make_colored(barrel.part, "cam_lens_barrel", (0.16, 0.16, 0.19, 1.0)))

    # Blue-tinted anti-reflective front glass optic
    with BuildPart() as glass:
        with BuildSketch(Plane.YZ.offset(barrel_x0 + barrel_len)):
            with Locations((0.0, lens_z)):
                Circle(2.6)
        extrude(amount=0.3)
    parts.append(bd.make_colored(glass.part, "cam_glass_optic", (0.12, 0.48, 0.90, 1.0)))

    # Trimmed dual pin header rows (16 pins per side @ 2.54 mm, straddling MPU6050)
    with BuildPart() as hdr:
        pin_x_start = -19.05
        for side in (-1, 1):
            hy = side * (CAM_HDR_SPACING / 2.0)  # +-11.43 mm
            with BuildSketch(Plane.XY.offset(-1.4)):
                with Locations((pin_x_start + 15 * 2.54 / 2.0, hy)):
                    Rectangle(15 * 2.54 + 2.0, 2.2)
            extrude(amount=1.4)
            for i in range(16):
                px = pin_x_start + i * 2.54
                with BuildSketch(Plane.XY.offset(-2.3)):
                    with Locations((px, hy)):
                        Rectangle(0.64, 0.64)
                extrude(amount=0.9)
    parts.append(bd.make_colored(hdr.part, "cam_headers", (0.86, 0.70, 0.25, 1.0)))

    return Compound(label="esp32_s3_cam_module", children=parts)


def main():
    print("Building CAM-variant chassis...")
    chassis_cam = bd.make_colored(build_chassis_cam(), "chassis_cam", (0.14, 0.22, 0.26, 1.0))
    assert len(chassis_cam.solids()) == 1, f"chassis_cam split into {len(chassis_cam.solids())} solids!"
    assert chassis_cam.volume > 10000.0, f"chassis_cam volume too small: {chassis_cam.volume}"

    print("Building ESP32-S3 N16R8 CAM module (with forward OV2640 lens)...")
    cam_local = build_esp32_s3_cam_module()
    cam_pos = (0.0, 0.0, CAM_Z_BOT)
    cam_world = cam_local.moved(Pos(*cam_pos))

    print("Building shared drone components (MPU6050, 1S LiPo, 4x bare BD135, 4x 720 motors, 4x 55mm props)...")
    imu_local = bd.build_mpu6050()
    imu_pos = (0.0, 0.0, bd.IMU_Z_BOT)
    imu_world = imu_local.moved(Pos(*imu_pos))

    bat_local = bd.build_lipo_battery()
    bat_pos = (0.0, 0.0, (bd.BAT_Z_BOT + bd.BAT_Z_TOP) / 2.0)
    bat_world = bat_local.moved(Pos(*bat_pos))

    bd135_local, bd135_world = {}, {}
    for ch, (mx, my) in bd.MOSFET_POSITIONS.items():
        name = f"bd135_{ch}"
        m_loc = bd.build_mosfet_channel(name)
        m_pos = (mx, my, bd.MOS_Z_BOT)
        yaw = 0.0 if mx > 0 else 180.0
        bd135_local[ch] = (name, m_loc, m_pos, yaw)
        w = m_loc.rotate(Axis.Z, yaw) if yaw != 0.0 else m_loc
        bd135_world[ch] = w.moved(Pos(*m_pos))

    motors_local, motors_world = {}, {}
    props_local, props_world = {}, {}
    for key, (mx, my, spin) in bd.MOTOR_POSITIONS.items():
        mname = f"motor_{key}_{spin}"
        ml = bd.build_motor_8520(mname, spin)
        mp = (mx, my, bd.MOTOR_Z_BOT)
        motors_local[key] = (mname, ml, mp, spin)
        motors_world[key] = ml.moved(Pos(*mp))

        pname = f"prop_{key}_{spin}"
        # Distinct green/gold tint for CAM drones? Keep orange front / teal rear props, dark teal chassis!
        rgba = (0.95, 0.42, 0.08, 1.0) if key.startswith("f") else (0.10, 0.72, 0.78, 1.0)
        pl = bd.build_propeller(pname, spin, rgba)
        pp = (mx, my, bd.PROP_Z_MID)
        props_local[key] = (pname, pl, pp, spin)
        props_world[key] = pl.moved(Pos(*pp))

    # Export STEPs
    print("Exporting CAM-drone STEP files...")
    export_step(chassis_cam, str(STEP_DIR / "chassis_cam.step"))
    export_step(cam_local, str(STEP_DIR / "esp32_s3_cam_module.step"))
    asm = Compound(
        label="esp32_s3_cam_drone",
        children=[
            chassis_cam, cam_world, imu_world, bat_world,
            bd135_world["fl"], bd135_world["fr"], bd135_world["rl"], bd135_world["rr"],
            motors_world["fl"], motors_world["fr"], motors_world["rl"], motors_world["rr"],
            props_world["fl"], props_world["fr"], props_world["rl"], props_world["rr"],
        ],
    )
    export_step(asm, str(STEP_DIR / "esp32_s3_cam_drone_assembly.step"))

    # Export meter-scaled STLs for the two new CAM parts
    bd.export_stl_meters(chassis_cam, MESH_DIR / "chassis_cam.stl")
    bd.export_stl_meters(cam_local, MESH_DIR / "esp32_s3_cam_module.stl")

    # Compute cam_cad_metadata.json (reusing existing shared inertials)
    base_meta = json.loads((OUT_DIR / "cad_metadata.json").read_text())
    cam_inerts = dict(base_meta["inertials"])
    vol_cm3 = float(chassis_cam.volume) / 1000.0
    cam_ch_mass = vol_cm3 * 0.00124
    cam_inerts["chassis_cam"] = bd.compute_inertia_from_stl(MESH_DIR / "chassis_cam.stl", cam_ch_mass)
    cam_inerts["esp32_s3_cam_module"] = bd.compute_inertia_from_stl(MESH_DIR / "esp32_s3_cam_module.stl", 0.0130)

    cam_meta = {
        "variant": "esp32_s3_cam_drone",
        "frame_convention": base_meta["frame_convention"],
        "ground_clearance_offset_m": base_meta["ground_clearance_offset_m"],
        "wheelbase_diag_mm": base_meta["wheelbase_diag_mm"],
        "camera_lens_xyz_m_in_chassis": [(cam_pos[i] + CAM_LENS_LOCAL[i]) * 0.001 for i in range(3)],
        "camera_fov_h_rad": math.radians(66.0),
        "motors": base_meta["motors"],
        "components": {
            "esp32_s3_cam_module": {"xyz_m": [p * 0.001 for p in cam_pos]},
            "mpu6050_gy521": base_meta["components"]["mpu6050_gy521"],
            "lipo_battery_1s": base_meta["components"]["lipo_battery_1s"],
            **{f"bd135_{ch}": base_meta["components"][f"bd135_{ch}"] for ch in ("fl", "fr", "rl", "rr")},
        },
        "inertials": cam_inerts,
    }
    total_mass = (
        cam_ch_mass
        + 0.0130
        + 0.0021
        + 0.0145
        + 4 * 0.00055
        + 4 * 0.0030
        + 4 * 0.00045
    )
    cam_meta["total_mass_kg"] = total_mass
    (OUT_DIR / "cam_cad_metadata.json").write_text(json.dumps(cam_meta, indent=2))
    print(f"chassis_cam volume = {vol_cm3:.3f} cm^3 -> PLA mass = {cam_ch_mass*1000:.2f} g")
    print(f"CAM Drone Total AUW: {total_mass*1000:.2f} g ({total_mass:.5f} kg)")
    print(f"Camera lens world pos in chassis frame: {np.round(np.array(cam_meta['camera_lens_xyz_m_in_chassis'])*1000, 2)} mm")


if __name__ == "__main__":
    main()
