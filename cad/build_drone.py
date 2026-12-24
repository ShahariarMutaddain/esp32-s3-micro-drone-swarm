#!/usr/bin/env python3
"""
Parametric CAD generator for the ESP32-S3 Micro Quadcopter Drone.

Coordinate convention (ROS REP-103):
  +X = Forward (ESP32-S3 antenna side)
  +Y = Left
  +Z = Up
  Origin = Center of main chassis deck underside plane (Z = 0.0 mm).

Motor layout & spin directions (viewed from +Z looking down):
  FL (+42, +42): CW   (red/blue collar, CW-pitched propeller)
  FR (+42, -42): CCW  (black/white collar, CCW-pitched propeller)
  RL (-42, +42): CCW  (black/white collar, CCW-pitched propeller)
  RR (-42, -42): CW   (red/blue collar, CW-pitched propeller)

Outputs:
  step/chassis.step
  step/esp32_s3_devkit.step
  step/mpu6050_gy521.step
  step/lipo_battery_1s.step
  step/mosfet_ch1_fl.step ... mosfet_ch4_rr.step
  step/motor_fl_cw.step ... motor_rr_cw.step
  step/prop_fl_cw.step ... prop_rr_cw.step
  step/esp32_drone_assembly.step   (colored multi-body assembly, every part movable)
  meshes/<link>.stl                (scaled to meters, in each link's local frame)
  cad_metadata.json                (exact positions, masses, inertias, volumes)
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import trimesh
from build123d import (
    Align,
    Axis,
    Box,
    BuildLine,
    BuildPart,
    BuildSketch,
    CenterArc,
    Circle,
    Color,
    Compound,
    Cylinder,
    Location,
    Locations,
    Mode,
    Plane,
    Polygon,
    Polyline,
    Pos,
    Rectangle,
    RectangleRounded,
    Rot,
    Solid,
    Spline,
    Vector,
    export_step,
    export_stl,
    extrude,
    fillet,
    loft,
    make_face,
)

# =============================================================================
# MASTER PARAMETERS (all units mm unless noted)
# =============================================================================

OUT_DIR = Path("/home/adam/workspace/esp32_s3_drone")
STEP_DIR = OUT_DIR / "step"
MESH_DIR = OUT_DIR / "meshes"
STEP_DIR.mkdir(parents=True, exist_ok=True)
MESH_DIR.mkdir(parents=True, exist_ok=True)

# Motor layout (True-X)
MOTOR_XY = 42.0  # Diagonal wheelbase = 118.79 mm
MOTOR_POSITIONS = {
    "fl": (+MOTOR_XY, +MOTOR_XY, "cw"),
    "fr": (+MOTOR_XY, -MOTOR_XY, "ccw"),
    "rl": (-MOTOR_XY, +MOTOR_XY, "ccw"),
    "rr": (-MOTOR_XY, -MOTOR_XY, "cw"),
}

# Chassis deck
DECK_Z0 = 0.0
DECK_T = 2.5
DECK_TOP = DECK_Z0 + DECK_T  # 2.5 mm
SPINE_L = 66.0
SPINE_W = 29.0
ARM_WIDTH = 6.8
ARM_RIB_W = 2.8
ARM_RIB_H = 2.2

# 720 (7x20 mm) Coreless brushed motor (e.g., RoboticsBD 7x20mm 48,000 RPM)
MOTOR_D = 7.0
MOTOR_R = MOTOR_D / 2.0
MOTOR_H = 20.0
MOTOR_Z_BOT = -4.0
MOTOR_Z_TOP = MOTOR_Z_BOT + MOTOR_H  # 16.0 mm
SHAFT_D = 1.0
SHAFT_H = 5.0

# Motor pod on chassis (sized for Ø7.0 mm 720 coreless can)
POD_ID = 7.18       # slight slide/pinch fit clearance over 7.00 mm motor
POD_OD = 10.6       # 1.71 mm wall thickness
POD_Z_BOT = -3.5
POD_Z_TOP = 12.5
POD_SLIT_W = 0.85

# Propeller (55 mm 2-blade twisted micro prop)
PROP_D = 55.0
PROP_R = PROP_D / 2.0  # 27.5 mm
PROP_HUB_D = 4.4
PROP_HUB_H = 5.0
PROP_Z_BOT = 16.8      # sits 0.8 mm above motor can top on shaft
PROP_Z_MID = PROP_Z_BOT + PROP_HUB_H / 2.0  # 19.3 mm

# Landing feet (integrated onto chassis below motor pods)
GROUND_Z = -15.5       # bottom plane of all 4 feet

# 1S 600mAh LiPo battery (under chassis)
BAT_L = 44.0
BAT_W = 25.0
BAT_H = 9.0
BAT_Z_TOP = -0.5       # 0.5 mm foam pad/clearance under deck
BAT_Z_BOT = BAT_Z_TOP - BAT_H  # -9.5 mm
BAT_CRADLE_CLEAR = 0.35
BAT_WALL_T = 1.5
BAT_LIP_T = 1.5
BAT_LIP_Z_BOT = BAT_Z_BOT - 0.3 - BAT_LIP_T  # -11.3 mm

# MPU6050 (GY-521 module) centered on main deck
IMU_L = 21.2
IMU_W = 16.4
IMU_T = 1.6
IMU_STANDOFF_H = 2.0
IMU_Z_BOT = DECK_TOP + IMU_STANDOFF_H  # 4.5 mm
IMU_Z_TOP = IMU_Z_BOT + IMU_T          # 6.1 mm
IMU_HOLE_SPAN = 15.5
IMU_HOLE_Y = 5.4
IMU_HOLE_D = 3.0

# 4x Low-side NPN BJT Darlington driver channel modules (BD135 TO-126 + SS8050/2N2222A TO-92)
MOS_L = 17.6
MOS_W = 10.6
MOS_T = 1.6
MOS_STAND_H = 0.5
MOS_Z_BOT = DECK_TOP + MOS_STAND_H  # 3.0 mm
MOS_Z_TOP = MOS_Z_BOT + MOS_T       # 4.6 mm
DRIVER_PREFIX = "bjt"
MOSFET_POSITIONS = {
    "fl": (+11.6, +19.8),
    "fr": (+11.6, -19.8),
    "rl": (-11.6, +19.8),
    "rr": (-11.6, -19.8),
}

# ESP32-S3-DevKitC-1 N16R8
ESP_L = 62.74
ESP_W = 25.4
ESP_T = 1.6
ESP_Z_BOT = 10.5
ESP_Z_TOP = ESP_Z_BOT + ESP_T  # 12.1 mm
ESP_HEADER_SPACING = 22.86     # 0.9"
ESP_WROOM_L = 25.5             # 19.2 shield + 6.3 antenna overhang
ESP_WROOM_W = 18.0
ESP_WROOM_H = 3.1
ESP_ANTENNA_OVERHANG = 6.26    # overhangs +X beyond PCB edge


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def safe_solid(shape):
    """Return a single merged Solid or Compound suitable for export."""
    return shape


def make_colored(shape, name, rgba):
    """Tag a build123d shape with label and color."""
    shape.label = name
    shape.color = Color(*rgba)
    return shape


def capsule_2d(p1, p2, width):
    """Create a 2D stadium/capsule face connecting p1 to p2."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    ang = math.degrees(math.atan2(dy, dx))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    with BuildSketch() as sk:
        with Locations((cx, cy)):
            RectangleRounded(length + width, width, radius=width / 2.0 - 0.01, rotation=ang)
    return sk.face()


# =============================================================================
# 1. CHASSIS BUILDER
# =============================================================================

def build_chassis():
    """
    Build the compact X-quad chassis with:
    - Rounded central spine deck with front direction arrow cutout
    - 4 MOSFET wing shelves (2 left, 2 right) with corner retention nubs
    - 4 reinforced diagonal arms with underside stiffening ribs
    - 4 split-clamp 8520 motor pods with wire-egress slots
    - 4 integrated arched landing legs + flat foot pads down to GROUND_Z
    - Under-chassis 1S LiPo battery cradle with strap slots
    - MPU6050 M3 standoffs + header-side support pads
    - 4 ESP32-S3 corner snap-in cradle towers clear of pin headers, USB-C, antenna
    """
    with BuildPart() as p:
        # --- Central spine deck ---
        with BuildSketch(Plane.XY.offset(DECK_Z0)):
            RectangleRounded(SPINE_L, SPINE_W, radius=4.0)
        extrude(amount=DECK_T)

        # --- 4 BJT Driver Wing Shelves ---
        for ch, (mx, my) in MOSFET_POSITIONS.items():
            sy = my
            sx = mx
            with BuildSketch(Plane.XY.offset(DECK_Z0)):
                # Shelf spans cleanly from spine edge into wing for 17.6 x 10.6 mm BD139/SS8050 PCB
                shelf_y_center = (math.copysign(12.0, my) + math.copysign(26.8, my)) / 2.0
                shelf_h = abs(26.8 - 12.0)
                with Locations((sx, shelf_y_center)):
                    RectangleRounded(MOS_L + 3.2, shelf_h, radius=2.2)
            extrude(amount=DECK_T)

        # --- 4 Motor Arms (top deck + underside T-rib) ---
        for key, (mx, my, _spin) in MOTOR_POSITIONS.items():
            sx = math.copysign(22.0, mx)
            sy = math.copysign(10.5, my)
            with BuildSketch(Plane.XY.offset(DECK_Z0)):
                dx, dy = mx - sx, my - sy
                length = math.hypot(dx, dy)
                ang = math.degrees(math.atan2(dy, dx))
                with Locations(((sx + mx) / 2.0, (sy + my) / 2.0)):
                    RectangleRounded(length + ARM_WIDTH * 0.4, ARM_WIDTH, radius=ARM_WIDTH * 0.35, rotation=ang)
            extrude(amount=DECK_T)

            # Underside stiffening rib along arm (starts outside battery bay footprint!)
            t_start = 0.16
            rx1 = sx + (mx - sx) * t_start
            ry1 = sy + (my - sy) * t_start
            with BuildSketch(Plane.XY.offset(DECK_Z0 - ARM_RIB_H)):
                dx, dy = mx - rx1, my - ry1
                length = math.hypot(dx, dy)
                ang = math.degrees(math.atan2(dy, dx))
                with Locations(((rx1 + mx) / 2.0, (ry1 + my) / 2.0)):
                    RectangleRounded(length, ARM_RIB_W, radius=ARM_RIB_W * 0.4, rotation=ang)
            extrude(amount=ARM_RIB_H + 0.05)

        # --- 4 Small diagonal bridge ribs from BJT shelf to spine/arm root ---
        for ch, (mx, my) in MOSFET_POSITIONS.items():
            p1 = (math.copysign(20.6, mx), math.copysign(24.0, my))
            p2 = (math.copysign(27.5, mx), math.copysign(19.0, my))
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            length = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(dy, dx))
            with BuildSketch(Plane.XY.offset(DECK_Z0)):
                with Locations(((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)):
                    RectangleRounded(length + 1.5, 3.0, radius=1.2, rotation=ang)
            extrude(amount=DECK_T)

        # --- 4 Motor Pod Outer Cylinders ---
        for key, (mx, my, _spin) in MOTOR_POSITIONS.items():
            with BuildSketch(Plane.XY.offset(POD_Z_BOT)):
                with Locations((mx, my)):
                    Circle(POD_OD / 2.0)
            extrude(amount=POD_Z_TOP - POD_Z_BOT)

        # --- 4 Integrated Landing Legs & Foot Pads (built BEFORE boring pods!) ---
        for key, (mx, my, _spin) in MOTOR_POSITIONS.items():
            rad_out = math.atan2(my, mx)
            leg_ang = rad_out + (math.radians(38) if mx * my > 0 else math.radians(-38))
            # Anchored cleanly into pod outer wall (bored cleanly afterward)
            top_x = mx + math.cos(leg_ang) * (POD_OD / 2.0 - 0.65)
            top_y = my + math.sin(leg_ang) * (POD_OD / 2.0 - 0.65)
            bot_x = mx + math.cos(leg_ang) * (POD_OD / 2.0 + 1.8)
            bot_y = my + math.sin(leg_ang) * (POD_OD / 2.0 + 1.8)

            with BuildSketch(Plane.XY.offset(POD_Z_BOT + 3.2)) as leg_top:
                with Locations((top_x, top_y)):
                    RectangleRounded(2.8, 2.8, radius=0.8, rotation=math.degrees(leg_ang))
            with BuildSketch(Plane.XY.offset(GROUND_Z + 1.6)) as leg_bot:
                with Locations((bot_x, bot_y)):
                    Circle(2.0)
            loft([leg_top.sketch, leg_bot.sketch])

            # Flat foot pad resting precisely on GROUND_Z
            with BuildSketch(Plane.XY.offset(GROUND_Z)):
                with Locations((bot_x, bot_y)):
                    Circle(2.9)
            extrude(amount=1.8)

        # --- Bore Motor Pods, Pinch Slits & Wire-Egress Slots LAST so bores are 100% clear ---
        for key, (mx, my, _spin) in MOTOR_POSITIONS.items():
            # Clean full-depth bore (Ø8.68 mm)
            with BuildSketch(Plane.XY.offset(POD_Z_BOT - 1.0)):
                with Locations((mx, my)):
                    Circle(POD_ID / 2.0)
            extrude(amount=(POD_Z_TOP - POD_Z_BOT) + 2.0, mode=Mode.SUBTRACT)

            # Outer pinch expansion slit (radial outward at 45 deg)
            ang = math.degrees(math.atan2(my, mx))
            rad = math.radians(ang)
            cx = mx + math.cos(rad) * (POD_OD / 2.0)
            cy = my + math.sin(rad) * (POD_OD / 2.0)
            with BuildSketch(Plane.XY.offset(POD_Z_BOT - 0.5)):
                with Locations((cx, cy)):
                    Rectangle(POD_OD * 0.55, POD_SLIT_W, rotation=ang)
            extrude(amount=(POD_Z_TOP - POD_Z_BOT) + 1.0, mode=Mode.SUBTRACT)

            # Inner lower wire-egress slot facing toward chassis center
            ang_in = ang + 180.0
            rad_in = math.radians(ang_in)
            wx = mx + math.cos(rad_in) * (POD_OD / 2.0 - 0.5)
            wy = my + math.sin(rad_in) * (POD_OD / 2.0 - 0.5)
            with BuildSketch(Plane.XY.offset(POD_Z_BOT - 0.5)):
                with Locations((wx, wy)):
                    Rectangle(4.0, 2.8, rotation=ang_in)
            extrude(amount=4.5, mode=Mode.SUBTRACT)

        # --- Under-Chassis 1S LiPo Battery Cradle ---
        inner_y = BAT_W / 2.0 + BAT_CRADLE_CLEAR  # 12.85 mm
        wall_y_mid = inner_y + BAT_WALL_T / 2.0   # 13.6 mm
        cradle_h = abs(BAT_LIP_Z_BOT)             # 11.3 mm
        for side in (-1, 1):
            # 2 cradle brackets per long side (leaves center open for velcro strap)
            for bx in (-14.5, 14.5):
                with BuildSketch(Plane.XY.offset(BAT_LIP_Z_BOT)):
                    with Locations((bx, side * wall_y_mid)):
                        RectangleRounded(11.0, BAT_WALL_T, radius=0.4)
                extrude(amount=cradle_h)
                # Bottom retention lip pointing inward
                lip_w = 2.8
                lip_y_mid = side * (inner_y - lip_w / 2.0 + BAT_WALL_T)
                with BuildSketch(Plane.XY.offset(BAT_LIP_Z_BOT)):
                    with Locations((bx, lip_y_mid)):
                        RectangleRounded(11.0, lip_w + BAT_WALL_T, radius=0.4)
                extrude(amount=BAT_LIP_T)

            # Front end-stop wall (+X side of battery, open on -X for slide-in!)
            with BuildSketch(Plane.XY.offset(BAT_LIP_Z_BOT)):
                with Locations((BAT_L / 2.0 + BAT_CRADLE_CLEAR + 0.8, side * 7.5)):
                    RectangleRounded(1.6, 5.5, radius=0.4)
            extrude(amount=cradle_h)

        # --- Lightening & Strap Cutouts in Spine Deck ---
        # Front orientation arrow cutout near +X nose
        with BuildSketch(Plane.XY.offset(DECK_Z0 - 0.5)):
            with Locations((28.0, 0.0)):
                Polygon([(2.6, 0.0), (-1.4, 2.3), (-1.4, -2.3)])
        extrude(amount=DECK_T + 1.0, mode=Mode.SUBTRACT)

        # Small velcro strap slots on deck edges outside battery cradle
        for side in (-1, 1):
            with BuildSketch(Plane.XY.offset(DECK_Z0 - 0.5)):
                with Locations((0.0, side * 12.6)):
                    RectangleRounded(10.0, 1.8, radius=0.6)
            extrude(amount=DECK_T + 1.0, mode=Mode.SUBTRACT)

        # Weight-saving cutouts under ESP32 area (avoiding MPU6050 holes!)
        for cx in (-17.5, 17.5):
            with BuildSketch(Plane.XY.offset(DECK_Z0 - 0.5)):
                with Locations((cx, 0.0)):
                    RectangleRounded(7.5, 12.0, radius=2.0)
            extrude(amount=DECK_T + 1.0, mode=Mode.SUBTRACT)

        # --- MPU6050 Mounting Standoffs (2 M3 bosses + 2 flat support pads) ---
        for hx in (-IMU_HOLE_SPAN / 2.0, +IMU_HOLE_SPAN / 2.0):
            # M3 standoff boss
            with BuildSketch(Plane.XY.offset(DECK_TOP)):
                with Locations((hx, IMU_HOLE_Y)):
                    Circle(2.7)
            extrude(amount=IMU_STANDOFF_H)
            # Pilot hole (2.5 mm for M3 self-tap / thread)
            with BuildSketch(Plane.XY.offset(DECK_Z0 - 0.2)):
                with Locations((hx, IMU_HOLE_Y)):
                    Circle(1.25)
            extrude(amount=DECK_T + IMU_STANDOFF_H + 0.5, mode=Mode.SUBTRACT)

            # Rear support pad (no hole, supports opposite edge of GY-521)
            with BuildSketch(Plane.XY.offset(DECK_TOP)):
                with Locations((hx, -IMU_HOLE_Y)):
                    Circle(2.0)
            extrude(amount=IMU_STANDOFF_H)

        # --- 4 MOSFET Module Bays (corner stand pads + retention nubs) ---
        for ch, (mx, my) in MOSFET_POSITIONS.items():
            # 4 tiny raised stand pads under PCB corners
            for dx in (-MOS_L / 2.0 + 1.3, +MOS_L / 2.0 - 1.3):
                for dy in (-MOS_W / 2.0 + 1.2, +MOS_W / 2.0 - 1.2):
                    with BuildSketch(Plane.XY.offset(DECK_TOP)):
                        with Locations((mx + dx, my + dy)):
                            RectangleRounded(2.0, 2.0, radius=0.4)
                    extrude(amount=MOS_STAND_H)
            # Low outer edge retention nubs (0.25 mm gap around 12x9 PCB)
            nub_h = 1.6
            for dx in (-MOS_L / 2.0 - 0.75, +MOS_L / 2.0 + 0.75):
                with BuildSketch(Plane.XY.offset(DECK_TOP)):
                    with Locations((mx + dx, my)):
                        RectangleRounded(1.0, 3.6, radius=0.35)
                extrude(amount=nub_h)
            for dy in (-MOS_W / 2.0 - 0.75, +MOS_W / 2.0 + 0.75):
                with BuildSketch(Plane.XY.offset(DECK_TOP)):
                    with Locations((mx, my + dy)):
                        RectangleRounded(4.0, 1.0, radius=0.35)
                extrude(amount=nub_h)

        # --- 4 ESP32-S3 Corner Snap-In Cradle Towers ---
        # Positioned at X = -30.0 and +29.5 (completely clear of 2x22 pin headers
        # which span X in [-27.8, +27.8] along Y = +-11.43 mm!)
        esp_tower_xs = (-30.0, +29.5)
        for tx in esp_tower_xs:
            for side in (-1, 1):
                # Main corner column on spine deck up to ESP_Z_BOT (10.5 mm)
                with BuildSketch(Plane.XY.offset(DECK_TOP)):
                    with Locations((tx, side * 12.6)):
                        RectangleRounded(2.8, 3.2, radius=0.5)
                extrude(amount=ESP_Z_BOT - DECK_TOP)
                # Outer retention lip rising alongside PCB edge (0.25 mm clearance at Y=12.95)
                with BuildSketch(Plane.XY.offset(ESP_Z_BOT - 0.1)):
                    with Locations((tx, side * 13.6)):
                        RectangleRounded(2.8, 1.3, radius=0.4)
                extrude(amount=ESP_T + 0.8)
                # Gentle upper snap barb inward over PCB top corner
                with BuildSketch(Plane.XY.offset(ESP_Z_TOP + 0.18)):
                    with Locations((tx, side * 12.75)):
                        RectangleRounded(2.4, 0.75, radius=0.2)
                extrude(amount=0.45)

        # Front/Rear axial stop tabs near corners (leaving USB-C & antenna wide open!)
        for side in (-1, 1):
            with BuildSketch(Plane.XY.offset(ESP_Z_BOT - 0.9)):
                with Locations((ESP_L / 2.0 + 0.85, side * 11.4)):
                    RectangleRounded(1.2, 2.2, radius=0.35)
            extrude(amount=ESP_T + 1.1)
            with BuildSketch(Plane.XY.offset(ESP_Z_BOT - 0.9)):
                with Locations((-ESP_L / 2.0 - 0.85, side * 11.4)):
                    RectangleRounded(1.2, 2.2, radius=0.35)
            extrude(amount=ESP_T + 1.1)

        # Smooth tie bridge connecting axial stop tabs to corner columns (clear of PCB bottom)
        for side in (-1, 1):
            with BuildSketch(Plane.XY.offset(ESP_Z_BOT - 0.9)):
                with Locations((30.8, side * 12.1)):
                    RectangleRounded(3.2, 1.8, radius=0.35)
            extrude(amount=0.88)
            with BuildSketch(Plane.XY.offset(ESP_Z_BOT - 0.9)):
                with Locations((-31.0, side * 12.1)):
                    RectangleRounded(3.0, 1.8, radius=0.35)
            extrude(amount=0.88)

    return p.part


# =============================================================================
# 2. ESP32-S3-DevKitC-1 N16R8
# =============================================================================

def build_esp32_s3():
    """
    Model in LOCAL frame centered at PCB X=0, Y=0, bottom face Z=0.
    +X points forward (PCB antenna overhang).
    """
    parts = []
    # Main dark-matte-black PCB (62.74 x 25.4 x 1.6 mm)
    with BuildPart() as pcb:
        with BuildSketch(Plane.XY):
            RectangleRounded(ESP_L, ESP_W, radius=1.0)
        extrude(amount=ESP_T)
    parts.append(make_colored(pcb.part, "esp32_pcb", (0.09, 0.13, 0.20, 1.0)))

    # ESP32-S3-WROOM-1-N16R8 RF shield + antenna substrate overhanging +X
    wroom_x_rear = ESP_L / 2.0 + ESP_ANTENNA_OVERHANG - ESP_WROOM_L  # ~12.11 mm
    shield_l = ESP_WROOM_L - ESP_ANTENNA_OVERHANG  # 19.24 mm
    shield_cx = wroom_x_rear + shield_l / 2.0
    ant_cx = wroom_x_rear + shield_l + ESP_ANTENNA_OVERHANG / 2.0

    with BuildPart() as wroom_sub:
        with BuildSketch(Plane.XY.offset(ESP_T)):
            with Locations((wroom_x_rear + ESP_WROOM_L / 2.0, 0.0)):
                RectangleRounded(ESP_WROOM_L, ESP_WROOM_W, radius=0.3)
        extrude(amount=0.8)
    parts.append(make_colored(wroom_sub.part, "esp32_wroom_pcb", (0.10, 0.11, 0.12, 1.0)))

    with BuildPart() as shield:
        with BuildSketch(Plane.XY.offset(ESP_T + 0.8)):
            with Locations((shield_cx, 0.0)):
                RectangleRounded(shield_l - 0.8, ESP_WROOM_W - 1.2, radius=0.5)
        extrude(amount=ESP_WROOM_H - 0.8)
    parts.append(make_colored(shield.part, "esp32_rf_shield", (0.76, 0.78, 0.80, 1.0)))

    # Gold meander antenna strip on overhang
    with BuildPart() as ant:
        with BuildSketch(Plane.XY.offset(ESP_T + 0.8)):
            with Locations((ant_cx, 0.0)):
                Rectangle(ESP_ANTENNA_OVERHANG - 1.6, ESP_WROOM_W - 3.6)
        extrude(amount=0.15)
    parts.append(make_colored(ant.part, "esp32_antenna", (0.85, 0.68, 0.25, 1.0)))

    # Dual USB-C ports at rear (-X edge)
    with BuildPart() as usbs:
        for uy in (-5.6, +5.6):
            with BuildSketch(Plane.XY.offset(ESP_T)):
                with Locations((-ESP_L / 2.0 + 3.2, uy)):
                    RectangleRounded(7.4, 8.9, radius=0.6)
            extrude(amount=3.1)
    parts.append(make_colored(usbs.part, "esp32_usbc", (0.72, 0.74, 0.77, 1.0)))

    # BOOT & RST tactile buttons near rear
    with BuildPart() as btns:
        for by in (-7.2, +7.2):
            with BuildSketch(Plane.XY.offset(ESP_T)):
                with Locations((-19.5, by)):
                    RectangleRounded(3.8, 3.0, radius=0.3)
            extrude(amount=1.6)
    parts.append(make_colored(btns.part, "esp32_buttons", (0.82, 0.82, 0.80, 1.0)))

    # WS2812 RGB LED + voltage regulator IC
    with BuildPart() as ic_block:
        with BuildSketch(Plane.XY.offset(ESP_T)):
            with Locations((4.0, 0.0)):
                Rectangle(5.0, 5.0)
        extrude(amount=1.1)
        with BuildSketch(Plane.XY.offset(ESP_T)):
            with Locations((-10.5, 0.0)):
                Rectangle(6.5, 3.5)
        extrude(amount=1.5)
        with BuildSketch(Plane.XY.offset(ESP_T)):
            with Locations((-10.0, 6.2)):
                Rectangle(4.5, 4.5)
        extrude(amount=0.9)
    parts.append(make_colored(ic_block.part, "esp32_ics", (0.20, 0.22, 0.24, 1.0)))

    # 2x22 low-profile header strips (clean non-overlapping underside + topside pins)
    with BuildPart() as headers:
        pin_x_start = -26.67
        for side in (-1, 1):
            hy = side * (ESP_HEADER_SPACING / 2.0)  # +-11.43 mm
            # Plastic rail strip flush under PCB bottom (Z in [-1.4, 0.0])
            with BuildSketch(Plane.XY.offset(-1.4)):
                with Locations((pin_x_start + 21 * 2.54 / 2.0, hy)):
                    Rectangle(21 * 2.54 + 2.0, 2.2)
            extrude(amount=1.4)
            # Individual gold solder stubs above PCB top & below plastic rail (non-overlapping!)
            for i in range(22):
                px = pin_x_start + i * 2.54
                with BuildSketch(Plane.XY.offset(-2.4)):
                    with Locations((px, hy)):
                        Rectangle(0.64, 0.64)
                extrude(amount=1.0)
                with BuildSketch(Plane.XY.offset(ESP_T)):
                    with Locations((px, hy)):
                        Rectangle(0.64, 0.64)
                extrude(amount=0.8)
    parts.append(make_colored(headers.part, "esp32_headers", (0.85, 0.70, 0.26, 1.0)))

    return Compound(label="esp32_s3_devkit", children=parts)


# =============================================================================
# 3. MPU6050 IMU MODULE (GY-521)
# =============================================================================

def build_mpu6050():
    """Local frame centered on PCB X=0, Y=0, bottom face Z=0."""
    parts = []
    # Classic blue GY-521 PCB with 2 M3 mounting holes
    with BuildPart() as pcb:
        with BuildSketch(Plane.XY):
            RectangleRounded(IMU_L, IMU_W, radius=1.0)
        extrude(amount=IMU_T)
        for hx in (-IMU_HOLE_SPAN / 2.0, +IMU_HOLE_SPAN / 2.0):
            with BuildSketch(Plane.XY.offset(-0.2)):
                with Locations((hx, IMU_HOLE_Y)):
                    Circle(IMU_HOLE_D / 2.0)
            extrude(amount=IMU_T + 0.4, mode=Mode.SUBTRACT)
    parts.append(make_colored(pcb.part, "mpu6050_pcb", (0.08, 0.30, 0.68, 1.0)))

    # QFN-24 MPU6050 IC centered at (0, 0)
    with BuildPart() as chip:
        with BuildSketch(Plane.XY.offset(IMU_T)):
            with Locations((0.0, 0.0)):
                RectangleRounded(4.0, 4.0, radius=0.2)
        extrude(amount=0.9)
    parts.append(make_colored(chip.part, "mpu6050_ic", (0.14, 0.14, 0.16, 1.0)))

    # Small regulator + passive SMD blocks + green power LED
    with BuildPart() as smd:
        with BuildSketch(Plane.XY.offset(IMU_T)):
            with Locations((-5.2, 0.0)):
                Rectangle(2.8, 1.6)
            with Locations((5.2, -1.0)):
                Rectangle(2.0, 1.2)
            with Locations((5.2, +1.2)):
                Rectangle(2.0, 1.2)
        extrude(amount=0.8)
    parts.append(make_colored(smd.part, "mpu6050_smd", (0.28, 0.28, 0.30, 1.0)))

    # Low-profile 8-pin header bar along -Y edge (clipped vertical stubs <= Z=3.4 mm)
    with BuildPart() as hdr:
        with BuildSketch(Plane.XY.offset(IMU_T)):
            with Locations((0.0, -IMU_W / 2.0 + 1.5)):
                Rectangle(8 * 2.54 - 0.3, 2.2)
        extrude(amount=1.4)
        for i in range(8):
            px = (i - 3.5) * 2.54
            with BuildSketch(Plane.XY.offset(IMU_T + 1.4)):
                with Locations((px, -IMU_W / 2.0 + 1.5)):
                    Rectangle(0.64, 0.64)
            extrude(amount=0.7)
    parts.append(make_colored(hdr.part, "mpu6050_header", (0.86, 0.72, 0.24, 1.0)))

    return Compound(label="mpu6050_gy521", children=parts)


# =============================================================================
# 4. 1S LiPo BATTERY (3.7V 600mAh)
# =============================================================================

def build_lipo_battery():
    """Local frame centered at pouch X=0, Y=0, Z=0 (spans Z in [-BAT_H/2, +BAT_H/2])."""
    parts = []
    # Silver aluminum foil pouch cell (stops cleanly at rear Kapton collar X = -BAT_L/2 + 3.6)
    kapton_l = 3.6
    pouch_l = BAT_L - kapton_l
    pouch_cx = kapton_l / 2.0
    with BuildPart() as cell:
        with BuildSketch(Plane.XY.offset(-BAT_H / 2.0)):
            with Locations((pouch_cx, 0.0)):
                RectangleRounded(pouch_l, BAT_W, radius=1.6)
        extrude(amount=BAT_H)
    parts.append(make_colored(cell.part, "lipo_pouch", (0.76, 0.78, 0.81, 1.0)))

    # Amber Kapton protection tape collar flush against rear of pouch
    with BuildPart() as tape:
        with BuildSketch(Plane.XY.offset(-BAT_H / 2.0 + 0.3)):
            with Locations((-BAT_L / 2.0 + kapton_l / 2.0, 0.0)):
                RectangleRounded(kapton_l, BAT_W - 0.6, radius=0.6)
        extrude(amount=BAT_H - 0.6)
    parts.append(make_colored(tape.part, "lipo_kapton", (0.88, 0.62, 0.14, 1.0)))

    # Red / black lead stubs spanning cleanly between Kapton (-22.0) and JST plug (-24.2)
    wire_l = 2.2
    with BuildPart() as wire_r:
        with BuildSketch(Plane.YZ.offset(-BAT_L / 2.0 - wire_l)):
            with Locations((1.5, 0.0)):
                Circle(0.65)
        extrude(amount=wire_l)
    parts.append(make_colored(wire_r.part, "lipo_wire_pos", (0.82, 0.14, 0.14, 1.0)))

    with BuildPart() as wire_b:
        with BuildSketch(Plane.YZ.offset(-BAT_L / 2.0 - wire_l)):
            with Locations((-1.5, 0.0)):
                Circle(0.65)
        extrude(amount=wire_l)
    parts.append(make_colored(wire_b.part, "lipo_wire_neg", (0.14, 0.14, 0.16, 1.0)))

    # Micro JST-PH plug flush against wire ends
    plug_l = 5.4
    with BuildPart() as plug:
        with BuildSketch(Plane.XY.offset(-2.0)):
            with Locations((-BAT_L / 2.0 - wire_l - plug_l / 2.0, 0.0)):
                RectangleRounded(plug_l, 6.2, radius=0.4)
        extrude(amount=4.0)
    parts.append(make_colored(plug.part, "lipo_jst_plug", (0.92, 0.90, 0.86, 1.0)))

    return Compound(label="lipo_battery_1s", children=parts)


# =============================================================================
# 5. SINGLE LOW-SIDE NPN BJT TRANSISTOR DRIVER CHANNEL (BD135 + SS8050/2N2222A)
# =============================================================================

def build_mosfet_channel(channel_name):
    """
    Compact 17.6 x 10.6 x 1.6 mm single-channel NPN BJT Darlington driver PCB:
    - BD135 (TO-126 / SOT-32, 45V 1.5A) power NPN transistor lying flat (10.8 x 7.8 x 3.0 mm,
      Ø3.2 mm heatsink tab hole, brushed metal back-plate, 3 flat-formed leads @ 2.29 mm pitch)
    - SS8050 / 2N2222A (TO-92) pre-driver NPN transistor (D-body on 3 wire legs)
    - SS14 / 1N5819 flyback Schottky diode
    - Base current-limiting (100-220 ohm) + pull-down (10k ohm) resistors
    - 2-pin motor output pads + 3-pin control pads (VCC, GND, PWM)
    Local frame: centered at X=0, Y=0, bottom face Z=0.
    """
    parts = []
    # Forest green FR-4 PCB
    with BuildPart() as pcb:
        with BuildSketch(Plane.XY):
            RectangleRounded(MOS_L, MOS_W, radius=0.6)
        extrude(amount=MOS_T)
    parts.append(make_colored(pcb.part, f"{channel_name}_pcb", (0.08, 0.44, 0.22, 1.0)))

    # BD139 (TO-126) brushed metal collector/heatsink back-plate flush on PCB (X in [-8.0, +2.8])
    bd_cx = -2.6
    bd_l, bd_w = 10.8, 7.8
    hole_x = bd_cx - 1.6  # near upper tab end (-4.2)
    with BuildPart() as bd_plate:
        with BuildSketch(Plane.XY.offset(MOS_T)):
            with Locations((bd_cx, 0.0)):
                RectangleRounded(bd_l, bd_w, radius=0.25)
        extrude(amount=0.4)
        with BuildSketch(Plane.XY.offset(MOS_T - 0.1)):
            with Locations((hole_x, 0.0)):
                Circle(1.6)
        extrude(amount=0.7, mode=Mode.SUBTRACT)
    parts.append(make_colored(bd_plate.part, f"{channel_name}_bd135_tab", (0.76, 0.79, 0.82, 1.0)))

    # BD135 (TO-126) black molded epoxy body above plate (Z in [2.0, 4.6])
    with BuildPart() as bd_body:
        with BuildSketch(Plane.XY.offset(MOS_T + 0.4)):
            with Locations((bd_cx, 0.0)):
                RectangleRounded(bd_l, bd_w, radius=0.35)
        extrude(amount=2.6)
        with BuildSketch(Plane.XY.offset(MOS_T + 0.3)):
            with Locations((hole_x, 0.0)):
                Circle(1.6)
        extrude(amount=2.9, mode=Mode.SUBTRACT)
    parts.append(make_colored(bd_body.part, f"{channel_name}_bd135_body", (0.12, 0.12, 0.14, 1.0)))

    # 3 flat-formed tinned E-C-B leads exiting +X edge of BD135 (X in [2.8, 3.8], pitch 2.29 mm)
    with BuildPart() as bd_leads:
        for ly in (-2.29, 0.0, +2.29):
            with BuildSketch(Plane.XY.offset(MOS_T)):
                with Locations((3.3, ly)):
                    Rectangle(1.0, 0.75)
            extrude(amount=0.5)
    parts.append(make_colored(bd_leads.part, f"{channel_name}_bd135_leads", (0.78, 0.80, 0.82, 1.0)))

    # SS8050 / 2N2222A (TO-92) D-shaped pre-driver transistor (tucked cleanly inside PCB corner)
    t92_x, t92_y = 5.75, 2.00
    with BuildPart() as t92_legs:
        for dy in (-1.27, 0.0, +1.27):
            with BuildSketch(Plane.XY.offset(MOS_T)):
                with Locations((t92_x + 0.10, t92_y + dy)):
                    Circle(0.24)
            extrude(amount=1.2)
    parts.append(make_colored(t92_legs.part, f"{channel_name}_to92_legs", (0.78, 0.80, 0.82, 1.0)))

    with BuildPart() as t92_body:
        with BuildSketch(Plane.XY.offset(MOS_T + 1.2)):
            with Locations((t92_x, t92_y)):
                Circle(2.15)
            # Clip flat face on +X side so total depth is ~3.65 mm
            with Locations((t92_x + 2.15, t92_y)):
                Rectangle(1.30, 5.0, mode=Mode.SUBTRACT)
        extrude(amount=4.58)
    parts.append(make_colored(t92_body.part, f"{channel_name}_ss8050_body", (0.14, 0.14, 0.17, 1.0)))

    # Flyback Schottky diode (SS14 / 1N5819 style)
    with BuildPart() as diode:
        with BuildSketch(Plane.XY.offset(MOS_T)):
            with Locations((5.9, -1.6)):
                RectangleRounded(3.0, 2.0, radius=0.2)
        extrude(amount=1.4)
    parts.append(make_colored(diode.part, f"{channel_name}_diode", (0.18, 0.18, 0.20, 1.0)))

    # Base current-limit & pull-down resistors
    with BuildPart() as res:
        with BuildSketch(Plane.XY.offset(MOS_T)):
            with Locations((4.8, -3.6)):
                Rectangle(1.8, 1.0)
            with Locations((7.1, -3.6)):
                Rectangle(1.8, 1.0)
        extrude(amount=0.65)
    parts.append(make_colored(res.part, f"{channel_name}_res", (0.20, 0.28, 0.42, 1.0)))

    # Gold motor output + control input solder pads
    with BuildPart() as pads:
        for px in (4.5, 6.2):
            with BuildSketch(Plane.XY.offset(MOS_T)):
                with Locations((px, -4.6)):
                    Circle(0.50)
            extrude(amount=0.28)
        for px in (-6.6, -4.2, -1.8):
            with BuildSketch(Plane.XY.offset(MOS_T)):
                with Locations((px, -4.6)):
                    Rectangle(1.1, 0.85)
            extrude(amount=0.2)
    parts.append(make_colored(pads.part, f"{channel_name}_pads", (0.88, 0.72, 0.24, 1.0)))

    return Compound(label=channel_name, children=parts)


# =============================================================================
# 6. 720 (7x20 mm) CORELESS BRUSHED MOTOR
# =============================================================================

def build_motor_8520(label_name, spin_dir):
    """
    720 (7x20 mm) coreless brushed motor: Ø7.0 x 20.0 mm can, Ø1.0 x 5.0 mm output shaft.
    Local frame: centered at X=0, Y=0, bottom of can at Z=0, top at Z=20.0,
    shaft extends from Z=20.5 to Z=25.0.
    CW end-cap ring: red/blue; CCW end-cap ring: black/white.
    """
    parts = []
    # Brushed nickel/aluminum cylindrical can
    with BuildPart() as can:
        with BuildSketch(Plane.XY.offset(1.2)):
            Circle(MOTOR_R)
        extrude(amount=MOTOR_H - 1.2)
        # Bearing boss on top
        with BuildSketch(Plane.XY.offset(MOTOR_H)):
            Circle(1.55)
        extrude(amount=0.5)
    parts.append(make_colored(can.part, f"{label_name}_can", (0.78, 0.80, 0.84, 1.0)))

    # Color-coded rear end-cap (CW = Red, CCW = Dark Slate/Black)
    cap_color = (0.82, 0.16, 0.14, 1.0) if spin_dir == "cw" else (0.16, 0.18, 0.22, 1.0)
    with BuildPart() as cap:
        with BuildSketch(Plane.XY):
            Circle(MOTOR_R - 0.05)
        extrude(amount=1.2)
    parts.append(make_colored(cap.part, f"{label_name}_endcap", cap_color))

    # Steel output shaft (Ø1.0 mm, starts flush at top of bearing boss Z = MOTOR_H + 0.5)
    with BuildPart() as shaft:
        with BuildSketch(Plane.XY.offset(MOTOR_H + 0.5)):
            Circle(SHAFT_D / 2.0)
        extrude(amount=SHAFT_H - 0.5)
    parts.append(make_colored(shaft.part, f"{label_name}_shaft", (0.58, 0.60, 0.64, 1.0)))

    # Short twin lead wire stubs flush with bottom of end-cap (Z in [-2.0, 0.0])
    lead_c1 = (0.85, 0.12, 0.12, 1.0) if spin_dir == "cw" else (0.90, 0.90, 0.92, 1.0)
    lead_c2 = (0.12, 0.35, 0.85, 1.0) if spin_dir == "cw" else (0.12, 0.12, 0.14, 1.0)
    with BuildPart() as w1:
        with BuildSketch(Plane.XY.offset(-2.0)):
            with Locations((1.3, 0.0)):
                Circle(0.45)
        extrude(amount=2.0)
    parts.append(make_colored(w1.part, f"{label_name}_wire1", lead_c1))

    with BuildPart() as w2:
        with BuildSketch(Plane.XY.offset(-2.0)):
            with Locations((-1.3, 0.0)):
                Circle(0.45)
        extrude(amount=2.0)
    parts.append(make_colored(w2.part, f"{label_name}_wire2", lead_c2))

    return Compound(label=label_name, children=parts)


# =============================================================================
# 7. 55 mm 2-BLADE TWISTED PROPELLER (TRUE CW / CCW PITCH)
# =============================================================================

def build_propeller(label_name, spin_dir, rgba):
    """
    True pitched 55 mm 2-blade micro drone propeller.
    Local frame: hub centered at X=0, Y=0, Z in [-PROP_HUB_H/2, +PROP_HUB_H/2].

    Pitch sign check (ROS REP-103: +Z is UP):
      - CW (viewed from +Z looking down): blade along +X moves toward -Y.
        To push air DOWN (-Z) for UP (+Z) lift, leading edge (-Y) must be HIGHER (+Z)
        than trailing edge (+Y).
        Positive rotation around +X (right-hand rule) lifts +Y UP and pushes -Y DOWN,
        so CW blade uses NEGATIVE twist angle around +X.
      - CCW (viewed from +Z looking down): blade along +X moves toward +Y.
        Leading edge (+Y) must be HIGHER (+Z) than trailing edge (-Y),
        so CCW blade uses POSITIVE twist angle around +X.
    """
    twist_sign = -1.0 if spin_dir == "cw" else +1.0

    # Build hub cylinder with shaft bore
    with BuildPart() as prop:
        with BuildSketch(Plane.XY.offset(-PROP_HUB_H / 2.0)):
            Circle(PROP_HUB_D / 2.0)
        extrude(amount=PROP_HUB_H)
        # Small nose cap dome/taper on top
        with BuildSketch(Plane.XY.offset(PROP_HUB_H / 2.0)) as cap_b:
            Circle(PROP_HUB_D / 2.0)
        with BuildSketch(Plane.XY.offset(PROP_HUB_H / 2.0 + 1.0)) as cap_t:
            Circle(PROP_HUB_D / 2.0 - 0.8)
        loft([cap_b.sketch, cap_t.sketch])

        # Two symmetric smooth twisted elliptical-airfoil blades along +X and -X
        radii = [1.8, 7.0, 14.0, 21.0, PROP_R - 1.0, PROP_R]
        chords = [3.8, 7.6, 8.6, 7.2, 4.5, 2.2]
        thicks = [1.45, 1.25, 1.05, 0.88, 0.72, 0.58]
        pitches = [26.0, 22.0, 17.5, 13.5, 10.5, 8.0]  # deg

        # Smooth twist loft (outside main prop BuildPart context)
    with BuildPart() as blade_bp:
            sections = []
            for r, c, t, deg in zip(radii, chords, thicks, pitches):
                ang_rad = math.radians(twist_sign * deg)
                pts = []
                n_pts = 20
                for i in range(n_pts):
                    th = 2.0 * math.pi * i / n_pts
                    y0 = (c / 2.0) * math.cos(th)
                    # Clean smooth biconvex airfoil section (no ripple)
                    z0 = (t / 2.0) * math.sin(th)
                    yr = y0 * math.cos(ang_rad) - z0 * math.sin(ang_rad)
                    zr = y0 * math.sin(ang_rad) + z0 * math.cos(ang_rad)
                    pts.append((yr, zr))
                pl = Plane(origin=(r, 0.0, 0.0), x_dir=(0, 1, 0), z_dir=(1, 0, 0))
                with BuildSketch(pl) as s:
                    with BuildLine():
                        Spline(pts, periodic=True)
                    make_face()
                sections.append(s.sketch)
            loft(sections, clean=True)
        # Bore central blind shaft hole (Z_local from -2.5 to +1.9, clears shaft tip)
    combined = prop.part + blade_bp.part + blade_bp.part.rotate(Axis.Z, 180.0)
    with BuildPart() as hole_bp:
        with BuildSketch(Plane.XY.offset(-PROP_HUB_H / 2.0 - 0.2)):
            Circle(0.55)
        extrude(amount=PROP_HUB_H - 0.3)
    combined = combined - hole_bp.part

    return make_colored(combined, label_name, rgba)


# =============================================================================
# INERTIA & MESH EXPORT HELPERS
# =============================================================================

def compute_inertia_from_stl(stl_path_m, target_mass_kg):
    """
    Use trimesh on the meter-scaled STL mesh to compute realistic center of mass
    and principal/Cartesian inertia tensor scaled uniformly to target_mass_kg.
    """
    mesh = trimesh.load(str(stl_path_m), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    vol_m3 = abs(float(mesh.volume))
    if not mesh.is_watertight or vol_m3 < 1e-12:
        # Fallback to bounding-box uniform inertia
        ext = mesh.extents
        lx, ly, lz = float(ext[0]), float(ext[1]), float(ext[2])
        ixx = target_mass_kg * (ly**2 + lz**2) / 12.0
        iyy = target_mass_kg * (lx**2 + lz**2) / 12.0
        izz = target_mass_kg * (lx**2 + ly**2) / 12.0
        com = [float(v) for v in mesh.bounding_box.centroid]
        return {
            "mass_kg": target_mass_kg,
            "com_m": com,
            "inertia": {"ixx": ixx, "ixy": 0.0, "ixz": 0.0, "iyy": iyy, "iyz": 0.0, "izz": izz},
            "volume_cm3": vol_m3 * 1e6,
            "watertight": bool(mesh.is_watertight),
            "method": "bbox_fallback",
        }
    density = target_mass_kg / vol_m3
    mesh.density = density
    mp = mesh.mass_properties
    I = mp.inertia
    return {
        "mass_kg": float(target_mass_kg),
        "com_m": [float(v) for v in mp.center_mass],
        "inertia": {
            "ixx": float(I[0, 0]),
            "ixy": float(I[0, 1]),
            "ixz": float(I[0, 2]),
            "iyy": float(I[1, 1]),
            "iyz": float(I[1, 2]),
            "izz": float(I[2, 2]),
        },
        "volume_cm3": float(vol_m3 * 1e6),
        "watertight": True,
        "method": "mesh_exact",
    }


def export_stl_meters(shape, out_path):
    """Export build123d shape (mm) to binary STL scaled to meters (0.001x)."""
    tmp_mm = out_path.with_suffix(".mm.stl")
    export_stl(shape, str(tmp_mm), tolerance=0.05, angular_tolerance=0.25)
    mesh = trimesh.load(str(tmp_mm), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    mesh.apply_scale(0.001)
    mesh.export(str(out_path))
    tmp_mm.unlink(missing_ok=True)
    return out_path


# =============================================================================
# MAIN ASSEMBLY BUILD
# =============================================================================

def main():
    print("Building chassis...")
    chassis = make_colored(build_chassis(), "chassis", (0.18, 0.20, 0.24, 1.0))
    n_sol = len(chassis.solids())
    assert n_sol == 1, f"ERROR: chassis split into {n_sol} solids! Check boolean cuts."
    assert chassis.volume > 10000.0, f"ERROR: chassis volume unexpectedly small ({chassis.volume:.1f} mm^3)!"

    print("Building ESP32-S3-DevKitC-1 N16R8...")
    esp32_local = build_esp32_s3()
    esp32_pos = (0.0, 0.0, ESP_Z_BOT)
    esp32_world = esp32_local.moved(Pos(*esp32_pos))

    print("Building MPU6050 (GY-521)...")
    imu_local = build_mpu6050()
    imu_pos = (0.0, 0.0, IMU_Z_BOT)
    imu_world = imu_local.moved(Pos(*imu_pos))

    print("Building 1S 600mAh LiPo battery...")
    bat_local = build_lipo_battery()
    bat_pos = (0.0, 0.0, (BAT_Z_BOT + BAT_Z_TOP) / 2.0)  # -5.0 mm
    bat_world = bat_local.moved(Pos(*bat_pos))

    print("Building 4x Low-Side NPN BJT transistor driver channels (BD135 + SS8050)...")
    mosfets_local = {}
    mosfets_world = {}
    for ch, (mx, my) in MOSFET_POSITIONS.items():
        name = f"{DRIVER_PREFIX}_{ch}"
        m_loc = build_mosfet_channel(name)
        m_pos = (mx, my, MOS_Z_BOT)
        mosfets_local[ch] = (name, m_loc, m_pos)
        mosfets_world[ch] = m_loc.moved(Pos(*m_pos))

    print("Building 4x 720 (7x20 mm) coreless motors (FL/RR=CW, FR/RL=CCW)...")
    motors_local = {}
    motors_world = {}
    for key, (mx, my, spin) in MOTOR_POSITIONS.items():
        name = f"motor_{key}_{spin}"
        mot_loc = build_motor_8520(name, spin)
        mot_pos = (mx, my, MOTOR_Z_BOT)
        motors_local[key] = (name, mot_loc, mot_pos, spin)
        motors_world[key] = mot_loc.moved(Pos(*mot_pos))

    print("Building 4x 55mm matched CW/CCW propellers...")
    props_local = {}
    props_world = {}
    for key, (mx, my, spin) in MOTOR_POSITIONS.items():
        name = f"prop_{key}_{spin}"
        # Signal Orange for front props, Bright Teal/Cyan for rear props
        rgba = (0.95, 0.42, 0.08, 1.0) if key.startswith("f") else (0.10, 0.72, 0.78, 1.0)
        pr_loc = build_propeller(name, spin, rgba)
        pr_pos = (mx, my, PROP_Z_MID)
        props_local[key] = (name, pr_loc, pr_pos, spin)
        props_world[key] = pr_loc.moved(Pos(*pr_pos))

    # --- Export individual STEP files ---
    print("\nExporting individual STEP files...")
    export_step(chassis, str(STEP_DIR / "chassis.step"))
    export_step(esp32_local, str(STEP_DIR / "esp32_s3_devkit.step"))
    export_step(imu_local, str(STEP_DIR / "mpu6050_gy521.step"))
    export_step(bat_local, str(STEP_DIR / "lipo_battery_1s.step"))

    mosfet_step_map = {
        "fl": "bjt_ch1_fl.step",
        "fr": "bjt_ch2_fr.step",
        "rl": "bjt_ch3_rl.step",
        "rr": "bjt_ch4_rr.step",
    }
    for ch, (name, m_loc, _pos) in mosfets_local.items():
        export_step(m_loc, str(STEP_DIR / mosfet_step_map[ch]))

    for key, (name, mot_loc, _pos, spin) in motors_local.items():
        export_step(mot_loc, str(STEP_DIR / f"{name}.step"))

    for key, (name, pr_loc, _pos, spin) in props_local.items():
        export_step(pr_loc, str(STEP_DIR / f"{name}.step"))

    # --- Export full multi-body colored assembly STEP ---
    print("Exporting full multi-body assembly STEP...")
    assembly_children = [
        chassis,
        esp32_world,
        imu_world,
        bat_world,
        mosfets_world["fl"],
        mosfets_world["fr"],
        mosfets_world["rl"],
        mosfets_world["rr"],
        motors_world["fl"],
        motors_world["fr"],
        motors_world["rl"],
        motors_world["rr"],
        props_world["fl"],
        props_world["fr"],
        props_world["rl"],
        props_world["rr"],
    ]
    assembly = Compound(label="esp32_s3_micro_drone", children=assembly_children)
    export_step(assembly, str(STEP_DIR / "esp32_drone_assembly.step"))

    # --- Also export a chassis-only + separate posed parts summary ---
    # Export local STL meshes scaled to meters for URDF
    print("Exporting meter-scaled STL meshes for URDF...")
    mesh_targets = [
        ("chassis", chassis, None),
        ("esp32_s3_devkit", esp32_local, 0.0105),
        ("mpu6050_gy521", imu_local, 0.0021),
        ("lipo_battery_1s", bat_local, 0.0145),
    ]
    for ch, (name, m_loc, _pos) in mosfets_local.items():
        mesh_targets.append((name, m_loc, 0.0022))
    for key, (name, mot_loc, _pos, spin) in motors_local.items():
        mesh_targets.append((name, mot_loc, 0.0030))
    for key, (name, pr_loc, _pos, spin) in props_local.items():
        mesh_targets.append((name, pr_loc, 0.00045))

    metadata = {
        "frame_convention": "ROS REP-103 (+X forward, +Y left, +Z up)",
        "ground_clearance_offset_m": abs(GROUND_Z) * 0.001,
        "wheelbase_diag_mm": round(math.hypot(2 * MOTOR_XY, 2 * MOTOR_XY), 3),
        "motor_xy_mm": MOTOR_XY,
        "motors": {
            key: {
                "name": motors_local[key][0],
                "prop_name": props_local[key][0],
                "spin": spin,
                "urdf_axis": [0, 0, -1] if spin == "cw" else [0, 0, 1],
                "motor_xyz_m": [p * 0.001 for p in motors_local[key][2]],
                "prop_rel_xyz_m": [0.0, 0.0, (PROP_Z_MID - MOTOR_Z_BOT) * 0.001],
            }
            for key, (_mx, _my, spin) in MOTOR_POSITIONS.items()
        },
        "components": {
            "esp32_s3_devkit": {"xyz_m": [p * 0.001 for p in esp32_pos]},
            "mpu6050_gy521": {"xyz_m": [p * 0.001 for p in imu_pos]},
            "lipo_battery_1s": {"xyz_m": [p * 0.001 for p in bat_pos]},
            **{
                mosfets_local[ch][0]: {"xyz_m": [p * 0.001 for p in mosfets_local[ch][2]]}
                for ch in MOSFET_POSITIONS
            },
        },
        "inertials": {},
    }

    total_mass = 0.0
    for name, shp, fixed_mass in mesh_targets:
        stl_path = MESH_DIR / f"{name}.stl"
        export_stl_meters(shp, stl_path)
        if fixed_mass is None:
            # Compute chassis mass directly from solid CAD volume at PLA density 1.24 g/cm3
            vol_cm3 = float(shp.volume) / 1000.0
            mass_kg = vol_cm3 * 0.00124
            print(f"  chassis volume = {vol_cm3:.3f} cm^3 -> PLA mass = {mass_kg*1000:.2f} g")
        else:
            mass_kg = fixed_mass
        inert = compute_inertia_from_stl(stl_path, mass_kg)
        metadata["inertials"][name] = inert
        total_mass += mass_kg
        print(f"  {name:20s}: {mass_kg*1000:6.2f} g | watertight={inert['watertight']} | vol={inert['volume_cm3']:.3f} cm^3")

    metadata["total_mass_kg"] = total_mass
    with open(OUT_DIR / "cad_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nTotal All-Up Weight (AUW): {total_mass*1000:.2f} g ({total_mass:.5f} kg)")
    print(f"Done! STEP files in {STEP_DIR}, STL meshes in {MESH_DIR}.")


if __name__ == "__main__":
    main()
