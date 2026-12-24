#!/usr/bin/env python3
"""
Generate the complete 20-drone Gazebo Harmonic Jungle Swarm World:
  - 10 standard ESP32-S3-DevKitC-1 N16R8 drones (drone_00..drone_09; drone_00 = leader w/ gold beacon)
  - 10 ESP32-S3-CAM N16R8 drones (cam_00..cam_09) with forward OV2640 <sensor type="camera">
  - Lush tropical jungle clearing, 38 layered trees, bushes, mossy rocks, fallen logs
  - 10 distinct multi-part animal models (elephant, tiger, deer, bear, zebra, parrot, boar)
    with distinct silhouettes & HSV color signatures for real OpenCV detection!

Outputs inside /home/adam/workspace/esp32_s3_drone_jungle_swarm:
  models/esp32_s3_drone/            (standard model.config, model.sdf, meshes/)
  models/esp32_s3_cam_drone/        (CAM model.config, model.sdf, meshes/)
  worlds/esp32_jungle_swarm_20.sdf  (full 20-drone jungle world)
  jungle_config.json                (single source of truth for controller, CV, & dashboard)
"""

import json
import math
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SRC_DIR = Path("/home/adam/workspace/esp32_s3_drone")
STD_META_PATH = SRC_DIR / "cad_metadata.json"
CAM_META_PATH = SRC_DIR / "cam_cad_metadata.json"

OUT_DIR = Path("/home/adam/workspace/esp32_s3_drone_jungle_swarm")
STD_MODEL_DIR = OUT_DIR / "models" / "esp32_s3_drone"
CAM_MODEL_DIR = OUT_DIR / "models" / "esp32_s3_cam_drone"
WORLD_DIR = OUT_DIR / "worlds"

WORLD_NAME = "esp32_jungle_swarm_20"

# Shared 720 (7x20mm) motor parameters
MOTOR_CONSTANT = 5.0e-8
MOMENT_CONSTANT = 0.010
MAX_ROT_VELOCITY = 2500.0
ROTOR_SLOWDOWN_SIM = 25.0
TIME_CONST_UP = 0.0125
TIME_CONST_DOWN = 0.025
ROTOR_DRAG_COEFF = 8.0e-6
ROLLING_MOMENT_COEFF = 1.0e-7

# Fleet composition: 10 standard + 10 CAM = 20 drones
STD_NAMES = [f"drone_{i:02d}" for i in range(10)]
CAM_NAMES = [f"cam_{i:02d}" for i in range(10)]
ALL_NAMES = STD_NAMES + CAM_NAMES

# 4x 20-drone formations (leader drone_00 at index 0, CAM drones interleaved on perimeter & scouts!)
def build_formations():
    # Delta / Diamond 20 (front scout CAMs on outer flanks so jungle vision sweeps wide!)
    delta = [
        (0.00,  0.00, 0.00),   # drone_00 (Leader)
        (-0.55,  0.40, 0.00),  # drone_01
        (-0.55, -0.40, 0.00),  # drone_02
        (-1.10,  0.80, 0.00),  # drone_03
        (-1.10,  0.00, 0.00),  # drone_04
        (-1.10, -0.80, 0.00),  # drone_05
        (-1.65,  1.20, 0.00),  # drone_06
        (-1.65,  0.40, 0.00),  # drone_07
        (-1.65, -0.40, 0.00),  # drone_08
        (-1.65, -1.20, 0.00),  # drone_09
        # 10 CAM scout drones framing the outer wing & forward screen
        (0.55,  0.65, 0.00),   # cam_00
        (0.55, -0.65, 0.00),   # cam_01
        (0.10,  1.30, 0.00),   # cam_02
        (0.10, -1.30, 0.00),   # cam_03
        (-0.55,  1.70, 0.00),  # cam_04
        (-0.55, -1.70, 0.00),  # cam_05
        (-1.25,  2.10, 0.00),  # cam_06
        (-1.25, -2.10, 0.00),  # cam_07
        (-2.25,  0.80, 0.00),  # cam_08
        (-2.25, -0.80, 0.00),  # cam_09
    ]
    # V-Arrow 20 (long sweeping chevron)
    v_arrow = [(0.0, 0.0, 0.0)]
    for k in range(1, 5):
        v_arrow.append((-0.55 * k,  0.52 * k, 0.0))
        v_arrow.append((-0.55 * k, -0.52 * k, 0.0))
    v_arrow.append((-1.10, 0.0, 0.08))  # drone_09 center escort
    # 10 CAM scouts ahead/outer wing
    for k in range(5):
        v_arrow.append((0.45 - 0.55 * k,  0.85 + 0.52 * k, 0.0))
        v_arrow.append((0.45 - 0.55 * k, -0.85 - 0.52 * k, 0.0))

    # 4x5 Grid 20 (clean neat rectangular formation)
    grid = []
    for r in range(2):  # 10 standard in back 2 rows
        for c in range(5):
            grid.append((-0.65 * (r + 1), (c - 2) * 0.65, 0.0))
    for r in range(2):  # 10 CAM scouts in front 2 rows
        for c in range(5):
            grid.append((0.65 * (1 - r) + 0.05, (c - 2) * 0.65, 0.0))

    # Double Concentric 3D Ring 20 (inner 10 standard + outer 10 CAM scanners facing outward/forward!)
    ring = [(0.0, 0.0, 0.28)]  # leader elevated center
    for k in range(9):
        a = 2.0 * math.pi * k / 9.0
        ring.append((math.cos(a) * 1.05, math.sin(a) * 1.05, 0.08))
    for k in range(10):
        a = 2.0 * math.pi * k / 10.0 + 0.15
        ring.append((math.cos(a) * 1.85, math.sin(a) * 1.85, 0.0))

    return {"delta": delta, "v_arrow": v_arrow, "grid": grid, "ring": ring}


# 10 distinct animals placed cleanly in scenic jungle pockets around the clearing
ANIMALS = [
    {"id": "animal_elephant_01", "species": "elephant", "xyz": [ 4.6,  2.2, 0.0], "yaw":  2.4, "radius": 0.95, "height": 1.45, "color_tag": "grey"},
    {"id": "animal_tiger_01",    "species": "tiger",    "xyz": [ 5.8, -1.8, 0.0], "yaw":  2.8, "radius": 0.65, "height": 0.72, "color_tag": "orange"},
    {"id": "animal_deer_01",     "species": "deer",     "xyz": [ 2.9,  4.8, 0.0], "yaw": -1.4, "radius": 0.55, "height": 1.10, "color_tag": "tan"},
    {"id": "animal_bear_01",     "species": "bear",     "xyz": [ 3.2, -5.2, 0.0], "yaw":  1.2, "radius": 0.70, "height": 0.95, "color_tag": "brown"},
    {"id": "animal_zebra_01",    "species": "zebra",    "xyz": [ 8.2,  0.4, 0.0], "yaw": -2.9, "radius": 0.70, "height": 1.25, "color_tag": "bw_stripe"},
    {"id": "animal_parrot_01",   "species": "parrot",   "xyz": [ 4.0,  0.1, 0.0], "yaw":  3.1, "radius": 0.30, "height": 1.35, "color_tag": "crimson"},
    {"id": "animal_boar_01",     "species": "boar",     "xyz": [-4.8,  3.8, 0.0], "yaw": -0.7, "radius": 0.50, "height": 0.58, "color_tag": "charcoal"},
    {"id": "animal_elephant_02", "species": "elephant", "xyz": [-6.2, -3.5, 0.0], "yaw":  0.5, "radius": 0.95, "height": 1.45, "color_tag": "grey"},
    {"id": "animal_tiger_02",    "species": "tiger",    "xyz": [-2.2, -6.6, 0.0], "yaw":  1.6, "radius": 0.65, "height": 0.72, "color_tag": "orange"},
    {"id": "animal_deer_02",     "species": "deer",     "xyz": [-1.8,  6.8, 0.0], "yaw": -1.6, "radius": 0.55, "height": 1.10, "color_tag": "tan"},
]

MATS = {
    "chassis":     (0.18, 0.20, 0.24, 1.0),
    "chassis_cam": (0.10, 0.24, 0.28, 1.0),
    "esp32":       (0.10, 0.14, 0.22, 1.0),
    "esp32_cam":   (0.06, 0.22, 0.32, 1.0),
    "mpu6050":     (0.08, 0.30, 0.68, 1.0),
    "battery":     (0.76, 0.78, 0.81, 1.0),
    "bd135":       (0.14, 0.14, 0.17, 1.0),
    "motor_cw":    (0.78, 0.24, 0.22, 1.0),
    "motor_ccw":   (0.32, 0.36, 0.42, 1.0),
    "prop_front":  (0.95, 0.42, 0.08, 1.0),
    "prop_rear":   (0.10, 0.72, 0.78, 1.0),
    "prop_cam":    (0.18, 0.90, 0.42, 1.0),  # Bright emerald rear props on CAM drones for instant visual ID!
    "leader_gold": (0.98, 0.78, 0.12, 1.0),
    "cam_beacon":  (0.08, 0.85, 0.98, 1.0),
}


def fmt(vals, prec=5):
    return " ".join(f"{float(v):.{prec}f}" for v in vals)


def add_material(visual, rgba):
    mat = ET.SubElement(visual, "material")
    c_amb = [min(1.0, v * 0.75) for v in rgba[:3]] + [rgba[3]]
    ET.SubElement(mat, "ambient").text = fmt(c_amb, 3)
    ET.SubElement(mat, "diffuse").text = fmt(rgba, 3)
    ET.SubElement(mat, "specular").text = "0.22 0.22 0.22 1.0"


def add_prim_vis(link, name, shape, attrs, xyz, rpy, rgba):
    vis = ET.SubElement(link, "visual", {"name": name})
    ET.SubElement(vis, "pose", {"relative_to": link.attrib["name"]}).text = f"{fmt(xyz, 4)} {fmt(rpy, 4)}"
    geom = ET.SubElement(vis, "geometry")
    el = ET.SubElement(geom, shape)
    for k, v in attrs.items():
        ET.SubElement(el, k).text = str(v)
    add_material(vis, rgba)


def I_mat(d):
    return np.array([
        [d["ixx"], d["ixy"], d["ixz"]],
        [d["ixy"], d["iyy"], d["iyz"]],
        [d["ixz"], d["iyz"], d["izz"]],
    ], dtype=float)


def compute_composite(meta, is_cam):
    inerts = meta["inertials"]
    ch_key = "chassis_cam" if is_cam else "chassis"
    board_key = "esp32_s3_cam_module" if is_cam else "esp32_s3_devkit"
    items = [
        (ch_key, np.zeros(3)),
        (board_key, np.array(meta["components"][board_key]["xyz_m"])),
        ("mpu6050_gy521", np.array(meta["components"]["mpu6050_gy521"]["xyz_m"])),
        ("lipo_battery_1s", np.array(meta["components"]["lipo_battery_1s"]["xyz_m"])),
    ]
    for ch in ("fl", "fr", "rl", "rr"):
        k = f"bd135_{ch}"
        items.append((k, np.array(meta["components"][k]["xyz_m"])))
        mk = meta["motors"][ch]["name"]
        items.append((mk, np.array(meta["motors"][ch]["motor_xyz_m"])))

    m_base = sum(inerts[n]["mass_kg"] for n, _ in items)
    com_base = sum(inerts[n]["mass_kg"] * (pos + np.array(inerts[n]["com_m"])) for n, pos in items) / m_base
    I_base = np.zeros((3, 3))
    for n, pos in items:
        d = inerts[n]
        r = (pos + np.array(d["com_m"])) - com_base
        I_base += I_mat(d["inertia"]) + d["mass_kg"] * (np.dot(r, r) * np.eye(3) - np.outer(r, r))

    all_items = list(items)
    for ch in ("fl", "fr", "rl", "rr"):
        m = meta["motors"][ch]
        all_items.append((m["prop_name"], np.array(m["motor_xyz_m"]) + np.array(m["prop_rel_xyz_m"])))
    m_tot = sum(inerts[n]["mass_kg"] for n, _ in all_items)
    com_tot = sum(inerts[n]["mass_kg"] * (pos + np.array(inerts[n]["com_m"])) for n, pos in all_items) / m_tot
    I_tot = np.zeros((3, 3))
    for n, pos in all_items:
        d = inerts[n]
        r = (pos + np.array(d["com_m"])) - com_tot
        I_tot += I_mat(d["inertia"]) + d["mass_kg"] * (np.dot(r, r) * np.eye(3) - np.outer(r, r))

    wn_rp, wn_y, zeta = 10.0, 6.0, 0.9
    kv = np.array([m_tot * 2.2, m_tot * 2.2, m_tot * 3.0])
    kR = np.array([I_tot[0, 0] * wn_rp**2, I_tot[1, 1] * wn_rp**2, I_tot[2, 2] * wn_y**2])
    kw = np.array([I_tot[0, 0] * 2.0 * zeta * wn_rp, I_tot[1, 1] * 2.0 * zeta * wn_rp, I_tot[2, 2] * 2.0 * zeta * wn_y])
    return m_base, com_base, I_base, m_tot, kv, kR, kw


def add_mesh_vis(link, name, model_dir_name, mesh_file, xyz, rgba, yaw_rad=0.0):
    vis = ET.SubElement(link, "visual", {"name": name})
    ET.SubElement(vis, "pose", {"relative_to": link.attrib["name"]}).text = f"{fmt(xyz, 6)} 0 0 {yaw_rad:.6f}"
    mesh = ET.SubElement(ET.SubElement(vis, "geometry"), "mesh")
    ET.SubElement(mesh, "uri").text = f"model://{model_dir_name}/meshes/{mesh_file}"
    ET.SubElement(mesh, "scale").text = "1 1 1"
    add_material(vis, rgba)


def add_inertia(link, mass, com, I):
    inert = ET.SubElement(link, "inertial")
    ET.SubElement(inert, "pose", {"relative_to": link.attrib["name"]}).text = f"{fmt(com, 6)} 0 0 0"
    ET.SubElement(inert, "mass").text = f"{mass:.6f}"
    mat = ET.SubElement(inert, "inertia")
    for k, v in [("ixx", I[0,0]), ("ixy", I[0,1]), ("ixz", I[0,2]),
                 ("iyy", I[1,1]), ("iyz", I[1,2]), ("izz", I[2,2])]:
        ET.SubElement(mat, k).text = f"{v:.9e}"


def build_drone_el(meta, comp, model_name, robot_ns, spawn_xyz, is_cam=False, is_leader=False, parent_frame="world"):
    m_base, com_base, I_base, _m_tot, kv, kR, kw = comp
    model_dir_name = "esp32_s3_cam_drone" if is_cam else "esp32_s3_drone"
    ch_key = "chassis_cam" if is_cam else "chassis"
    board_key = "esp32_s3_cam_module" if is_cam else "esp32_s3_devkit"

    model = ET.Element("model", {"name": model_name})
    if parent_frame is not None:
        ET.SubElement(model, "pose", {"relative_to": parent_frame}).text = f"{fmt(spawn_xyz, 5)} 0 0 0"
    ET.SubElement(model, "self_collide").text = "false"

    base = ET.SubElement(model, "link", {"name": "base_link"})
    add_inertia(base, m_base, com_base, I_base)

    # Lightweight collisions
    for idx, (fx, fy) in enumerate([(0.047, 0.047), (0.047, -0.047), (-0.047, 0.047), (-0.047, -0.047)]):
        col = ET.SubElement(base, "collision", {"name": f"foot_{idx}_col"})
        ET.SubElement(col, "pose", {"relative_to": "base_link"}).text = f"{fx:.5f} {fy:.5f} -0.014600 0 0 0"
        c = ET.SubElement(ET.SubElement(col, "geometry"), "cylinder")
        ET.SubElement(c, "radius").text = "0.004"
        ET.SubElement(c, "length").text = "0.0018"

    bcol = ET.SubElement(base, "collision", {"name": "body_col"})
    ET.SubElement(bcol, "pose", {"relative_to": "base_link"}).text = "0 0 0.002800 0 0 0"
    ET.SubElement(ET.SubElement(ET.SubElement(bcol, "geometry"), "box"), "size").text = "0.072 0.056 0.028"

    # Visuals
    add_mesh_vis(base, "chassis_vis", model_dir_name, f"{ch_key}.stl", (0, 0, 0),
                 MATS["chassis_cam"] if is_cam else MATS["chassis"])
    add_mesh_vis(base, "board_vis", model_dir_name, f"{board_key}.stl", meta["components"][board_key]["xyz_m"],
                 MATS["esp32_cam"] if is_cam else MATS["esp32"])
    add_mesh_vis(base, "mpu6050_vis", model_dir_name, "mpu6050_gy521.stl", meta["components"]["mpu6050_gy521"]["xyz_m"],
                 MATS["mpu6050"])
    add_mesh_vis(base, "battery_vis", model_dir_name, "lipo_battery_1s.stl", meta["components"]["lipo_battery_1s"]["xyz_m"],
                 MATS["battery"])
    for ch in ("fl", "fr", "rl", "rr"):
        mk = f"bd135_{ch}"
        yr = float(np.radians(meta["components"][mk].get("yaw_deg", 0.0)))
        add_mesh_vis(base, f"{mk}_vis", model_dir_name, f"{mk}.stl", meta["components"][mk]["xyz_m"], MATS["bd135"], yaw_rad=yr)
        m = meta["motors"][ch]
        add_mesh_vis(base, f"motor_{ch}_vis", model_dir_name, f"{m['name']}.stl", m["motor_xyz_m"],
                     MATS["motor_cw"] if m["spin"] == "cw" else MATS["motor_ccw"])

    if is_leader:
        add_prim_vis(base, "leader_beacon", "sphere", {"radius": "0.008"}, (0.02, 0.0, 0.023), (0, 0, 0), MATS["leader_gold"])
    if is_cam:
        # Subtle cyan LED beacon on top of CAM drones so you can spot all 10 CAM units in the jungle!
        add_prim_vis(base, "cam_status_led", "sphere", {"radius": "0.006"}, (-0.015, 0.0, 0.021), (0, 0, 0), MATS["cam_beacon"])
        # Real Gazebo Harmonic OV2640 Camera Sensor (320x240, 10 Hz, 66 deg FOV)
        cam_xyz = meta["camera_lens_xyz_m_in_chassis"]
        sensor = ET.SubElement(base, "sensor", {"name": "front_cam", "type": "camera"})
        ET.SubElement(sensor, "pose", {"relative_to": "base_link"}).text = f"{fmt(cam_xyz, 5)} 0 0 0"
        ET.SubElement(sensor, "always_on").text = "1"
        ET.SubElement(sensor, "update_rate").text = "8"
        ET.SubElement(sensor, "visualize").text = "false"
        ET.SubElement(sensor, "topic").text = f"/{robot_ns}/camera/image_raw"
        cam = ET.SubElement(sensor, "camera")
        ET.SubElement(cam, "horizontal_fov").text = "1.1519"  # 66 deg OV2640
        img = ET.SubElement(cam, "image")
        ET.SubElement(img, "width").text = "320"
        ET.SubElement(img, "height").text = "240"
        ET.SubElement(img, "format").text = "R8G8B8"
        clip = ET.SubElement(cam, "clip")
        ET.SubElement(clip, "near").text = "0.05"
        ET.SubElement(clip, "far").text = "25.0"

    # 4 rotors + plugins
    rotor_cfg = ET.Element("rotorConfiguration")
    for act_idx, key in enumerate(["fl", "fr", "rl", "rr"]):
        m = meta["motors"][key]
        pl_name = f"prop_{key}_link"
        jn = f"rotor_{key}_joint"
        p_xyz = np.array(m["motor_xyz_m"]) + np.array(m["prop_rel_xyz_m"])
        p_inert = meta["inertials"][m["prop_name"]]

        plink = ET.SubElement(model, "link", {"name": pl_name})
        ET.SubElement(plink, "pose", {"relative_to": "base_link"}).text = f"{fmt(p_xyz, 6)} 0 0 0"
        add_inertia(plink, p_inert["mass_kg"], np.array(p_inert["com_m"]), I_mat(p_inert["inertia"]))
        if is_cam:
            p_rgba = MATS["prop_cam"] if key.startswith("r") else MATS["prop_front"]
        else:
            p_rgba = MATS["prop_front"] if key.startswith("f") else MATS["prop_rear"]
        add_mesh_vis(plink, f"prop_{key}_vis", model_dir_name, f"{m['prop_name']}.stl", (0, 0, 0), p_rgba)

        pcol = ET.SubElement(plink, "collision", {"name": f"prop_{key}_col"})
        pc = ET.SubElement(ET.SubElement(pcol, "geometry"), "cylinder")
        ET.SubElement(pc, "radius").text = "0.0275"
        ET.SubElement(pc, "length").text = "0.003"

        j = ET.SubElement(model, "joint", {"name": jn, "type": "revolute"})
        ET.SubElement(j, "parent").text = "base_link"
        ET.SubElement(j, "child").text = pl_name
        ax = ET.SubElement(j, "axis")
        ET.SubElement(ax, "xyz").text = "0 0 1"
        lim = ET.SubElement(ax, "limit")
        ET.SubElement(lim, "lower").text = "-1e16"
        ET.SubElement(lim, "upper").text = "1e16"
        dyn = ET.SubElement(ax, "dynamics")
        ET.SubElement(dyn, "spring_reference").text = "0"
        ET.SubElement(dyn, "spring_stiffness").text = "0"

        mp = ET.SubElement(model, "plugin", {
            "filename": "gz-sim-multicopter-motor-model-system",
            "name": "gz::sim::systems::MulticopterMotorModel",
        })
        ET.SubElement(mp, "robotNamespace").text = robot_ns
        ET.SubElement(mp, "jointName").text = jn
        ET.SubElement(mp, "linkName").text = pl_name
        ET.SubElement(mp, "turningDirection").text = m["spin"]
        ET.SubElement(mp, "timeConstantUp").text = str(TIME_CONST_UP)
        ET.SubElement(mp, "timeConstantDown").text = str(TIME_CONST_DOWN)
        ET.SubElement(mp, "maxRotVelocity").text = str(MAX_ROT_VELOCITY)
        ET.SubElement(mp, "motorConstant").text = f"{MOTOR_CONSTANT:.6e}"
        ET.SubElement(mp, "momentConstant").text = str(MOMENT_CONSTANT)
        ET.SubElement(mp, "commandSubTopic").text = "gazebo/command/motor_speed"
        ET.SubElement(mp, "actuator_number").text = str(act_idx)
        ET.SubElement(mp, "rotorDragCoefficient").text = f"{ROTOR_DRAG_COEFF:.6e}"
        ET.SubElement(mp, "rollingMomentCoefficient").text = f"{ROLLING_MOMENT_COEFF:.6e}"
        ET.SubElement(mp, "motorSpeedPubTopic").text = f"motor_speed/{act_idx}"
        ET.SubElement(mp, "rotorVelocitySlowdownSim").text = str(ROTOR_SLOWDOWN_SIM)
        ET.SubElement(mp, "motorType").text = "velocity"

        r_el = ET.SubElement(rotor_cfg, "rotor")
        ET.SubElement(r_el, "jointName").text = jn
        ET.SubElement(r_el, "forceConstant").text = f"{MOTOR_CONSTANT:.6e}"
        ET.SubElement(r_el, "momentConstant").text = str(MOMENT_CONSTANT)
        ET.SubElement(r_el, "direction").text = "-1" if m["spin"] == "cw" else "1"

    vc = ET.SubElement(model, "plugin", {
        "filename": "gz-sim-multicopter-control-system",
        "name": "gz::sim::systems::MulticopterVelocityControl",
    })
    ET.SubElement(vc, "robotNamespace").text = robot_ns
    ET.SubElement(vc, "commandSubTopic").text = "cmd_vel"
    ET.SubElement(vc, "enableSubTopic").text = "enable"
    ET.SubElement(vc, "comLinkName").text = "base_link"
    ET.SubElement(vc, "velocityGain").text = fmt(kv, 5)
    ET.SubElement(vc, "attitudeGain").text = fmt(kR, 6)
    ET.SubElement(vc, "angularRateGain").text = fmt(kw, 6)
    ET.SubElement(vc, "maximumLinearAcceleration").text = "4.0 4.0 5.0"
    ET.SubElement(vc, "maximumLinearVelocity").text = "3.0 3.0 2.0"
    ET.SubElement(vc, "maximumAngularVelocity").text = "4.0 4.0 3.0"
    vc.append(rotor_cfg)
    return model


def build_animal_model(animal):
    """Build recognizable multi-part procedural animal model with distinct HSV colors."""
    m = ET.Element("model", {"name": animal["id"]})
    ET.SubElement(m, "static").text = "true"
    x, y, z = animal["xyz"]
    ET.SubElement(m, "pose", {"relative_to": "world"}).text = f"{x:.3f} {y:.3f} {z:.3f} 0 0 {animal['yaw']:.4f}"
    lk = ET.SubElement(m, "link", {"name": "body_link"})
    sp = animal["species"]

    if sp == "elephant":
        grey = (0.48, 0.50, 0.54, 1.0)
        ivory = (0.96, 0.94, 0.86, 1.0)
        add_prim_vis(lk, "torso", "box", {"size": "1.25 0.72 0.72"}, (0.0, 0.0, 0.92), (0, 0, 0), grey)
        for i, (lx, ly) in enumerate([(0.42, 0.24), (0.42, -0.24), (-0.42, 0.24), (-0.42, -0.24)]):
            add_prim_vis(lk, f"leg_{i}", "cylinder", {"radius": "0.13", "length": "0.62"}, (lx, ly, 0.31), (0, 0, 0), grey)
        add_prim_vis(lk, "head", "sphere", {"radius": "0.34"}, (0.72, 0.0, 1.12), (0, 0, 0), grey)
        add_prim_vis(lk, "ear_l", "box", {"size": "0.08 0.42 0.48"}, (0.60, 0.38, 1.15), (0, 0, 0.35), grey)
        add_prim_vis(lk, "ear_r", "box", {"size": "0.08 0.42 0.48"}, (0.60, -0.38, 1.15), (0, 0, -0.35), grey)
        add_prim_vis(lk, "trunk", "cylinder", {"radius": "0.09", "length": "0.78"}, (1.02, 0.0, 0.78), (0, 0.28, 0), grey)
        add_prim_vis(lk, "tusk_l", "cylinder", {"radius": "0.03", "length": "0.42"}, (0.96, 0.14, 0.95), (0, 1.25, 0.15), ivory)
        add_prim_vis(lk, "tusk_r", "cylinder", {"radius": "0.03", "length": "0.42"}, (0.96, -0.14, 0.95), (0, 1.25, -0.15), ivory)

    elif sp == "tiger":
        orange = (0.96, 0.48, 0.06, 1.0)
        stripe = (0.08, 0.08, 0.08, 1.0)
        add_prim_vis(lk, "torso", "box", {"size": "0.95 0.36 0.34"}, (0.0, 0.0, 0.48), (0, 0, 0), orange)
        for k, sx in enumerate([-0.32, -0.10, 0.12, 0.32]):
            add_prim_vis(lk, f"stripe_{k}", "box", {"size": "0.06 0.38 0.35"}, (sx, 0.0, 0.48), (0, 0, 0), stripe)
        for i, (lx, ly) in enumerate([(0.34, 0.12), (0.34, -0.12), (-0.34, 0.12), (-0.34, -0.12)]):
            add_prim_vis(lk, f"leg_{i}", "cylinder", {"radius": "0.055", "length": "0.34"}, (lx, ly, 0.17), (0, 0, 0), orange)
        add_prim_vis(lk, "head", "sphere", {"radius": "0.18"}, (0.58, 0.0, 0.62), (0, 0, 0), orange)
        add_prim_vis(lk, "ear_l", "sphere", {"radius": "0.05"}, (0.54, 0.13, 0.77), (0, 0, 0), stripe)
        add_prim_vis(lk, "ear_r", "sphere", {"radius": "0.05"}, (0.54, -0.13, 0.77), (0, 0, 0), stripe)
        add_prim_vis(lk, "tail", "cylinder", {"radius": "0.03", "length": "0.55"}, (-0.68, 0.0, 0.56), (0, 1.25, 0), orange)

    elif sp == "deer":
        tan = (0.78, 0.56, 0.30, 1.0)
        antler = (0.90, 0.86, 0.76, 1.0)
        add_prim_vis(lk, "torso", "box", {"size": "0.82 0.28 0.30"}, (0.0, 0.0, 0.70), (0, 0, 0), tan)
        for i, (lx, ly) in enumerate([(0.30, 0.10), (0.30, -0.10), (-0.30, 0.10), (-0.30, -0.10)]):
            add_prim_vis(lk, f"leg_{i}", "cylinder", {"radius": "0.035", "length": "0.58"}, (lx, ly, 0.29), (0, 0, 0), tan)
        add_prim_vis(lk, "neck", "cylinder", {"radius": "0.08", "length": "0.42"}, (0.38, 0.0, 0.94), (0, 0.35, 0), tan)
        add_prim_vis(lk, "head", "box", {"size": "0.26 0.14 0.14"}, (0.54, 0.0, 1.12), (0, 0, 0), tan)
        add_prim_vis(lk, "antler_l", "cylinder", {"radius": "0.015", "length": "0.32"}, (0.48, 0.12, 1.28), (0.35, -0.2, 0), antler)
        add_prim_vis(lk, "antler_r", "cylinder", {"radius": "0.015", "length": "0.32"}, (0.48, -0.12, 1.28), (-0.35, -0.2, 0), antler)
        add_prim_vis(lk, "tail", "sphere", {"radius": "0.06"}, (-0.44, 0.0, 0.78), (0, 0, 0), antler)

    elif sp == "bear":
        brown = (0.34, 0.20, 0.10, 1.0)
        snout = (0.48, 0.32, 0.18, 1.0)
        add_prim_vis(lk, "torso", "box", {"size": "1.05 0.56 0.52"}, (0.0, 0.0, 0.58), (0, 0, 0), brown)
        for i, (lx, ly) in enumerate([(0.36, 0.20), (0.36, -0.20), (-0.36, 0.20), (-0.36, -0.20)]):
            add_prim_vis(lk, f"leg_{i}", "cylinder", {"radius": "0.10", "length": "0.38"}, (lx, ly, 0.19), (0, 0, 0), brown)
        add_prim_vis(lk, "head", "sphere", {"radius": "0.24"}, (0.62, 0.0, 0.72), (0, 0, 0), brown)
        add_prim_vis(lk, "snout", "sphere", {"radius": "0.11"}, (0.82, 0.0, 0.68), (0, 0, 0), snout)
        add_prim_vis(lk, "ear_l", "sphere", {"radius": "0.065"}, (0.56, 0.18, 0.90), (0, 0, 0), brown)
        add_prim_vis(lk, "ear_r", "sphere", {"radius": "0.065"}, (0.56, -0.18, 0.90), (0, 0, 0), brown)

    elif sp == "zebra":
        white = (0.94, 0.94, 0.94, 1.0)
        black = (0.08, 0.08, 0.09, 1.0)
        add_prim_vis(lk, "torso", "box", {"size": "0.98 0.38 0.38"}, (0.0, 0.0, 0.78), (0, 0, 0), white)
        for k, sx in enumerate([-0.34, -0.16, 0.02, 0.20, 0.38]):
            add_prim_vis(lk, f"stripe_{k}", "box", {"size": "0.065 0.40 0.39"}, (sx, 0.0, 0.78), (0, 0, 0), black)
        for i, (lx, ly) in enumerate([(0.36, 0.12), (0.36, -0.12), (-0.36, 0.12), (-0.36, -0.12)]):
            add_prim_vis(lk, f"leg_{i}", "cylinder", {"radius": "0.045", "length": "0.62"}, (lx, ly, 0.31), (0, 0, 0), white)
        add_prim_vis(lk, "neck", "cylinder", {"radius": "0.10", "length": "0.46"}, (0.44, 0.0, 1.04), (0, 0.32, 0), white)
        add_prim_vis(lk, "mane", "box", {"size": "0.08 0.05 0.42"}, (0.38, 0.0, 1.08), (0, 0.32, 0), black)
        add_prim_vis(lk, "head", "box", {"size": "0.32 0.14 0.16"}, (0.64, 0.0, 1.24), (0, 0.15, 0), white)

    elif sp == "parrot":
        crimson = (0.94, 0.10, 0.14, 1.0)
        blue = (0.10, 0.46, 0.94, 1.0)
        yellow = (0.98, 0.84, 0.08, 1.0)
        bark = (0.36, 0.24, 0.14, 1.0)
        # Small perch stump so macaw sits clearly in camera FOV!
        add_prim_vis(lk, "perch_post", "cylinder", {"radius": "0.06", "length": "1.12"}, (0.0, 0.0, 0.56), (0, 0, 0), bark)
        add_prim_vis(lk, "body", "sphere", {"radius": "0.16"}, (0.0, 0.0, 1.28), (0, 0, 0), crimson)
        add_prim_vis(lk, "wing_l", "box", {"size": "0.18 0.06 0.22"}, (-0.02, 0.16, 1.26), (0, 0, 0), blue)
        add_prim_vis(lk, "wing_r", "box", {"size": "0.18 0.06 0.22"}, (-0.02, -0.16, 1.26), (0, 0, 0), blue)
        add_prim_vis(lk, "head", "sphere", {"radius": "0.11"}, (0.04, 0.0, 1.46), (0, 0, 0), crimson)
        add_prim_vis(lk, "beak", "box", {"size": "0.10 0.06 0.06"}, (0.15, 0.0, 1.46), (0, 0.2, 0), yellow)
        add_prim_vis(lk, "tail", "box", {"size": "0.30 0.08 0.04"}, (-0.22, 0.0, 1.12), (0, 0.6, 0), yellow)

    elif sp == "boar":
        dark = (0.20, 0.20, 0.22, 1.0)
        ivory = (0.94, 0.92, 0.86, 1.0)
        add_prim_vis(lk, "torso", "box", {"size": "0.78 0.38 0.36"}, (0.0, 0.0, 0.42), (0, 0, 0), dark)
        for i, (lx, ly) in enumerate([(0.28, 0.13), (0.28, -0.13), (-0.28, 0.13), (-0.28, -0.13)]):
            add_prim_vis(lk, f"leg_{i}", "cylinder", {"radius": "0.045", "length": "0.28"}, (lx, ly, 0.14), (0, 0, 0), dark)
        add_prim_vis(lk, "head", "box", {"size": "0.30 0.22 0.24"}, (0.48, 0.0, 0.46), (0, 0, 0), dark)
        add_prim_vis(lk, "tusk_l", "cylinder", {"radius": "0.02", "length": "0.18"}, (0.64, 0.12, 0.44), (0, 1.2, 0.25), ivory)
        add_prim_vis(lk, "tusk_r", "cylinder", {"radius": "0.02", "length": "0.18"}, (0.64, -0.12, 0.44), (0, 1.2, -0.25), ivory)

    return m


def generate_trees():
    """Place 38 lush tropical jungle trees clear of launch clearing and animal spots."""
    rng = random.Random(42)
    trees = []
    attempts = 0
    while len(trees) < 38 and attempts < 2000:
        attempts += 1
        r = rng.uniform(3.8, 13.5)
        ang = rng.uniform(-math.pi, math.pi)
        tx, ty = math.cos(ang) * r, math.sin(ang) * r
        # Keep open central clearing around launch pads (|x| < 3.6, |y| < 3.0)
        if -3.8 < tx < 3.2 and -3.2 < ty < 3.2:
            continue
        # Keep clear of animal footprints + camera observation corridors
        if any(math.hypot(tx - a["xyz"][0], ty - a["xyz"][1]) < (a["radius"] + 1.55) for a in ANIMALS):
            continue
        if any(math.hypot(tx - t["x"], ty - t["y"]) < 2.25 for t in trees):
            continue
        trees.append({
            "id": f"tree_{len(trees):02d}",
            "x": round(tx, 2),
            "y": round(ty, 2),
            "trunk_r": round(rng.uniform(0.16, 0.28), 2),
            "trunk_h": round(rng.uniform(2.8, 5.2), 2),
            "canopy_r": round(rng.uniform(1.15, 2.05), 2),
            "shade": rng.randint(0, 3),
        })
    return trees


def build_jungle_environment(world, trees, delta_form):
    # Forest floor plane
    gp = ET.SubElement(world, "model", {"name": "jungle_ground"})
    ET.SubElement(gp, "static").text = "true"
    gl = ET.SubElement(gp, "link", {"name": "ground_link"})
    gcol = ET.SubElement(gl, "collision", {"name": "col"})
    gp_el = ET.SubElement(ET.SubElement(gcol, "geometry"), "plane")
    ET.SubElement(gp_el, "normal").text = "0 0 1"
    ET.SubElement(gp_el, "size").text = "80 80"
    add_prim_vis(gl, "floor_vis", "plane", {"normal": "0 0 1", "size": "80 80"}, (0, 0, 0), (0, 0, 0), (0.16, 0.30, 0.14, 1.0))

    # Central sunlit dirt/moss launch clearing disc
    clr = ET.SubElement(world, "model", {"name": "launch_clearing"})
    ET.SubElement(clr, "static").text = "true"
    cl = ET.SubElement(clr, "link", {"name": "clr_link"})
    add_prim_vis(cl, "clearing_disc", "cylinder", {"radius": "3.4", "length": "0.004"}, (-0.7, 0.0, 0.002), (0, 0, 0), (0.44, 0.38, 0.25, 1.0))
    for i, (ox, oy, _oz) in enumerate(delta_form):
        is_cam = i >= 10
        color = (0.98, 0.78, 0.12, 1.0) if i == 0 else ((0.08, 0.80, 0.90, 1.0) if is_cam else (0.20, 0.56, 0.72, 1.0))
        add_prim_vis(cl, f"pad_{i:02d}", "cylinder", {"radius": "0.13", "length": "0.003"}, (ox, oy, 0.005), (0, 0, 0), color)

    # Layered tropical jungle trees
    canopy_colors = [
        (0.08, 0.36, 0.12, 1.0),
        (0.12, 0.44, 0.15, 1.0),
        (0.16, 0.48, 0.18, 1.0),
        (0.07, 0.30, 0.10, 1.0),
    ]
    bark_color = (0.30, 0.20, 0.12, 1.0)
    forest = ET.SubElement(world, "model", {"name": "jungle_trees"})
    ET.SubElement(forest, "static").text = "true"
    fl = ET.SubElement(forest, "link", {"name": "trees_link"})
    for t in trees:
        x, y, tr, th, cr = t["x"], t["y"], t["trunk_r"], t["trunk_h"], t["canopy_r"]
        cc = canopy_colors[t["shade"]]
        cc_top = tuple(min(1.0, v * 1.18) for v in cc[:3]) + (1.0,)
        # Trunk visual + simple collision cylinder
        add_prim_vis(fl, f"{t['id']}_trunk", "cylinder", {"radius": f"{tr}", "length": f"{th}"}, (x, y, th / 2.0), (0, 0, 0), bark_color)
        col = ET.SubElement(fl, "collision", {"name": f"{t['id']}_col"})
        ET.SubElement(col, "pose", {"relative_to": "trees_link"}).text = f"{x:.2f} {y:.2f} {th/2.0:.2f} 0 0 0"
        ccyl = ET.SubElement(ET.SubElement(col, "geometry"), "cylinder")
        ET.SubElement(ccyl, "radius").text = f"{tr}"
        ET.SubElement(ccyl, "length").text = f"{th}"
        # Multi-layered tropical canopy
        add_prim_vis(fl, f"{t['id']}_can_a", "sphere", {"radius": f"{cr:.2f}"}, (x, y, th), (0, 0, 0), cc)
        add_prim_vis(fl, f"{t['id']}_can_b", "sphere", {"radius": f"{cr*0.72:.2f}"}, (x + cr*0.42, y - cr*0.25, th + cr*0.35), (0, 0, 0), cc_top)
        add_prim_vis(fl, f"{t['id']}_can_c", "sphere", {"radius": f"{cr*0.64:.2f}"}, (x - cr*0.38, y + cr*0.32, th - cr*0.18), (0, 0, 0), cc)

    # Low bushes & mossy boulders
    rng = random.Random(99)
    props = ET.SubElement(world, "model", {"name": "jungle_undergrowth"})
    ET.SubElement(props, "static").text = "true"
    ul = ET.SubElement(props, "link", {"name": "under_link"})
    for k in range(22):
        r = rng.uniform(3.9, 10.5)
        a = rng.uniform(-math.pi, math.pi)
        bx, by = math.cos(a) * r, math.sin(a) * r
        if any(math.hypot(bx - an["xyz"][0], by - an["xyz"][1]) < 1.3 for an in ANIMALS):
            continue
        if k % 3 == 0:
            add_prim_vis(ul, f"rock_{k}", "sphere", {"radius": f"{rng.uniform(0.28, 0.55):.2f}"},
                         (bx, by, 0.16), (0, 0, 0), (0.36, 0.38, 0.35, 1.0))
        else:
            add_prim_vis(ul, f"bush_{k}", "sphere", {"radius": f"{rng.uniform(0.35, 0.68):.2f}"},
                         (bx, by, 0.25), (0, 0, 0), (0.14, 0.42, 0.14, 1.0))

    # 10 animals
    for an in ANIMALS:
        world.append(build_animal_model(an))


def write_xml(root, path):
    ET.indent(root, space="  ")
    txt = ET.tostring(root, encoding="unicode")
    path.write_text(f'<?xml version="1.0"?>\n{txt}\n', encoding="utf-8")


def main():
    std_meta = json.loads(STD_META_PATH.read_text())
    cam_meta = json.loads(CAM_META_PATH.read_text())
    std_comp = compute_composite(std_meta, is_cam=False)
    cam_comp = compute_composite(cam_meta, is_cam=True)
    formations = build_formations()
    trees = generate_trees()

    for d in (STD_MODEL_DIR / "meshes", CAM_MODEL_DIR / "meshes", WORLD_DIR):
        d.mkdir(parents=True, exist_ok=True)
        if d.name == "meshes":
            for old in d.glob("*.stl"):
                old.unlink()

    # Copy exact meshes for each model
    for f in sorted((SRC_DIR / "meshes").glob("*.stl")):
        if f.name in ("chassis_cam.stl", "esp32_s3_cam_module.stl"):
            shutil.copy2(f, CAM_MODEL_DIR / "meshes" / f.name)
        elif f.name in ("chassis.stl", "esp32_s3_devkit.stl"):
            shutil.copy2(f, STD_MODEL_DIR / "meshes" / f.name)
        else:
            shutil.copy2(f, STD_MODEL_DIR / "meshes" / f.name)
            shutil.copy2(f, CAM_MODEL_DIR / "meshes" / f.name)

    # Write model.config + standalone model.sdf for both models
    for mdir, name, meta, comp, is_cam, desc in [
        (STD_MODEL_DIR, "esp32_s3_drone", std_meta, std_comp, False,
         "ESP32-S3 N16R8 micro quadcopter (59.78 g, 720 motors, bare BD135, FL/RR=CW, FR/RL=CCW)."),
        (CAM_MODEL_DIR, "esp32_s3_cam_drone", cam_meta, cam_comp, True,
         "ESP32-S3 N16R8 CAM micro quadcopter (62.32 g, OV2640 66 deg front camera, 720 motors, bare BD135)."),
    ]:
        mc = ET.Element("model")
        ET.SubElement(mc, "name").text = name
        ET.SubElement(mc, "version").text = "1.0"
        ET.SubElement(mc, "sdf", {"version": "1.9"}).text = "model.sdf"
        ET.SubElement(ET.SubElement(mc, "author"), "name").text = "Adam"
        ET.SubElement(mc, "description").text = desc
        write_xml(mc, mdir / "model.config")

        sdf_m = ET.Element("sdf", {"version": "1.9"})
        sdf_m.append(build_drone_el(meta, comp, name, name, (0, 0, 0), is_cam=is_cam, is_leader=False, parent_frame=None))
        write_xml(sdf_m, mdir / "model.sdf")

    # Build 20-drone Jungle World SDF
    sdf_w = ET.Element("sdf", {"version": "1.9"})
    world = ET.SubElement(sdf_w, "world", {"name": WORLD_NAME})

    phys = ET.SubElement(world, "physics", {"name": "3ms", "type": "ignored"})
    ET.SubElement(phys, "max_step_size").text = "0.003"
    ET.SubElement(phys, "real_time_factor").text = "1.0"

    for fn, name in [
        ("gz-sim-physics-system", "gz::sim::systems::Physics"),
        ("gz-sim-scene-broadcaster-system", "gz::sim::systems::SceneBroadcaster"),
        ("gz-sim-user-commands-system", "gz::sim::systems::UserCommands"),
    ]:
        ET.SubElement(world, "plugin", {"filename": fn, "name": name})
    sensors_p = ET.SubElement(world, "plugin", {
        "filename": "gz-sim-sensors-system",
        "name": "gz::sim::systems::Sensors",
    })
    ET.SubElement(sensors_p, "render_engine").text = "ogre2"

    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "ambient").text = "0.60 0.65 0.60 1.0"
    ET.SubElement(scene, "background").text = "0.62 0.80 0.90 1.0"
    ET.SubElement(scene, "shadows").text = "true"

    sun = ET.SubElement(world, "light", {"type": "directional", "name": "sun"})
    ET.SubElement(sun, "cast_shadows").text = "true"
    ET.SubElement(sun, "pose").text = "0 0 18 0 0 0"
    ET.SubElement(sun, "diffuse").text = "0.95 0.92 0.84 1.0"
    ET.SubElement(sun, "specular").text = "0.28 0.28 0.25 1.0"
    att = ET.SubElement(sun, "attenuation")
    ET.SubElement(att, "range").text = "1000"
    ET.SubElement(att, "constant").text = "0.9"
    ET.SubElement(att, "linear").text = "0.005"
    ET.SubElement(att, "quadratic").text = "0.0005"
    ET.SubElement(sun, "direction").text = "-0.40 0.30 -0.86"

    build_jungle_environment(world, trees, formations["delta"])

    # Spawn 10 standard + 10 CAM drones in Delta 20 formation
    for i, name in enumerate(ALL_NAMES):
        is_cam = i >= 10
        ox, oy, oz = formations["delta"][i]
        world.append(build_drone_el(
            cam_meta if is_cam else std_meta,
            cam_comp if is_cam else std_comp,
            model_name=name,
            robot_ns=name,
            spawn_xyz=(ox, oy, 0.016 + oz),
            is_cam=is_cam,
            is_leader=(i == 0),
        ))

    world_path = WORLD_DIR / f"{WORLD_NAME}.sdf"
    write_xml(sdf_w, world_path)

    cfg = {
        "world_name": WORLD_NAME,
        "pose_topic": f"/world/{WORLD_NAME}/dynamic_pose/info",
        "drones": ALL_NAMES,
        "std_drones": STD_NAMES,
        "cam_drones": CAM_NAMES,
        "leader": STD_NAMES[0],
        "formations": formations,
        "default_formation": "delta",
        "spawn_altitude_m": 0.016,
        "default_hover_alt_m": 1.35,
        "camera": {
            "hfov_deg": 66.0,
            "vfov_deg": 50.0,
            "detect_range_m": 5.5,
            "observe_standoff_m": 1.55,
            "observe_alt_m": 1.25,
            "image_topic_template": "/{name}/camera/image_raw",
        },
        "safety": {
            "separation_radius_m": 0.50,
            "repulsion_gain": 1.9,
            "swirl_gain": 0.42,
            "max_speed_mps": 2.4,
            "max_climb_mps": 1.5,
            "tree_avoid_margin_m": 0.55,
        },
        "animals": ANIMALS,
        "trees": trees,
    }
    (OUT_DIR / "jungle_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Wrote {STD_MODEL_DIR / 'model.sdf'}")
    print(f"Wrote {CAM_MODEL_DIR / 'model.sdf'}")
    print(f"Wrote {world_path} (20 drones, {len(trees)} trees, {len(ANIMALS)} animals)")
    print(f"Wrote {OUT_DIR / 'jungle_config.json'}")


if __name__ == "__main__":
    main()
