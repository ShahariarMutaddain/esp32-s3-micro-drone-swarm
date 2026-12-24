#!/usr/bin/env python3
"""
Generate Gazebo Harmonic (gz-sim8) SDF model and 10-drone swarm world
directly from /home/adam/workspace/esp32_s3_drone/cad_metadata.json.

Produces:
  models/esp32_s3_drone/model.config
  models/esp32_s3_drone/model.sdf       (reusable single-drone template)
  models/esp32_s3_drone/meshes/*.stl    (16 watertight meter-scaled STLs)
  worlds/esp32_swarm_10.sdf             (10-drone swarm world, drone_00 leader + drone_01..09 followers)
  swarm_config.json                     (formations, physics, topics shared with swarm_control.py)

Key Gazebo Harmonic conventions verified against gz-sim8 source:
  - All 4 rotor joints have axis (0 0 1) so LeeVelocityController projects forceConstant positively (+1).
  - FL & RR: <turningDirection>cw</turningDirection> and <direction>-1</direction>
    -> negative angular velocity around +Z (CW from above!), upward thrust (+Z), CCW reaction torque (+Z).
  - FR & RL: <turningDirection>ccw</turningDirection> and <direction>1</direction>
    -> positive angular velocity around +Z (CCW from above!), upward thrust (+Z), CW reaction torque (-Z).
"""

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SRC_DIR = Path("/home/adam/workspace/esp32_s3_drone")
META_PATH = SRC_DIR / "cad_metadata.json"

OUT_DIR = Path("/home/adam/workspace/esp32_s3_drone_gazebo_swarm")
MODEL_DIR = OUT_DIR / "models" / "esp32_s3_drone"
MESH_DST = MODEL_DIR / "meshes"
WORLD_DIR = OUT_DIR / "worlds"

WORLD_NAME = "esp32_swarm_10"
NUM_DRONES = 10

# Motor physics parameters (1S 720 7x20mm coreless brushed motor + 55 mm micro prop)
MOTOR_CONSTANT = 5.0e-8       # N / (rad/s)^2  -> hover ~1712 rad/s (0.147 N/motor), max ~0.313 N/motor
MOMENT_CONSTANT = 0.010       # m  (yaw drag torque / thrust)
MAX_ROT_VELOCITY = 2500.0     # rad/s (~24,000 RPM loaded)
ROTOR_SLOWDOWN_SIM = 25.0     # physics visual speed <= 100 rad/s (no aliasing at 2-4 ms step)
TIME_CONST_UP = 0.0125        # s
TIME_CONST_DOWN = 0.025       # s
ROTOR_DRAG_COEFF = 8.0e-6
ROLLING_MOMENT_COEFF = 1.0e-7

# Formations (offsets in meters relative to leader drone_00, in leader frame +X fwd, +Y left, +Z up)
# Slots are ordered consistently (left-to-right, front-to-back) so live switching avoids crossing paths!
FORMATIONS = {
    "delta": [
        # 1-2-3-4 Delta / Triangle formation (default spawn formation!)
        (0.00,  0.00, 0.00),   # drone_00 (Leader)
        (-0.60,  0.35, 0.00),  # drone_01 (front-left)
        (-0.60, -0.35, 0.00),  # drone_02 (front-right)
        (-1.20,  0.70, 0.00),  # drone_03 (mid-left)
        (-1.20,  0.00, 0.00),  # drone_04 (mid-center)
        (-1.20, -0.70, 0.00),  # drone_05 (mid-right)
        (-1.80,  1.05, 0.00),  # drone_06 (rear-far-left)
        (-1.80,  0.35, 0.00),  # drone_07 (rear-inner-left)
        (-1.80, -0.35, 0.00),  # drone_08 (rear-inner-right)
        (-1.80, -1.05, 0.00),  # drone_09 (rear-far-right)
    ],
    "v_arrow": [
        (0.00,  0.00, 0.00),   # drone_00 (Leader nose)
        (-0.55,  0.48, 0.00),  # drone_01 (left 1)
        (-0.55, -0.48, 0.00),  # drone_02 (right 1)
        (-1.10,  0.96, 0.00),  # drone_03 (left 2)
        (-0.85,  0.00, 0.08),  # drone_04 (center escort)
        (-1.10, -0.96, 0.00),  # drone_05 (right 2)
        (-1.65,  1.44, 0.00),  # drone_06 (left 3)
        (-2.20,  1.92, 0.00),  # drone_07 (left 4)
        (-1.65, -1.44, 0.00),  # drone_08 (right 3)
        (-2.20, -1.92, 0.00),  # drone_09 (right 4)
    ],
    "grid": [
        # 2x5 Line/Grid mapped cleanly to matching left/right/front/rear indices
        (0.00,  0.00, 0.00),   # drone_00 (front center)
        (0.00,  0.65, 0.00),   # drone_01 (front left 1)
        (0.00, -0.65, 0.00),   # drone_02 (front right 1)
        (0.00,  1.30, 0.00),   # drone_03 (front left 2)
        (-0.70,  0.00, 0.00),  # drone_04 (rear center)
        (0.00, -1.30, 0.00),   # drone_05 (front right 2)
        (-0.70,  1.30, 0.00),  # drone_06 (rear left 2)
        (-0.70,  0.65, 0.00),  # drone_07 (rear left 1)
        (-0.70, -0.65, 0.00),  # drone_08 (rear right 1)
        (-0.70, -1.30, 0.00),  # drone_09 (rear right 2)
    ],
    "ring": [
        # Leader elevated at center; 9 followers mapped to nearest azimuth around 1.20 m circle
        (0.00,  0.00, 0.25),   # drone_00 (Leader center, raised)
        (0.92,  0.77, 0.00),   # drone_01 (+40 deg)
        (0.92, -0.77, 0.00),   # drone_02 (-40 deg)
        (0.21,  1.18, 0.00),   # drone_03 (+80 deg)
        (-1.20, 0.00, 0.00),   # drone_04 (180 deg)
        (0.21, -1.18, 0.00),   # drone_05 (-80 deg)
        (-0.60, 1.04, 0.00),   # drone_06 (+120 deg)
        (-1.13, 0.41, 0.00),   # drone_07 (+160 deg)
        (-1.13, -0.41, 0.00),  # drone_08 (-160 deg)
        (-0.60, -1.04, 0.00),  # drone_09 (-120 deg)
    ],
}

# Distinct component materials (ambient, diffuse, specular)
MATS = {
    "chassis":     (0.18, 0.20, 0.24, 1.0),
    "esp32":       (0.10, 0.14, 0.22, 1.0),
    "mpu6050":     (0.08, 0.30, 0.68, 1.0),
    "battery":     (0.76, 0.78, 0.81, 1.0),
    "bd135":       (0.14, 0.14, 0.17, 1.0),
    "motor_cw":    (0.78, 0.24, 0.22, 1.0),
    "motor_ccw":   (0.32, 0.36, 0.42, 1.0),
    "prop_front":  (0.95, 0.42, 0.08, 1.0),
    "prop_rear":   (0.10, 0.72, 0.78, 1.0),
    "leader_gold": (0.98, 0.78, 0.12, 1.0),
}


def fmt(vals, prec=6):
    return " ".join(f"{float(v):.{prec}f}" for v in vals)


def add_material(visual, rgba):
    mat = ET.SubElement(visual, "material")
    c_amb = [min(1.0, v * 0.75) for v in rgba[:3]] + [rgba[3]]
    ET.SubElement(mat, "ambient").text = fmt(c_amb, 3)
    ET.SubElement(mat, "diffuse").text = fmt(rgba, 3)
    ET.SubElement(mat, "specular").text = "0.25 0.25 0.25 1.0"


def I_mat(d):
    return np.array([
        [d["ixx"], d["ixy"], d["ixz"]],
        [d["ixy"], d["iyy"], d["iyz"]],
        [d["ixz"], d["iyz"], d["izz"]],
    ], dtype=float)


def compute_composite_inertial(meta):
    inerts = meta["inertials"]
    items = [
        ("chassis", np.zeros(3)),
        ("esp32_s3_devkit", np.array(meta["components"]["esp32_s3_devkit"]["xyz_m"])),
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
        mi = d["mass_kg"]
        r = (pos + np.array(d["com_m"])) - com_base
        I_base += I_mat(d["inertia"]) + mi * (np.dot(r, r) * np.eye(3) - np.outer(r, r))

    all_items = list(items)
    for ch in ("fl", "fr", "rl", "rr"):
        m = meta["motors"][ch]
        p_pos = np.array(m["motor_xyz_m"]) + np.array(m["prop_rel_xyz_m"])
        all_items.append((m["prop_name"], p_pos))
    m_tot = sum(inerts[n]["mass_kg"] for n, _ in all_items)
    com_tot = sum(inerts[n]["mass_kg"] * (pos + np.array(inerts[n]["com_m"])) for n, pos in all_items) / m_tot
    I_tot = np.zeros((3, 3))
    for n, pos in all_items:
        d = inerts[n]
        mi = d["mass_kg"]
        r = (pos + np.array(d["com_m"])) - com_tot
        I_tot += I_mat(d["inertia"]) + mi * (np.dot(r, r) * np.eye(3) - np.outer(r, r))

    # LeeVelocityController gains derived from actual mass & inertia
    wn_rp, wn_y, zeta = 10.0, 6.0, 0.9
    kv = np.array([m_tot * 2.2, m_tot * 2.2, m_tot * 3.0])
    kR = np.array([I_tot[0, 0] * wn_rp**2, I_tot[1, 1] * wn_rp**2, I_tot[2, 2] * wn_y**2])
    kw = np.array([I_tot[0, 0] * 2.0 * zeta * wn_rp, I_tot[1, 1] * 2.0 * zeta * wn_rp, I_tot[2, 2] * 2.0 * zeta * wn_y])
    return m_base, com_base, I_base, m_tot, com_tot, I_tot, kv, kR, kw


def add_mesh_visual(link, name, mesh_file, xyz, rgba, yaw_rad=0.0):
    vis = ET.SubElement(link, "visual", {"name": name})
    ET.SubElement(vis, "pose", {"relative_to": link.attrib["name"]}).text = f"{fmt(xyz, 6)} 0 0 {yaw_rad:.6f}"
    geom = ET.SubElement(vis, "geometry")
    mesh = ET.SubElement(geom, "mesh")
    ET.SubElement(mesh, "uri").text = f"model://esp32_s3_drone/meshes/{mesh_file}"
    ET.SubElement(mesh, "scale").text = "1 1 1"
    add_material(vis, rgba)


def add_inertia_el(link, mass, com, I):
    inert = ET.SubElement(link, "inertial")
    ET.SubElement(inert, "pose", {"relative_to": link.attrib["name"]}).text = f"{fmt(com, 6)} 0 0 0"
    ET.SubElement(inert, "mass").text = f"{mass:.6f}"
    mat = ET.SubElement(inert, "inertia")
    ET.SubElement(mat, "ixx").text = f"{I[0, 0]:.9e}"
    ET.SubElement(mat, "ixy").text = f"{I[0, 1]:.9e}"
    ET.SubElement(mat, "ixz").text = f"{I[0, 2]:.9e}"
    ET.SubElement(mat, "iyy").text = f"{I[1, 1]:.9e}"
    ET.SubElement(mat, "iyz").text = f"{I[1, 2]:.9e}"
    ET.SubElement(mat, "izz").text = f"{I[2, 2]:.9e}"


def build_drone_model_element(meta, comp, model_name, robot_ns, spawn_pose, is_leader=False, use_mesh_prefix=True, parent_frame="world"):
    m_base, com_base, I_base, m_tot, _com_tot, _I_tot, kv, kR, kw = comp
    model = ET.Element("model", {"name": model_name})
    ET.SubElement(model, "pose", {"relative_to": parent_frame}).text = f"{fmt(spawn_pose, 6)} 0 0 0"
    ET.SubElement(model, "self_collide").text = "false"

    # === base_link (chassis + all fixed electronics & motor cans) ===
    base = ET.SubElement(model, "link", {"name": "base_link"})
    add_inertia_el(base, m_base, com_base, I_base)

    # Lightweight primitive collisions: 4 foot pads (bottom at z = -0.0155) + 1 body box
    foot_offset = 0.0475
    for idx, (fx, fy) in enumerate([(foot_offset, foot_offset), (foot_offset, -foot_offset),
                                    (-foot_offset, foot_offset), (-foot_offset, -foot_offset)]):
        col = ET.SubElement(base, "collision", {"name": f"foot_{idx}_col"})
        ET.SubElement(col, "pose", {"relative_to": "base_link"}).text = f"{fx:.5f} {fy:.5f} -0.014600 0 0 0"
        geom = ET.SubElement(col, "geometry")
        cyl = ET.SubElement(geom, "cylinder")
        ET.SubElement(cyl, "radius").text = "0.004"
        ET.SubElement(cyl, "length").text = "0.0018"

    body_col = ET.SubElement(base, "collision", {"name": "body_col"})
    ET.SubElement(body_col, "pose", {"relative_to": "base_link"}).text = "0 0 0.002800 0 0 0"
    bc_geom = ET.SubElement(body_col, "geometry")
    bc_box = ET.SubElement(bc_geom, "box")
    ET.SubElement(bc_box, "size").text = "0.072 0.056 0.028"

    # Visual meshes for all fixed electronics (crisp authentic colors!)
    add_mesh_visual(base, "chassis_vis", "chassis.stl", (0, 0, 0), MATS["chassis"])
    add_mesh_visual(base, "esp32_vis", "esp32_s3_devkit.stl", meta["components"]["esp32_s3_devkit"]["xyz_m"], MATS["esp32"])
    add_mesh_visual(base, "mpu6050_vis", "mpu6050_gy521.stl", meta["components"]["mpu6050_gy521"]["xyz_m"], MATS["mpu6050"])
    add_mesh_visual(base, "battery_vis", "lipo_battery_1s.stl", meta["components"]["lipo_battery_1s"]["xyz_m"], MATS["battery"])
    for ch in ("fl", "fr", "rl", "rr"):
        mk = f"bd135_{ch}"
        yaw_rad = float(np.radians(meta["components"][mk].get("yaw_deg", 0.0)))
        add_mesh_visual(base, f"{mk}_vis", f"{mk}.stl", meta["components"][mk]["xyz_m"], MATS["bd135"], yaw_rad=yaw_rad)
        m = meta["motors"][ch]
        m_rgba = MATS["motor_cw"] if m["spin"] == "cw" else MATS["motor_ccw"]
        add_mesh_visual(base, f"motor_{ch}_vis", f"{m['name']}.stl", m["motor_xyz_m"], m_rgba)

    # Distinct bright gold beacon dome on leader drone_00 so it's unmistakable in the swarm!
    if is_leader:
        beacon = ET.SubElement(base, "visual", {"name": "leader_beacon_vis"})
        ET.SubElement(beacon, "pose", {"relative_to": "base_link"}).text = "0.022 0 0.021 0 0 0"
        bg = ET.SubElement(beacon, "geometry")
        sph = ET.SubElement(bg, "sphere")
        ET.SubElement(sph, "radius").text = "0.006"
        add_material(beacon, MATS["leader_gold"])

    # === 4 Rotating Propeller Links + Continuous Joints ===
    rotor_order = ["fl", "fr", "rl", "rr"]
    rotor_cfg = ET.Element("rotorConfiguration")

    for act_idx, key in enumerate(rotor_order):
        m = meta["motors"][key]
        prop_link_name = f"prop_{key}_link"
        joint_name = f"rotor_{key}_joint"
        p_xyz = np.array(m["motor_xyz_m"]) + np.array(m["prop_rel_xyz_m"])
        p_inert = meta["inertials"][m["prop_name"]]

        plink = ET.SubElement(model, "link", {"name": prop_link_name})
        ET.SubElement(plink, "pose", {"relative_to": "base_link"}).text = f"{fmt(p_xyz, 6)} 0 0 0"
        add_inertia_el(plink, p_inert["mass_kg"], np.array(p_inert["com_m"]), I_mat(p_inert["inertia"]))
        p_rgba = MATS["prop_front"] if key.startswith("f") else MATS["prop_rear"]
        add_mesh_visual(plink, f"prop_{key}_vis", f"{m['prop_name']}.stl", (0, 0, 0), p_rgba)

        # Light disc collision
        pcol = ET.SubElement(plink, "collision", {"name": f"prop_{key}_col"})
        pg = ET.SubElement(pcol, "geometry")
        pcyl = ET.SubElement(pg, "cylinder")
        ET.SubElement(pcyl, "radius").text = "0.0275"
        ET.SubElement(pcyl, "length").text = "0.003"

        # Joint axis is ALWAYS (0 0 1) per gz-sim8 MulticopterVelocityControl/MotorModel contract.
        # turningDirection (cw / ccw) sets spin sign (-1 for CW, +1 for CCW) and upward thrust sign!
        j = ET.SubElement(model, "joint", {"name": joint_name, "type": "revolute"})
        ET.SubElement(j, "parent").text = "base_link"
        ET.SubElement(j, "child").text = prop_link_name
        axis = ET.SubElement(j, "axis")
        ET.SubElement(axis, "xyz").text = "0 0 1"
        lim = ET.SubElement(axis, "limit")
        ET.SubElement(lim, "lower").text = "-1e16"
        ET.SubElement(lim, "upper").text = "1e16"
        dyn = ET.SubElement(axis, "dynamics")
        ET.SubElement(dyn, "spring_reference").text = "0"
        ET.SubElement(dyn, "spring_stiffness").text = "0"

        # MulticopterMotorModel plugin for this rotor
        mp = ET.SubElement(model, "plugin", {
            "filename": "gz-sim-multicopter-motor-model-system",
            "name": "gz::sim::systems::MulticopterMotorModel",
        })
        ET.SubElement(mp, "robotNamespace").text = robot_ns
        ET.SubElement(mp, "jointName").text = joint_name
        ET.SubElement(mp, "linkName").text = prop_link_name
        ET.SubElement(mp, "turningDirection").text = m["spin"]  # "cw" (FL/RR) or "ccw" (FR/RL)
        ET.SubElement(mp, "timeConstantUp").text = f"{TIME_CONST_UP}"
        ET.SubElement(mp, "timeConstantDown").text = f"{TIME_CONST_DOWN}"
        ET.SubElement(mp, "maxRotVelocity").text = f"{MAX_ROT_VELOCITY}"
        ET.SubElement(mp, "motorConstant").text = f"{MOTOR_CONSTANT:.6e}"
        ET.SubElement(mp, "momentConstant").text = f"{MOMENT_CONSTANT}"
        ET.SubElement(mp, "commandSubTopic").text = "gazebo/command/motor_speed"
        ET.SubElement(mp, "actuator_number").text = str(act_idx)
        ET.SubElement(mp, "rotorDragCoefficient").text = f"{ROTOR_DRAG_COEFF:.6e}"
        ET.SubElement(mp, "rollingMomentCoefficient").text = f"{ROLLING_MOMENT_COEFF:.6e}"
        ET.SubElement(mp, "motorSpeedPubTopic").text = f"motor_speed/{act_idx}"
        ET.SubElement(mp, "rotorVelocitySlowdownSim").text = f"{ROTOR_SLOWDOWN_SIM}"
        ET.SubElement(mp, "motorType").text = "velocity"

        # Entry inside LeeVelocityController rotorConfiguration
        r_el = ET.SubElement(rotor_cfg, "rotor")
        ET.SubElement(r_el, "jointName").text = joint_name
        ET.SubElement(r_el, "forceConstant").text = f"{MOTOR_CONSTANT:.6e}"
        ET.SubElement(r_el, "momentConstant").text = f"{MOMENT_CONSTANT}"
        ET.SubElement(r_el, "direction").text = "-1" if m["spin"] == "cw" else "1"

    # === MulticopterVelocityControl (inner-loop X-quad mixer + attitude stabilizer) ===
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


def build_ground_arena(world):
    # Ground plane with crisp subtle green-grey outdoor tarmac tone
    gp = ET.SubElement(world, "model", {"name": "ground_plane"})
    ET.SubElement(gp, "static").text = "true"
    link = ET.SubElement(gp, "link", {"name": "link"})
    col = ET.SubElement(link, "collision", {"name": "collision"})
    cg = ET.SubElement(col, "geometry")
    cp = ET.SubElement(cg, "plane")
    ET.SubElement(cp, "normal").text = "0 0 1"
    ET.SubElement(cp, "size").text = "100 100"
    vis = ET.SubElement(link, "visual", {"name": "visual"})
    vg = ET.SubElement(vis, "geometry")
    vp = ET.SubElement(vg, "plane")
    ET.SubElement(vp, "normal").text = "0 0 1"
    ET.SubElement(vp, "size").text = "100 100"
    add_material(vis, (0.28, 0.31, 0.34, 1.0))

    # Reference 1m grid lines across launch arena (-6 to +10 X, -6 to +6 Y)
    grid = ET.SubElement(world, "model", {"name": "arena_grid"})
    ET.SubElement(grid, "static").text = "true"
    gl = ET.SubElement(grid, "link", {"name": "grid_link"})
    for x in range(-4, 11, 2):
        gv = ET.SubElement(gl, "visual", {"name": f"gx_{x}"})
        ET.SubElement(gv, "pose", {"relative_to": "grid_link"}).text = f"{x:.1f} 0 0.001 0 0 0"
        gbox = ET.SubElement(ET.SubElement(gv, "geometry"), "box")
        ET.SubElement(gbox, "size").text = "0.02 12.0 0.002"
        add_material(gv, (0.42, 0.46, 0.50, 1.0))
    for y in range(-6, 7, 2):
        gv = ET.SubElement(gl, "visual", {"name": f"gy_{y}"})
        ET.SubElement(gv, "pose", {"relative_to": "grid_link"}).text = f"3.0 {y:.1f} 0.001 0 0 0"
        gbox = ET.SubElement(ET.SubElement(gv, "geometry"), "box")
        ET.SubElement(gbox, "size").text = "14.0 0.02 0.002"
        add_material(gv, (0.42, 0.46, 0.50, 1.0))

    # Subtle launch pad discs under the 10 Delta spawn slots
    pads = ET.SubElement(world, "model", {"name": "launch_pads"})
    ET.SubElement(pads, "static").text = "true"
    pl = ET.SubElement(pads, "link", {"name": "pads_link"})
    for i, (ox, oy, _oz) in enumerate(FORMATIONS["delta"]):
        pv = ET.SubElement(pl, "visual", {"name": f"pad_{i:02d}"})
        ET.SubElement(pv, "pose", {"relative_to": "pads_link"}).text = f"{ox:.3f} {oy:.3f} 0.0015 0 0 0"
        pc = ET.SubElement(ET.SubElement(pv, "geometry"), "cylinder")
        ET.SubElement(pc, "radius").text = "0.14"
        ET.SubElement(pc, "length").text = "0.003"
        color = (0.95, 0.72, 0.12, 1.0) if i == 0 else (0.18, 0.58, 0.72, 1.0)
        add_material(pv, color)


def write_xml(root, path):
    ET.indent(root, space="  ")
    txt = ET.tostring(root, encoding="unicode")
    path.write_text(f'<?xml version="1.0"?>\n{txt}\n', encoding="utf-8")


def main():
    meta = json.loads(META_PATH.read_text())
    comp = compute_composite_inertial(meta)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MESH_DST.mkdir(parents=True, exist_ok=True)
    WORLD_DIR.mkdir(parents=True, exist_ok=True)

    # Clean stale meshes from previous revisions, then copy all 16 watertight meter-scaled STLs
    for old_f in MESH_DST.glob("*.stl"):
        old_f.unlink()
    stl_files = sorted((SRC_DIR / "meshes").glob("*.stl"))
    for f in stl_files:
        shutil.copy2(f, MESH_DST / f.name)
    print(f"Copied {len(stl_files)} STL meshes -> {MESH_DST}")

    # 1. model.config
    mc = ET.Element("model")
    ET.SubElement(mc, "name").text = "esp32_s3_drone"
    ET.SubElement(mc, "version").text = "1.0"
    ET.SubElement(mc, "sdf", {"version": "1.9"}).text = "model.sdf"
    auth = ET.SubElement(mc, "author")
    ET.SubElement(auth, "name").text = "Adam"
    ET.SubElement(mc, "description").text = (
        "ESP32-S3 N16R8 micro quadcopter (59.8 g, 118.8 mm wheelbase, 720 7x20mm motors, bare BD135 TO-126 transistors, FL/RR=CW, FR/RL=CCW) "
        "with Gazebo Harmonic MulticopterMotorModel + MulticopterVelocityControl."
    )
    write_xml(mc, MODEL_DIR / "model.config")

    # 2. Standalone reusable model.sdf (omit world relative_to on top-level pose)
    sdf_model = ET.Element("sdf", {"version": "1.9"})
    mdl_el = build_drone_model_element(
        meta, comp, "esp32_s3_drone", "esp32_s3_drone", (0.0, 0.0, 0.016), is_leader=False, parent_frame="__model__"
    )
    # Remove pose on reusable single-model file so it spawns cleanly anywhere
    p_top = mdl_el.find("pose")
    if p_top is not None:
        mdl_el.remove(p_top)
    sdf_model.append(mdl_el)
    write_xml(sdf_model, MODEL_DIR / "model.sdf")

    # 3. 10-drone swarm world SDF
    sdf_world = ET.Element("sdf", {"version": "1.9"})
    world = ET.SubElement(sdf_world, "world", {"name": WORLD_NAME})

    # Physics: 2 ms step (500 Hz) for crisp stable Lee control across 10 micro drones
    phys = ET.SubElement(world, "physics", {"name": "2ms", "type": "ignored"})
    ET.SubElement(phys, "max_step_size").text = "0.002"
    ET.SubElement(phys, "real_time_factor").text = "1.0"

    # Essential Gazebo Harmonic system plugins
    for fn, name in [
        ("gz-sim-physics-system", "gz::sim::systems::Physics"),
        ("gz-sim-scene-broadcaster-system", "gz::sim::systems::SceneBroadcaster"),
        ("gz-sim-user-commands-system", "gz::sim::systems::UserCommands"),
    ]:
        ET.SubElement(world, "plugin", {"filename": fn, "name": name})

    # Clean bright daylight sky & lighting
    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "ambient").text = "0.65 0.68 0.72 1.0"
    ET.SubElement(scene, "background").text = "0.78 0.86 0.94 1.0"
    ET.SubElement(scene, "shadows").text = "true"

    sun = ET.SubElement(world, "light", {"type": "directional", "name": "sun"})
    ET.SubElement(sun, "cast_shadows").text = "true"
    ET.SubElement(sun, "pose").text = "0 0 10 0 0 0"
    ET.SubElement(sun, "diffuse").text = "0.92 0.90 0.86 1.0"
    ET.SubElement(sun, "specular").text = "0.3 0.3 0.3 1.0"
    att = ET.SubElement(sun, "attenuation")
    ET.SubElement(att, "range").text = "1000"
    ET.SubElement(att, "constant").text = "0.9"
    ET.SubElement(att, "linear").text = "0.01"
    ET.SubElement(att, "quadratic").text = "0.001"
    ET.SubElement(sun, "direction").text = "-0.45 0.25 -0.86"

    build_ground_arena(world)

    # Spawn 10 drones in Delta formation (feet rest cleanly on z = 0.0)
    drone_names = []
    for i, (ox, oy, oz) in enumerate(FORMATIONS["delta"]):
        dname = f"drone_{i:02d}"
        drone_names.append(dname)
        world.append(build_drone_model_element(
            meta,
            comp,
            model_name=dname,
            robot_ns=dname,
            spawn_pose=(ox, oy, 0.016 + oz),
            is_leader=(i == 0),
        ))

    world_path = WORLD_DIR / f"{WORLD_NAME}.sdf"
    write_xml(sdf_world, world_path)

    # 4. Shared swarm_config.json consumed by swarm_control.py
    cfg = {
        "world_name": WORLD_NAME,
        "pose_topic": f"/world/{WORLD_NAME}/dynamic_pose/info",
        "drones": drone_names,
        "leader": drone_names[0],
        "formations": FORMATIONS,
        "default_formation": "delta",
        "spawn_altitude_m": 0.016,
        "default_hover_alt_m": 1.20,
        "safety": {
            "separation_radius_m": 0.48,
            "repulsion_gain": 1.8,
            "swirl_gain": 0.40,
            "max_speed_mps": 2.2,
            "max_climb_mps": 1.4,
            "min_alt_m": 0.0,
        },
        "total_mass_kg": float(comp[3]),
        "velocity_gain": [float(v) for v in comp[6]],
        "attitude_gain": [float(v) for v in comp[7]],
        "angular_rate_gain": [float(v) for v in comp[8]],
    }
    (OUT_DIR / "swarm_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    print(f"Wrote {MODEL_DIR / 'model.sdf'}")
    print(f"Wrote {world_path} ({NUM_DRONES} drones)")
    print(f"Wrote {OUT_DIR / 'swarm_config.json'}")


if __name__ == "__main__":
    main()
