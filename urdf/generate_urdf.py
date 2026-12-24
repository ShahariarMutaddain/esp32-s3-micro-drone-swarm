#!/usr/bin/env python3
"""
Generate esp32_s3_drone.urdf directly from cad_metadata.json (single source of truth).

Kinematic tree:
  base_footprint (ground plane Z=0)
    └── chassis_link (fixed, z = +0.0155 m)
          ├── esp32_s3_link (fixed)
          ├── mpu6050_link (fixed)
          │     └── imu_link (fixed, QFN-24 sensor chip center)
          ├── battery_link (fixed)
          ├── bd135_fl_link (fixed)
          ├── bd135_fr_link (fixed)
          ├── bd135_rl_link (fixed)
          ├── bd135_rr_link (fixed)
          ├── motor_fl_link (fixed) ──► prop_fl_link (continuous, axis 0 0 -1, CW)
          ├── motor_fr_link (fixed) ──► prop_fr_link (continuous, axis 0 0  1, CCW)
          ├── motor_rl_link (fixed) ──► prop_rl_link (continuous, axis 0 0  1, CCW)
          └── motor_rr_link (fixed) ──► prop_rr_link (continuous, axis 0 0 -1, CW)

All meshes are pre-scaled to meters in meshes/*.stl (scale="1 1 1").
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path("/home/adam/workspace/esp32_s3_drone")
META_PATH = BASE_DIR / "cad_metadata.json"
URDF_PATH = BASE_DIR / "esp32_s3_drone.urdf"

COLORS = {
    "chassis": (0.20, 0.22, 0.26, 1.0),
    "esp32_s3_devkit": (0.12, 0.16, 0.24, 1.0),
    "mpu6050_gy521": (0.08, 0.30, 0.68, 1.0),
    "lipo_battery_1s": (0.76, 0.78, 0.81, 1.0),
    "bd135": (0.14, 0.14, 0.17, 1.0),
    "motor_cw": (0.76, 0.24, 0.22, 1.0),
    "motor_ccw": (0.34, 0.38, 0.44, 1.0),
    "prop_front": (0.95, 0.42, 0.08, 1.0),
    "prop_rear": (0.10, 0.72, 0.78, 1.0),
}


def fmt(vals, prec=6):
    return " ".join(f"{float(v):.{prec}f}" for v in vals)


def add_material(robot, name, rgba):
    mat = ET.SubElement(robot, "material", {"name": name})
    ET.SubElement(mat, "color", {"rgba": fmt(rgba, 3)})


def add_inertial(link, inert):
    el = ET.SubElement(link, "inertial")
    ET.SubElement(el, "origin", {"xyz": fmt(inert["com_m"], 6), "rpy": "0 0 0"})
    ET.SubElement(el, "mass", {"value": f"{inert['mass_kg']:.6f}"})
    I = inert["inertia"]
    ET.SubElement(
        el,
        "inertia",
        {
            "ixx": f"{I['ixx']:.9e}",
            "ixy": f"{I['ixy']:.9e}",
            "ixz": f"{I['ixz']:.9e}",
            "iyy": f"{I['iyy']:.9e}",
            "iyz": f"{I['iyz']:.9e}",
            "izz": f"{I['izz']:.9e}",
        },
    )


def add_mesh_link(robot, link_name, mesh_file, material_name, inert, use_mesh_collision=True, collision_prim=None):
    link = ET.SubElement(robot, "link", {"name": link_name})
    add_inertial(link, inert)

    vis = ET.SubElement(link, "visual")
    ET.SubElement(vis, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    geom_v = ET.SubElement(vis, "geometry")
    ET.SubElement(geom_v, "mesh", {"filename": f"meshes/{mesh_file}", "scale": "1 1 1"})
    ET.SubElement(vis, "material", {"name": material_name})

    col = ET.SubElement(link, "collision")
    if collision_prim is not None:
        shape, attrs, xyz = collision_prim
        ET.SubElement(col, "origin", {"xyz": fmt(xyz, 6), "rpy": "0 0 0"})
        geom_c = ET.SubElement(col, "geometry")
        ET.SubElement(geom_c, shape, attrs)
    elif use_mesh_collision:
        ET.SubElement(col, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        geom_c = ET.SubElement(col, "geometry")
        ET.SubElement(geom_c, "mesh", {"filename": f"meshes/{mesh_file}", "scale": "1 1 1"})
    return link


def add_fixed_joint(robot, name, parent, child, xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)):
    j = ET.SubElement(robot, "joint", {"name": name, "type": "fixed"})
    ET.SubElement(j, "parent", {"link": parent})
    ET.SubElement(j, "child", {"link": child})
    ET.SubElement(j, "origin", {"xyz": fmt(xyz, 6), "rpy": fmt(rpy, 6)})
    return j


def add_rotor_joint(robot, name, parent, child, xyz, axis_xyz):
    j = ET.SubElement(robot, "joint", {"name": name, "type": "continuous"})
    ET.SubElement(j, "parent", {"link": parent})
    ET.SubElement(j, "child", {"link": child})
    ET.SubElement(j, "origin", {"xyz": fmt(xyz, 6), "rpy": "0 0 0"})
    ET.SubElement(j, "axis", {"xyz": " ".join(str(int(a)) for a in axis_xyz)})
    # 720 (7x20mm) coreless brushed motor: ~45,000-48,000 RPM (~5000 rad/s), stall torque ~0.005 N*m
    ET.SubElement(j, "limit", {"effort": "0.005", "velocity": "5000.0"})
    ET.SubElement(j, "dynamics", {"damping": "1.0e-6", "friction": "1.0e-7"})
    return j


def add_transmission(robot, tx_name, joint_name):
    tx = ET.SubElement(robot, "transmission", {"name": tx_name})
    ET.SubElement(tx, "type").text = "transmission_interface/SimpleTransmission"
    j = ET.SubElement(tx, "joint", {"name": joint_name})
    ET.SubElement(j, "hardwareInterface").text = "hardware_interface/VelocityJointInterface"
    act = ET.SubElement(tx, "actuator", {"name": f"{joint_name}_motor"})
    ET.SubElement(act, "hardwareInterface").text = "hardware_interface/VelocityJointInterface"
    ET.SubElement(act, "mechanicalReduction").text = "1"


def main():
    meta = json.loads(META_PATH.read_text())
    inertials = meta["inertials"]

    robot = ET.Element("robot", {"name": "esp32_s3_micro_drone"})

    # Comment header with convention & motor map
    robot.append(
        ET.Comment(
            " ESP32-S3 N16R8 Micro Quadcopter (118.8 mm diagonal wheelbase, 1S 600mAh LiPo) | "
            "REP-103: +X Forward, +Y Left, +Z Up | "
            "Motor spin (viewed from +Z): FL=CW (0 0 -1), FR=CCW (0 0 1), RL=CCW (0 0 1), RR=CW (0 0 -1) | "
            "Total mass: {:.5f} kg ({:.2f} g) ".format(
                meta["total_mass_kg"], meta["total_mass_kg"] * 1000.0
            )
        )
    )

    # Materials
    for name, rgba in COLORS.items():
        add_material(robot, name, rgba)

    # Root frame at ground contact plane (Z = 0)
    ET.SubElement(robot, "link", {"name": "base_footprint"})
    add_fixed_joint(
        robot,
        "base_footprint_to_chassis",
        "base_footprint",
        "chassis_link",
        xyz=(0.0, 0.0, meta["ground_clearance_offset_m"]),
    )

    # Chassis link
    add_mesh_link(robot, "chassis_link", "chassis.stl", "chassis", inertials["chassis"])

    # ESP32-S3-DevKitC-1 N16R8
    add_mesh_link(
        robot,
        "esp32_s3_link",
        "esp32_s3_devkit.stl",
        "esp32_s3_devkit",
        inertials["esp32_s3_devkit"],
        collision_prim=("box", {"size": "0.06274 0.0254 0.0055"}, (0.0, 0.0, 0.0020)),
    )
    add_fixed_joint(
        robot,
        "esp32_s3_joint",
        "chassis_link",
        "esp32_s3_link",
        xyz=meta["components"]["esp32_s3_devkit"]["xyz_m"],
    )

    # MPU6050 (GY-521) + frame-only IMU sensor link centered on QFN-24 die
    add_mesh_link(
        robot,
        "mpu6050_link",
        "mpu6050_gy521.stl",
        "mpu6050_gy521",
        inertials["mpu6050_gy521"],
        collision_prim=("box", {"size": "0.0212 0.0164 0.0032"}, (0.0, 0.0, 0.0016)),
    )
    add_fixed_joint(
        robot,
        "mpu6050_joint",
        "chassis_link",
        "mpu6050_link",
        xyz=meta["components"]["mpu6050_gy521"]["xyz_m"],
    )
    ET.SubElement(robot, "link", {"name": "imu_link"})
    add_fixed_joint(robot, "imu_sensor_joint", "mpu6050_link", "imu_link", xyz=(0.0, 0.0, 0.00205))

    # 1S 600mAh LiPo battery
    add_mesh_link(
        robot,
        "battery_link",
        "lipo_battery_1s.stl",
        "lipo_battery_1s",
        inertials["lipo_battery_1s"],
        collision_prim=("box", {"size": "0.044 0.025 0.009"}, (0.0, 0.0, 0.0)),
    )
    add_fixed_joint(
        robot,
        "battery_joint",
        "chassis_link",
        "battery_link",
        xyz=meta["components"]["lipo_battery_1s"]["xyz_m"],
    )

    # 4x standalone bare BD135 (TO-126) NPN transistors (rear rotated 180 deg so leads point outward)
    import math
    for ch in ("fl", "fr", "rl", "rr"):
        key = f"bd135_{ch}"
        yaw_rad = math.radians(meta["components"][key].get("yaw_deg", 0.0))
        add_mesh_link(
            robot,
            f"{key}_link",
            f"{key}.stl",
            "bd135",
            inertials[key],
            collision_prim=("box", {"size": "0.0108 0.0078 0.0030"}, (0.0, 0.0, 0.0015)),
        )
        add_fixed_joint(
            robot,
            f"{key}_joint",
            "chassis_link",
            f"{key}_link",
            xyz=meta["components"][key]["xyz_m"],
            rpy=(0.0, 0.0, yaw_rad),
        )

    # 4x 720 (7x20mm) Coreless motors & 4x controllable CW/CCW propeller joints
    for key in ("fl", "fr", "rl", "rr"):
        m = meta["motors"][key]
        motor_link = f"motor_{key}_link"
        prop_link = f"prop_{key}_link"
        motor_mat = "motor_cw" if m["spin"] == "cw" else "motor_ccw"
        prop_mat = "prop_front" if key.startswith("f") else "prop_rear"

        add_mesh_link(
            robot,
            motor_link,
            f"{m['name']}.stl",
            motor_mat,
            inertials[m["name"]],
            collision_prim=("cylinder", {"radius": "0.0035", "length": "0.020"}, (0.0, 0.0, 0.010)),
        )
        add_fixed_joint(
            robot,
            f"motor_{key}_joint",
            "chassis_link",
            motor_link,
            xyz=m["motor_xyz_m"],
        )

        # Propeller link with thin disc collision envelope (55 mm dia x 3.2 mm)
        add_mesh_link(
            robot,
            prop_link,
            f"{m['prop_name']}.stl",
            prop_mat,
            inertials[m["prop_name"]],
            collision_prim=("cylinder", {"radius": "0.0275", "length": "0.0032"}, (0.0, 0.0, 0.0)),
        )
        joint_name = f"rotor_{key}_joint"
        add_rotor_joint(robot, joint_name, motor_link, prop_link, m["prop_rel_xyz_m"], m["urdf_axis"])
        add_transmission(robot, f"rotor_{key}_transmission", joint_name)

    # ros2_control hardware interface block for all 4 rotors
    rc = ET.SubElement(robot, "ros2_control", {"name": "ESP32DroneMotors", "type": "system"})
    hw = ET.SubElement(rc, "hardware")
    ET.SubElement(hw, "plugin").text = "mock_components/GenericSystem"
    for key in ("fl", "fr", "rl", "rr"):
        jn = ET.SubElement(rc, "joint", {"name": f"rotor_{key}_joint"})
        cmd = ET.SubElement(jn, "command_interface", {"name": "velocity"})
        ET.SubElement(cmd, "param", {"name": "min"}).text = "0.0"
        ET.SubElement(cmd, "param", {"name": "max"}).text = "5000.0"
        ET.SubElement(jn, "state_interface", {"name": "position"})
        ET.SubElement(jn, "state_interface", {"name": "velocity"})

    tree = ET.ElementTree(robot)
    ET.indent(tree, space="  ")
    tree.write(str(URDF_PATH), encoding="unicode", xml_declaration=True)
    print(f"Wrote {URDF_PATH} ({URDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
