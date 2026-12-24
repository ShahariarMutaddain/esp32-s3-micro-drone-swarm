#!/usr/bin/env python3
"""Generate esp32_s3_cam_drone.urdf from cam_cad_metadata.json (includes OV2640 camera frames)."""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path("/home/adam/workspace/esp32_s3_drone")
META_PATH = BASE_DIR / "cam_cad_metadata.json"
URDF_PATH = BASE_DIR / "esp32_s3_cam_drone.urdf"

COLORS = {
    "chassis_cam": (0.14, 0.22, 0.26, 1.0),
    "esp32_s3_cam_module": (0.09, 0.14, 0.22, 1.0),
    "mpu6050_gy521": (0.08, 0.30, 0.68, 1.0),
    "lipo_battery_1s": (0.76, 0.78, 0.81, 1.0),
    "bd135": (0.14, 0.14, 0.17, 1.0),
    "motor_cw": (0.78, 0.24, 0.22, 1.0),
    "motor_ccw": (0.32, 0.36, 0.42, 1.0),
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
            "ixx": f"{I['ixx']:.9e}", "ixy": f"{I['ixy']:.9e}", "ixz": f"{I['ixz']:.9e}",
            "iyy": f"{I['iyy']:.9e}", "iyz": f"{I['iyz']:.9e}", "izz": f"{I['izz']:.9e}",
        },
    )


def add_mesh_link(robot, link_name, mesh_file, material_name, inert, collision_prim=None):
    link = ET.SubElement(robot, "link", {"name": link_name})
    add_inertial(link, inert)
    vis = ET.SubElement(link, "visual")
    ET.SubElement(vis, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(ET.SubElement(vis, "geometry"), "mesh", {"filename": f"meshes/{mesh_file}", "scale": "1 1 1"})
    ET.SubElement(vis, "material", {"name": material_name})

    col = ET.SubElement(link, "collision")
    if collision_prim is not None:
        shape, attrs, xyz = collision_prim
        ET.SubElement(col, "origin", {"xyz": fmt(xyz, 6), "rpy": "0 0 0"})
        ET.SubElement(ET.SubElement(col, "geometry"), shape, attrs)
    else:
        ET.SubElement(col, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        ET.SubElement(ET.SubElement(col, "geometry"), "mesh", {"filename": f"meshes/{mesh_file}", "scale": "1 1 1"})
    return link


def add_fixed_joint(robot, name, parent, child, xyz=(0, 0, 0), rpy=(0, 0, 0)):
    j = ET.SubElement(robot, "joint", {"name": name, "type": "fixed"})
    ET.SubElement(j, "parent", {"link": parent})
    ET.SubElement(j, "child", {"link": child})
    ET.SubElement(j, "origin", {"xyz": fmt(xyz, 6), "rpy": fmt(rpy, 6)})


def main():
    meta = json.loads(META_PATH.read_text())
    inertials = meta["inertials"]

    robot = ET.Element("robot", {"name": "esp32_s3_cam_micro_drone"})
    robot.append(ET.Comment(
        f" ESP32-S3 N16R8 CAM Micro Quadcopter (OV2640 66 deg FOV, 720 7x20mm motors, bare BD135 TO-126) | "
        f"FL/RR=CW (0 0 -1), FR/RL=CCW (0 0 1) | Mass: {meta['total_mass_kg']:.5f} kg "
    ))

    for name, rgba in COLORS.items():
        add_material(robot, name, rgba)

    ET.SubElement(robot, "link", {"name": "base_footprint"})
    add_fixed_joint(robot, "base_footprint_to_chassis", "base_footprint", "chassis_link",
                    xyz=(0.0, 0.0, meta["ground_clearance_offset_m"]))

    add_mesh_link(robot, "chassis_link", "chassis_cam.stl", "chassis_cam", inertials["chassis_cam"])

    add_mesh_link(robot, "esp32_s3_cam_link", "esp32_s3_cam_module.stl", "esp32_s3_cam_module",
                  inertials["esp32_s3_cam_module"],
                  collision_prim=("box", {"size": "0.056 0.028 0.0085"}, (0.002, 0.0, 0.004)))
    add_fixed_joint(robot, "esp32_s3_cam_joint", "chassis_link", "esp32_s3_cam_link",
                    xyz=meta["components"]["esp32_s3_cam_module"]["xyz_m"])

    # Dedicated OV2640 camera_link (+X optical fwd) + ROS optical frame (+Z fwd, +X right, +Y down)
    ET.SubElement(robot, "link", {"name": "camera_link"})
    add_fixed_joint(robot, "camera_joint", "chassis_link", "camera_link",
                    xyz=meta["camera_lens_xyz_m_in_chassis"])
    ET.SubElement(robot, "link", {"name": "camera_optical_frame"})
    add_fixed_joint(robot, "camera_optical_joint", "camera_link", "camera_optical_frame",
                    rpy=(-math.pi / 2.0, 0.0, -math.pi / 2.0))

    add_mesh_link(robot, "mpu6050_link", "mpu6050_gy521.stl", "mpu6050_gy521", inertials["mpu6050_gy521"],
                  collision_prim=("box", {"size": "0.0212 0.0164 0.0032"}, (0.0, 0.0, 0.0016)))
    add_fixed_joint(robot, "mpu6050_joint", "chassis_link", "mpu6050_link",
                    xyz=meta["components"]["mpu6050_gy521"]["xyz_m"])
    ET.SubElement(robot, "link", {"name": "imu_link"})
    add_fixed_joint(robot, "imu_sensor_joint", "mpu6050_link", "imu_link", xyz=(0.0, 0.0, 0.00205))

    add_mesh_link(robot, "battery_link", "lipo_battery_1s.stl", "lipo_battery_1s", inertials["lipo_battery_1s"],
                  collision_prim=("box", {"size": "0.044 0.025 0.009"}, (0.0, 0.0, 0.0)))
    add_fixed_joint(robot, "battery_joint", "chassis_link", "battery_link",
                    xyz=meta["components"]["lipo_battery_1s"]["xyz_m"])

    for ch in ("fl", "fr", "rl", "rr"):
        key = f"bd135_{ch}"
        yaw_rad = math.radians(meta["components"][key].get("yaw_deg", 0.0))
        add_mesh_link(robot, f"{key}_link", f"{key}.stl", "bd135", inertials[key],
                      collision_prim=("box", {"size": "0.0108 0.0078 0.0030"}, (0.0, 0.0, 0.0015)))
        add_fixed_joint(robot, f"{key}_joint", "chassis_link", f"{key}_link",
                        xyz=meta["components"][key]["xyz_m"], rpy=(0.0, 0.0, yaw_rad))

    for key in ("fl", "fr", "rl", "rr"):
        m = meta["motors"][key]
        ml, pl = f"motor_{key}_link", f"prop_{key}_link"
        add_mesh_link(robot, ml, f"{m['name']}.stl", "motor_cw" if m["spin"] == "cw" else "motor_ccw",
                      inertials[m["name"]],
                      collision_prim=("cylinder", {"radius": "0.0035", "length": "0.020"}, (0.0, 0.0, 0.010)))
        add_fixed_joint(robot, f"motor_{key}_joint", "chassis_link", ml, xyz=m["motor_xyz_m"])

        add_mesh_link(robot, pl, f"{m['prop_name']}.stl", "prop_front" if key.startswith("f") else "prop_rear",
                      inertials[m["prop_name"]],
                      collision_prim=("cylinder", {"radius": "0.0275", "length": "0.0032"}, (0.0, 0.0, 0.0)))
        jn = f"rotor_{key}_joint"
        j = ET.SubElement(robot, "joint", {"name": jn, "type": "continuous"})
        ET.SubElement(j, "parent", {"link": ml})
        ET.SubElement(j, "child", {"link": pl})
        ET.SubElement(j, "origin", {"xyz": fmt(m["prop_rel_xyz_m"], 6), "rpy": "0 0 0"})
        ET.SubElement(j, "axis", {"xyz": " ".join(str(int(a)) for a in m["urdf_axis"])})
        ET.SubElement(j, "limit", {"effort": "0.005", "velocity": "5000.0"})
        ET.SubElement(j, "dynamics", {"damping": "1.0e-6", "friction": "1.0e-7"})

        tx = ET.SubElement(robot, "transmission", {"name": f"rotor_{key}_transmission"})
        ET.SubElement(tx, "type").text = "transmission_interface/SimpleTransmission"
        tj = ET.SubElement(tx, "joint", {"name": jn})
        ET.SubElement(tj, "hardwareInterface").text = "hardware_interface/VelocityJointInterface"
        act = ET.SubElement(tx, "actuator", {"name": f"{jn}_motor"})
        ET.SubElement(act, "hardwareInterface").text = "hardware_interface/VelocityJointInterface"
        ET.SubElement(act, "mechanicalReduction").text = "1"

    rc = ET.SubElement(robot, "ros2_control", {"name": "ESP32CamDroneMotors", "type": "system"})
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
