#!/usr/bin/env python3
"""Thorough structural, physical, and kinematic validator for esp32_s3_drone.urdf."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh


def validate(urdf_path: Path):
    errors = []
    warnings = []

    if not urdf_path.exists():
        print(f"FAIL: {urdf_path} does not exist")
        sys.exit(1)

    tree = ET.parse(urdf_path)
    root = tree.getroot()
    if root.tag != "robot":
        errors.append(f"Root tag is '{root.tag}', expected 'robot'")

    links = {}
    for link in root.findall("link"):
        name = link.attrib.get("name")
        if not name:
            errors.append("Link missing name attribute")
            continue
        if name in links:
            errors.append(f"Duplicate link name: {name}")
        links[name] = link

    joints = {}
    children = set()
    parents = {}
    for j in root.findall("joint"):
        name = j.attrib.get("name")
        jtype = j.attrib.get("type")
        if not name:
            errors.append("Joint missing name attribute")
            continue
        if name in joints:
            errors.append(f"Duplicate joint name: {name}")
        joints[name] = j

        p_el = j.find("parent")
        c_el = j.find("child")
        if p_el is None or c_el is None:
            errors.append(f"Joint {name} missing parent or child")
            continue
        p_name = p_el.attrib.get("link")
        c_name = c_el.attrib.get("link")
        if p_name not in links:
            errors.append(f"Joint {name} references unknown parent link '{p_name}'")
        if c_name not in links:
            errors.append(f"Joint {name} references unknown child link '{c_name}'")
        if c_name in children:
            errors.append(f"Link '{c_name}' has multiple parent joints (not a tree)")
        children.add(c_name)
        parents[c_name] = p_name

    roots = set(links.keys()) - children
    if len(roots) != 1:
        errors.append(f"Expected 1 root link, found {len(roots)}: {sorted(roots)}")
    root_link = next(iter(roots)) if roots else None

    # Check inertia positivity & triangle inequality + mesh files
    total_mass = 0.0
    mesh_count = 0
    for lname, link in links.items():
        inert = link.find("inertial")
        if inert is not None:
            m_el = inert.find("mass")
            i_el = inert.find("inertia")
            if m_el is None or i_el is None:
                errors.append(f"Link {lname} inertial block incomplete")
            else:
                mass = float(m_el.attrib["value"])
                if mass <= 0.0:
                    errors.append(f"Link {lname} has non-positive mass {mass}")
                total_mass += mass
                ixx = float(i_el.attrib["ixx"])
                iyy = float(i_el.attrib["iyy"])
                izz = float(i_el.attrib["izz"])
                ixy = float(i_el.attrib["ixy"])
                ixz = float(i_el.attrib["ixz"])
                iyz = float(i_el.attrib["iyz"])
                I = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=float)
                evals = np.linalg.eigvalsh(I)
                if np.any(evals <= 0.0):
                    errors.append(f"Link {lname} inertia not positive definite: eigenvalues={evals}")
                # Triangle inequality on principal moments
                s = np.sort(evals)
                if s[0] + s[1] < s[2] - 1e-12:
                    errors.append(f"Link {lname} inertia violates triangle inequality: {s}")

        for tag in ("visual", "collision"):
            el = link.find(tag)
            if el is None:
                continue
            mesh_el = el.find("./geometry/mesh")
            if mesh_el is not None:
                fname = mesh_el.attrib["filename"]
                fpath = urdf_path.parent / fname
                if not fpath.exists():
                    errors.append(f"Link {lname} {tag} mesh missing: {fname}")
                else:
                    mesh_count += 1
                    if tag == "visual":
                        m = trimesh.load(str(fpath), force="mesh")
                        ext_mm = m.extents * 1000.0
                        if ext_mm.max() > 500.0:
                            warnings.append(f"{fname} looks oversized for micro drone: {ext_mm} mm")

    # Verify expected CW / CCW rotor joints
    expected_rotors = {
        "rotor_fl_joint": ("continuous", [0, 0, -1]),
        "rotor_fr_joint": ("continuous", [0, 0, 1]),
        "rotor_rl_joint": ("continuous", [0, 0, 1]),
        "rotor_rr_joint": ("continuous", [0, 0, -1]),
    }
    for jname, (exp_type, exp_axis) in expected_rotors.items():
        if jname not in joints:
            errors.append(f"Missing rotor joint: {jname}")
            continue
        j = joints[jname]
        if j.attrib.get("type") != exp_type:
            errors.append(f"{jname}: type={j.attrib.get('type')}, expected {exp_type}")
        ax_el = j.find("axis")
        if ax_el is None:
            errors.append(f"{jname}: missing axis element")
        else:
            ax = [int(round(float(x))) for x in ax_el.attrib["xyz"].split()]
            if ax != exp_axis:
                errors.append(f"{jname}: axis={ax}, expected {exp_axis}")

    # Verify transmissions & ros2_control
    tx_joints = {tx.find("./joint").attrib["name"] for tx in root.findall("transmission") if tx.find("./joint") is not None}
    for jname in expected_rotors:
        if jname not in tx_joints:
            errors.append(f"Missing transmission for {jname}")

    rc_joints = {j.attrib["name"] for j in root.findall("./ros2_control/joint")}
    for jname in expected_rotors:
        if jname not in rc_joints:
            errors.append(f"Missing ros2_control joint for {jname}")

    # Cycle check (walk from each link up to root)
    for lname in links:
        seen = set()
        cur = lname
        while cur in parents:
            if cur in seen:
                errors.append(f"Cycle detected involving {cur}")
                break
            seen.add(cur)
            cur = parents[cur]

    print(f"Robot name   : {root.attrib.get('name')}")
    print(f"Root link    : {root_link}")
    print(f"Links        : {len(links)} ({sum(1 for l in links.values() if l.find('inertial') is not None)} inertial)")
    print(f"Joints       : {len(joints)} ({len(expected_rotors)} continuous rotors)")
    print(f"Transmissions: {len(tx_joints)} | ros2_control joints: {len(rc_joints)}")
    print(f"Mesh refs    : {mesh_count}")
    print(f"Total mass   : {total_mass:.5f} kg ({total_mass*1000:.2f} g)")

    for w in warnings:
        print(f"WARN: {w}")
    if errors:
        print("\nVALIDATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print("\nVALIDATION PASSED: 0 errors.")


if __name__ == "__main__":
    validate(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/adam/workspace/esp32_s3_drone/esp32_s3_drone.urdf"))
