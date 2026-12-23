#!/usr/bin/env python3
"""
Interactive WSL2 Gazebo Harmonic Swarm Controller for 10x ESP32-S3 Micro Quadcopters.

Controls (press & hold; releasing smoothly returns to hover):
  w / s       : Forward / Back  (+X / -X in leader heading frame)
  a / d       : Left / Right    (+Y / -Y in leader heading frame)
  u / h       : Lift / Down     (+Z / -Z)
  q / e       : Yaw Left / Right (rotates entire swarm formation)
  Space       : Hover / Brake
  t           : Auto-takeoff swarm to 1.2 m hover
  l           : Auto-land swarm gently and disarm
  1 / 2 / 3 / 4 : Switch formation live (Delta / V-Arrow / Grid / Ring)
  + / -       : Increase / decrease manual speed
  r           : Return swarm to home launch pad (1.2 m)
  x / Ctrl-C  : Stop & disarm

Usage in WSL2 Ubuntu 24.04 (while Gazebo Harmonic is running):
  python3 swarm_control.py
  python3 swarm_control.py --selftest   # offline closed-loop swarm verification
"""

import argparse
import json
import math
import select
import shutil
import subprocess
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np

CONFIG_PATH = Path(__file__).resolve().parent / "swarm_config.json"


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


class SwarmController:
    """
    Leader-Follower Swarm Controller with pairwise artificial-potential separation.
    Outputs body-frame Twist commands (vx, vy, vz, yaw_rate) for all 10 drones.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.drones = cfg["drones"]
        self.n = len(self.drones)
        self.formations = {
            k: np.array(v, dtype=float) for k, v in cfg["formations"].items()
        }
        self.formation_name = cfg.get("default_formation", "delta")
        self.sep_radius = float(cfg["safety"]["separation_radius_m"])
        self.rep_gain = float(cfg["safety"]["repulsion_gain"])
        self.swirl_gain = float(cfg["safety"].get("swirl_gain", 0.45))
        self.max_speed = float(cfg["safety"]["max_speed_mps"])
        self.max_climb = float(cfg["safety"]["max_climb_mps"])
        self.hover_alt = float(cfg.get("default_hover_alt_m", 1.20))

        self.cruise_speed = 1.0
        self.climb_speed = 0.7
        self.yaw_speed = 0.85

        self.armed = False
        self.mode = "idle"  # idle | manual | takeoff | land | home

        # Virtual leader target (set on takeoff/manual so releasing keys holds cleanly!)
        self.ref_pos = np.array([0.0, 0.0, 0.0], dtype=float)
        self.ref_yaw = 0.0

        # Live world state for each drone
        self.positions = self.formations[self.formation_name].copy()
        self.positions[:, 2] += float(cfg.get("spawn_altitude_m", 0.016))
        self.yaws = np.zeros(self.n, dtype=float)

    def set_pose(self, idx: int, pos_xyz, yaw: float):
        self.positions[idx] = pos_xyz
        self.yaws[idx] = yaw

    def set_formation(self, name: str):
        if name in self.formations:
            self.formation_name = name

    def trigger_takeoff(self):
        self.armed = True
        self.mode = "takeoff"
        self.ref_pos = self.positions[0].copy()
        self.ref_pos[2] = self.hover_alt
        self.ref_yaw = float(self.yaws[0])

    def trigger_land(self):
        self.mode = "land"
        self.ref_pos = self.positions[0].copy()
        self.ref_pos[2] = 0.02

    def trigger_home(self):
        self.armed = True
        self.mode = "home"
        self.ref_pos = np.array([0.0, 0.0, self.hover_alt], dtype=float)
        self.ref_yaw = 0.0

    def trigger_hover(self):
        if self.armed:
            self.mode = "manual"
            self.ref_pos = self.positions[0].copy()
            self.ref_yaw = float(self.yaws[0])

    def compute_commands(self, manual_body_vel: np.ndarray, manual_yaw_rate: float, dt: float):
        """
        Compute list of (vx_body, vy_body, vz_body, yaw_rate) for drones 0..9.
        manual_body_vel = [fwd, left, up] scaled in [-1, 1].
        """
        cmds = [(0.0, 0.0, 0.0, 0.0)] * self.n
        if not self.armed:
            return cmds

        # --- Leader reference update ---
        v_leader_world = np.zeros(3, dtype=float)
        yaw_rate_leader = 0.0

        if self.mode == "manual" or np.linalg.norm(manual_body_vel) > 1e-4 or abs(manual_yaw_rate) > 1e-4:
            self.mode = "manual"
            v_local = np.array([
                manual_body_vel[0] * self.cruise_speed,
                manual_body_vel[1] * self.cruise_speed,
                manual_body_vel[2] * self.climb_speed,
            ], dtype=float)
            v_leader_world = rot_z(self.ref_yaw) @ v_local
            yaw_rate_leader = manual_yaw_rate * self.yaw_speed

            if np.linalg.norm(v_local) > 1e-4 or abs(yaw_rate_leader) > 1e-4:
                self.ref_pos = self.ref_pos + v_leader_world * dt
                self.ref_pos[2] = max(0.08, self.ref_pos[2])
                self.ref_yaw = wrap_angle(self.ref_yaw + yaw_rate_leader * dt)

        elif self.mode == "land":
            if self.positions[0, 2] <= 0.08 and np.max(self.positions[:, 2]) <= 0.12:
                self.armed = False
                self.mode = "idle"
                return cmds

        elif self.mode == "takeoff":
            if abs(self.positions[0, 2] - self.hover_alt) < 0.08:
                self.mode = "manual"

        elif self.mode == "home":
            if np.linalg.norm(self.positions[0] - self.ref_pos) < 0.12:
                self.mode = "manual"

        # Desired formation slots rotated around leader heading
        offsets = self.formations[self.formation_name]
        R_leader = rot_z(self.ref_yaw)
        kp_leader = 1.6
        kp_follower = 1.8
        k_yaw = 2.0

        # Compute world-frame velocities for all drones
        for i in range(self.n):
            target_i = self.ref_pos + R_leader @ offsets[i]
            if self.mode == "land":
                # Keep XY spread during descent so drones land cleanly on their pads
                target_i[2] = 0.016

            err = target_i - self.positions[i]
            kp = kp_leader if i == 0 else kp_follower
            v_cmd = v_leader_world + kp * err

            # Pairwise artificial-potential collision avoidance (separation)
            rep = np.zeros(3, dtype=float)
            for j in range(self.n):
                if j == i:
                    continue
                diff = self.positions[i] - self.positions[j]
                dist = float(np.linalg.norm(diff))
                if dist < 1e-4:
                    diff = np.array([1.0 if i > j else -1.0, 0.0, 0.0])
                    dist = 0.01
                if dist < self.sep_radius:
                    u = diff / dist
                    strength = self.rep_gain * (1.0 / max(dist, 0.18) - 1.0 / self.sep_radius)
                    rep += strength * u
                    # Subtle right-hand tangent swirl prevents head-on crossing deadlocks
                    if i != 0:
                        tang = np.array([-u[1], u[0], 0.0])
                        rep += self.swirl_gain * (1.0 - dist / self.sep_radius) * tang
            v_cmd += rep

            # Clamp world velocity safely
            v_xy = v_cmd[:2]
            xy_norm = float(np.linalg.norm(v_xy))
            if xy_norm > self.max_speed:
                v_cmd[:2] = v_xy * (self.max_speed / xy_norm)
            v_cmd[2] = float(np.clip(v_cmd[2], -self.max_climb, self.max_climb))

            # Yaw tracking (leader tracks ref_yaw + rate, followers match leader heading)
            yaw_err = wrap_angle(self.ref_yaw - self.yaws[i])
            yr = yaw_rate_leader + k_yaw * yaw_err
            yr = float(np.clip(yr, -2.0, 2.0))

            # Rotate world linear velocity into drone i's BODY frame for MulticopterVelocityControl
            v_body = rot_z(-self.yaws[i]) @ v_cmd
            cmds[i] = (float(v_body[0]), float(v_body[1]), float(v_body[2]), yr)

        return cmds


class GzNativeTransport:
    """Fast native gz.transport13 + gz.msgs10 transport backend (preferred in WSL2)."""

    def __init__(self, cfg: dict, swarm: SwarmController):
        from gz.transport13 import Node
        from gz.msgs10.twist_pb2 import Twist
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.pose_v_pb2 import Pose_V

        self.Twist = Twist
        self.Boolean = Boolean
        self.node = Node()
        self.swarm = swarm
        self.name_to_idx = {name: i for i, name in enumerate(cfg["drones"])}
        self.pose_received = False

        self.cmd_pubs = [
            self.node.advertise(f"/{name}/cmd_vel", Twist) for name in cfg["drones"]
        ]
        self.enable_pubs = [
            self.node.advertise(f"/{name}/enable", Boolean) for name in cfg["drones"]
        ]

        ok = self.node.subscribe(Pose_V, cfg["pose_topic"], self._on_pose_v)
        if not ok:
            raise RuntimeError(f"Failed to subscribe to {cfg['pose_topic']}")

    def _on_pose_v(self, msg):
        for p in msg.pose:
            idx = self.name_to_idx.get(p.name)
            if idx is not None:
                pos = (p.position.x, p.position.y, p.position.z)
                yaw = quat_to_yaw(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)
                self.swarm.set_pose(idx, pos, yaw)
                self.pose_received = True

    def set_enabled(self, enabled: bool):
        msg = self.Boolean()
        msg.data = enabled
        for pub in self.enable_pubs:
            pub.publish(msg)

    def send_commands(self, cmds):
        for pub, (vx, vy, vz, yr) in zip(self.cmd_pubs, cmds):
            msg = self.Twist()
            msg.linear.x = vx
            msg.linear.y = vy
            msg.linear.z = vz
            msg.angular.z = yr
            pub.publish(msg)


def run_selftest(cfg: dict):
    """Offline kinematic swarm test verifying W/A/S/D/U/H, formations, and collision avoidance."""
    swarm = SwarmController(cfg)
    dt = 0.05
    min_pair_dist = 999.0

    def step(body_vel, yaw_rate=0.0, seconds=1.0):
        nonlocal min_pair_dist
        steps = int(round(seconds / dt))
        for _ in range(steps):
            cmds = swarm.compute_commands(np.array(body_vel, dtype=float), yaw_rate, dt)
            for i, (vx, vy, vz, yr) in enumerate(cmds):
                v_world = rot_z(swarm.yaws[i]) @ np.array([vx, vy, vz])
                swarm.positions[i] += v_world * dt
                swarm.positions[i, 2] = max(0.016, swarm.positions[i, 2])
                swarm.yaws[i] = wrap_angle(swarm.yaws[i] + yr * dt)
            for i in range(swarm.n):
                for j in range(i + 1, swarm.n):
                    d = float(np.linalg.norm(swarm.positions[i] - swarm.positions[j]))
                    min_pair_dist = min(min_pair_dist, d)

    print("Running 10-drone swarm controller selftest...")
    swarm.trigger_takeoff()
    step([0, 0, 0], seconds=2.5)
    p0 = swarm.positions[0].copy()
    print(f"  After takeoff : leader z={p0[2]:.3f} m | min_z={swarm.positions[:,2].min():.3f} m | max_z={swarm.positions[:,2].max():.3f} m")
    assert abs(p0[2] - swarm.hover_alt) < 0.10, "Takeoff altitude failed!"

    # Test W (+X forward)
    p_prev = swarm.positions[0].copy()
    step([1, 0, 0], seconds=1.5)
    dx_w = swarm.positions[0, 0] - p_prev[0]
    print(f"  W (forward)   : dX={dx_w:+.3f} m (expect > 0)")
    assert dx_w > 0.5

    # Test A (+Y left)
    p_prev = swarm.positions[0].copy()
    step([0, 1, 0], seconds=1.5)
    dy_a = swarm.positions[0, 1] - p_prev[1]
    print(f"  A (left)      : dY={dy_a:+.3f} m (expect > 0)")
    assert dy_a > 0.5

    # Test S (-X back)
    p_prev = swarm.positions[0].copy()
    step([-1, 0, 0], seconds=1.5)
    dx_s = swarm.positions[0, 0] - p_prev[0]
    print(f"  S (back)      : dX={dx_s:+.3f} m (expect < 0)")
    assert dx_s < -0.5

    # Test D (-Y right)
    p_prev = swarm.positions[0].copy()
    step([0, -1, 0], seconds=1.5)
    dy_d = swarm.positions[0, 1] - p_prev[1]
    print(f"  D (right)     : dY={dy_d:+.3f} m (expect < 0)")
    assert dy_d < -0.5

    # Test U (+Z lift)
    p_prev = swarm.positions[0].copy()
    step([0, 0, 1], seconds=1.5)
    dz_u = swarm.positions[0, 2] - p_prev[2]
    print(f"  U (lift)      : dZ={dz_u:+.3f} m (expect > 0)")
    assert dz_u > 0.5

    # Test H (-Z down)
    p_prev = swarm.positions[0].copy()
    step([0, 0, -1], seconds=1.5)
    dz_h = swarm.positions[0, 2] - p_prev[2]
    print(f"  H (down)      : dZ={dz_h:+.3f} m (expect < 0)")
    assert dz_h < -0.5

    # Switch formations live
    for fname in ("v_arrow", "grid", "ring", "delta"):
        swarm.set_formation(fname)
        step([0, 0, 0], seconds=3.0)
        offsets = swarm.formations[fname]
        max_err = max(
            float(np.linalg.norm(swarm.positions[i] - (swarm.ref_pos + rot_z(swarm.ref_yaw) @ offsets[i])))
            for i in range(swarm.n)
        )
        print(f"  Formation '{fname:7s}': max slot error = {max_err:.3f} m")
        assert max_err < 0.15, f"Formation {fname} did not converge!"

    print(f"  Min pairwise distance across entire flight: {min_pair_dist:.3f} m (prop span=0.139 m)")
    assert min_pair_dist > 0.25, f"Separation too close: {min_pair_dist:.3f} m"
    print("SELFTEST PASSED: all 10 drones, W/A/S/D/U/H, 4 formations, zero collisions.")


def print_banner(cfg: dict):
    print("\n" + "=" * 68)
    print("  ESP32-S3 10-Drone Swarm Teleop Controller (Gazebo Harmonic)")
    print("=" * 68)
    print("  t : Takeoff to 1.2 m hover     l : Land & disarm")
    print("  w : Forward (+X)               s : Back (-X)")
    print("  a : Left (+Y)                  d : Right (-Y)")
    print("  u : Lift / Up (+Z)             h : Down (-Z)")
    print("  q : Yaw Left                   e : Yaw Right")
    print("  Space : Hover / Brake          r : Return to home pad")
    print("  1: Delta   2: V-Arrow   3: 2x5 Grid   4: 3D Ring")
    print("  + / - : Speed up / slow down   x / Ctrl-C : Quit & disarm")
    print("=" * 68)


def interactive_loop(cfg: dict):
    swarm = SwarmController(cfg)
    try:
        tx = GzNativeTransport(cfg, swarm)
    except ImportError:
        print("ERROR: Python Gazebo Harmonic bindings (gz.transport13 / gz.msgs10) not found.")
        print("Install them in WSL2 Ubuntu 24.04 with:")
        print("  sudo apt update && sudo apt install -y python3-gz-transport13 python3-gz-msgs10")
        sys.exit(1)

    print_banner(cfg)
    print("Waiting briefly for pose telemetry from Gazebo Harmonic...")
    t0 = time.time()
    while not tx.pose_received and time.time() - t0 < 5.0:
        time.sleep(0.1)
    if tx.pose_received:
        print("Pose telemetry connected! Press 't' to take off the 10-drone swarm.")
    else:
        print(f"No pose messages yet on {cfg['pose_topic']} — make sure `gz sim -r` is running (unpaused).")

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    key_hold_until = 0.0
    held_vel = np.zeros(3, dtype=float)
    held_yaw = 0.0
    running = True
    dt = 0.05  # 20 Hz closed-loop swarm control
    last_print = 0.0
    hold_window = 0.30

    try:
        tty.setcbreak(fd)
        while running:
            t_loop = time.time()
            # Drain all pending keypresses
            while select.select([sys.stdin], [], [], 0.0)[0]:
                ch = sys.stdin.read(1).lower()
                if ch in ("x", "\x03"):
                    running = False
                    break
                elif ch == "t":
                    tx.set_enabled(True)
                    swarm.trigger_takeoff()
                elif ch == "l":
                    swarm.trigger_land()
                elif ch == "r":
                    tx.set_enabled(True)
                    swarm.trigger_home()
                elif ch == " ":
                    held_vel[:] = 0.0
                    held_yaw = 0.0
                    swarm.trigger_hover()
                elif ch == "1":
                    swarm.set_formation("delta")
                elif ch == "2":
                    swarm.set_formation("v_arrow")
                elif ch == "3":
                    swarm.set_formation("grid")
                elif ch == "4":
                    swarm.set_formation("ring")
                elif ch in ("+", "="):
                    swarm.cruise_speed = min(2.2, round(swarm.cruise_speed + 0.2, 2))
                elif ch in ("-", "_"):
                    swarm.cruise_speed = max(0.3, round(swarm.cruise_speed - 0.2, 2))
                elif ch == "w":
                    held_vel[:] = (1.0, 0.0, 0.0)
                    key_hold_until = t_loop + hold_window
                elif ch == "s":
                    held_vel[:] = (-1.0, 0.0, 0.0)
                    key_hold_until = t_loop + hold_window
                elif ch == "a":
                    held_vel[:] = (0.0, 1.0, 0.0)
                    key_hold_until = t_loop + hold_window
                elif ch == "d":
                    held_vel[:] = (0.0, -1.0, 0.0)
                    key_hold_until = t_loop + hold_window
                elif ch == "u":
                    held_vel[:] = (0.0, 0.0, 1.0)
                    key_hold_until = t_loop + hold_window
                elif ch == "h":
                    held_vel[:] = (0.0, 0.0, -1.0)
                    key_hold_until = t_loop + hold_window
                elif ch == "q":
                    held_yaw = 1.0
                    key_hold_until = t_loop + hold_window
                elif ch == "e":
                    held_yaw = -1.0
                    key_hold_until = t_loop + hold_window

            if not running:
                break

            if t_loop > key_hold_until:
                held_vel[:] = 0.0
                held_yaw = 0.0

            cmds = swarm.compute_commands(held_vel, held_yaw, dt)
            tx.send_commands(cmds)
            if not swarm.armed and swarm.mode == "idle":
                tx.set_enabled(False)

            if t_loop - last_print > 0.25:
                lp = swarm.positions[0]
                sys.stdout.write(
                    f"\r[{swarm.mode.upper():7s}] form={swarm.formation_name:7s} "
                    f"spd={swarm.cruise_speed:.1f}m/s | "
                    f"leader=({lp[0]:+5.2f}, {lp[1]:+5.2f}, {lp[2]:4.2f})m "
                    f"yaw={math.degrees(swarm.yaws[0]):+5.1f}deg   "
                )
                sys.stdout.flush()
                last_print = t_loop

            elapsed = time.time() - t_loop
            if elapsed < dt:
                time.sleep(dt - elapsed)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        tx.send_commands([(0.0, 0.0, 0.0, 0.0)] * swarm.n)
        tx.set_enabled(False)
        print("\nSwarm disarmed and controller exited.")


def main():
    parser = argparse.ArgumentParser(description="10-drone ESP32-S3 Gazebo Harmonic swarm controller")
    parser.add_argument("--selftest", action="store_true", help="Run offline closed-loop swarm test")
    args = parser.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if args.selftest:
        run_selftest(cfg)
    else:
        interactive_loop(cfg)


if __name__ == "__main__":
    main()
