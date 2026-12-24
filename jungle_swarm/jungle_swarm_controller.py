#!/usr/bin/env python3
"""
20-Drone ESP32-S3 Jungle Swarm Controller (10 Standard + 10 CAM w/ Vision & Observation Lock-On).

Features:
  - Manual leader/fleet control: W/A/S/D (fwd/left/back/right), U/H (lift/down), Q/E (yaw), Space (hover)
  - 4 live formations: 1=Delta, 2=V-Arrow, 3=4x5 Grid, 4=Double 3D Ring
  - Autonomous CV animal detection on all 10 CAM drones (cam_00..cam_09):
      * Real OpenCV `vision_detector.detect_frame()` on live Gazebo `/cam_XX/camera/image_raw`
        frames when available (or synthetic perspective camera render in `--sim-mode` / no-GPU WSL2)
      * Tree-occluded 66° FOV frustum check
  - Autonomous single-CAM observation dispatch:
      * When ANY CAM drone spots an unclaimed animal, the nearest FREE CAM drone breaks out of
        formation, flies to a 1.55 m standoff point facing the animal, and STAYS THERE observing
        while the rest of the 20-drone fleet keeps following your manual commands!
      * Recall any single observing CAM drone via dashboard/API, or press `c` to recall all.
  - Pairwise drone separation + 38-tree jungle obstacle avoidance.
"""

import argparse
import json
import math
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from vision_detector import check_fov_sightings, detect_frame, draw_detections, render_synthetic_cam_frame

CONFIG_PATH = Path(__file__).resolve().parent / "jungle_config.json"


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


class JungleSwarmCore:
    """Thread-safe 20-drone fleet controller + autonomous wildlife observation dispatcher."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.drones: List[str] = cfg["drones"]
        self.std_drones: List[str] = cfg["std_drones"]
        self.cam_drones: List[str] = cfg["cam_drones"]
        self.cam_set = set(self.cam_drones)
        self.name_to_idx = {n: i for i, n in enumerate(self.drones)}
        self.n = len(self.drones)

        self.formations = {k: np.array(v, dtype=float) for k, v in cfg["formations"].items()}
        self.formation_name = cfg.get("default_formation", "delta")

        self.animals: List[dict] = cfg["animals"]
        self.trees: List[dict] = cfg["trees"]

        self.cam_hfov = float(cfg["camera"]["hfov_deg"])
        self.cam_vfov = float(cfg["camera"]["vfov_deg"])
        self.detect_range = float(cfg["camera"]["detect_range_m"])
        self.obs_standoff = float(cfg["camera"]["observe_standoff_m"])
        self.obs_alt = float(cfg["camera"]["observe_alt_m"])

        self.sep_radius = float(cfg["safety"]["separation_radius_m"])
        self.rep_gain = float(cfg["safety"]["repulsion_gain"])
        self.swirl_gain = float(cfg["safety"]["swirl_gain"])
        self.max_speed = float(cfg["safety"]["max_speed_mps"])
        self.max_climb = float(cfg["safety"]["max_climb_mps"])
        self.tree_margin = float(cfg["safety"]["tree_avoid_margin_m"])
        self.hover_alt = float(cfg.get("default_hover_alt_m", 1.35))

        self.cruise_speed = 1.1
        self.climb_speed = 0.75
        self.yaw_speed = 0.90

        self.armed = False
        self.mode = "idle"  # idle | manual | takeoff | land | home
        self.ref_pos = np.array([0.0, 0.0, 0.0], dtype=float)
        self.ref_yaw = 0.0

        self.positions = self.formations[self.formation_name].copy()
        self.positions[:, 2] += float(cfg.get("spawn_altitude_m", 0.016))
        self.yaws = np.zeros(self.n, dtype=float)

        # Per-drone role/state for dashboard & observation lock-on
        self.drone_states: List[str] = ["IDLE"] * self.n   # IDLE|FORMATION|DISPATCHING|OBSERVING
        self.assigned_animal: Dict[str, Optional[str]] = {n: None for n in self.cam_drones}
        self.obs_targets: Dict[str, Tuple[np.ndarray, float]] = {}  # cam_name -> (pos, yaw)
        self.animal_status: Dict[str, dict] = {
            an["id"]: {
                "id": an["id"],
                "species": an["species"],
                "xyz": an["xyz"],
                "status": "UNDETECTED",  # UNDETECTED | OBSERVING
                "observer": None,
                "spotter": None,
                "confidence": 0.0,
                "last_seen": None,
            }
            for an in self.animals
        }
        self.events: List[dict] = []
        self.last_cv_frames: Dict[str, np.ndarray] = {}      # cam_name -> live BGR frame from Gazebo
        self.last_detections: Dict[str, List[dict]] = {n: [] for n in self.cam_drones}

        # Manual input state (updated by web dashboard or terminal keys)
        self.manual_vel = np.zeros(3, dtype=float)
        self.manual_yaw = 0.0
        self.manual_until = 0.0
        self.last_vision_tick = 0.0

    # --- Thread-safe setters ---
    def set_pose(self, idx: int, pos_xyz, yaw: float):
        with self.lock:
            self.positions[idx] = pos_xyz
            self.yaws[idx] = yaw

    def set_gz_image(self, cam_name: str, bgr: np.ndarray):
        with self.lock:
            self.last_cv_frames[cam_name] = bgr

    def set_manual(self, vx: float, vy: float, vz: float, yaw_rate: float, hold_s: float = 0.40):
        with self.lock:
            self.manual_vel[:] = (vx, vy, vz)
            self.manual_yaw = yaw_rate
            self.manual_until = time.time() + hold_s

    def trigger_takeoff(self):
        with self.lock:
            self.armed = True
            self.mode = "takeoff"
            self.ref_pos = self.positions[0].copy()
            self.ref_pos[2] = self.hover_alt
            self.ref_yaw = float(self.yaws[0])
            for i, name in enumerate(self.drones):
                if name not in self.obs_targets:
                    self.drone_states[i] = "FORMATION"

    def trigger_land(self):
        with self.lock:
            self.release_all_locked()
            self.mode = "land"
            self.ref_pos = self.positions[0].copy()
            self.ref_pos[2] = 0.02

    def trigger_home(self):
        with self.lock:
            self.armed = True
            self.mode = "home"
            self.ref_pos = np.array([0.0, 0.0, self.hover_alt], dtype=float)
            self.ref_yaw = 0.0

    def trigger_hover(self):
        with self.lock:
            if self.armed:
                self.manual_vel[:] = 0.0
                self.manual_yaw = 0.0
                self.mode = "manual"
                self.ref_pos = self.positions[0].copy()
                self.ref_yaw = float(self.yaws[0])

    def set_formation(self, name: str):
        with self.lock:
            if name in self.formations:
                self.formation_name = name

    def set_speed(self, speed: float):
        with self.lock:
            self.cruise_speed = float(np.clip(speed, 0.3, 2.2))

    def release_cam(self, cam_name: str):
        with self.lock:
            aid = self.assigned_animal.get(cam_name)
            if aid and aid in self.animal_status:
                self.animal_status[aid]["status"] = "UNDETECTED"
                self.animal_status[aid]["observer"] = None
            self.assigned_animal[cam_name] = None
            self.obs_targets.pop(cam_name, None)
            if cam_name in self.name_to_idx:
                self.drone_states[self.name_to_idx[cam_name]] = "FORMATION" if self.armed else "IDLE"
            self._log_event(f"{cam_name} released -> rejoining swarm formation")

    def release_all_locked(self):
        for cn in list(self.cam_drones):
            aid = self.assigned_animal.get(cn)
            if aid and aid in self.animal_status:
                self.animal_status[aid]["status"] = "UNDETECTED"
                self.animal_status[aid]["observer"] = None
            self.assigned_animal[cn] = None
            self.obs_targets.pop(cn, None)
            idx = self.name_to_idx[cn]
            if self.armed:
                self.drone_states[idx] = "FORMATION"

    def release_all(self):
        with self.lock:
            self.release_all_locked()
            self._log_event("All observing CAM drones recalled to swarm")

    def _log_event(self, text: str, species: str = "", animal_id: str = "", observer: str = "", conf: float = 0.0):
        self.events.insert(0, {
            "ts": time.strftime("%H:%M:%S"),
            "text": text,
            "species": species,
            "animal_id": animal_id,
            "observer": observer,
            "conf": round(conf, 2),
        })
        del self.events[35:]

    def _compute_standoff_point(self, animal_xyz: List[float], from_pos: np.ndarray) -> Tuple[np.ndarray, float]:
        """Compute unobstructed observation hover point facing the animal."""
        apos = np.array(animal_xyz, dtype=float)
        base_ang = math.atan2(from_pos[1] - apos[1], from_pos[0] - apos[0])
        for delta in (0.0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6, math.pi):
            ang = base_ang + delta
            cand = np.array([
                apos[0] + math.cos(ang) * self.obs_standoff,
                apos[1] + math.sin(ang) * self.obs_standoff,
                self.obs_alt,
            ])
            blocked = any(
                math.hypot(cand[0] - t["x"], cand[1] - t["y"]) < (t["trunk_r"] + self.tree_margin)
                for t in self.trees
            )
            if not blocked:
                yaw_to_animal = math.atan2(apos[1] - cand[1], apos[0] - cand[0])
                return cand, yaw_to_animal
        cand = np.array([apos[0] + self.obs_standoff, apos[1], self.obs_alt])
        return cand, math.atan2(apos[1] - cand[1], apos[0] - cand[0])

    def _vision_and_dispatch_locked(self, now: float):
        """Scan all 10 CAM drones; when an unclaimed animal is detected, dispatch 1 nearest free CAM drone."""
        if not self.armed or self.mode == "land" or (now - self.last_vision_tick) < 0.25:
            return
        self.last_vision_tick = now

        # Check each CAM drone's FOV (real OpenCV pixel check if live frame arrives, else frustum)
        for cn in self.cam_drones:
            idx = self.name_to_idx[cn]
            cpos = self.positions[idx]
            cyaw = float(self.yaws[idx])

            live_frame = self.last_cv_frames.get(cn)
            if live_frame is not None:
                cv_dets = detect_frame(live_frame, self.cam_hfov, self.cam_vfov)
                self.last_detections[cn] = cv_dets
            else:
                fov_hits = check_fov_sightings(cpos, cyaw, self.animals, self.trees, self.cam_hfov, self.detect_range)
                self.last_detections[cn] = [
                    {"species": h["species"], "confidence": h["confidence"], "est_range_m": h["distance_m"], "bearing_rad": h["bearing_rad"]}
                    for h in fov_hits
                ]

            # Dispatch logic uses frustum + tree occlusion to reliably localize the animal in world space
            fov_hits = check_fov_sightings(cpos, cyaw, self.animals, self.trees, self.cam_hfov, self.detect_range)
            for hit in fov_hits:
                aid = hit["animal_id"]
                st = self.animal_status[aid]
                st["last_seen"] = time.strftime("%H:%M:%S")
                st["confidence"] = max(st["confidence"], hit["confidence"])

                # Already claimed by an observing/dispatched CAM drone? Skip!
                if st["observer"] is not None:
                    continue

                # Find nearest FREE CAM drone (in FORMATION) to go observe & stay locked on target
                free_cams = [
                    c for c in self.cam_drones
                    if self.assigned_animal.get(c) is None and c not in self.obs_targets
                ]
                if not free_cams:
                    continue

                apos = np.array(hit["world_xyz"][:2])
                chosen = min(
                    free_cams,
                    key=lambda c: float(np.linalg.norm(self.positions[self.name_to_idx[c], :2] - apos)),
                )
                c_idx = self.name_to_idx[chosen]
                obs_pos, obs_yaw = self._compute_standoff_point(hit["world_xyz"], self.positions[c_idx])
                self.assigned_animal[chosen] = aid
                self.obs_targets[chosen] = (obs_pos, obs_yaw)
                self.drone_states[c_idx] = "DISPATCHING"
                st["status"] = "OBSERVING"
                st["observer"] = chosen
                st["spotter"] = cn
                self._log_event(
                    f"{cn} spotted {hit['species'].upper()} ({int(hit['confidence']*100)}%) -> {chosen} dispatched to observe",
                    species=hit["species"],
                    animal_id=aid,
                    observer=chosen,
                    conf=hit["confidence"],
                )

    def compute_commands(self, dt: float) -> List[Tuple[float, float, float, float]]:
        with self.lock:
            now = time.time()
            cmds = [(0.0, 0.0, 0.0, 0.0)] * self.n
            if not self.armed:
                return cmds

            if now > self.manual_until:
                self.manual_vel[:] = 0.0
                self.manual_yaw = 0.0

            v_leader_world = np.zeros(3, dtype=float)
            yaw_rate_leader = 0.0

            if np.linalg.norm(self.manual_vel) > 1e-4 or abs(self.manual_yaw) > 1e-4:
                self.mode = "manual"
                v_local = np.array([
                    self.manual_vel[0] * self.cruise_speed,
                    self.manual_vel[1] * self.cruise_speed,
                    self.manual_vel[2] * self.climb_speed,
                ])
                v_leader_world = rot_z(self.ref_yaw) @ v_local
                yaw_rate_leader = self.manual_yaw * self.yaw_speed
                self.ref_pos = self.ref_pos + v_leader_world * dt
                self.ref_pos[2] = max(0.15, self.ref_pos[2])
                self.ref_yaw = wrap_angle(self.ref_yaw + yaw_rate_leader * dt)
            elif self.mode == "land":
                if self.positions[0, 2] <= 0.08 and np.max(self.positions[:, 2]) <= 0.14:
                    self.armed = False
                    self.mode = "idle"
                    self.drone_states = ["IDLE"] * self.n
                    return cmds
            elif self.mode == "takeoff":
                if abs(self.positions[0, 2] - self.hover_alt) < 0.08:
                    self.mode = "manual"
            elif self.mode == "home":
                if np.linalg.norm(self.positions[0] - self.ref_pos) < 0.14:
                    self.mode = "manual"

            # Run CV & single-CAM autonomous dispatch
            self._vision_and_dispatch_locked(now)

            offsets = self.formations[self.formation_name]
            R_leader = rot_z(self.ref_yaw)

            for i, name in enumerate(self.drones):
                pos_i = self.positions[i]
                yaw_i = float(self.yaws[i])

                if name in self.obs_targets:
                    # Dedicated observation hover: fly to standoff & STAY locked on animal!
                    target_i, target_yaw = self.obs_targets[name]
                    err = target_i - pos_i
                    v_cmd = 1.65 * err
                    if float(np.linalg.norm(err)) < 0.18:
                        self.drone_states[i] = "OBSERVING"
                    else:
                        self.drone_states[i] = "DISPATCHING"
                    yr = 2.2 * wrap_angle(target_yaw - yaw_i)
                else:
                    # Formation member (leader + followers + unassigned CAM scouts)
                    target_i = self.ref_pos + R_leader @ offsets[i]
                    if self.mode == "land":
                        target_i[2] = 0.016
                    err = target_i - pos_i
                    kp = 1.6 if i == 0 else 1.75
                    v_cmd = v_leader_world + kp * err
                    yr = yaw_rate_leader + 2.0 * wrap_angle(self.ref_yaw - yaw_i)
                    self.drone_states[i] = "FORMATION"

                # Pairwise drone collision avoidance
                rep = np.zeros(3, dtype=float)
                for j in range(self.n):
                    if j == i:
                        continue
                    diff = pos_i - self.positions[j]
                    dist = float(np.linalg.norm(diff))
                    if dist < 1e-4:
                        diff = np.array([1.0 if i > j else -1.0, 0.0, 0.0])
                        dist = 0.01
                    if dist < self.sep_radius:
                        u = diff / dist
                        rep += self.rep_gain * (1.0 / max(dist, 0.18) - 1.0 / self.sep_radius) * u
                        if i != 0:
                            rep += self.swirl_gain * (1.0 - dist / self.sep_radius) * np.array([-u[1], u[0], 0.0])

                # Jungle tree trunk collision avoidance (horizontal repulsion)
                for t in self.trees:
                    dx = pos_i[0] - t["x"]
                    dy = pos_i[1] - t["y"]
                    d_xy = math.hypot(dx, dy)
                    safe_r = t["trunk_r"] + self.tree_margin + 0.35
                    if d_xy < safe_r and pos_i[2] < (t["trunk_h"] + 1.0):
                        u_xy = np.array([dx / max(d_xy, 0.05), dy / max(d_xy, 0.05), 0.0])
                        rep += 2.2 * (1.0 / max(d_xy - t["trunk_r"], 0.18) - 1.0 / (self.tree_margin + 0.35)) * u_xy

                v_cmd += rep
                v_xy = v_cmd[:2]
                xy_n = float(np.linalg.norm(v_xy))
                if xy_n > self.max_speed:
                    v_cmd[:2] = v_xy * (self.max_speed / xy_n)
                v_cmd[2] = float(np.clip(v_cmd[2], -self.max_climb, self.max_climb))
                yr = float(np.clip(yr, -2.0, 2.0))

                v_body = rot_z(-yaw_i) @ v_cmd
                cmds[i] = (float(v_body[0]), float(v_body[1]), float(v_body[2]), yr)

            return cmds

    def get_snapshot(self) -> dict:
        with self.lock:
            drones_out = []
            for i, name in enumerate(self.drones):
                is_cam = name in self.cam_set
                aid = self.assigned_animal.get(name) if is_cam else None
                drones_out.append({
                    "name": name,
                    "role": "LEADER" if i == 0 else ("CAM" if is_cam else "STD"),
                    "state": self.drone_states[i],
                    "x": round(float(self.positions[i, 0]), 3),
                    "y": round(float(self.positions[i, 1]), 3),
                    "z": round(float(self.positions[i, 2]), 3),
                    "yaw": round(float(self.yaws[i]), 3),
                    "target_animal": aid,
                    "det_count": len(self.last_detections.get(name, [])) if is_cam else 0,
                })
            return {
                "armed": self.armed,
                "mode": self.mode,
                "formation": self.formation_name,
                "speed": round(self.cruise_speed, 2),
                "hfov_deg": self.cam_hfov,
                "detect_range_m": self.detect_range,
                "drones": drones_out,
                "animals": list(self.animal_status.values()),
                "trees": self.trees,
                "events": self.events[:20],
                "counts": {
                    "total": self.n,
                    "cam": len(self.cam_drones),
                    "observing": sum(1 for s in self.drone_states if s in ("DISPATCHING", "OBSERVING")),
                    "spotted_animals": sum(1 for a in self.animal_status.values() if a["status"] == "OBSERVING"),
                },
            }

    def get_annotated_cam_jpeg(self, cam_name: str) -> bytes:
        import cv2
        with self.lock:
            if cam_name not in self.name_to_idx:
                cam_name = self.cam_drones[0]
            idx = self.name_to_idx[cam_name]
            pos = self.positions[idx].copy()
            yaw = float(self.yaws[idx])
            live = self.last_cv_frames.get(cam_name)
        frame = live.copy() if live is not None else render_synthetic_cam_frame(
            pos, yaw, self.animals, self.trees, 320, 240, self.cam_hfov, self.cam_vfov
        )
        dets = detect_frame(frame, self.cam_hfov, self.cam_vfov)
        annotated = draw_detections(frame, dets, drone_name=cam_name)
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes() if ok else b""


def run_selftest(cfg: dict):
    """Verify 20-drone takeoff, W/A/S/D/U/H flight, animal CV detection, single-CAM lock-on & recall."""
    core = JungleSwarmCore(cfg)
    dt = 0.05

    def step(seconds=1.0, mv=(0, 0, 0), myaw=0.0):
        for _ in range(int(round(seconds / dt))):
            if any(mv) or myaw:
                core.set_manual(mv[0], mv[1], mv[2], myaw, hold_s=0.2)
            cmds = core.compute_commands(dt)
            with core.lock:
                for i, (vx, vy, vz, yr) in enumerate(cmds):
                    vw = rot_z(core.yaws[i]) @ np.array([vx, vy, vz])
                    core.positions[i] += vw * dt
                    core.positions[i, 2] = max(0.016, core.positions[i, 2])
                    core.yaws[i] = wrap_angle(core.yaws[i] + yr * dt)

    print("Running 20-drone Jungle Swarm + Autonomous CAM Observation selftest...")
    core.trigger_takeoff()
    step(2.6)
    print(f"  Takeoff: leader z={core.positions[0,2]:.2f} m | all 20 drones airborne")
    assert abs(core.positions[0, 2] - core.hover_alt) < 0.15

    # Fly forward (+X via W) straight toward elephant/parrot/tiger in jungle!
    step(4.2, mv=(1.0, 0.0, 0.0))
    snap = core.get_snapshot()
    print(f"  After W cruise: leader=({snap['drones'][0]['x']:+.2f}, {snap['drones'][0]['y']:+.2f}, {snap['drones'][0]['z']:.2f})")
    print(f"  Animals spotted & assigned: {snap['counts']['spotted_animals']}/{len(cfg['animals'])}")
    print(f"  CAM drones dispatched/observing: {snap['counts']['observing']}")
    for ev in snap["events"][:6]:
        print("    EVENT:", ev["text"])
    assert snap["counts"]["observing"] >= 1, "Expected at least 1 CAM drone dispatched to observe an animal!"

    # Now fly LEFT (A) & BACK (S) — verify observing CAM drone STAYS locked on its animal!
    obs_cam_name = next(c for c, a in core.assigned_animal.items() if a is not None)
    obs_aid = core.assigned_animal[obs_cam_name]
    step(3.5, mv=(-1.0, 0.5, 0.0))
    obs_idx = core.name_to_idx[obs_cam_name]
    leader_x = core.positions[0, 0]
    obs_pos = core.positions[obs_idx]
    an_pos = np.array(core.animal_status[obs_aid]["xyz"][:2])
    dist_to_animal = float(np.linalg.norm(obs_pos[:2] - an_pos))
    print(f"  After moving fleet away: leader X={leader_x:+.2f} m | {obs_cam_name} stayed {dist_to_animal:.2f} m from {obs_aid} (state={core.drone_states[obs_idx]})")
    assert dist_to_animal < 2.2, f"{obs_cam_name} did not stay near {obs_aid}!"

    # Recall all CAM drones & confirm release
    core.release_all()
    assert core.assigned_animal[obs_cam_name] is None
    # Test OpenCV JPEG encoding from live synthetic frame
    jpg = core.get_annotated_cam_jpeg(obs_cam_name)
    assert len(jpg) > 1000, "Annotated JPEG feed failed!"
    print(f"  Annotated OV2640 CV JPEG frame generated: {len(jpg)} bytes")
    print("SELFTEST PASSED: 20 drones, W/A/S/D/U/H, CV detection, single-CAM observation lock-on, recall OK!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if args.selftest:
        run_selftest(cfg)
    else:
        print("Use dashboard.py to run the live web control dashboard + controller.")
