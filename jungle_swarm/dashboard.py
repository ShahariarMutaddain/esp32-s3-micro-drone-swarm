#!/usr/bin/env python3
"""
Local Web Control Dashboard & Telemetry Bridge for the 20-Drone ESP32-S3 Jungle Swarm.

Usage:
  In WSL2 with Gazebo Harmonic running (`./launch_jungle.sh`):
      python3 dashboard.py
  Standalone offline simulation/demo (no Gazebo required):
      python3 dashboard.py --sim-mode

Then open http://localhost:8080 in your browser.
"""

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from jungle_swarm_controller import JungleSwarmCore, quat_to_yaw, rot_z, wrap_angle

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "jungle_config.json"
HTML_PATH = BASE_DIR / "dashboard.html"


class GzFleetTransport:
    """Native gz.transport13 bridge for all 20 drones (10 std + 10 CAM w/ camera streams)."""

    def __init__(self, cfg: dict, core: JungleSwarmCore):
        from gz.transport13 import Node
        from gz.msgs10.twist_pb2 import Twist
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.msgs10.image_pb2 import Image

        self.Twist = Twist
        self.Boolean = Boolean
        self.node = Node()
        self.core = core
        self.pose_received = False

        self.cmd_pubs = [self.node.advertise(f"/{n}/cmd_vel", Twist) for n in cfg["drones"]]
        self.enable_pubs = [self.node.advertise(f"/{n}/enable", Boolean) for n in cfg["drones"]]
        self.node.subscribe(Pose_V, cfg["pose_topic"], self._on_pose_v)

        # Subscribe to all 10 CAM drones' Gazebo camera streams for real OpenCV detection!
        for cn in cfg["cam_drones"]:
            topic = cfg["camera"]["image_topic_template"].format(name=cn)
            self.node.subscribe(Image, topic, lambda msg, _cn=cn: self._on_image(_cn, msg))

    def _on_pose_v(self, msg):
        for p in msg.pose:
            idx = self.core.name_to_idx.get(p.name)
            if idx is not None:
                yaw = quat_to_yaw(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)
                self.core.set_pose(idx, (p.position.x, p.position.y, p.position.z), yaw)
                self.pose_received = True

    def _on_image(self, cam_name: str, msg):
        try:
            import cv2
            w, h = msg.width, msg.height
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            if arr.size == w * h * 3:
                rgb = arr.reshape((h, w, 3))
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                self.core.set_gz_image(cam_name, bgr)
        except Exception:
            pass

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


def make_handler(core: JungleSwarmCore, backend_label: str, gz_tx):
    html_bytes = HTML_PATH.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj, code=200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif path == "/api/state":
                snap = core.get_snapshot()
                snap["backend"] = backend_label
                self._send_json(snap)
            elif path.startswith("/api/cam/") and path.endswith(".jpg"):
                cname = path.split("/")[-1][:-4]
                jpg = core.get_annotated_cam_jpeg(cname)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            else:
                self.send_error(404)

        def do_POST(self):
            path = urlparse(self.path).path
            if path != "/api/cmd":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            act = body.get("action")
            if act == "takeoff":
                if gz_tx:
                    gz_tx.set_enabled(True)
                core.trigger_takeoff()
            elif act == "land":
                core.trigger_land()
            elif act == "hover":
                core.trigger_hover()
            elif act == "home":
                if gz_tx:
                    gz_tx.set_enabled(True)
                core.trigger_home()
            elif act == "recall_all":
                core.release_all()
            elif act == "release":
                core.release_cam(body.get("drone", ""))
            elif act == "formation":
                core.set_formation(body.get("name", "delta"))
            elif act == "speed":
                core.set_speed(float(body.get("value", 1.1)))
            elif act == "move":
                core.set_manual(
                    float(body.get("vx", 0.0)),
                    float(body.get("vy", 0.0)),
                    float(body.get("vz", 0.0)),
                    float(body.get("yaw_rate", 0.0)),
                    hold_s=0.35,
                )
            self._send_json({"ok": True})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="20-drone Jungle Swarm Dashboard & Controller")
    parser.add_argument("--sim-mode", action="store_true", help="Run built-in kinematic sim without Gazebo")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    core = JungleSwarmCore(cfg)
    gz_tx = None
    backend = "SIM"

    if not args.sim_mode:
        try:
            gz_tx = GzFleetTransport(cfg, core)
            backend = "GAZEBO"
        except ImportError:
            print("python3-gz-transport13 not found -> falling back to --sim-mode (offline demo).")
            print("To drive Gazebo Harmonic in WSL2, run:")
            print("  sudo apt install -y python3-gz-transport13 python3-gz-msgs10 python3-opencv")

    stop_ev = threading.Event()

    def control_loop():
        dt = 0.05  # 20 Hz
        while not stop_ev.is_set():
            t0 = time.time()
            cmds = core.compute_commands(dt)
            if gz_tx is not None:
                gz_tx.send_commands(cmds)
                if not core.armed and core.mode == "idle":
                    gz_tx.set_enabled(False)
            else:
                # Smooth kinematic integration in SIM mode
                with core.lock:
                    for i, (vx, vy, vz, yr) in enumerate(cmds):
                        vw = rot_z(core.yaws[i]) @ np.array([vx, vy, vz])
                        core.positions[i] += vw * dt
                        core.positions[i, 2] = max(0.016, core.positions[i, 2])
                        core.yaws[i] = wrap_angle(core.yaws[i] + yr * dt)
            rem = dt - (time.time() - t0)
            if rem > 0:
                time.sleep(rem)

    th = threading.Thread(target=control_loop, daemon=True)
    th.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(core, backend, gz_tx))
    print(f"20-Drone Jungle Swarm Dashboard [{backend}] running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        if gz_tx:
            gz_tx.send_commands([(0, 0, 0, 0)] * core.n)
            gz_tx.set_enabled(False)
        server.server_close()


if __name__ == "__main__":
    main()
