#!/usr/bin/env python3
"""
Real OpenCV Computer Vision Detector for the ESP32-S3-CAM Drone Fleet.

Two seamlessly unified paths:
  1. Image-frame CV (`detect_frame(bgr_image)`):
     Real pixel-based HSV segmentation + morphological filtering + contour/stripe
     analysis for jungle animals (tiger, parrot, deer, bear, zebra, elephant, boar).
     Runs identically on live Gazebo `/cam_XX/camera/image_raw` frames OR on
     synthetic perspective frames rendered by `render_synthetic_cam_frame()`.
  2. Frustum + tree-occlusion check (`check_fov_sightings(...)`):
     Fast geometric sight-line verification for 10 simultaneous CAM drones.
"""

import math
from typing import Dict, List, Tuple

import cv2
import numpy as np

# Species nominal heights (meters) for pinhole range estimation
SPECIES_HEIGHT_M = {
    "elephant": 1.45,
    "tiger":    0.72,
    "deer":     1.10,
    "bear":     0.95,
    "zebra":    1.25,
    "parrot":   0.52,
    "boar":     0.58,
}

# BGR colors matching Gazebo animal visual models
SPECIES_BGR = {
    "elephant": (138, 128, 122),
    "tiger":    (15,  122, 245),
    "deer":     (76,  143, 199),
    "bear":     (25,  51,  87),
    "zebra":    (240, 240, 240),
    "parrot":   (36,  26,  240),
    "boar":     (56,  52,  52),
}

# HUD box colors (bright readable overlays)
HUD_BGR = {
    "elephant": (220, 210, 190),
    "tiger":    (0,   165, 255),
    "deer":     (80,  210, 255),
    "bear":     (60,  140, 220),
    "zebra":    (255, 255, 255),
    "parrot":   (80,  80,  255),
    "boar":     (180, 180, 200),
}


def detect_frame(bgr: np.ndarray, hfov_deg: float = 66.0, vfov_deg: float = 50.0) -> List[Dict]:
    """
    Detect and classify jungle animals directly from RGB/BGR camera pixels using OpenCV.
    Returns list of dicts: species, confidence, bbox (x,y,w,h), bearing_rad, est_range_m.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    detections: List[Dict] = []

    # Define non-foliage HSV signature masks (excluding green jungle hues H=35..88)
    masks = {
        "parrot": cv2.bitwise_or(
            cv2.inRange(hsv, (0, 150, 110), (7, 255, 255)),
            cv2.inRange(hsv, (170, 150, 110), (180, 255, 255)),
        ),
        "tiger": cv2.inRange(hsv, (8, 175, 110), (20, 255, 255)),
        "deer":  cv2.inRange(hsv, (14, 75, 95), (26, 178, 225)),
        "bear":  cv2.inRange(hsv, (8, 95, 32), (24, 210, 115)),
        "zebra": cv2.inRange(hsv, (0, 0, 205), (180, 32, 255)),
        "elephant": cv2.inRange(hsv, (0, 0, 95), (180, 30, 175)),
        "boar":  cv2.inRange(hsv, (0, 0, 25), (180, 42, 72)),
    }

    focal_px = (h / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
    hfov_rad = math.radians(hfov_deg)
    stripe_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))

    for species, raw_mask in masks.items():
        # Suppress sky region (top 22% of frame) for bright white/grey masks
        mask = raw_mask.copy()
        if species in ("zebra", "elephant"):
            mask[: int(h * 0.28), :] = 0
        # Merge vertical-striped silhouettes (tiger, zebra) horizontally into single body bbox
        if species in ("tiger", "zebra"):
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, stripe_kernel)
        else:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            min_area = 95 if species == "parrot" else 170
            if area < min_area or area > (w * h * 0.65):
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bh < 10 or bw < 8:
                continue

            # Distinguish zebra & tiger via dark-stripe variance inside ROI
            roi_gray = cv2.cvtColor(bgr[by:by + bh, bx:bx + bw], cv2.COLOR_BGR2GRAY)
            dark_frac = float(np.mean(roi_gray < 48))
            if species == "zebra":
                if dark_frac < 0.10:
                    continue  # skip plain bright patch
            elif species == "tiger":
                if dark_frac < 0.08:
                    continue  # smooth orange/tan without stripes -> let deer claim it
            elif species == "bear":
                # Reject tall vertical tree trunks sharing brown bark hue
                if bw / max(bh, 1) < 0.72:
                    continue
            elif species == "elephant":
                # Exclude huge flat ground shadows or thin horizontal bars
                if bw / max(bh, 1) > 3.6 or area < 260:
                    continue

            fill_ratio = area / float(max(bw * bh, 1))
            base_conf = min(0.98, 0.52 + 0.35 * min(1.0, area / 2400.0) + 0.14 * fill_ratio)
            if species in ("tiger", "zebra") and dark_frac >= 0.08:
                base_conf = min(0.99, base_conf + 0.08)

            cx = bx + bw / 2.0
            bearing_rad = -((cx - w / 2.0) / (w / 2.0)) * (hfov_rad / 2.0)
            est_range = float(SPECIES_HEIGHT_M[species] * focal_px / max(bh, 1))
            est_range = float(np.clip(est_range, 0.4, 15.0))

            detections.append({
                "species": species,
                "confidence": round(base_conf, 3),
                "bbox": [int(bx), int(by), int(bw), int(bh)],
                "bearing_rad": round(bearing_rad, 4),
                "est_range_m": round(est_range, 2),
                "area_px": int(area),
            })

    # Keep top non-overlapping detections per species
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    kept: List[Dict] = []
    for det in detections:
        x1, y1, w1, h1 = det["bbox"]
        overlap = False
        for prev in kept:
            x2, y2, w2, h2 = prev["bbox"]
            ix = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            iy = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
            inter = ix * iy
            union = w1 * h1 + w2 * h2 - inter
            if union > 0 and inter / union > 0.45:
                overlap = True
                break
        if not overlap:
            kept.append(det)
    return kept[:5]


def draw_detections(bgr: np.ndarray, detections: List[Dict], drone_name: str = "") -> np.ndarray:
    """Annotate frame with HUD bounding boxes, species label, confidence, and range."""
    out = bgr.copy()
    for det in detections:
        x, y, bw, bh = det["bbox"]
        sp = det["species"]
        color = HUD_BGR.get(sp, (0, 255, 0))
        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, 2)
        label = f"{sp.upper()} {int(det['confidence']*100)}% {det['est_range_m']:.1f}m"
        cv2.putText(out, label, (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    if drone_name:
        cv2.putText(out, f"{drone_name} | OV2640 CV", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 255, 230), 1, cv2.LINE_AA)
    return out


def render_synthetic_cam_frame(
    cam_pos: np.ndarray,
    cam_yaw: float,
    animals: List[Dict],
    trees: List[Dict],
    width: int = 320,
    height: int = 240,
    hfov_deg: float = 66.0,
    vfov_deg: float = 50.0,
) -> np.ndarray:
    """
    Render a perspective 320x240 BGR camera frame from a CAM drone's viewpoint
    so the exact same OpenCV `detect_frame()` pipeline runs even headless / w/o GPU.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    horizon = int(height * 0.42)
    # Sky & mossy jungle floor
    img[:horizon, :] = (228, 206, 160)
    img[horizon:, :] = (36, 86, 40)

    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    fy = (height / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
    cy, sy = math.cos(-cam_yaw), math.sin(-cam_yaw)

    def project(wx, wy, wz):
        dx, dy, dz = wx - cam_pos[0], wy - cam_pos[1], wz - cam_pos[2]
        # Camera forward = +X, left = +Y, up = +Z
        x_cam = cy * dx - sy * dy
        y_cam = sy * dx + cy * dy
        if x_cam <= 0.25:
            return None
        u = width / 2.0 - (y_cam / x_cam) * fx
        v = height / 2.0 - (dz / x_cam) * fy
        return x_cam, u, v

    drawables = []
    # Trees
    for t in trees:
        pr = project(t["x"], t["y"], 1.0)
        if pr is None:
            continue
        depth, u, _ = pr
        if depth > 14.0 or u < -80 or u > width + 80:
            continue
        drawables.append((depth, "tree", t))
    # Animals
    for an in animals:
        pr = project(an["xyz"][0], an["xyz"][1], an["height"] * 0.5)
        if pr is None:
            continue
        depth, u, _ = pr
        if depth > 9.5 or u < -60 or u > width + 60:
            continue
        drawables.append((depth, "animal", an))

    # Painter's algorithm (back to front)
    drawables.sort(key=lambda item: item[0], reverse=True)
    for depth, kind, obj in drawables:
        if kind == "tree":
            p_bot = project(obj["x"], obj["y"], 0.0)
            p_top = project(obj["x"], obj["y"], obj["trunk_h"])
            if p_bot is None or p_top is None:
                continue
            _, u, v_bot = p_bot
            _, _, v_top = p_top
            tw = max(2, int(obj["trunk_r"] * 2.0 * fx / depth))
            cr = max(6, int(obj["canopy_r"] * fx / depth))
            cv2.rectangle(img, (int(u - tw / 2), int(v_top)), (int(u + tw / 2), int(v_bot)), (30, 52, 78), -1)
            cv2.circle(img, (int(u), int(v_top)), cr, (30, 108, 34), -1)
        else:
            sp = obj["species"]
            sh = obj["height"]
            sr = obj["radius"]
            p_mid = project(obj["xyz"][0], obj["xyz"][1], sh * 0.52)
            if p_mid is None:
                continue
            _, u, v_mid = p_mid
            pw = max(6, int(sr * 1.9 * fx / depth))
            ph = max(8, int(sh * fy / depth))
            x1, y1 = int(u - pw / 2), int(v_mid - ph / 2)
            x2, y2 = int(u + pw / 2), int(v_mid + ph / 2)
            color = SPECIES_BGR.get(sp, (200, 200, 200))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            # Distinctive black stripes for tiger & zebra so CV stripe filter fires!
            if sp in ("tiger", "zebra"):
                stripe_w = max(2, pw // 10)
                for frac in (0.18, 0.42, 0.66, 0.84):
                    sx = int(x1 + pw * frac)
                    cv2.rectangle(img, (sx, y1), (sx + stripe_w, y2), (18, 18, 18), -1)
            elif sp == "parrot":
                # Blue wing + yellow beak
                cv2.rectangle(img, (x1 + pw // 3, y1 + ph // 3), (x2, y2 - ph // 4), (240, 118, 25), -1)
                cv2.rectangle(img, (x1, y1), (x1 + pw // 4, y1 + ph // 4), (20, 215, 250), -1)

    return img


def _is_occluded_by_tree(p0: np.ndarray, p1: np.ndarray, trees: List[Dict]) -> bool:
    d = p1[:2] - p0[:2]
    seg_len2 = float(np.dot(d, d))
    if seg_len2 < 1e-6:
        return False
    for t in trees:
        c = np.array([t["x"], t["y"]])
        u = float(np.clip(np.dot(c - p0[:2], d) / seg_len2, 0.0, 1.0))
        if u < 0.05 or u > 0.95:
            continue
        closest = p0[:2] + u * d
        if float(np.linalg.norm(c - closest)) < (t["trunk_r"] + 0.14):
            return True
    return False


def check_fov_sightings(
    cam_pos: np.ndarray,
    cam_yaw: float,
    animals: List[Dict],
    trees: List[Dict],
    hfov_deg: float = 66.0,
    max_range_m: float = 5.5,
) -> List[Dict]:
    """Return unoccluded animals inside the camera horizontal FOV cone."""
    half_fov = math.radians(hfov_deg) / 2.0
    hits = []
    for an in animals:
        apos = np.array([an["xyz"][0], an["xyz"][1], an["height"] * 0.55], dtype=float)
        diff = apos - cam_pos
        dist = float(np.linalg.norm(diff[:2]))
        if dist > max_range_m or dist < 0.35:
            continue
        ang = math.atan2(diff[1], diff[0])
        rel = (ang - cam_yaw + math.pi) % (2.0 * math.pi) - math.pi
        if abs(rel) > half_fov:
            continue
        if _is_occluded_by_tree(cam_pos, apos, trees):
            continue
        conf = max(0.55, min(0.98, 1.0 - (dist / (max_range_m * 1.45))))
        hits.append({
            "animal_id": an["id"],
            "species": an["species"],
            "world_xyz": an["xyz"],
            "distance_m": round(dist, 2),
            "bearing_rad": round(rel, 4),
            "confidence": round(conf, 3),
        })
    hits.sort(key=lambda h: h["distance_m"])
    return hits


if __name__ == "__main__":
    import json
    from pathlib import Path

    cfg = json.loads((Path(__file__).resolve().parent / "jungle_config.json").read_text())
    passed = 0
    for an in cfg["animals"]:
        # Place virtual CAM drone 2.6 m straight in front of animal looking right at it
        ax, ay, _ = an["xyz"]
        cam_p = np.array([ax - 2.6, ay, 1.15])
        frame = render_synthetic_cam_frame(cam_p, 0.0, [an], [], 320, 240)
        dets = detect_frame(frame)
        top = dets[0]["species"] if dets else "NONE"
        ok = any(d["species"] == an["species"] for d in dets)
        passed += int(ok)
        print(f"  {an['id']:20s} -> top={top:9s} | match={ok} | dets={[(d['species'], d['confidence']) for d in dets[:2]]}")
    print(f"OpenCV detector self-check: {passed}/{len(cfg['animals'])} species recognized from pixels.")
