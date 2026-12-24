# 20-Drone ESP32-S3 Jungle Swarm + OV2640 Vision + Control Dashboard

Self-contained Gazebo Harmonic (`gz-sim8`) simulation package combining:
- **10 standard drones** (`drone_00`..`drone_09`, ESP32-S3-DevKitC-1 N16R8, 720 7x20mm motors, bare BD135 TO-126 transistors, **59.78 g**)
- **10 CAM drones** (`cam_00`..`cam_09`, ESP32-S3-CAM N16R8 + forward **OV2640 66 deg FOV camera sensor**, **62.32 g**)
- **Tropical Jungle World** (`worlds/esp32_jungle_swarm_20.sdf`): sunlit launch clearing, **38 layered jungle trees**, undergrowth/boulders, and **10 distinct animals** (2 elephants, 2 tigers, 2 deer, 1 bear, 1 zebra, 1 crimson parrot, 1 boar)
- **Real OpenCV Computer Vision** (`vision_detector.py`): HSV color-signature + horizontal stripe-merging + contour/aspect classifier achieving **10/10 species detection** on 320x240 frames, plus a matching **ESP32-S3-CAM Arduino sketch** (`firmware/esp32_s3_cam_vision/esp32_s3_cam_vision.ino`)
- **Autonomous Single-CAM Observation Dispatch**: When any CAM drone spots an unclaimed animal, the nearest free CAM drone automatically leaves formation, hovers at a **1.55 m** standoff facing the animal, and **stays there observing** while the rest of the 20-drone fleet continues following your manual `w/a/s/d/u/h` commands!
- **Interactive Web Control Dashboard** (`dashboard.py` + `dashboard.html` on `http://localhost:8080`) with live 2D tactical map, OV2640 OpenCV feed, clickable & keyboard controls, fleet telemetry table, Release/Recall buttons, and sighting event log.

## Quick Run (WSL2 Ubuntu 24.04 + Gazebo Harmonic)

### 1. Install prerequisites (once)
```bash
sudo apt update
sudo apt install -y python3-numpy python3-opencv python3-gz-transport13 python3-gz-msgs10
```

### 2. Terminal 1 - Launch the 20-drone Jungle World
```bash
cd ~/esp32-s3-micro-drone-swarm/jungle_swarm
chmod +x launch_jungle.sh dashboard.py
./launch_jungle.sh
```
*(Software rendering fallback for WSLg black screen: `LIBGL_ALWAYS_SOFTWARE=1 ./launch_jungle.sh`)*

### 3. Terminal 2 - Launch the Control Dashboard
```bash
cd ~/esp32-s3-micro-drone-swarm/jungle_swarm
python3 dashboard.py
```
Open **`http://localhost:8080`** in your browser!
*(Want to test the dashboard, OpenCV vision, and 20-drone observation dispatch without starting Gazebo? Run `python3 dashboard.py --sim-mode`.)*

### 4. Controls (in Browser Dashboard or Keyboard)
- **`t`**: Arm & take off all 20 drones to `1.35 m`
- **`w` / `s`**: Forward (`+X`) / Back (`-X`)
- **`a` / `d`**: Left (`+Y`) / Right (`-Y`)
- **`u` / `h`**: Lift (`+Z`) / Down (`-Z`)
- **`q` / `e`**: Yaw Left / Right (rotates formation)
- **`Space`**: Hover / Brake
- **`1` / `2` / `3` / `4`**: Delta / V-Arrow / 4x5 Grid / Double 3D Ring
- **`c`**: Recall all observing CAM drones back to swarm formation (or click **Release** next to any single drone)
- **`r`**: Return home | **`l`**: Auto-land & disarm

## Verify Offline Anytime
```bash
python3 vision_detector.py              # 10/10 species OpenCV test
python3 jungle_swarm_controller.py --selftest   # 20-drone flight + animal dispatch + stay-to-observe test
```
