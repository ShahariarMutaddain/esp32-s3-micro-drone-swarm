# ESP32-S3 Micro Quadcopter & 10-Drone Gazebo Swarm

Compact **118.8 mm** True-X micro quadcopter powered by an **ESP32-S3-DevKitC-1 (N16R8)**, **MPU6050 (GY-521)** IMU, **1S 600 mAh LiPo**, **four 720 (7×20 mm) coreless brushed motors** (matched CW/CCW, 55 mm props), and **four NPN BJT Darlington driver modules (BD135 TO-126 + SS8050/2N2222A TO-92)**.

Includes:
- Individual movable **STEP files** for every component + standalone **chassis STEP** + colored multi-body **assembly STEP** (0 interferences across 165 solids)
- Validated **URDF** (`urdf/esp32_s3_drone.urdf`) with meter-scaled STL meshes, exact CAD inertia tensors, and 4 independent continuous rotor joints
- Ready-to-run **10-drone Gazebo Harmonic (`gz-sim8`) swarm simulation** with manual keyboard control (`w/a/s/d/u/h`), live formation switching, and inter-drone collision avoidance

![ESP32-S3 Micro Quadcopter Assembly](images/asm_iso_bjt_v2.png)

| Bare Chassis (Ø7.18 mm Pods + BJT Bays) | BD135 (TO-126) + SS8050 (TO-92) Driver Module |
|---|---|
| ![Bare Chassis](images/chassis_iso_bjt.png) | ![BJT Driver Module](images/bjt_ch1_iso_v2.png) |

---

## Repository Structure

```text
esp32-s3-micro-drone-swarm/
├── cad/
│   ├── build_drone.py              # Parametric build123d source generator
│   ├── cad_metadata.json           # Single-source-of-truth poses, masses, inertias
│   └── step/                       # 16 individual movable STEPs + chassis.step + assembly STEP (.zip)
├── urdf/
│   ├── esp32_s3_drone.urdf         # Validated URDF (FL/RR=CW, FR/RL=CCW, 67.76 g)
│   ├── generate_urdf.py            # Generates URDF from cad_metadata.json
│   ├── validate_urdf.py            # Structural, inertial, mesh, and rotor-axis validator
│   └── meshes/                     # 16 meter-scaled STL meshes (scale="1 1 1")
├── gazebo_swarm/
│   ├── models/esp32_s3_drone/      # Reusable Gazebo Harmonic model + meshes
│   ├── worlds/esp32_swarm_10.sdf   # 10-drone world with grid arena & launch pads
│   ├── swarm_control.py            # Interactive w/a/s/d/u/h swarm controller (+ --selftest)
│   ├── swarm_config.json           # Formations, separation radius, tuned Lee gains
│   ├── launch_swarm.sh             # Sets GZ_SIM_RESOURCE_PATH and launches gz sim -r
│   └── generate_swarm_sdf.py       # Rebuilds model.sdf, world SDF, and swarm_config.json
└── images/                         # Verified CAD renders
```

---

## Motor Layout & Spin Directions (ROS REP-103: `+X` Forward, `+Y` Left, `+Z` Up)

| Corner | XY Position (mm) | Spin (viewed from `+Z`) | URDF Joint | URDF Axis | Gazebo `turningDirection` / `direction` | Prop Color |
|---|---|---|---|---|---|---|
| Front Left (FL) | `(+42.0, +42.0)` | **CW** | `rotor_fl_joint` | `0 0 -1` | `cw` / `-1` | Signal Orange |
| Front Right (FR) | `(+42.0, -42.0)` | **CCW** | `rotor_fr_joint` | `0 0 1` | `ccw` / `+1` | Signal Orange |
| Rear Left (RL) | `(-42.0, +42.0)` | **CCW** | `rotor_rl_joint` | `0 0 1` | `ccw` / `+1` | Teal |
| Rear Right (RR) | `(-42.0, -42.0)` | **CW** | `rotor_rr_joint` | `0 0 -1` | `cw` / `-1` | Teal |

Each propeller blade is physically twisted to match its assigned spin direction so thrust always acts toward `+Z` (upward). Note that inside Gazebo Harmonic SDF, all four rotor joints use `axis=(0 0 1)` per the `gz-sim8` `MulticopterVelocityControl` + `MulticopterMotorModel` sign contract, while `turningDirection` (`cw`/`ccw`) and `direction` (`-1`/`+1`) spin CW rotors negatively around `+Z` and generate positive `+Z` lift.

### Mass Budget (Modeled AUW: 67.76 g)
| Component | Qty | Mass Each (g) | Subtotal (g) |
|---|---:|---:|---:|
| Chassis (solid PLA @ 1.24 g/cm³) | 1 | 18.06 | 18.06 |
| ESP32-S3-DevKitC-1 N16R8 | 1 | 10.50 | 10.50 |
| MPU6050 (GY-521) | 1 | 2.10 | 2.10 |
| BD135 + SS8050 BJT Driver Channel | 4 | 2.20 | 8.80 |
| 1S 600 mAh LiPo Battery | 1 | 14.50 | 14.50 |
| 720 (7×20 mm) Coreless Brushed Motor | 4 | 3.00 | 12.00 |
| 55 mm Twisted Propeller | 4 | 0.45 | 1.80 |
| **Total** | | | **67.76 g** |

---

## Hardware Notes & BD135 + 720 Caveat
- **ESP32-S3 N16R8 pins**: Avoid **GPIO 35, 36, and 37** (reserved for internal Octal PSRAM). Suggested mapping: PWM drivers on **GPIO 4 (FL), 5 (FR), 6 (RL), 7 (RR)**; MPU6050 I2C on **GPIO 8 (SDA), 9 (SCL)**.
- **BD135 vs MOSFET note**: **BD135** (`45 V V_CEO`, `1.5 A I_C`, `12.5 W`, TO-126) shares the same physical package as BD139 and drops ~0.5 V in `V_CE(sat)` (closer to 0.8-1.1 V in a Darlington pair) off a 3.7 V 1S cell. Each module pairs a TO-92 pre-driver (SS8050/2N2222A) feeding the BD135 so the ESP32-S3 GPIO stays safe.
- **720 (7×20 mm) thrust margin**: 720 motors are lighter (~3 g vs ~5.2 g for 8520) and great for ~30-50 g tiny quads, so at ~60-68 g AUW (especially with BJT voltage drop) keep the real build as light as possible (35% infill chassis ≈ 10 g, lighter 300-400 mAh 1S LiPo, trimmed headers) for confident lift-off. For extra thrust headroom, logic-level N-MOSFETs (AO3400/IRLML2502) and/or 8520 motors give noticeably higher margin.

---

## Complete Gazebo Harmonic Simulation Procedure (WSL2 Ubuntu 24.04)

### Step 1: Install Gazebo Harmonic & Python bindings (one-time)
```bash
sudo apt update
sudo apt install -y git python3-numpy python3-gz-transport13 python3-gz-msgs10
```
If Gazebo Harmonic (`gz sim`) is not installed yet:
```bash
sudo apt install -y curl lsb-release gnupg
sudo curl https://packages.osrfoundation.org/gazebo.gpg --output /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] https://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/gazebo-stable.list > /dev/null
sudo apt update && sudo apt install -y gz-harmonic
```

### Step 2: Clone this repository
```bash
cd ~
git clone https://github.com/ShahariarMutaddain/esp32-s3-micro-drone-swarm.git
cd ~/esp32-s3-micro-drone-swarm/gazebo_swarm
chmod +x launch_swarm.sh swarm_control.py
```

### Step 3: Optional offline check (no Gazebo GUI required)
```bash
python3 swarm_control.py --selftest
```
Verifies takeoff, `w/a/s/d/u/h` manual motion, live transitions across all 4 formations, and collision-free separation.

### Step 4: Terminal 1 - Launch Gazebo Harmonic with 10 drones
```bash
cd ~/esp32-s3-micro-drone-swarm/gazebo_swarm
./launch_swarm.sh
```
This exports `GZ_SIM_RESOURCE_PATH=$PWD/models:$GZ_SIM_RESOURCE_PATH` and launches `gz sim -r worlds/esp32_swarm_10.sdf` running immediately (unpaused) with `drone_00` (leader with gold top beacon) and `drone_01`..`drone_09` spawned on the Delta launch pads.

### Step 5: Terminal 2 - Start the Swarm Teleop Controller
Open a second WSL2 terminal:
```bash
cd ~/esp32-s3-micro-drone-swarm/gazebo_swarm
python3 swarm_control.py
```
Wait for `Pose telemetry connected!`, then press **`t`** to arm and lift all 10 drones to `1.2 m` hover.

### Keyboard Controls
| Key | Action |
|---|---|
| `t` | Arm & auto-takeoff entire swarm to `1.2 m` hover |
| `l` | Auto-land gently & disarm |
| `w` / `s` | Forward (`+X`) / Back (`-X`) |
| `a` / `d` | Left (`+Y`) / Right (`-Y`) |
| `u` / `h` | Lift / Up (`+Z`) / Down (`-Z`) |
| `q` / `e` | Yaw Left / Right (rotates entire formation around leader) |
| `Space` | Hover / Brake immediately |
| `1` | Delta / Triangle (1-2-3-4) formation *(default)* |
| `2` | V-Arrow / Chevron formation |
| `3` | 2×5 Grid formation |
| `4` | 3D Ring formation (leader elevated at center of 9 drones) |
| `+` / `-` | Increase / decrease speed (`0.3` to `2.2 m/s`) |
| `r` | Return swarm to launch pad at `1.2 m` |
| `x` / `Ctrl-C` | Disarm motors cleanly & exit |

### Troubleshooting (WSLg / Gazebo Harmonic)
- **Black viewport or `ogre2` crash in WSLg**:
  ```bash
  LIBGL_ALWAYS_SOFTWARE=1 ./launch_swarm.sh
  ```
- **`No pose messages yet on /world/esp32_swarm_10/dynamic_pose/info`**:
  Confirm the simulation is playing (Play button in Gazebo bottom-left bar, or launched with `-r` via `./launch_swarm.sh`), and verify in a third terminal:
  ```bash
  gz topic -l | grep -E "dynamic_pose|drone_00"
  ```
- **Verify SDF directly in your WSL2 install**:
  ```bash
  GZ_SIM_RESOURCE_PATH=$PWD/models gz sdf --check worlds/esp32_swarm_10.sdf
  ```
- **Slow frame rate with 10 drones on CPU rendering**:
  Edit `max_step_size` in `gazebo_swarm/worlds/esp32_swarm_10.sdf` from `0.002` to `0.004` (still stable for the Lee controller) or disable shadows by changing `<shadows>true</shadows>` to `false`.

---

## Using the Standalone URDF (ROS 2 / MuJoCo / PyBullet)
Validate anytime:
```bash
cd ~/esp32-s3-micro-drone-swarm/urdf
python3 validate_urdf.py esp32_s3_drone.urdf
```
The URDF uses portable relative mesh paths (`meshes/*.stl`, `scale="1 1 1"`). To convert for a ROS 2 package named `esp32_s3_drone`:
```bash
sed -i 's|filename="meshes/|filename="package://esp32_s3_drone/meshes/|g' esp32_s3_drone.urdf
```
