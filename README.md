# Relational Bias for Morphological Generalization (`morpho_v2`)

> **Morphology-agnostic Pure-RL locomotion, stair-trip recovery reflexes, 6-package pure C++17 ROS 2 Jazzy stack (`0 MB` GPU VRAM for control & perception), 50 Hz RGB/Color+Shape/YOLOv8 vision, and centimeter-accurate 3D LiDAR-camera fusion on ANYmal-C (`J=12`) with verified zero-shot inference parity on an `18-DOF` Hexapod (`J=18`).**

Trained end-to-end on a single **RTX 5060 (8 GB VRAM)** at up to **`2.16M` physics steps/sec** in **MuJoCo MJX + JAX/Flax**, exported as a pure **`onnx.helper` Opset 17** dynamic graph (`291.9 KB`, **`0.101 ms/step` / `9,916 Hz`** on CPU), and deployed inside a live ROS 2 Jazzy C++17 simulation & perception stack with interactive hold-to-drive teleop and a live mid-stair trip-perturbation hotkey.

---

## Table of Contents

- [Highlights & Verified Benchmarks](#highlights--verified-benchmarks)
- [System Architecture](#system-architecture)
  - [End-to-End Pipeline (GPU Training → ROS 2 Jazzy C++17 Stack → Upcoming HLC & LLM)](#end-to-end-pipeline-gpu-training--ros-2-jazzy-c17-stack--upcoming-hlc--llm)
  - [Asymmetric Metric HeteroGNN Actor-Critic](#asymmetric-metric-heterognn-actor-critic)
- [How It Works](#how-it-works)
  - [1. Metric Kinematic Graph (`robot_graph.py` & `morpho_graph_cpp`)](#1-metric-kinematic-graph-robot_graphpy--morpho_graph_cpp)
  - [2. Pure-RL Asymmetric MJX Env & Stair-Trip Recovery (`env_anymal.py`)](#2-pure-rl-asymmetric-mjx-env--stair-trip-recovery-env_anymalpy)
  - [3. 9-Tile Stair Mastery Quilt & Two-Story Apartment (`terrain_arena.py`)](#3-9-tile-stair-mastery-quilt--two-story-apartment-terrain_arenapy)
  - [4. Asymmetric PPO, TensorBoard & Dynamic ONNX Export (`ppo.py`, `export_onnx.py`)](#4-asymmetric-ppo-tensorboard--dynamic-onnx-export-ppopy-export_onnxpy)
  - [5. Pure C++17 ROS 2 Jazzy Stack (6 Packages)](#5-pure-c17-ros-2-jazzy-stack-6-packages)
  - [6. Planned: Goal-Free FiLM Neural HLC & Ollama LLM Control](#6-planned-goal-free-film-neural-hlc--ollama-llm-control)
- [Observation, Action & Reward Specification](#observation-action--reward-specification)
- [Key Engineering Lessons Resolved](#key-engineering-lessons-resolved)
- [Project Roadmap & Status](#project-roadmap--status)
- [Hardware & Software Environment](#hardware--software-environment)
- [Repository Structure](#repository-structure)
- [Quickstart & CLI Reference](#quickstart--cli-reference)
  - [Python Training & ONNX Export](#python-training--onnx-export)
  - [ROS 2 Jazzy C++17 Build, Test & Live Launch](#ros-2-jazzy-c17-build-test--live-launch)
  - [Hold-to-Drive Viewer Controls](#hold-to-drive-viewer-controls)
- [Git Tracking Policy](#git-tracking-policy)
- [License](#license)

---

## Highlights & Verified Benchmarks

| Benchmark / Milestone | Measured Result |
| :--- | :--- |
| **MJX GPU Physics Throughput** (`2,048` parallel envs) | `2,157,944` raw physics steps/s (`137k` flat policy SPS; `7,495` SPS on 9-tile stair quilt; `6,035` SPS with `--trip-recovery`) |
| **Dynamic ONNX Model (`policy.onnx`)** | `291.9 KB`, Opset 17, dynamic joint (`J`) and node (`N = 1 + J`) axes |
| **CPU ONNX Runtime Inference Latency** | **`0.101 ms/step`** (`9,916 Hz` on CPU — **`0 MB` GPU VRAM**) |
| **Flax ↔ ONNX Parity (ANYmal-C, `J=12`)** | **`1.49e-06`** max absolute difference (`< 1e-5`) |
| **Zero-Shot Morphology Parity (Hexapod, `J=18`)** | **`1.61e-06`** max absolute difference (`< 1e-5`, same weights, zero re-export) |
| **Mid-Stair Trip Recovery (`demo_apartment.xml`, open-loop `wz=0`)** | **`6/6` (100% survival & 2nd-floor climb)** — clean climbs (`vx=0.60, 0.80`) + `0.15 s` leg-snags & pitch/roll kicks on `LF`, `RF`, `LH`, `RH` (max tilt `28.9°–39.5°`) |
| **Rolling Elevation Map (`elevation_map_cpp`)** | **`0` false stair obstacles** on main 8-step stairs (`3×3` median downsampling + gap-tolerant BFS) |
| **50 Hz Onboard Vision (`vision_yolo_cpp`)** | **`50 Hz`** RGB camera + `~2 ms` OpenCV HSV color/shape segmentation + non-blocking async CPU YOLOv8n (`0 MB` VRAM) |
| **3D LiDAR-Camera Fusion (`lidar_cam_fusion_cpp`)** | Centimeter-accurate range lock (`12.44 m` live fused `pos_odom.x` vs. `12.44 m` XML front face of `obj_backpack` at `3.15 m` distance) |
| **Pure C++17 GoogleTest Suites** | `morpho_graph_cpp` (`4/4`), `elevation_map_cpp`, `rl_policy_cpp`, `vision_yolo_cpp` (`5/5`), `lidar_cam_fusion_cpp` (`3/3`) |

### Mid-Stair Trip-Recovery Benchmark (`stair_recovery_gnn` ONNX, Open-Loop `wz = 0`)

Each trip injects the same disturbance as the live viewer **`P`** hotkey (`0.15 s` single-leg joint snag + `±0.22 rad` HFE pull-back + `+1.5 rad/s` nose-dive pitch kick + `±1.2 rad/s` roll kick) midway up the 8-step `14 cm` apartment staircase:

| Trial | Outcome | Max Tilt | Final `(x, z)` |
| :--- | :--- | :---: | :--- |
| Clean climb (`vx = 0.60`, no trip) | **2nd floor in `8.7 s`** | `30.0°` | `(7.65, 1.68 m)` |
| Clean climb (`vx = 0.80`, no trip) | **2nd floor in `8.7 s`** | `38.7°` | `(7.75, 1.66 m)` |
| **Trip `LF`** (`t = 2.5 s`) | **Saved & 2nd floor in `7.4 s`** | `28.9°` | `(8.10, 1.65 m)` |
| **Trip `RF`** (`t = 3.0 s`) | **Saved & 2nd floor in `8.8 s`** | `36.0°` | `(7.68, 1.69 m)` |
| **Trip `LH`** (`t = 3.5 s`) | **Saved & 2nd floor in `9.5 s`** | `39.5°` | `(7.16, 1.66 m)` |
| **Trip `RH`** (`t = 2.8 s`) | **Saved & 2nd floor in `8.7 s`** | `31.4°` | `(7.57, 1.65 m)` |

---

## System Architecture

### End-to-End Pipeline (GPU Training → ROS 2 Jazzy C++17 Stack → Upcoming HLC & LLM)

![Morpho-V2 End-to-End System Architecture](./docs/system_architecture.svg)

### Asymmetric Metric HeteroGNN Actor-Critic

![Asymmetric Metric HeteroGNN Actor-Critic](./docs/heterognn_architecture.svg)

---

## How It Works

### 1. Metric Kinematic Graph (`robot_graph.py` & `morpho_graph_cpp`)

[robot_graph.py](./morpho_v2/rl/robot_graph.py) (Python) and [morpho_graph_cpp](./morpho_v2/ros2_ws/src/morpho_graph_cpp/) (pure C++17 + `tinyxml2` + `Eigen3`) extract identical `StaticGraphSpec` / `GraphSpec` tensors straight from MJCF XML using **true physical units** (meters, radians, kg/10, N·m/100) with **no per-URDF z-scoring**:

- **Nodes (`N = 1 + J`)**: Node `0` represents the base/torso (+ local terrain context), and nodes `1..J` represent all controllable joints (`J = 12` for ANYmal-C, `J = 18` for the synthetic Hexapod).
- **Per-joint static features (`J × 12`)**: joint anchor offset in body frame (`3-D`), joint axis unit vector (`3-D`), nominal angle `q_nom`, role encoding (`HAA`, `HFE`, `KFE`), distal body mass (`kg/10`), and actuator torque/gain scale.
- **Adjacency (`adj_mask`, `N × N`) & Edge features (`edge_attr`, `N × N × 6`)**: sparse parent–child kinematic links, root–hip hub connections, and self-loops carrying relative 3D spatial offsets and topological edge descriptors.

### 2. Pure-RL Asymmetric MJX Env & Stair-Trip Recovery (`env_anymal.py`)

[env_anymal.py](./morpho_v2/rl/env_anymal.py) controls native MuJoCo `<position>` actuators (`kp = 100` in [anymal_c_v2.xml](./morpho_v2/assets/anybotics_anymal_c/anymal_c_v2.xml)) at **`50 Hz`** over **`500 Hz`** physics (`decimation = 10`, `action_clip = 2.5`, EMA `alpha = 0.6`, `ctrl = q_nom + 0.5 * filtered_action`):

- **Asymmetric Option-B observability**: The **Actor** receives only deployable sensors (3-frame proprioceptive history + velocity command + noisy `9×7` elevation scan; no base linear velocity). The **Critic** receives privileged `lin_vel_b`, `base_height_rel - 0.53`, 4 foot contact flags, and the noiseless heightscan.
- **Structured 5-mode `(vx, vy, vw)` command sampling** (`use_rospug_cmd_sampling = True`): `10%` stand, `40%` straight (`35%` fwd, `5%` bwd), `25%` turning arcs, `15%` crab/strafe, `10%` omni (with `50%` pure stop-and-pivot).
- **Domain randomization**: Per-episode friction `[0.4, 1.4]`, mass & inertia `[0.85, 1.15]`, actuator `kp` `[0.85, 1.15]`, sensor noise, LiDAR drift/jitter/dropout (`z_bias ±0.03 m`, `xy_jitter ±0.03 m`, `8%` dropout), and periodic XY/yaw velocity pushes.
- **Stair-trip & stumble-saving reflexes (`--trip-recovery`)**:
  - **Mid-stumble spawns (`25%` of resets):** Tilted up to `±32°` roll/pitch, dropped height, perturbed leg poses (`±0.35 rad`), and nonzero initial linear/angular velocity.
  - **3 mid-climb trip events** every `2.0–4.4 s`: `55%` stair-riser leg snag (`0.08–0.20 s` branchless joint hold + HFE bias + nose-dive pitch/roll kick), `25%` stair-edge slip-off (drop + slip + single-leg velocity kick), `20%` heavy 6-DOF torso shove.
  - **Survival reward:** Adds `w_alive = 1.0`, relaxes termination (`min_base_height = 0.16 m`, `max_tilt_gz = -0.25` ≈ `75.5°`) so the robot has room to catch itself, and applies an **unclipped `w_fall_penalty = -3.0`** outside `only_positive_rewards`.
- **Clean Low-Level vs. High-Level Separation**: Obstacle-free stair mastery runs with `terminate_on_crash = False` so the locomotion policy climbs stairs fearlessly; obstacle avoidance lives in `elevation_map_cpp` + the upcoming High-Level Controller.

### 3. 9-Tile Stair Mastery Quilt & Two-Story Apartment (`terrain_arena.py`)

[terrain_arena.py](./morpho_v2/rl/terrain_arena.py) provides vectorized JAX height/footprint queries shared across three arenas:

1. **9-Tile Seamless Stair Mastery Quilt (`scene_stair_mastery.xml`)** — generated by [build_stair_benchmark_arena.py](./morpho_v2/scripts/build_stair_benchmark_arena.py), `18 m × 18 m` wall-to-wall `102`-box quilt with zero flat alleys (upright pyramid, RoboGauge `18 cm` stairs, Y-cross-stairs, narrow-tread stairs, apartment-matched `14 cm` 8-step stairs, dense hurdles, inverted pit, irregular parkour stairs, and Isaac Lab `5×5` stepping grid).
2. **Connected `3×3` Curriculum Arena (`scene_stairs_v2.xml`)** — `18 m × 18 m` walled arena with 7 spawn curriculum levels (`0–16 cm` upright pyramids and inverted craters).
3. **Large Two-Story Apartment (`demo_apartment.xml`)** — `24 m × 16 m` (`x ∈ [-10, 14], y ∈ [-8, 8]`, `offwidth="640" offheight="480"`, all structural geoms in `group="0"`) with **6 stair types** (4-tier pyramid, inverted pit, overpass bridge, main wide 8-step `14 cm` staircase, north mid-landing 8-step staircase, and upstairs loft steps) plus downstairs/upstairs obstacles and target objects (`chair`, `potted plant`, `backpack`, `safety cone`).

### 4. Asymmetric PPO, TensorBoard & Dynamic ONNX Export (`ppo.py`, `export_onnx.py`)

- [ppo.py](./morpho_v2/rl/ppo.py): Pure-JAX vectorized rollout (`2,048` envs × `24` steps = `49,152` transitions/update), truncation-aware GAE, zero-loss Phase 1 → Phase 2 warm-start (`transfer_flat_params_to_terrain`), optional `--reset-std`, and `fall_per_1k < 5.0` safety gating for `best.pkl`.
- [tb_logger.py](./morpho_v2/rl/tb_logger.py): Logs per-component rewards, base pose/Euler/gravity, velocity tracking errors, per-joint & role-grouped stats, per-leg air-time/clearance/slip/stumble rate, and PPO/termination diagnostics.
- [export_onnx.py](./morpho_v2/scripts/export_onnx.py): Pure `onnx.helper` **Opset 17** exporter (zero PyTorch dependency) producing `morpho_v2/exported/policy.onnx` (`291.9 KB`) with dynamic `J` and `N` axes (`h_base [21]`, `h_terrain [63]`, `h_joints ["J", 30]`, `adj_mask ["N", "N"]`, `edge_attr ["N", "N", 6]` → `action_mean ["J"]`), verifying `< 1e-5` parity on both ANYmal-C (`1.49e-06`) and Hexapod (`1.61e-06`).

### 5. Pure C++17 ROS 2 Jazzy Stack (6 Packages)

All packages compile cleanly under C++17 with `-Wall -Wextra -Wpedantic`, and the entire control + perception stack runs on **CPU (`0 MB` GPU VRAM)** for `rl_policy_cpp`, `vision_yolo_cpp`, and `lidar_cam_fusion_cpp`:

| Package | Role & Key Engineering Details | Primary Topics / Rates |
| :--- | :--- | :--- |
| [`morpho_graph_cpp`](./morpho_v2/ros2_ws/src/morpho_graph_cpp/) | Pure C++17 + `tinyxml2` + `Eigen3` MJCF kinematic graph builder (`<include>`/`<default>` resolution) + zero-allocation `ActorInputBuffers` (`4/4` GoogleTests) | Library (`policy_meta.json` parity `< 1e-5`) |
| [`mujoco_sim_cpp`](./morpho_v2/ros2_ws/src/mujoco_sim_cpp/) | Native `libmujoco 4.1.0` simulator (`500 Hz` physics + `100 ms` watchdog, `200 Hz` state/TF, `24×180 @ 15 Hz` `mj_multiRay` LiDAR with `geomgroup={1,0,0,0,0,0}`, **`50 Hz` offscreen OpenGL `head_cam`** with `glfwSwapInterval(0)`, interactive 30/50 Hz GLFW viewer with **hold-to-drive multi-key teleop HUD** & **`P` live stair-trip test**) | `/joint_states`, `/odom`, `/imu` (`200 Hz`), `/lidar/points` (`15 Hz`), `/camera/image_raw`, `/camera/camera_info` (`50 Hz`), TF `odom→base`, `base→lidar_link`, `base→head_cam_optical` |
| [`elevation_map_cpp`](./morpho_v2/ros2_ws/src/elevation_map_cpp/) | Dual-resolution rolling elevation map (`105×105 @ 0.05 m` fine + `35×35 @ 0.15 m` coarse), **`3×3` median downsampling**, **gap-tolerant 4-connected BFS** that never overrides visited climbable stairs to `Obstacle` (`0` false stair obstacles), timestamp-synced TF2 lookup | `/elevation_map/heightscan` (`50 Hz`, `63` floats), `/elevation_map/traversability`, `/elevation_map/grid_cloud` |
| [`rl_policy_cpp`](./morpho_v2/ros2_ws/src/rl_policy_cpp/) | CPU ONNX Runtime (`ros-jazzy-onnxruntime-vendor` `1.24.3`, **`0.101 ms/step`**, `0 MB` VRAM) executing `policy.onnx` at `50 Hz` with `action_scale=0.5`, `action_clip=2.5`, EMA `alpha=0.6`; includes unified `teleop_stairs.launch.py` & `teleop_stairs.rviz` | `/joint_targets` (`50 Hz`) |
| [`vision_yolo_cpp`](./morpho_v2/ros2_ws/src/vision_yolo_cpp/) | Inline **`50 Hz` OpenCV HSV Color + Shape Segmenter** (`~2 ms/frame`, enclosing-circle fill + hull solidity + tight polygon vertex count to separate cubes/boxes from spheres!) + non-blocking **async CPU YOLOv8n worker thread** (`yolov8n.onnx`, zero `ultralytics`/`torch`/`cv_bridge`, `5/5` GoogleTests) | `/detections_2d` (`vision_msgs/Detection2DArray`), `/camera/segmented`, `/camera/yolo_debug` (`50 Hz`) |
| [`lidar_cam_fusion_cpp`](./morpho_v2/ros2_ws/src/lidar_cam_fusion_cpp/) | Projects 3D `/lidar/points` into `/detections_2d` boxes via exact TF2 extrinsics + pinhole `K`, uses **`15%` core shrink + `30th`-percentile foreground depth clustering (`±0.35 m` band)** to reject walls behind thin objects, and computes component-wise median 3D pose, horizontal `dist_m`, and `bearing_deg` (`3/3` GoogleTests) | `/detections_3d` (`Detection3DArray`), `/scene_objects` (compact LLM-ready JSON), `/scene_objects/markers` (RViz2 3D cubes + distance labels) |

### 6. Planned: Goal-Free FiLM Neural HLC & Ollama LLM Control

Full architecture is documented in [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md):

- **`hlc_policy_cpp` (`10 Hz` CPU ONNX, `~0.25 ms`, `0 MB` VRAM):** Goal-free Dual-Stream Spatial CNN (`3×33×33` ego elevation grid) + Circular 1D-Conv (`36`-ray polar LiDAR ring) + `6-D` proprio MLP + **FiLM Intent Modulation** (`9-D`: `STOP`, `MOVE_DIR`, `TURN`, `CLIMB_STAIRS`, `EXPLORE`, `dx`, `dy`, `turn`, `speed`) + `GRU(128)` outputting safe, obstacle-avoiding **`/cmd_vel` `(vx, vy, vw)`** and an **8-D `/hlc/affordances`** summary (`clear F/L/R/B`, `stair F/L/R`, `blocked`).
- **`llm_planner_node` (`0.5–2 Hz`, Ollama `qwen2.5:3b`):** Reads `/hlc/affordances` + `/scene_objects` JSON and emits simple JSON intents to `/hlc/intent` with zero coordinate math.

---

## Observation, Action & Reward Specification

### Observation & Action Dimensions (ANYmal-C, `enable_terrain=True`)

| Stream | Dim | Contents |
| :--- | :--- | :--- |
| **Proprioceptive Frame (×3 history)** | `42 × 3 = 126` | Body gravity `g_b (3)`, angular vel `ω_b * 0.25 (3)`, `q - q_nom (12)`, `q_dot * 0.05 (12)`, `last_action (12)` |
| **Velocity Command** | `3` | `[vx*, vy*, wz*]` |
| **Elevation Heightscan** | `63` | Yaw-aligned `9×7` grid (`x ∈ [-0.45, +0.75] m`, `y ∈ [-0.45, +0.45] m`, `0.15 m` spacing): `clip((base_z - z_terrain) - 0.53, -1, 1)` |
| **Total Actor Input** | **`192`** | Routed to GNN nodes (`21-D` base, `63-D` terrain, `J × 30-D` joints) |
| **Critic Privileged Extras** | `+71` | `lin_vel_b (3)`, `base_height_rel - 0.53 (1)`, `foot_contact (4)`, clean `63-D` scan → **`263-D` total Critic input** |
| **Action Output (`50 Hz`)** | **`12`** | Clipped `[-2.5, 2.5]`, EMA smoothed (`α = 0.6`), `ctrl = q_nom + 0.5 * action` |

### Key Stair Mastery & Trip-Recovery Rewards (`train_stairs.py --stair-mastery --trip-recovery`)

| Term | Weight | Purpose |
| :--- | :--- | :--- |
| Decoupled `vx` / `vy` tracking | `+4.0` / `+1.5` (`σ² = 0.12`) | Crisp forward/strafe response matching high-level `(vx, vy, vw)` commands |
| Conditional yaw tracking + heading lock | `+3.0`, `w_heading_err = -2.5` | Tight `σ² = 0.02` when straight vs `0.08` when turning; `±8.5°` deadband kills stair-tread yaw-escape |
| ROSpug L1 drift penalties | `w_vy_drift_l1 = -1.5`, `w_yaw_drift_l1 = -1.5` | Penalizes sideways/yaw drift whenever commanded straight (`|cmd_vw| < 0.01`) |
| Alive + unclipped fall penalty | `w_alive = +1.0`, `w_fall_penalty = -3.0` | Rewards surviving trips; `-3.0` applied outside `only_positive_rewards` clamp on true falls |
| Per-leg air-time & clearance (`0.25 m`) | `+1.5` / `+1.8` per leg | Asynchronous stepping (symmetric trot disabled) + high riser clearance |
| Riser stumble & position-stuck | `w_stumble = -2.0`, `w_pos_stuck = -4.0` | Discourages hooking risers or stalling against steps |
| Orientation & relaxed reflex damping | `w_orientation = -2.0` (`pitch_scale = 0.25`), `action_rate = -0.03` | Pulls back upright from trips without fighting `~25°` stair slopes; allows fast corrective leg snaps |

---

## Key Engineering Lessons Resolved

1. **Low-Level RL vs. High-Level Obstacle Avoidance**: Training the low-level policy with `terminate_on_crash=True` around apartment obstacles caused it to veer `+110°` away from stairs. Separating obstacle-free stair mastery (`terminate_on_crash=False`) from high-level avoidance solved climbing immediately.
2. **Yaw-Escape Stair-Tread Reward Hack**: Under loose angular penalties, the policy turned sideways to walk along flat treads instead of climbing. Adding ROSpug's L1 `|w_z|` straight-mode penalty, tight `σ² = 0.02`, heading-lock deadband, and 5-mode `(vx, vy, vw)` sampling fixed straight climbs completely.
3. **IEEE-754 Float32 Stair Seam Cracks & `3×3` Elevation Smearing**: Adding `+1e-4 m` box tolerance eliminated phantom pits between stair treads; switching `elevation_map_cpp` from `3×3 max` to **`3×3 median` downsampling** + **1-cell `NaN`-bridging BFS** that never overrides visited climbable stairs to `Obstacle` dropped false stair obstacles from `36 → 0`.
4. **VSync Quantizing `50 Hz` → `30 Hz`**: `glfwSwapInterval(1)` locked the `20 ms` (`50 Hz`) render loop to a `60 Hz` monitor's half-refresh (`33.3 ms`). Switching to `glfwSwapInterval(0)` with `sleep_until` pacing unlocked true `50 Hz` publishing, while moving YOLOv8 to an async worker thread kept per-frame segmentation latency at `~2 ms`.
5. **Squares/Cubes Classified as `sphere` (`π/4 ≈ 0.785`)**: Both squares (`circ = 0.785`) and 3D cube hexagons (`circ = 0.824`) exceeded the naive `0.72` circularity threshold. Adding enclosing-circle fill (`square = 0.637`, `cube_hex = 0.823`, `sphere = 0.975`), convex hull solidity, and tight `approxPolyDP` vertex count (`0.022 × perimeter`) fixed every cuboid cleanly.
6. **Background Walls Behind Thin Objects**: Taking raw box medians in `lidar_cam_fusion_cpp` latched onto distant walls behind pillars/cones. Shrinking the box core `15%` and clustering within `±0.35 m` of the `30th`-percentile foreground depth locked range directly onto the object surface.
7. **Goal-Free HLC Open-Space Curving Loophole (`|vw| ≈ 0.6 rad/s` in Clear Space)**: Stage 1 headless diagnostics (`256` envs × `15 s` on `demo_apartment.xml`) achieved `0.00–0.10 coll/1k` and `97.8%–98.6%` affordance accuracy, but revealed that `MOVE_DIR`, `CLIMB_STAIRS`, and `EXPLORE` curved at `vw ≈ -0.55 rad/s` even in unobstructed space to stay clear of far walls (no open-space yaw penalty), alongside minor `0.12 m/s` creep in `STOP`. Extracting a shared `compute_hlc_mode_reward()` helper (used identically by Stage 1 and Stage 2) added clear-space `vw²` and orthogonal-drift penalties (`MOVE_DIR`, `CLIMB_STAIRS` on stairs/aligned, `EXPLORE` in clear hallways) while keeping blocked-detour freedom untouched, plus a tighter `0.02` `STOP` deadband and `-1.5·‖cmd‖²` command penalty.
8. **Blackwell TF32 vs. Strict FP32 ONNX Parity & Opset 17 Circular Padding**: On RTX 5060 (`sm_120`), JAX defaults to TF32 matmuls, producing `~4e-4` drift over 10 recurrent GRU steps when compared against strict FP32 CPU `onnxruntime`, and ONNX Opset 17 `Pad` lacks `mode="wrap"` for the 36-ray circular LiDAR encoder. Scoping parity checks with `jax.default_matmul_precision("highest")` and implementing wrap-padding via Opset 17 `Slice + Concat` in `export_hlc_onnx.py` verified `2.98e-7` (`cmd_vel`), `7.15e-7` (`affordances`), and `1.22e-6` (`h_out`) max error at `0.070 ms/step` (`14,221 Hz`, `0 MB` VRAM).

---

## Project Roadmap & Status

Full 20-day roadmap is tracked in [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md).

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1 (Days 1–4)** | RTX 5060 MJX setup, Asymmetric Option-B Flat Env, Metric HeteroGNN, DR, Push Recovery, EMA Filter | Complete |
| **Phase 2 (Days 5–8)** | Stair Quilt + Two-Story Apartment, Dynamic Opset 17 ONNX Export, Headless LiDAR/Dijkstra Demo | Complete |
| **Phase 3 (Days 9–14)** | Pure C++17 ROS 2 Stack (`morpho_graph_cpp`, `mujoco_sim_cpp`, `elevation_map_cpp`, `rl_policy_cpp`), Stair Mastery, **`6/6` Trip Recovery**, Hold-to-Drive Viewer Teleop + `P` Trip Test | Complete |
| **Phase 4a (Perception)** | `50 Hz` Offscreen `head_cam` RGB, `vision_yolo_cpp` (`50 Hz` Color+Shape + async YOLOv8n), `lidar_cam_fusion_cpp` (3D Fusion + `/scene_objects` JSON + RViz2 Markers) | Complete |
| **Phase 4b (Control & LLM)** | Goal-Free FiLM Neural High-Level Controller (`hlc_policy_cpp`, `9-D` intent + `8-D` `/hlc/affordances`) & Ollama `qwen2.5:3b` `llm_planner_node` | Next |

---

## Hardware & Software Environment

| Component | Version / Spec |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5060 Laptop (8 GB VRAM, Blackwell `sm_120`) |
| **OS & Python** | Ubuntu 24.04 · Python `3.12.3` (`.venv` for training; system Python for `colcon`) |
| **Physics & ML** | MuJoCo `4.1.0` + MJX · JAX `0.12.1` + Flax + Optax |
| **ONNX & Vision** | `onnx 1.23.2` · `onnxruntime 1.32.0` (Py) · `ros-jazzy-onnxruntime-vendor 1.24.3` (C++) · OpenCV `4.6.0` |
| **ROS 2 & LLM Stack** | ROS 2 Jazzy · Ollama `qwen2.5:3b` (`~1.9 GB`) |

---

## Repository Structure

```text
Relational_Bias_for_Morphological_Generalization/
├── IMPLEMENTATION_PLAN.md                  # 20-day technical architecture & milestone plan
├── README.md
├── docs/
│   ├── system_architecture.svg             # End-to-end vector pipeline diagram
│   └── heterognn_architecture.svg          # Asymmetric Metric HeteroGNN diagram
└── morpho_v2/
    ├── assets/anybotics_anymal_c/          # ANYmal-C MJCFs, meshes & arenas
    │   ├── anymal_c_v2.xml                 # Robot MJCF + torso collision + lidar_site + head_cam
    │   ├── scene_v2.xml                    # Flat-ground training/eval scene
    │   ├── scene_stairs_v2.xml             # 18m x 18m 3x3 connected stair quilt
    │   ├── scene_stair_mastery.xml         # 18m x 18m 9-tile wall-to-wall stair benchmark quilt
    │   └── demo_apartment.xml              # 24m x 16m 2-story apartment (offwidth=640x480)
    ├── exported/
    │   ├── policy.onnx                     # Dynamic-graph Opset 17 Metric HeteroGNN (291.9 KB)
    │   ├── policy_meta.json                # Action scaling, scan config, nominal pose & graph spec
    │   └── yolov8n.onnx                    # Pre-exported YOLOv8n weights for C++ ORT (downloaded)
    ├── rl/
    │   ├── robot_graph.py                  # Metric StaticGraphSpec extractor + synthetic Hexapod (J=18)
    │   ├── networks.py                     # AsymmetricHeteroGNNActorCritic & zero-loss Phase 1->2 transfer
    │   ├── env_anymal.py                   # Pure-RL MJX env (ROSpug cmds, DR, pushes, trip recovery)
    │   ├── terrain_arena.py                # Analytic height queries, 9x7 scan & stratified spawn banks
    │   ├── ppo.py                          # Vectorized Asymmetric PPO trainer & checkpoint manager
    │   └── tb_logger.py                    # Multi-group TensorBoard diagnostic logger
    ├── scripts/
    │   ├── build_stair_benchmark_arena.py  # Generates scene_stair_mastery.xml (9-tile quilt)
    │   ├── test_env_anymal.py              # Flat env contract, standing & 2048-env throughput check
    │   ├── test_gnn.py                     # Metric GNN invariance & 12->18 DOF zero-shot shape tests
    │   ├── test_day5_arena.py              # Stair quilt mj_ray parity, warm-start & Hexapod check
    │   ├── train_flat.py                   # Phase 1 flat locomotion training (MLP or Metric HeteroGNN)
    │   ├── train_stairs.py                 # Phase 2/3 training (--stair-mastery, --trip-recovery)
    │   ├── eval_policy.py                  # Interactive viewer evaluation & push-recovery testing
    │   ├── viz_lidar_arena.py              # Interactive LiDAR ray & 9x7 heightscan visualizer
    │   ├── export_onnx.py                  # Pure onnx.helper Opset 17 exporter + CPU parity benchmark
    │   └── demo_stairs_avoidance.py        # Standalone Python ONNX + LiDAR + Dijkstra demo
    └── ros2_ws/src/                        # Pure C++17 ROS 2 Jazzy workspace (6 packages)
        ├── morpho_graph_cpp/               # MJCF kinematic graph library + ActorInputBuffers
        ├── mujoco_sim_cpp/                 # 500 Hz MuJoCo sim, 15 Hz LiDAR, 50 Hz RGB cam, teleop HUD
        ├── elevation_map_cpp/              # Median-downsampled rolling elevation map & stair BFS
        ├── rl_policy_cpp/                  # 50 Hz CPU ORT policy + teleop_stairs.launch.py / .rviz
        ├── vision_yolo_cpp/                # 50 Hz color+shape segmenter + async CPU YOLOv8n
        └── lidar_cam_fusion_cpp/           # 3D LiDAR->RGB fusion (/detections_3d, /scene_objects)
```

---

## Quickstart & CLI Reference

### Python Training & ONNX Export

```bash
source .venv/bin/activate

# 1. Verify contracts & GNN morphology invariance
python -m morpho_v2.scripts.test_env_anymal
python -m morpho_v2.scripts.test_gnn
python -m morpho_v2.scripts.test_day5_arena

# 2. Phase 1: Flat locomotion + DR + pushes (Metric HeteroGNN)
python -m morpho_v2.scripts.train_flat --arch gnn

# 3. Phase 2: 9-tile stair mastery with ROSpug (vx, vy, vw) sampling
python -m morpho_v2.scripts.train_stairs \
  --stair-mastery \
  --resume morpho_v2/checkpoints/stair_mastery_gnn/best.pkl \
  --checkpoint-dir morpho_v2/checkpoints/stair_mastery_gnn_v2 \
  --reset-std -1.10 \
  --total-steps 25000000 \
  --lr 3e-4

# 4. Phase 3: Fine-tune stair-trip & stumble-saving reflexes
python -m morpho_v2.scripts.train_stairs \
  --stair-mastery \
  --trip-recovery \
  --resume morpho_v2/checkpoints/stair_mastery_gnn_v2/best.pkl \
  --checkpoint-dir morpho_v2/checkpoints/stair_recovery_gnn \
  --reset-std -1.10 \
  --total-steps 20000000 \
  --lr 3e-4

# 5. Export dynamic Opset 17 policy.onnx + verify ANYmal-C (J=12) & Hexapod (J=18) parity
python -m morpho_v2.scripts.export_onnx \
  --checkpoint morpho_v2/checkpoints/stair_recovery_gnn/best.pkl \
  --out-dir morpho_v2/exported

# Optional: Monitor live TensorBoard scalars
tensorboard --logdir runs/morpho_v2 --port 6006
```

### ROS 2 Jazzy C++17 Build, Test & Live Launch

*(Always `deactivate` `.venv` before `colcon build` so CMake uses `/usr/bin/python3` where `catkin_pkg` lives.)*

```bash
# 1. One-time download of pre-exported YOLOv8n ONNX (~12.8 MB)
curl -L https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx \
  -o morpho_v2/exported/yolov8n.onnx

# 2. Build & run GoogleTests across all 6 C++17 packages
deactivate 2>/dev/null || true
cd morpho_v2/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
colcon test --event-handlers console_direct+

# 3. Launch the full stack (single command: MuJoCo viewer + RViz2 + LiDAR + 50 Hz Vision + 3D Fusion)
source install/setup.bash
ros2 launch rl_policy_cpp teleop_stairs.launch.py start_x:=2.2 start_y:=0.0
```

Useful launch toggles: `use_viewer:=false`, `enable_viewer_teleop:=false`, `enable_camera:=false`, `camera_rate_hz:=50.0`, `use_yolo:=false`, `use_fusion:=false`, `use_rviz:=false`.

Inspect live topics in a second terminal:

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic echo /scene_objects --full-length
ros2 topic hz /camera/image_raw /camera/segmented /camera/yolo_debug
```

### Hold-to-Drive Viewer Controls

Click inside the **MuJoCo 3D Viewer** window and hold keys (multi-key chords like **`W+A`**, **`W+Q`**, or **`W+Shift`** work naturally; releasing stops cleanly):

| Key(s) | Action |
| :--- | :--- |
| **`W` / `Up`**, **`S` / `Down`** | Forward (`+0.60 m/s`) / Backward (`-0.40 m/s`) |
| **`A` / `Left`**, **`D` / `Right`** | Turn Left (`+0.70 rad/s`) / Turn Right (`-0.70 rad/s`) |
| **`Q` / `E`** | Strafe Left / Right (`±0.35 m/s`) |
| **`Shift`** / **`Ctrl`** (hold) | Turbo (`1.35×`) / Precision slow (`0.55×`) |
| **`+` / `-`** | Adjust `speed_scale` (`0.4×` to `1.5×`) |
| **`Space`** | Immediate stop (`0, 0, 0`) |
| **`P`** | **Live Stair-Trip Test** (`0.15 s` leg snag + pitch/roll nose-dive kick, cycles `LF→RF→LH→RH`) |
| **`T`** / **`R`** | Toggle viewer teleop ON/OFF / Reset tracking camera |

---

## Git Tracking Policy

Source files, MJCF arenas, exported policy artifacts (`morpho_v2/exported/policy.onnx`, `policy_meta.json`), and documentation are tracked in Git. Training checkpoints (`*.pkl`, `morpho_v2/checkpoints/`), TensorBoard logs (`runs/`), `.venv/`, and ROS 2 `build/` / `install/` / `log/` outputs are gitignored.

---

## License

See [LICENSE](./LICENSE).

---

*Research project by Chaitanya Parate — MIT World Peace University, Pune.*
