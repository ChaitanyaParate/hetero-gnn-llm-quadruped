# Relational Bias for Morphological Generalization (`morpho_v2`)

> **Morphology-agnostic Pure-RL locomotion, stair-trip recovery reflexes, Goal-Free FiLM Neural High-Level Controller (`0.063 ms/step`), 8-package ROS 2 Jazzy stack (`7` pure C++17 + `llm_planner_py` with local Ollama `qwen2.5:3b` & zero-object-label Semantic Topological Map, `0 MB` GPU VRAM for control & perception), 50 Hz RGB/Color+Shape/YOLOv8 vision, and centimeter-accurate 3D LiDAR-camera fusion on ANYmal-C (`J=12`) with verified zero-shot inference parity on an `18-DOF` Hexapod (`J=18`).**

Trained end-to-end on a single **RTX 5060 (8 GB VRAM)** at up to **`2.16M` physics steps/sec** in **MuJoCo MJX + JAX/Flax**, exported as pure **`onnx.helper` Opset 17** graphs (`policy.onnx` `291.9 KB` @ **`0.101 ms/step`** + `high_level_hlc.onnx` `1.15 MB` @ **`0.063 ms/step`** on CPU), and deployed inside a live ROS 2 Jazzy simulation, autonomous exploration, LLM search, & perception stack with interactive hold-to-drive teleop and a live mid-stair trip-perturbation hotkey.

---

## Table of Contents

- [Demo Video](#demo-video)
- [Highlights & Verified Benchmarks](#highlights--verified-benchmarks)
- [System Architecture](#system-architecture)
  - [End-to-End Pipeline (GPU Training → ROS 2 Jazzy Stack → Neural HLC & LLM Planner)](#end-to-end-pipeline-gpu-training--ros-2-jazzy-stack--neural-hlc--llm-planner)
  - [Asymmetric Metric HeteroGNN Actor-Critic](#asymmetric-metric-heterognn-actor-critic)
- [How It Works](#how-it-works)
  - [1. Metric Kinematic Graph (`robot_graph.py` & `morpho_graph_cpp`)](#1-metric-kinematic-graph-robot_graphpy--morpho_graph_cpp)
  - [2. Pure-RL Asymmetric MJX Env & Stair-Trip Recovery (`env_anymal.py`)](#2-pure-rl-asymmetric-mjx-env--stair-trip-recovery-env_anymalpy)
  - [3. 9-Tile Stair Mastery Quilt, Apartment & 6-Tile Stepped HLC Arena (`terrain_arena.py`)](#3-9-tile-stair-mastery-quilt-apartment--6-tile-stepped-hlc-arena-terrain_arenapy)
  - [4. Asymmetric PPO, TensorBoard & Dynamic ONNX Export (`ppo.py`, `export_onnx.py`)](#4-asymmetric-ppo-tensorboard--dynamic-onnx-export-ppopy-export_onnxpy)
  - [5. ROS 2 Jazzy Stack (8 Packages)](#5-ros-2-jazzy-stack-8-packages)
  - [6. Goal-Free FiLM Neural HLC & Ollama LLM + Semantic Topological Map](#6-goal-free-film-neural-hlc--ollama-llm--semantic-topological-map)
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

## Demo Video

End-to-end **2.5×** autonomous 2-story mission (`"find green sphere"`) combining the zero-object-label semantic topological map, local Ollama `qwen2.5:3b`, `50 Hz` HSV color/shape + async YOLOv8n vision, 3D LiDAR-camera fusion, Pure-RL FiLM Neural HLC, and the Metric HeteroGNN locomotion policy — zero pre-labeled objects, zero hand-coded guidance overrides:

https://github.com/user-attachments/assets/fbc633c3-8085-40f2-9af0-a7155281aeac

*Compressed git-tracked copy: [docs/demo_llm_search_10mb.mp4](./docs/demo_llm_search_10mb.mp4) (`1280×720 @ 24 fps`, `< 10 MB`).*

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
| **Rolling Elevation Map (`elevation_map_cpp`)** | `47×47` rolling grid, **`25 Hz` `[3,33,33]` `/elevation_map/ego_grid`**, **`0` false stair obstacles**, vertical-wall preservation (`> 0.28 m`) & cliff-rim BFS guard (`> 0.30 m`) catching `0.36–0.44 m` chairs, cubes & sheer loft side ledges (`6/6` GoogleTests) |
| **Stage 1 HLC Surrogate Throughput** (`4,096` envs, 64-map bank) | **`49,147` HLC SPS** (`10.67 min` for `29.9M` steps; `0.00–0.02 coll/1k`, **`98.9%`** affordance acc) |
| **Direct Stage 2 6-Tile Stepped HLC (Pure RL, 4-Stage Chain)** | `scene_hlc_nav_arena.xml` (`48 m × 32 m`, `9,677` uniform spawns, `60 s` episodes, `512` envs @ **`1,135` HLC SPS**, `11.0M` closed-loop MJX steps: `nav` → `nav_polish` → `nav_straight` → **`hlc_stage2_nav_stairs`**): **`Best step_rew = +0.1129`**, **`coll/1k = 0.33`**, **`fell/1k = 0.00`**, **`ep_len = 53.5 s / 60 s`**, **`aff_acc = 98.7%–99.0%`**, `mode/climb_stairs_rew_s = +1.33 to +1.52`, `in_narrow_frac = 1.67%`, `in_hallway_frac = 4.73%–5.35%` |
| **Neural HLC ONNX (`high_level_hlc.onnx`)** | `1,181.1 KB` (`1.15 MB`), Opset 17 (`hlc_stage2_nav_stairs/best.pkl`), **`0.063 ms/step` (`15,757 Hz`, `0 MB` VRAM)**; 10-step GRU parity **`2.24e-07` (`cmd_vel`) / `4.47e-07` (`affordances`) / `1.22e-06` (`h_out`)** |
| **50 Hz Onboard Vision (`vision_yolo_cpp`)** | **`50 Hz`** RGB camera + `~2 ms` OpenCV HSV color/shape segmentation (including border-clipped sphere detection) + non-blocking async CPU YOLOv8n (`0 MB` VRAM, **`6/6` GoogleTests**) |
| **3D LiDAR-Camera Fusion (`lidar_cam_fusion_cpp`)** | Centimeter-accurate range lock (`12.44 m` live fused `pos_odom.x` vs. `12.44 m` XML front face of `obj_backpack` at `3.15 m` distance) |
| **`llm_planner_py` + Semantic Topological Map** | `84` nodes, **`105` edges**, **`15` zero-object-label areas** (`0` disconnected pairs), centered `north_stair` (`y = 5.50`), obstacle-cleared upstairs lane (`>= 0.70 m` clearance), squared west `loft_stair` entry (`y = -5.30`), `VisualApproachTracker` (`10 Hz` closed-loop 3D `pos_odom` approach to **`1.00 / 1.10 m`**), elevation-aware Dijkstra handoff + `10 s` `LOST` cooldown, 1-char search-verb typo tolerance, `0 ms` stop reflex, **`10/10` pytest** — **full end-to-end 2-story `find green sphere` verified live (`qwen2.5:3b`)** |
| **ROS 2 Test Suites (8 Packages, `35` tests)** | `morpho_graph_cpp` (`4/4`), `elevation_map_cpp` (`6/6`), `rl_policy_cpp` (`2/2`), `vision_yolo_cpp` (`6/6`), `lidar_cam_fusion_cpp` (`3/3`), `hlc_policy_cpp` (`4/4`), `llm_planner_py` (`10/10` pytest) |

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

### Stage 2 Closed-Loop Real-MJX HLC 5-Mode Benchmark (Earlier `demo_apartment.xml`, `64` Robots × `8 s`)

Evaluated across `demo_apartment.xml` with real 12-DOF ANYmal-C MuJoCo physics (`env_steps = 614,400`, zero goal coordinates) over frozen `stair_recovery_gnn`:

| Intent Mode | Mean `vx` | Mean `vy` | Mean `vw` | `\|vw\|` Clear vs Blocked | `coll/1k` | `fell/1k` | `aff_acc` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`STOP`** | `-0.030` | `+0.036` | `+0.019` | `0.110` / `0.182` | `0.39` | **`0.20`** | **97.7%** |
| **`MOVE_DIR (+X)`** | **`+0.640`** | `-0.054` | `-0.123` | **`0.281` / `0.707`** | `0.78` | `1.95` | **97.3%** |
| **`MOVE_DIR (+Y)`** | `+0.281` | **`+0.271`** | `-0.430` | `0.469` / `0.760` | **`0.20`** | `1.37` | **96.6%** |
| **`TURN (+0.85)`** | **`-0.002`** | `-0.065` | **`+0.709`** | `0.761` / `0.552` | `0.59` | `0.78` | **97.4%** |
| **`CLIMB_STAIRS`** | **`+0.566`** | `-0.049` | `-0.267` | `0.422` / `0.770` (`47.6%` on stairs) | `0.78` | `2.15` | **97.3%** |
| **`EXPLORE`** | **`+0.614`** | `+0.042` | `-0.106` | **`0.308` / `0.763`** | **`0.00`** | `2.73` | **98.2%** |

### Pure-RL Stage 2 HLC Training Progression (`scene_hlc_nav_arena.xml`, `60 s` Episodes)

| Stage / Run | Steps | Best `step_rew` | `ep_len` | `coll/1k` | `fell/1k` | `aff_acc` | Key Behavior Unlocked |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`hlc_stage2_nav`** (from scratch) | `4.5M` | `+0.0788` | `55.0 s` | `0.16` | `0.08` | `98.8%` | Uniform 6-tile `360°` navigation, common `-10` termination |
| **`hlc_stage2_nav_polish`** | `+3.0M` | `+0.0887` | `56.6 s` | `0.24` | **`0.00`** | **`99.1%`** | Zero-creep `STOP` & pure pivot `TURN` (`mode/stop_rew_s: -1.64 → -0.17`) |
| **`hlc_stage2_nav_straight`** | `+2.0M` | `+0.0969` | `56.5 s` | `0.16` | **`0.00`** | `99.0%` | Quadruped forward-and-turn `MOVE_DIR` (`cmd_vy_abs: 0.16 → 0.10`) |
| **`hlc_stage2_nav_stairs`** (active ONNX) | `+1.5M` | **`+0.1129`** | `53.5 s` | `0.33` | **`0.00`** | `98.7%–99.0%` | Walled 8-step stair commitment (`mode/climb_stairs_rew_s: +1.33 to +1.52`) |

Final CPU ONNX probe (`high_level_hlc.onnx`, `0.063 ms/step`, `0 MB` VRAM):
`STOP = (0.003, 0.018, -0.018)` · `TURN L/R = (+0.524 / -0.539 rad/s)` · `MOVE_DIR ±30° = (vy +0.012 / -0.045)` · `north_stair_foot/step0 MOVE_DIR = (vx +0.345 / +0.529)` · `main_stair_foot MOVE_DIR = (vx +0.453)`.

---

## System Architecture

### End-to-End Pipeline (GPU Training → ROS 2 Jazzy Stack → Neural HLC & LLM Planner)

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
- **Clean Low-Level vs. High-Level Separation**: Obstacle-free stair mastery runs with `terminate_on_crash = False` so the locomotion policy climbs stairs fearlessly; obstacle avoidance lives in `elevation_map_cpp` + the Goal-Free FiLM Neural HLC (`hlc_policy_cpp`).

### 3. 9-Tile Stair Mastery Quilt, Apartment & 6-Tile Stepped HLC Arena (`terrain_arena.py`)

[terrain_arena.py](./morpho_v2/rl/terrain_arena.py) provides vectorized JAX height/footprint queries shared across our training and evaluation arenas:

1. **9-Tile Seamless Stair Mastery Quilt (`scene_stair_mastery.xml`)** — generated by [build_stair_benchmark_arena.py](./morpho_v2/scripts/build_stair_benchmark_arena.py), `18 m × 18 m` wall-to-wall `102`-box quilt with zero flat alleys (upright pyramid, RoboGauge `18 cm` stairs, Y-cross-stairs, narrow-tread stairs, apartment-matched `14 cm` 8-step stairs, dense hurdles, inverted pit, irregular parkour stairs, and Isaac Lab `5×5` stepping grid).
2. **Connected `3×3` Curriculum Arena (`scene_stairs_v2.xml`)** — `18 m × 18 m` walled arena with 7 spawn curriculum levels (`0–16 cm` upright pyramids and inverted craters).
3. **Large Two-Story Apartment (`demo_apartment.xml`)** — `24 m × 16 m` (`x ∈ [-10, 14], y ∈ [-8, 8]`, `offwidth="640" offheight="480"`, all structural geoms in `group="0"`) with **4 stair structures** (4-tier pyramid, main wide 8-step `14 cm` staircase, north mid-landing 8-step staircase, and upstairs loft steps — downstairs inverted pit & overpass bridge removed for cleaner flat downstairs navigation) plus downstairs/upstairs obstacles and target objects (`chair`, `potted plant`, `backpack`, `safety cone`).
4. **6-Tile Stepped HLC Navigation Arena (`scene_hlc_nav_arena.xml`)** — generated by [build_hlc_nav_arena.py](./morpho_v2/scripts/build_hlc_nav_arena.py), `48 m × 32 m` (`130` static primitives: `1` plane, `115` axis-aligned boxes, `14` cylinder pillars; **`9,677` uniform spawns**, **`3,827` stepped/stair spawns**, zero plain flat floors) arranged as 6 walled `16 m × 16 m` tiles scaled `×2.2` for ANYmal-C: industrial warehouse + loading dock/curbs, narrow stepped hallways (`1.30–1.50 m` with in-hallway stairs), 3-sided U-traps over a 3-tier stepped plaza, repeated boxes on multi-level terraces, `14` cylindrical pillars + 3-tier pyramid, and dual 8-step staircases with a `1.12 m` upstairs deck. *(Supersedes the earlier single-room `scene_hlc_narrow_arena.xml`.)*

### 4. Asymmetric PPO, TensorBoard & Dynamic ONNX Export (`ppo.py`, `export_onnx.py`)

- [ppo.py](./morpho_v2/rl/ppo.py): Pure-JAX vectorized rollout (`2,048` envs × `24` steps = `49,152` transitions/update), truncation-aware GAE, zero-loss Phase 1 → Phase 2 warm-start (`transfer_flat_params_to_terrain`), optional `--reset-std`, and `fall_per_1k < 5.0` safety gating for `best.pkl`.
- [tb_logger.py](./morpho_v2/rl/tb_logger.py): Logs per-component rewards, base pose/Euler/gravity, velocity tracking errors, per-joint & role-grouped stats, per-leg air-time/clearance/slip/stumble rate, and PPO/termination diagnostics.
- [export_onnx.py](./morpho_v2/scripts/export_onnx.py): Pure `onnx.helper` **Opset 17** exporter (zero PyTorch dependency) producing `morpho_v2/exported/policy.onnx` (`291.9 KB`) with dynamic `J` and `N` axes (`h_base [21]`, `h_terrain [63]`, `h_joints ["J", 30]`, `adj_mask ["N", "N"]`, `edge_attr ["N", "N", 6]` → `action_mean ["J"]`), verifying `< 1e-5` parity on both ANYmal-C (`1.49e-06`) and Hexapod (`1.61e-06`).

### 5. ROS 2 Jazzy Stack (8 Packages)

All 7 C++17 packages compile cleanly with `-Wall -Wextra -Wpedantic`, and the entire control + perception stack runs on **CPU (`0 MB` GPU VRAM)** for `rl_policy_cpp`, `hlc_policy_cpp`, `vision_yolo_cpp`, and `lidar_cam_fusion_cpp`:

| Package | Role & Key Engineering Details | Primary Topics / Rates |
| :--- | :--- | :--- |
| [`morpho_graph_cpp`](./morpho_v2/ros2_ws/src/morpho_graph_cpp/) | Pure C++17 + `tinyxml2` + `Eigen3` MJCF kinematic graph builder (`<include>`/`<default>` resolution) + zero-allocation `ActorInputBuffers` (`4/4` GoogleTests) | Library (`policy_meta.json` parity `< 1e-5`) |
| [`mujoco_sim_cpp`](./morpho_v2/ros2_ws/src/mujoco_sim_cpp/) | Native `libmujoco 4.1.0` simulator (`500 Hz` physics + `100 ms` watchdog, `200 Hz` state/TF, `24×180 @ 15 Hz` `mj_multiRay` LiDAR with `geomgroup={1,0,0,0,0,0}`, **`50 Hz` offscreen OpenGL `head_cam`** with `glfwSwapInterval(0)`, interactive 30/50 Hz GLFW viewer with **hold-to-drive multi-key teleop HUD** & **`P` live stair-trip test**) | `/joint_states`, `/odom`, `/imu` (`200 Hz`), `/lidar/points` (`15 Hz`), `/camera/image_raw`, `/camera/camera_info` (`50 Hz`), TF `odom→base`, `base→lidar_link`, `base→head_cam_optical` |
| [`elevation_map_cpp`](./morpho_v2/ros2_ws/src/elevation_map_cpp/) | Dual-resolution rolling elevation map (`141×141 @ 0.05 m` fine + **`47×47 @ 0.15 m` coarse**), **`3×3` median downsampling** with vertical-wall face preservation (`> 0.28 m` jump), **cliff-rim BFS guard** (`> 0.30 m` drop) & 1-cell `NaN` bridge (`0` false stair obstacles; catches `0.36–0.44 m` chairs, cubes & sheer loft side ledges), yaw-aligned **`[3,33,33]` `/elevation_map/ego_grid` @ `25 Hz`** (`6/6` GoogleTests) | `/elevation_map/heightscan` (`50 Hz`), `/elevation_map/ego_grid` (`25 Hz`), `/elevation_map/traversability`, `/elevation_map/grid_cloud` |
| [`rl_policy_cpp`](./morpho_v2/ros2_ws/src/rl_policy_cpp/) | CPU ONNX Runtime (`ros-jazzy-onnxruntime-vendor` `1.24.3`, **`0.101 ms/step`**, `0 MB` VRAM) executing `policy.onnx` at `50 Hz` with `action_scale=0.5`, `action_clip=2.5`, EMA `alpha=0.6`; includes unified `teleop_stairs.launch.py` & `teleop_stairs.rviz` (`2/2` GoogleTests) | `/joint_targets` (`50 Hz`) |
| [`hlc_policy_cpp`](./morpho_v2/ros2_ws/src/hlc_policy_cpp/) | CPU ONNX Runtime (**`0.063 ms/step`**, `0 MB` VRAM) executing raw `high_level_hlc.onnx` at `10 Hz` with persistent `GRU-128` state, **two-pass stair-immune `36`-ray polar ring** (`min_wall_z = 0.26 m` catching short obstacles & sheer loft ledges), zero-dep JSON `/hlc/intent` parser, LLM-ready `/hlc/affordances`, and **passive-only Safety Filter** (stair-tread governor + narrow `±10°` `0.55→0.32 m` front stop + `0.44→0.32 m` passive side clamp + `10 Hz` slew-rate limiter — **zero hand-coded guidance overrides**; `4/4` GoogleTests) | `/cmd_vel` (`10 Hz`), `/hlc/affordances` (`10 Hz`), `/hlc/debug_markers` (RViz2 polar ring & velocity arrow) |
| [`vision_yolo_cpp`](./morpho_v2/ros2_ws/src/vision_yolo_cpp/) | Inline **`50 Hz` OpenCV HSV Color + Shape Segmenter** (`~2 ms/frame`, enclosing-circle fill + hull solidity + tight polygon vertex count to separate cubes/boxes from spheres + **border-clipped sphere detection** via `touches_border`) + non-blocking **async CPU YOLOv8n worker thread** (`yolov8n.onnx`, zero `ultralytics`/`torch`/`cv_bridge`, `6/6` GoogleTests) | `/detections_2d` (`vision_msgs/Detection2DArray`), `/camera/segmented`, `/camera/yolo_debug` (`50 Hz`) |
| [`lidar_cam_fusion_cpp`](./morpho_v2/ros2_ws/src/lidar_cam_fusion_cpp/) | Projects 3D `/lidar/points` into `/detections_2d` boxes via exact TF2 extrinsics + pinhole `K`, uses **`15%` core shrink + `30th`-percentile foreground depth clustering (`±0.35 m` band)** to reject walls behind thin objects, and computes component-wise median 3D pose, horizontal `dist_m`, and `bearing_deg` (`3/3` GoogleTests) | `/detections_3d` (`Detection3DArray`), `/scene_objects` (compact LLM-ready JSON), `/scene_objects/markers` (RViz2 3D cubes + distance labels) |
| [`llm_planner_py`](./morpho_v2/ros2_ws/src/llm_planner_py/) | Pure-stdlib local Ollama **`qwen2.5:3b`** planner + **zero-object-label Semantic Topological Map** (`map_recorder`, `TopologicalFollower` w/ monotonic lookahead, `dz_goal <= 0.25 m` loft guard, `360°` scan & stall watchdog, `VisualApproachTracker` `10 Hz` closed-loop 3D `pos_odom` approach to **`1.00 / 1.10 m`**, elevation-aware Dijkstra handoff `should_route_via_map_to_target`, `10 s` `LOST` cooldown, `resolve_search_intent` anti-respin guard, 1-char search-verb typo tolerance `_is_close_word`, `0 ms` stop reflex; **`10/10` pytest**) | `/user_command`, `/hlc/intent`, `/llm/status`, `/semantic_map/markers` |

### 6. Goal-Free FiLM Neural HLC & Ollama LLM + Semantic Topological Map

Full architecture is documented in [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md):

- **Goal-Free FiLM Neural HLC (`hlc_env.py` → `hlc_mjx_env.py` → `export_hlc_onnx.py` → `hlc_policy_cpp`):**
  - **Dual-Stream Architecture:** Spatial CNN (`3×33×33` ego grid) + circular wrap-padded 1D-Conv (`36`-ray polar LiDAR) + `6-D` proprio + **FiLM (`9-D` intent)** + explicit `GRU(128)` + auxiliary `8-D` affordance head.
  - **Direct Stage 2 Closed-Loop MJX Training (`train_hlc_stage2.py`):** Runs clean from-scratch or resume closed-loop training directly on top of the frozen `stair_recovery_gnn` HeteroGNN (`5 × 50 Hz` LLC substeps per `10 Hz` HLC tick) inside the 6-tile stepped arena (`scene_hlc_nav_arena.xml`) with **`60 s` (`600`-step) episodes**, purely uniform 6-tile random spawning with full **`360°` yaw** (`--long-stair-spawn-prob 0.0 --stair-spawn-prob 0.0`), `num_envs=512` (`100%` RTX 5060 GPU saturation within 8 GB VRAM), and RSL-RL-style multi-line per-reward terminal logging (`34` metrics).
  - **Pure-RL Behavior Shaping (Zero Hand-Coded Guidance):** `compute_hlc_mode_reward()` and `compute_hlc_narrow_reward()` use a **common `-10.0` termination penalty** (unified across collisions and falls), a small shared two-sided narrow-space traversal reward (`+0.60`, when both flanks `< 1.25 m` and gap `< 2.20 m`) + pure-LiDAR hallway centering (`+1.0`), action-rate smoothness (`-1.5`) + sign-flip dithering penalty (`-1.2`), **axis-normalized `STOP`/`TURN` dual-scale capture basins** (`20% STOP | 28% MOVE_DIR | 20% TURN | 16% CLIMB_STAIRS | 16% EXPLORE`), **quadruped forward-and-turn `MOVE_DIR` + anti-crab-walk `EXPLORE`/`CLIMB_STAIRS`** (body-frame `vy` suppressed when clear, while keeping sidestep + turn corner dodging active when blocked `< 0.48 m`), and **walled 8-step staircase commitment** (`stair_f = aff_target[4]` reward in `MOVE_DIR`/`CLIMB_STAIRS`, finished via the 4-stage `11.0M`-step chain ending with `--long-stair-spawn-prob 0.25 --stair-spawn-prob 0.15`). `hlc_policy_cpp` feeds raw ONNX output straight through passive-only safety clamps.
- **LLM Planner + Zero-Object-Label Semantic Topological Map (`llm_planner_py`):**
  - **`map_recorder`:** Interactive teleop recorder over `/odom` that builds connected floor/stair breadcrumbs & named room/area tags (`morpho_v2/maps/apartment_map.json` — **zero pre-labeled objects**), auto-saving on every `tag`, `untag`, and `Ctrl-C`, with a `dist_3d > 3.5 m` respawn/teleport guard.
  - **`llm_planner_node` (`qwen2.5:3b`):** Routes nearest-first across unvisited areas (`GOTO_SPOT` + `360°` camera scan on arrival) using Dijkstra + `TopologicalFollower` (monotonic bypass, `dz_goal <= 0.25 m` loft arrival/skip guard, `1.35 m` flat / `1.0 m` stair pure-pursuit lookahead, `66°/30°` flat & **`40°/12°` stair-entry alignment hysteresis**, centered `north_stair` waypoints at `y = 5.50`, obstacle-cleared upstairs lane `>= 0.70 m` clear of `obj_chair`/`obs_up_crate_east`/`obj_backpack`/`obs_up_table_south`, squared west `loft_stair` entry at `y = -5.30`, `12 s` scan timeout, and `8 s` goal-distance stall watchdog).
  - **Anti-Respin Guard, Elevation-Aware Handoff & Closed-Loop Visual Approach:** `resolve_search_intent()` deterministically blocks duplicate scans and stray `MOVE_DIR`/`EXPLORE`/`TURN` outputs during search (with 1-char search-verb typo resilience via `_is_close_word()`), while strict AND `object_matches_command()` hands off live `/scene_objects` detections to either `should_route_via_map_to_target()` (if the target sits `> 0.30 m` higher than the robot at `dist_m > 1.10 m`, routes via Dijkstra stairs onto its platform first!) or **`VisualApproachTracker`** (`10 Hz` closed-loop 3D `pos_odom` approach stopping at **`1.00 m` same-surface / `1.10 m` elevated**, with a `6 s` stall timeout and `10 s` `LOST` cooldown that prevents re-locking into sheer ledges).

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

### Pure-RL Neural HLC Rewards (`hlc_env.py` / `hlc_mjx_env.py`)

| Term | Weight / Scale | Purpose |
| :--- | :--- | :--- |
| Common termination penalty | `w_termination = -10.0` | Unified penalty across collisions and falls |
| Alive bonus | `+0.20 / s` (`+0.02 / step`) | Rewards sustained safe locomotion over `60 s` episodes |
| `STOP` / `TURN` dual-scale basins | Axis-normalized `cmd_norm` | Penalizes `vy` equally with `vx` (`max 0.40` vs `0.85 m/s`); removes sideways creep & drift |
| `MOVE_DIR` (quadruped forward-and-turn) | `-3.5·vy² - 2.0·\|vy\| - 2.0·\|cmd_y/0.40\|` | Suppresses crab-walk when clear; keeps sidestep + turn corner dodging when blocked (`< 0.48 m`) |
| `CLIMB_STAIRS` & walled stair commitment | `+1.5·vx/des_speed - 1.5·vw²` (`stair_f`) | Commits straight up walled 8-step staircases without hesitating at the foot |
| `EXPLORE` anti-crab-walk | Forward progress + clear-space yaw penalty | Steady straight cruising in open hallways with obstacle dodging |
| Narrow-space traversal bonus | `w_narrow_space = +0.60` | Shared bonus in moving modes when both flanks `< 1.25 m`, gap `< 2.20 m`, `obs_dist >= 0.25 m` |
| LiDAR hallway centering | `r_hall_center = +1.0` | Keeps robot centered inside narrow corridors using pure LiDAR clearance |
| Smoothness & sign-flip damping | `-1.5` / `-1.2` | Eliminates command chatter and rapid steering dithering |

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
9. **Guard-Wall BFS Leak, Polar Ring `Flat` Filtering & Passive Narrow-Opening Safety Filter**: In `elevation_map_cpp`, Step 7 (`z = 1.12 m`) sat adjacent to a `1.20 m` guard wall (`|dz| = 0.08 m <= 0.24 m`), letting BFS climb onto wall tops while `3×3` median downsampling erased vertical wall faces; in `hlc_policy_cpp`, skipping torso-height LiDAR points on `Flat` (`ch2 < 0.25`) cells hid close obstacles, and violent lateral/yaw spikes caused falls on the north stairs. Adding vertical-face preservation (`max - min > 0.42 m`), a downward cliff-rim BFS guard (`> 0.45 m` drop), stair-only polar masking (`3×3` `Ch1 > 0.5`), and a passive-only Safety Filter (stair-tread governor + narrow `±10°` `0.55→0.32 m` front stop so side doorframes never brake narrow doorways + `0.44→0.32 m` passive side clamp + `10 Hz` slew-rate limiter) fixed both wall detection (`5/5` GoogleTests) and stair safety (`4/4` GoogleTests).
10. **Zero-Object-Label Semantic Topological Map & 3B LLM Search Guardrails**: Letting `qwen2.5:3b` re-plan every `1 s` mid-walk caused flip-flopping, OR-token matching woke on unrelated objects, and prompt-only `Searched_Areas` allowed duplicate 5-minute spins. Committing to active `GOTO_SPOT` routes, switching `object_matches_command()` to strict AND token matching, upgrading `TopologicalFollower` with monotonic lookahead + `12 s` scan timeout + goal-distance stall watchdog, and enforcing deterministic `resolve_search_intent()` redirection achieved clean sequential `8/8` downstairs area search with zero duplicate loops.
11. **Pure-RL 6-Tile Stepped Arena, Common Termination, `STOP`/`TURN` Axis Scaling & Anti-Crab-Walk `MOVE_DIR`**: Hand-coded `apply_intent_guidance()` overrides masked RL loopholes, unnormalized `||cmd||²` penalized `vy` (`max 0.40 m/s`) **`4.5×` weaker** than `vx` (`max 0.85 m/s`) causing sideways `STOP` creep, and holonomic `v_proj` / `-v_ortho²` rewarded `vy = ±0.36 m/s` crab-walking on angled waypoints. Removing `apply_intent_guidance()`, training directly in Stage 2 MJX on the 6-tile stepped `scene_hlc_nav_arena.xml` with a common `-10.0` termination penalty, small shared two-sided narrow-space reward (`+0.60`), axis-normalized dual-scale `STOP`/`TURN` capture basins (`20/28/20/16/16%` mode split), and quadruped forward-and-turn `MOVE_DIR` (preserving sidestep corner dodging when blocked `< 0.48 m`) fixes all three natively in pure RL.
12. **Stairwell Wall Squeeze & `TURN ↔ MOVE_DIR` Ping-Pong on `north_stair`**: Recorded stair waypoints (`49–53`) drifted south (`y = 4.90–5.25`) inside the `y ∈ [4.40, 6.60]` stairwell, and the `30°` flat turn-exit threshold sent `MOVE_DIR(dx=0.89, dy=-0.45)` into the south wall (`min_ray = 0.30 m`). Centering nodes `49–53` on `y = 5.50` (`1.10 m` clearance on both sides) and adding tighter **`40°` enter / `12°` exit** stair-segment alignment hysteresis in `TopologicalFollower` aligns the robot squarely before climbing (`10/10` pytest).
13. **Walled Staircase Commitment, Short Obstacles & Border-Clipped Spheres**: Because only `~1.5%` of random spawns landed on walled 8-step stairs, the HLC hesitated at the foot of `north_stair` (`vx = -0.008, vw = +0.719`); adding `stair_f = aff_target[4]` commitment + a `1.5M` resume (`--long-stair-spawn-prob 0.25 --stair-spawn-prob 0.15`) unlocked clean climbs (`mode/climb_stairs_rew_s = +1.33 to +1.52`, `fell/1k = 0.00`). Meanwhile, `0.36–0.44 m` chairs, small cubes, and sheer loft ledges slipped under the old `0.42/0.45 m` elevation thresholds; lowering `elevation_map_cpp` jumps/drops to **`0.28 / 0.30 m`** (`6/6` GoogleTests) and `hlc_policy_cpp`'s `min_wall_z` to **`0.26 m`** caught all of them with `0` false stair obstacles, and adding a `touches_border` guard in `vision_yolo_cpp` fixed border-clipped sphere detection (`6/6` GoogleTests).
14. **Elevation-Aware Visual Approach, `LOST` Cooldown & Upstairs Clearance**: Even after climbing `north_stair`, `apartment_map.json` cut behind `obj_chair`/`obj_backpack`, and `VisualApproachTracker` looped ~10× driving straight into the sheer `0.36 m` north side ledge of `loft_deck` facing `green_sphere` (re-locking `20 ms` after every `LOST`). Rerouting upstairs nodes `56–75` through the wide western lane (`>= 0.70 m` clearance, squared west `loft_stair` entry at `y = -5.30`, `105` edges), tightening `dz_goal <= 0.25 m`, adding `should_route_via_map_to_target()` + a `10 s` `LOST` cooldown + `6 s` stall timeout, and pulling final `stop_dist` down to **`1.00 / 1.10 m`** delivered smooth zero-thrash end-to-end 2-story `find green sphere` completion.

---

## Project Roadmap & Status

Full 20-day roadmap is tracked in [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md).

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1 (Days 1–4)** | RTX 5060 MJX setup, Asymmetric Option-B Flat Env, Metric HeteroGNN, DR, Push Recovery, EMA Filter | Complete |
| **Phase 2 (Days 5–8)** | Stair Quilt + Two-Story Apartment, Dynamic Opset 17 ONNX Export, Headless LiDAR/Dijkstra Demo | Complete |
| **Phase 3 (Days 9–14)** | Pure C++17 ROS 2 Stack (`morpho_graph_cpp`, `mujoco_sim_cpp`, `elevation_map_cpp`, `rl_policy_cpp`), Stair Mastery, **`6/6` Trip Recovery**, Hold-to-Drive Viewer Teleop + `P` Trip Test | Complete |
| **Phase 4a (Perception)** | `50 Hz` Offscreen `head_cam` RGB, `vision_yolo_cpp` (`50 Hz` Color+Shape + async YOLOv8n), `lidar_cam_fusion_cpp` (3D Fusion + `/scene_objects` JSON + RViz2 Markers) | Complete |
| **Phase 4b-1 (Neural HLC)** | Goal-Free FiLM Neural HLC (`hlc_env.py`, `hlc_mjx_env.py`, `scene_hlc_nav_arena.xml`, `export_hlc_onnx.py`), RSL-RL-style per-reward logger (`34` metrics), `25 Hz` `/elevation_map/ego_grid`, passive-only `hlc_policy_cpp` (`0.063 ms/step`, `0 MB` VRAM); 4-stage `11.0M`-step chain complete (`hlc_stage2_nav_stairs`: `Best step_rew = +0.1129`, `coll/1k = 0.33`, `fell/1k = 0.00`, `aff_acc = 98.7%–99.0%`, `2.24e-07` GRU parity) | Complete |
| **Phase 4b-2 (LLM Control + Semantic Map)** | `llm_planner_py` (`map_recorder`, zero-object-label `apartment_map.json`, Dijkstra + `TopologicalFollower` w/ `dz_goal <= 0.25 m`, `VisualApproachTracker` `1.00 / 1.10 m`, elevation-aware stair handoff + `10 s` `LOST` cooldown, Ollama `qwen2.5:3b`, `llm_cli`, `resolve_search_intent` + typo guard, **`10/10` pytest**, full end-to-end 2-story `find green sphere` verified live) | Complete |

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
│   ├── demo_llm_search_10mb.mp4            # Git-friendly 10 MB 2.5x autonomous demo video (1280x720)
│   ├── system_architecture.svg             # End-to-end vector pipeline diagram
│   └── heterognn_architecture.svg          # Asymmetric Metric HeteroGNN diagram
└── morpho_v2/
    ├── assets/anybotics_anymal_c/          # ANYmal-C MJCFs, meshes & arenas
    │   ├── anymal_c_v2.xml                 # Robot MJCF + torso collision + lidar_site + head_cam
    │   ├── scene_v2.xml                    # Flat-ground training/eval scene
    │   ├── scene_stairs_v2.xml             # 18m x 18m 3x3 connected stair quilt
    │   ├── scene_stair_mastery.xml         # 18m x 18m 9-tile wall-to-wall stair benchmark quilt
    │   ├── scene_hlc_nav_arena.xml         # 48m x 32m 6-tile stepped HLC navigation arena
    │   ├── scene_hlc_narrow_arena.xml      # Earlier 24m x 16m single-room narrow-opening arena
    │   └── demo_apartment.xml              # 24m x 16m 2-story apartment (offwidth=640x480)
    ├── maps/
    │   └── apartment_map.json              # Recorded zero-object-label semantic topological map (84 nodes, 105 edges, 15 areas)
    ├── exported/
    │   ├── policy.onnx                     # Dynamic-graph Opset 17 Metric HeteroGNN (291.9 KB)
    │   ├── policy_meta.json                # Action scaling, scan config, nominal pose & graph spec
    │   ├── high_level_hlc.onnx             # Goal-Free FiLM Neural HLC Opset 17 (1.15 MB)
    │   ├── high_level_hlc_meta.json        # HLC tensor shapes, bounds, intent & affordance schema
    │   └── yolov8n.onnx                    # Pre-exported YOLOv8n weights for C++ ORT (downloaded)
    ├── rl/
    │   ├── robot_graph.py                  # Metric StaticGraphSpec extractor + synthetic Hexapod (J=18)
    │   ├── networks.py                     # AsymmetricHeteroGNNActorCritic & zero-loss Phase 1->2 transfer
    │   ├── env_anymal.py                   # Pure-RL MJX env (ROSpug cmds, DR, pushes, trip recovery)
    │   ├── terrain_arena.py                # Analytic height queries, 9x7 scan & stratified spawn banks
    │   ├── ppo.py                          # Vectorized Asymmetric PPO trainer & checkpoint manager
    │   ├── hlc_env.py                      # Stage 1 2.5D JAX surrogate (64 maps, 33x33x3 ego, 36 rays)
    │   ├── hlc_mjx_env.py                  # Stage 2 closed-loop MJX env over frozen stair_recovery_gnn
    │   ├── hlc_networks.py                 # Dual-Stream SpatialCNN + wrap 1D-Conv + FiLM + GRU-128
    │   ├── hlc_ppo.py                      # Pure-JAX Recurrent BPTT PPO + affordance BCE trainer
    │   └── tb_logger.py                    # Multi-group TensorBoard diagnostic logger
    ├── scripts/
    │   ├── build_stair_benchmark_arena.py  # Generates scene_stair_mastery.xml (9-tile quilt)
    │   ├── build_hlc_nav_arena.py          # Generates scene_hlc_nav_arena.xml (6-tile stepped arena)
    │   ├── test_env_anymal.py              # Flat env contract, standing & 2048-env throughput check
    │   ├── test_gnn.py                     # Metric GNN invariance & 12->18 DOF zero-shot shape tests
    │   ├── test_day5_arena.py              # Stair quilt mj_ray parity, warm-start & Hexapod check
    │   ├── test_hlc_stage1.py              # Stage 1 surrogate throughput, GRU BPTT parity & mini-PPO
    │   ├── test_hlc_stage2.py              # Stage 2 MJX rollout, PPO & strict FP32 ONNX parity check
    │   ├── train_flat.py                   # Phase 1 flat locomotion training (MLP or Metric HeteroGNN)
    │   ├── train_stairs.py                 # Phase 2/3 training (--stair-mastery, --trip-recovery)
    │   ├── train_hlc_stage1.py             # Stage 1 HLC training & straightness polish (--reset-std)
    │   ├── train_hlc_stage2.py             # Stage 2 closed-loop MJX HLC fine-tuning
    │   ├── eval_policy.py                  # Interactive viewer evaluation & push-recovery testing
    │   ├── viz_lidar_arena.py              # Interactive LiDAR ray & 9x7 heightscan visualizer
    │   ├── export_onnx.py                  # Pure onnx.helper Opset 17 exporter (LLC HeteroGNN)
    │   ├── export_hlc_onnx.py              # Pure onnx.helper Opset 17 exporter (HLC FiLM + GRU-128)
    │   ├── record_demo_session.py          # Live ROS 2 mission recorder (/odom, cam, ego_grid, LLM)
    │   ├── render_demo_video.py            # Offline 1080p multi-panel MuJoCo + PIL + ffmpeg compositor
    │   └── demo_stairs_avoidance.py        # Standalone Python ONNX + LiDAR + Dijkstra demo
    └── ros2_ws/src/                        # ROS 2 Jazzy workspace (7 C++17 + 1 Python package)
        ├── morpho_graph_cpp/               # MJCF kinematic graph library + ActorInputBuffers
        ├── mujoco_sim_cpp/                 # 500 Hz MuJoCo sim, 15 Hz LiDAR, 50 Hz RGB cam, teleop HUD
        ├── elevation_map_cpp/              # Median-downsampled rolling map, cliff guard & ego_grid
        ├── rl_policy_cpp/                  # 50 Hz CPU ORT policy + teleop_stairs.launch.py / .rviz
        ├── hlc_policy_cpp/                 # 10 Hz CPU ORT HLC + passive safety filter + debug markers
        ├── vision_yolo_cpp/                # 50 Hz color+shape segmenter + async CPU YOLOv8n
        ├── lidar_cam_fusion_cpp/           # 3D LiDAR->RGB fusion (/detections_3d, /scene_objects)
        └── llm_planner_py/                 # Ollama qwen2.5:3b planner, map_recorder & llm_cli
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

# 6. Phase 4b-1: Train Pure-RL Goal-Free FiLM Neural HLC directly in Stage 2 MJX (6-tile stepped arena)
python -m morpho_v2.scripts.train_hlc_stage2 \
  --xml morpho_v2/assets/anybotics_anymal_c/scene_hlc_nav_arena.xml \
  --checkpoint-dir morpho_v2/checkpoints/hlc_stage2_nav \
  --total-steps 4500000 --num-envs 512 --episode-length 600 --rollout-steps 24 \
  --lr 4e-4 --lr-end 4e-5 --ent-coef 0.0015 \
  --long-stair-spawn-prob 0.0 --stair-spawn-prob 0.0

# 6b. Anti-crab-walk & zero-creep STOP/TURN resume polish
python -m morpho_v2.scripts.train_hlc_stage2 \
  --xml morpho_v2/assets/anybotics_anymal_c/scene_hlc_nav_arena.xml \
  --resume morpho_v2/checkpoints/hlc_stage2_nav_polish/best.pkl \
  --checkpoint-dir morpho_v2/checkpoints/hlc_stage2_nav_straight \
  --total-steps 2000000 --num-envs 512 --episode-length 600 --rollout-steps 24 \
  --lr 2e-4 --lr-end 2e-5 --ent-coef 0.001 --reset-std -1.1 \
  --long-stair-spawn-prob 0.0 --stair-spawn-prob 0.0

# 6c. Walled 8-step staircase commitment resume polish (active exported ONNX)
python -m morpho_v2.scripts.train_hlc_stage2 \
  --xml morpho_v2/assets/anybotics_anymal_c/scene_hlc_nav_arena.xml \
  --resume morpho_v2/checkpoints/hlc_stage2_nav_straight/best.pkl \
  --checkpoint-dir morpho_v2/checkpoints/hlc_stage2_nav_stairs \
  --total-steps 1500000 --num-envs 512 --episode-length 600 --rollout-steps 24 \
  --lr 1.5e-4 --lr-end 2e-5 --ent-coef 0.001 \
  --long-stair-spawn-prob 0.25 --stair-spawn-prob 0.15

python -m morpho_v2.scripts.export_hlc_onnx \
  --checkpoint morpho_v2/checkpoints/hlc_stage2_nav_stairs/best.pkl \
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

# 2. Build & run tests across all 8 ROS 2 packages
deactivate 2>/dev/null || true
cd morpho_v2/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
colcon test --event-handlers console_direct+

# 3a. Launch full stack with manual viewer teleop
source install/setup.bash
ros2 launch rl_policy_cpp teleop_stairs.launch.py start_x:=2.2 start_y:=0.0

# 3b. Launch full autonomous stack with Neural HLC (EXPLORE mode)
ros2 launch rl_policy_cpp teleop_stairs.launch.py \
  start_x:=-8.0 start_y:=0.0 \
  use_hlc:=true hlc_mode:=EXPLORE enable_viewer_teleop:=false

# 3c. Launch full autonomous LLM + Semantic Topological Map stack (Terminal 1)
ros2 launch rl_policy_cpp teleop_stairs.launch.py \
  start_x:=-8.0 start_y:=0.0 \
  use_hlc:=true use_llm:=true enable_viewer_teleop:=false

# 3d. Terminal 2: Interactive LLM CLI (or record a new map with map_recorder)
source morpho_v2/ros2_ws/install/setup.bash
ros2 run llm_planner_py llm_cli
# ros2 run llm_planner_py map_recorder
```

Useful launch toggles: `use_viewer:=false`, `enable_viewer_teleop:=false`, `enable_camera:=false`, `camera_rate_hz:=50.0`, `use_yolo:=false`, `use_fusion:=false`, `use_hlc:=true`, `hlc_mode:=STOP|MOVE_DIR|TURN|CLIMB_STAIRS|EXPLORE`, `use_llm:=true`, `llm_model:=qwen2.5:3b`, `map_path:=/path/to/map.json`, `use_rviz:=false`.

Inspect live topics & send LLM-style intents in a second terminal:

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic echo /scene_objects --full-length
ros2 topic echo /hlc/affordances --full-length
ros2 topic pub --once /hlc/intent std_msgs/msg/String '{data: "{\"mode\":\"MOVE_DIR\",\"dx\":1.0,\"dy\":0.0,\"speed\":0.85}"}'
ros2 topic pub --once /hlc/intent std_msgs/msg/String '{data: "CLIMB_STAIRS"}'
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

Source files, MJCF arenas, recorded semantic map (`morpho_v2/maps/apartment_map.json`), compressed demo video (`docs/demo_llm_search_10mb.mp4`), exported policy artifacts (`morpho_v2/exported/policy.onnx`, `policy_meta.json`, `high_level_hlc.onnx`, `high_level_hlc_meta.json`), and documentation are tracked in Git. Full-resolution renders (`docs/demo_llm_search_2p5x.mp4`), raw demo captures (`morpho_v2/demo_captures/`), training checkpoints (`*.pkl`, `morpho_v2/checkpoints/`), TensorBoard logs (`runs/`), `.venv/`, and ROS 2 `build/` / `install/` / `log/` outputs are gitignored.

---

## License

See [LICENSE](./LICENSE).

---

*Research project by Chaitanya Parate — MIT World Peace University, Pune.*
