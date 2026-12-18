# Relational Bias for Morphological Generalization (`morpho_v2`)

> **Morphology-agnostic Pure-RL locomotion, 3D LiDAR stair climbing, dynamic-graph CPU ONNX deployment (`0.107 ms/step`), and autonomous multi-floor obstacle navigation on ANYmal-C (`J=12`) with verified zero-shot inference parity on an `18-DOF` Hexapod (`J=18`).**

Trained end-to-end on a single **RTX 5060 (8 GB VRAM)** at up to **`2.16M` physics steps/sec** in **MuJoCo MJX + JAX/Flax**, and deployed on CPU via a pure **`onnx.helper` Opset 17** dynamic graph (`291.9 KB`, **0 MB VRAM**) alongside a 10 Hz `mj_multiRay` 3D LiDAR rolling elevation mapper and Dijkstra traversability navigator.

---

## Table of Contents

- [Highlights & Verified Benchmarks](#highlights--verified-benchmarks)
- [System Architecture](#system-architecture)
  - [End-to-End Pipeline (Training → ONNX → Live / ROS 2 C++)](#end-to-end-pipeline-training--onnx--live--ros-2-c)
  - [Asymmetric Metric HeteroGNN Actor-Critic](#asymmetric-metric-heterognn-actor-critic)
- [How It Works](#how-it-works)
  - [1. Metric Kinematic Graph (`robot_graph.py`)](#1-metric-kinematic-graph-robot_graphpy)
  - [2. Pure-RL Asymmetric MJX Environment (`env_anymal.py`)](#2-pure-rl-asymmetric-mjx-environment-env_anymalpy)
  - [3. Box-Stair Quilt & Two-Story Apartment (`terrain_arena.py`)](#3-box-stair-quilt--two-story-apartment-terrain_arenapy)
  - [4. Asymmetric PPO & TensorBoard Logging (`ppo.py`, `tb_logger.py`)](#4-asymmetric-ppo--tensorboard-logging-ppopy-tb_loggerpy)
  - [5. Pure-ONNX Dynamic-Graph Exporter (`export_onnx.py`)](#5-pure-onnx-dynamic-graph-exporter-export_onnxpy)
  - [6. Live 3D LiDAR Mapping & Navigation (`demo_stairs_avoidance.py`)](#6-live-3d-lidar-mapping--navigation-demo_stairs_avoidancepy)
- [Observation, Action & Reward Specification](#observation-action--reward-specification)
- [Key Engineering Lessons Resolved](#key-engineering-lessons-resolved)
- [Project Roadmap & Status](#project-roadmap--status)
- [Hardware & Software Environment](#hardware--software-environment)
- [Repository Structure](#repository-structure)
- [Quickstart & CLI Reference](#quickstart--cli-reference)
- [Git Tracking Policy](#git-tracking-policy)
- [License](#license)

---

## Highlights & Verified Benchmarks

| Benchmark / Milestone | Measured Result |
|---|---|
| **MJX GPU Physics Throughput** (`2,048` parallel envs) | `2,157,944` raw physics steps/sec (`137k` policy steps/s flat; `6,285` SPS inside full `125`-geom apartment) |
| **Dynamic ONNX Model (`policy.onnx`)** | `291.9 KB`, Opset 17, dynamic joint (`J`) and node (`N = 1 + J`) axes |
| **CPU ONNX Runtime Inference Latency** | `0.107 ms/step` (`9,336 Hz` on CPU — `0 MB` GPU VRAM) |
| **Flax ↔ ONNX Numerical Parity (ANYmal-C, `J=12`)** | `1.48e-06` max absolute difference (`< 1e-5`) |
| **Zero-Shot Morphology Parity (Hexapod, `J=18`)** | `2.36e-06` max absolute difference (`< 1e-5`, same weights, zero re-export) |
| **Dual-Resolution 3D LiDAR `9×7` Heightscan Accuracy** | `0.004 m` (`4 mm`) mean error vs. ground truth on `14 cm` stairs (`0.05 m` fine grid) |
| **Autonomous Two-Story Apartment Missions (`24 m × 16 m`)** | **3/3 routes pass with `0` falls**: Main→Backpack (`31.6 s`), Main→Loft Plant (`34.2 s`), North Mid-Landing→Chair (`35.8 s`) |

---

## System Architecture

### End-to-End Pipeline (Training → ONNX → Live / ROS 2 C++)

```mermaid
flowchart TD
    subgraph Train["Phase A: Pure-RL GPU Training (MuJoCo MJX + JAX/Flax)"]
        MJCF["ANYmal-C MJCF (anymal_c_v2.xml)\n44.97 kg, kp=100 position actuators @ 500 Hz\nlidar_site + head_cam + base_collision"]
        ARENA["Stair Quilt & Two-Story Apartment\n3x3 Quilt (18x18 m) & Apartment (24x16 m)\nNoisy 9x7 Scan + Crash & Stumble Shaping"]
        PPO["Asymmetric PPO (2,048 Envs @ 50 Hz)\nCritic Welford RMS | Identity Actor RMS\nTruncation-Aware GAE"]
        EXPORT["Pure onnx.helper Exporter (Opset 17)\nDynamic J & N Axes -> policy.onnx (291.9 KB)"]

        MJCF --> ARENA
        ARENA --> PPO
        PPO --> EXPORT
    end

    subgraph Deploy["Phase B: Live CPU Demo & ROS 2 Jazzy C++ Stack"]
        SIM["MuJoCo C / C++ Physics (500 Hz)\n16x120 3D LiDAR (+15 to -65 deg, group=0)\nOnboard head_cam RGB (Phase 4)"]
        MAP["Dual-Res RollingElevationMap (10 Hz)\n105x105 @ 0.05 m (Actor 9x7 Scan)\n35x35 @ 0.15 m (BFS Traversability)"]
        NAV["TraversabilityNavigator\n8-Connected Inflated Dijkstra\nPre-Stair Alignment & Centerline Climb"]
        ORT["CPU ONNX Runtime @ 50 Hz\n0.107 ms/step, 0 MB VRAM\naction_filter_alpha = 0.6 EMA"]

        SIM -->|"Proprioception + Joint State"| ORT
        SIM -->|"3D LiDAR Ray Hits (group=0)"| MAP
        MAP -->|"9x7 Scan (63-D)"| ORT
        MAP -->|"FLAT / STAIR / OBSTACLE Grid"| NAV
        NAV -->|"cmd_vel (vx*, vy*, wz*)"| ORT
        ORT -->|"q_nom + 0.5 * action @ 50 Hz"| SIM
    end

    EXPORT -->|"policy.onnx + policy_meta.json"| ORT
```

### Asymmetric Metric HeteroGNN Actor-Critic

```mermaid
flowchart LR
    subgraph Actor["Actor Network (Exported to policy.onnx - 72,700 Params)"]
        H_BASE["h_base (21-D)\n3x [g_b(3), w_b*0.25(3)] + cmd(3)"]
        H_TERR["h_terrain (63-D)\n9x7 Yaw-Aligned Heightscan"]
        H_JOINTS["h_joints (J x 30-D)\n3x [q_off, q_dot*0.05, a_prev] (9-D)\n+ Metric URDF Static (12-D)\n+ Global Context (9-D)"]

        ENC_B["base_encoder\nDense(21->64) -> ELU -> Dense(64->64) -> ELU"]
        ENC_T["terrain_encoder\nDense(63->64) -> ELU -> Dense(64->64, 0-init)"]
        ENC_J["Shared joint_encoder\nDense(30->64) -> ELU -> Dense(64->64) -> ELU"]

        ROOT["Root Node (1 x 64) = b_emb + t_emb\nConcat Joint Nodes -> X (N x 64)"]
        GAT["2 x EdgeGraphAttentionLayer\nPre-LN LayerNorm(eps=1e-6), 4 Heads (d=16)\n6-D Metric edge_bias + adj_mask + FFN"]
        FNORM["final_norm (LayerNorm) + Slice Joints [1:]"]
        HEAD["Shared action_head (64 -> 32 -> ELU -> 1)\n+ 3-Role role_log_std [HAA, HFE, KFE]"]
        ACT["action_mean (J,) -> ctrl = q_nom + 0.5 * a"]

        H_BASE --> ENC_B
        H_TERR --> ENC_T
        H_JOINTS --> ENC_J
        ENC_B --> ROOT
        ENC_T --> ROOT
        ENC_J --> ROOT
        ROOT --> GAT
        GAT --> FNORM
        FNORM --> HEAD
        HEAD --> ACT
    end

    subgraph Critic["Privileged Critic (Training Only - 166,401 Params)"]
        C_OBS["critic_obs (263-D)\nactor_obs (192-D) + [v_b(3), z_rel-0.53(1), 4x contact(4)]\n+ Clean 63-D Ground-Truth Scan"]
        C_MLP["Critic MLP (256 -> 256 -> 128 -> 1)"]
        VAL["Scalar Value V(s)"]

        C_OBS --> C_MLP
        C_MLP --> VAL
    end
```

---

## How It Works

### 1. Metric Kinematic Graph (`robot_graph.py`)

[robot_graph.py](file:///wpf/Programming/Python/Deep_Learning/Relational_Bias_for_Morphological_Generalization/morpho_v2/rl/robot_graph.py) builds a hashable `StaticGraphSpec` directly from a MuJoCo `MjModel` using **true physical units** (meters, radians, kg/10, N·m/100) with **no per-URDF z-scoring**, ensuring identical physical signals generalize across different legged robots:

- **Nodes (`N = 1 + J`)**: Node `0` represents the base/torso (plus local terrain context), and nodes `1..J` represent all controllable joints (`J = 12` for ANYmal-C, `J = 18` for `make_synthetic_hexapod_graph()`).
- **Per-joint static features (`J × 12`)**: joint anchor offset in body frame (`3-D`), joint axis unit vector (`3-D`), nominal angle `q_nom`, role encoding (`HAA`, `HFE`, `KFE`), distal body mass (`kg/10`), and actuator torque/gain scale.
- **Adjacency (`adj_mask`, `N × N`) & Edge features (`edge_attr`, `N × N × 6`)**: sparse parent–child kinematic links, root–hip hub connections, and self-loops carrying relative 3D spatial offsets and topological edge descriptors.

### 2. Pure-RL Asymmetric MJX Environment (`env_anymal.py`)

[env_anymal.py](file:///wpf/Programming/Python/Deep_Learning/Relational_Bias_for_Morphological_Generalization/morpho_v2/rl/env_anymal.py) replaces oscillator/CPG scaffolding with **pure RL** targeting native MuJoCo `<position>` actuators (`kp = 100` in [anymal_c_v2.xml](file:///wpf/Programming/Python/Deep_Learning/Relational_Bias_for_Morphological_Generalization/morpho_v2/assets/anybotics_anymal_c/anymal_c_v2.xml)):

- **Rates & smoothing**: `500 Hz` MJX physics (`dt = 0.002 s`), `decimation = 10` (`50 Hz` policy), `action_clip = 2.5`, 1st-order EMA low-pass filter (`action_filter_alpha = 0.6`), `ctrl = q_nom + 0.5 * filtered_action`.
- **Asymmetric Option-B observability**: The **Actor** receives only deployable sensors (no `lin_vel_b`, using a 3-frame proprioceptive history + velocity command + noisy `9×7` elevation scan). The **Critic** receives privileged `lin_vel_b`, `base_height_rel - 0.53`, 4 foot contact flags, and the noiseless heightscan.
- **Domain randomization & disturbances**: Per-episode randomization of ground/foot friction `[0.4, 1.4]`, link mass & inertia `[0.85, 1.15]`, actuator `kp` `[0.85, 1.15]`, sensor noise (`obs_noise_scale = 1.0`), LiDAR drift/jitter/dropout (`z_bias ±0.03 m`, `xy_jitter ±0.03 m`, `8%` dropout), and periodic XY/yaw velocity shoves (`±0.6 m/s`, `±0.3 rad/s`).
- **Crash & fall termination**:
  - **Fall / tilt**: `base_height_rel < min_base_height` or `g_b[2] > -0.5` (`> 60°` tilt).
  - **3D Obstacle/wall crash (`terminate_on_crash = True`)**: `_check_blocker_crash()` projects 5 torso bumper probes (`center`, `±0.34 m X`, `±0.20 m Y` with `0.08 m` margin) and all 4 foot spheres (`0.04 m` margin) against all `wall_*`, `obs_*`, and `obj_*` 3D AABBs.

### 3. Box-Stair Quilt & Two-Story Apartment (`terrain_arena.py`)

[terrain_arena.py](file:///wpf/Programming/Python/Deep_Learning/Relational_Bias_for_Morphological_Generalization/morpho_v2/rl/terrain_arena.py) provides fast vectorized JAX height/footprint queries shared across two terrains:

1. **Connected `3×3` Stair Quilt (`scene_stairs_v2.xml`)** — `18 m × 18 m` walled arena with 7 spawn curriculum levels (`0–16 cm` upright pyramids and `12–16 cm` inverted craters).
2. **Large Two-Story Apartment (`demo_apartment.xml`)** — `24 m × 16 m` (`x ∈ [-10, 14], y ∈ [-8, 8]`, `125` geoms, `33` blockers) with every structural geom in `group="0"` and **6 distinct stair types** spread across both floors:
   - **Type A**: 4-tier concentric stepped pyramid (`(-4.0, 4.4)`, `12 cm` steps)
   - **Type B**: 3-step inverted pyramid pit (`(-7.0, -4.6)`, `0.36 → 0.00 m`)
   - **Type C**: Up-and-down overpass bridge (`y = -5.4, x ∈ [-2.0, 2.2]`, `0.56 m` deck)
   - **Type D**: Main wide 8-step `14 cm` staircase (`x ∈ [4.0, 6.4], y ∈ [-1.4, 1.4]`, rising `0 → 1.12 m`)
   - **Type E**: North mid-landing 8-step staircase (`x ∈ [3.4, 6.4], y ∈ [4.4, 6.6]`, 4 steps → landing → 4 steps)
   - **Type F**: Upstairs elevated loft steps (`x ∈ [10.4, 13.8], y ∈ [-7.4, -3.2]`, `1.12 → 1.48 m`)
   - **Dynamic spawn parser (`build_arena_from_mj_model`)**: Precomputes `2,235` obstacle-free spawn cells (with 9-point `0.45 m` footprint leveling checks) and stratifies each episode reset (`35%` on/approaching the `106` 8-step staircase cells with stair-aligned `±35°` headings, `35%` across all `1,092` stair-zone cells, `30%` on open floors/corridors).

### 4. Asymmetric PPO & TensorBoard Logging (`ppo.py`, `tb_logger.py`)

- [ppo.py](file:///wpf/Programming/Python/Deep_Learning/Relational_Bias_for_Morphological_Generalization/morpho_v2/rl/ppo.py): Pure-JAX vectorized rollout (`2,048` envs × `24` steps = `49,152` transitions/update), truncation-aware GAE (bootstrapping time-limit truncations with `terminal_critic_obs` while masking true falls/crashes), zero-loss Phase 1 → Phase 2 checkpoint weight transfer (`transfer_flat_params_to_terrain` zero-initializes `terrain_encoder`'s output layer so flat walking starts undisturbed), and a `fall_per_1k < 5.0` safety gate for `best.pkl`.
- [tb_logger.py](file:///wpf/Programming/Python/Deep_Learning/Relational_Bias_for_Morphological_Generalization/morpho_v2/rl/tb_logger.py): Logs per-component rewards (`01_reward/*`), pose/Euler/gravity (`02_base_pose/*`), velocity tracking errors (`03_velocity/*`), per-joint & role-grouped angles/torques/actions (`04_*`), per-leg air-time/clearance/slip/stumble rate (`05_feet_gait/*`), and PPO/termination/crash diagnostics (`06_ppo/*`).

### 5. Pure-ONNX Dynamic-Graph Exporter (`export_onnx.py`)

[export_onnx.py](file:///wpf/Programming/Python/Deep_Learning/Relational_Bias_for_Morphological_Generalization/morpho_v2/scripts/export_onnx.py) constructs an **Opset 17** computational graph directly with `onnx.helper` (zero PyTorch or external converter dependency):

- **Inputs**: `h_base [21]`, `h_terrain [63]`, `h_joints ["J", 30]`, `adj_mask ["N", "N"]`, `edge_attr ["N", "N", 6]`
- **Output**: `action_mean ["J"]`
- Saves `morpho_v2/exported/policy.onnx` and `morpho_v2/exported/policy_meta.json`, then asserts `< 1e-5` parity against Flax `act_for_graph` across both ANYmal-C (`J=12`) and the synthetic Hexapod (`J=18`) before benchmarking 500 CPU ORT calls.

### 6. Live 3D LiDAR Mapping & Navigation (`demo_stairs_avoidance.py`)

[demo_stairs_avoidance.py](file:///wpf/Programming/Python/Deep_Learning/Relational_Bias_for_Morphological_Generalization/morpho_v2/scripts/demo_stairs_avoidance.py) runs the full closed-loop deployment pipeline on CPU `onnxruntime`:

- **10 Hz Simulated 3D LiDAR**: `16 × 120 = 1,920` rays (`+15°` to `-65°` vertical FOV, `360°` azimuth) via `mujoco.mj_multiRay` with `geomgroup = [1, 0, 0, 0, 0, 0]`, completely ignoring ANYmal-C's own body and legs.
- **Dual-resolution `RollingElevationMap`**:
  - Accumulates sweep maxima on a rolling **`105 × 105` `0.05 m` (`5 cm`) fine grid** (6 cells per `30 cm` tread) so `extract_heightscan_63()` samples crisp step edges (`4 mm` mean error vs. ground truth).
  - Block-max downsamples (`3 × 3`) to a **`35 × 35` `0.15 m` coarse grid** and runs flood-fill reachability BFS (`|Δz_step| ≤ 0.22 m`) from the robot's current support height to classify cells into `FLAT (0)`, `STAIR (1)`, and unreachable high `OBSTACLE (2)`.
- **`TraversabilityNavigator`**:
  - Runs 8-connected Dijkstra over the obstacle-inflated (`0.30 m` hard, `0.45 m` soft) `35 × 35` cost grid with `CELL_STAIR` cost `3.0`, preferring open corridors over diagonal stair shortcuts while ascending stairs whenever needed.
  - Executes pre-stair heading alignment before stepping onto `main_stair` or `north_stair`, followed by steady `0.65 m/s` centerline climbing with gentle lateral/yaw hold.
- **MuJoCo Viewer Overlays**: **RED** = obstacles, **ORANGE** = detected stair risers, **GREEN** = active upstairs goal beacon, **YELLOW** = Dijkstra steering vector.

---

## Observation, Action & Reward Specification

### Observation & Action Dimensions (ANYmal-C, `enable_terrain=True`)

| Stream | Dim | Contents |
|---|---|---|
| **Proprioceptive Frame (×3 history)** | `42 × 3 = 126` | Body gravity `g_b (3)`, angular vel `ω_b * 0.25 (3)`, `q - q_nom (12)`, `q_dot * 0.05 (12)`, `last_action (12)` |
| **Velocity Command** | `3` | `[vx*, vy*, wz*]` (omni-directional + turning + stand commands) |
| **Elevation Heightscan** | `63` | Yaw-aligned `9×7` grid (`x ∈ [-0.45, +0.75] m`, `y ∈ [-0.45, +0.45] m`, `0.15 m` spacing): `clip((base_z - z_terrain) - 0.53, -1, 1)` |
| **Total Actor Input** | **`192`** | Routed to GNN nodes (`21-D` base, `63-D` terrain, `J × 30-D` joints) |
| **Critic Privileged Extras** | `+71` | `lin_vel_b (3)`, `base_height_rel - 0.53 (1)`, `foot_contact (4)`, noiseless `63-D` heightscan → **`263-D` total Critic input** |
| **Action Output (`50 Hz`)** | **`12`** | Clipped `[-2.5, 2.5]`, EMA smoothed (`α = 0.6`), `ctrl = q_nom + 0.5 * action` |

### Key Stair & Locomotion Reward Shaping (`train_stairs.py`)

| Term | Weight | Purpose |
|---|---|---|
| Linear / angular velocity tracking | `+3.5` / `+1.2` | `exp(-err² / 0.25)` command following |
| Directional alignment & anti-drift | `+2.0` / `-2.5` | Rewards progress strictly along `cmd_dir`; penalizes orthogonal `X ↔ Y` drift |
| Per-leg air-time & clearance (`0.23 m` target) | `+1.5` / `+1.8` per leg | Asynchronous leg stepping (symmetric trot penalty disabled on stairs) + `6 cm` extra toe clearance above `14 cm` risers |
| Foot-stumble penalty (`w_stumble`) | `-0.8` | Penalizes foot-sphere contacts with vertical riser faces (`|nz| < 0.5`, `dist < 0.005`) |
| Position-stuck penalty (`stuck_dist_thresh = 0.35 m`) | `-3.0` | Prevents low-speed stalling or bouncing at stair risers |
| Roll / slope-scaled pitch & height | `-1.5` (`pitch_orient_scale = 0.30`), `-8.0` | Keeps roll flat while allowing natural `~25°` torso pitch when climbing stairs |
| Smoothness (`action_rate`, `smooth2`, `dof_acc/vel`) | `-0.05`, `-0.02`, `-4e-7`, `-5e-4` | Clean joint trajectories compatible with real actuator bandwidth |

---

## Key Engineering Lessons Resolved

1. **IEEE-754 Float32 Stair Seam Cracks**: Side-by-side `0.30 m` stair boxes at `x = 4.60` evaluated `|4.60 - 4.45| = 0.15000010 > 0.15`, creating phantom `-31 cm` pits between consecutive steps. Adding `+ 1.0e-4` (`0.1 mm`) box tolerance in `query_terrain_height` completely eliminated heightscan cracks.
2. **LiDAR Grid Resolution vs. Tread Width**: `0.15 m` grid cells (`50%` of a `30 cm` tread) smeared vertical risers onto adjacent treads (`0.136 m` scan error). Upgrading `RollingElevationMap` to a `0.05 m` (`5 cm`) fine accumulation grid cut stair scan error to **`0.004 m`**.
3. **Stumble Penalty vs. Forward Drive**: Over-penalizing riser touches (`w_stumble = -3.0`) caused cautious `0.15 m/s` tiptoeing. Pairing a gentler `-0.8` stumble signal with `w_track_lin_vel = 3.5`, `stuck_dist_thresh = 0.35 m`, and `35%` 8-step stair spawning cut full 8-step climb time from `21.3 s` down to **`~7.1 s`**.
4. **Corridor vs. Stair Routing**: Setting `CELL_STAIR` Dijkstra cost too low (`1.15`) made the planner cut diagonally across decorative pyramids; raising it to `3.0` with pre-stair yaw alignment routes cleanly along flat hallways before climbing staircases squarely.

---

## Project Roadmap & Status

Full 20-day roadmap is tracked in [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md).

| Phase | Scope | Status |
|---|---|---|
| **Phase 1 (Days 1–4)** | RTX 5060 MJX setup, Asymmetric Option-B Flat Env, Metric HeteroGNN, DR, Push Recovery, EMA Action Filter | ✅ Complete |
| **Phase 2 (Days 5–8)** | 3×3 Stair Quilt + Two-Story Apartment, Stratified Stair/Crash/Stumble Training, Dynamic Opset 17 ONNX Export, Live `0.05 m` LiDAR Avoidance Demo | ✅ Complete |
| **Phase 3 (Days 9–14)** | Hand-Typed ROS 2 Jazzy C++ Stack (`morpho_graph_cpp`, `mujoco_sim_cpp` @ 500 Hz + 10 Hz `mj_multiRay`, `elevation_map_cpp`, `rl_policy_cpp` CPU ORT, Teleop Stair Climbing) | ⏳ Next (Day 9) |
| **Phase 4 (Days 15–20)** | Onboard `head_cam` GL Thread, YOLOv8 + LiDAR 3D Projection Fusion, `nav_controller_cpp`, Ollama `qwen2.5:3b` Autonomous Goal Navigation | ⏳ Planned |

---

## Hardware & Software Environment

| Component | Version / Spec |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5060 Laptop (8 GB VRAM, Blackwell `sm_120`) |
| **OS & Python** | Ubuntu 24.04 · Python `3.12.3` (`.venv`) |
| **Physics & ML** | MuJoCo `4.1.0` + MJX · JAX `0.12.1` + Flax + Optax |
| **ONNX Deployment** | `onnx 1.23.2` · `onnxruntime 1.32.0` (CPU Execution Provider) |
| **ROS 2 & LLM Stack** | ROS 2 Jazzy · Ollama `qwen2.5:3b` (`~1.9 GB`) |

---

## Repository Structure

```text
Relational_Bias_for_Morphological_Generalization/
├── IMPLEMENTATION_PLAN.md                  # 20-day technical architecture & milestone plan
├── README.md
└── morpho_v2/
    ├── assets/anybotics_anymal_c/          # ANYmal-C MJCFs, meshes & arenas
    │   ├── anymal_c_v2.xml                 # Robot MJCF + torso collision + lidar_site + head_cam
    │   ├── scene_v2.xml                    # Flat-ground training/eval scene
    │   ├── scene_stairs_v2.xml             # 18m x 18m 3x3 connected stair quilt
    │   └── demo_apartment.xml              # 24m x 16m 2-story apartment (6 stair types + obstacles)
    ├── exported/
    │   ├── policy.onnx                     # Dynamic-graph Opset 17 Metric HeteroGNN (291.9 KB)
    │   └── policy_meta.json                # Action scaling, scan config, nominal pose & graph spec
    ├── rl/
    │   ├── robot_graph.py                  # Metric StaticGraphSpec extractor + synthetic Hexapod (J=18)
    │   ├── networks.py                     # AsymmetricHeteroGNNActorCritic & zero-loss Phase 1->2 transfer
    │   ├── env_anymal.py                   # Pure-RL MJX environment (DR, pushes, crash, stumble)
    │   ├── terrain_arena.py                # Analytic height queries, 9x7 scan & stratified spawn banks
    │   ├── ppo.py                          # Vectorized Asymmetric PPO trainer & checkpoint manager
    │   └── tb_logger.py                    # Multi-group TensorBoard diagnostic logger
    ├── scripts/
    │   ├── test_env_anymal.py              # Flat env contract, standing & 2048-env throughput check
    │   ├── test_gnn.py                     # Metric GNN invariance & 12->18 DOF zero-shot shape tests
    │   ├── test_day5_arena.py              # Stair quilt mj_ray parity, warm-start & Hexapod check
    │   ├── train_flat.py                   # Phase 1 flat locomotion training (MLP or Metric HeteroGNN)
    │   ├── train_stairs.py                 # Phase 2 stair quilt & apartment training (--xml, --resume)
    │   ├── eval_policy.py                  # Interactive viewer evaluation & push-recovery testing
    │   ├── viz_lidar_arena.py              # Interactive LiDAR ray & 9x7 heightscan visualizer
    │   ├── export_onnx.py                  # Pure onnx.helper Opset 17 exporter + CPU parity benchmark
    │   └── demo_stairs_avoidance.py        # Live 2-story apartment ONNX + LiDAR + Dijkstra demo
    └── ros2_ws/src/                        # Phase 3-4 hand-typed ROS 2 Jazzy C++ workspace
```

---

## Quickstart & CLI Reference

Activate the virtual environment first:

```bash
source .venv/bin/activate
```

### 1. Run Verification Checks

```bash
python -m morpho_v2.scripts.test_env_anymal
python -m morpho_v2.scripts.test_gnn
python -m morpho_v2.scripts.test_day5_arena
```

### 2. Inspect the Two-Story Apartment Scene

```bash
python -m mujoco.viewer --mjcf=morpho_v2/assets/anybotics_anymal_c/demo_apartment.xml
```

### 3. Train (Phase 1 Flat → Phase 2 Stairs → Two-Story Apartment)

```bash
# Phase 1: Flat locomotion + DR + pushes with Metric HeteroGNN
python -m morpho_v2.scripts.train_flat --arch gnn

# Phase 2a: Zero-loss warm-start onto the 3x3 stair curriculum
python -m morpho_v2.scripts.train_stairs --total-steps 20000000

# Phase 2b: Resume inside the 24m x 16m apartment with stratified stair spawning + crash & stumble shaping
python -m morpho_v2.scripts.train_stairs \
  --xml morpho_v2/assets/anybotics_anymal_c/demo_apartment.xml \
  --resume morpho_v2/checkpoints/apartment_gnn_v2/best.pkl \
  --checkpoint-dir morpho_v2/checkpoints/apartment_gnn_v3 \
  --reset-std -1.10 \
  --total-steps 20000000 \
  --lr 3e-4

# Monitor live TensorBoard scalars
tensorboard --logdir runs/morpho_v2 --port 6006
```

### 4. Export Dynamic ONNX & Run Live Autonomous Demo

```bash
# Export dynamic-graph policy.onnx + verify ANYmal-C (J=12) and Hexapod (J=18) CPU parity
python -m morpho_v2.scripts.export_onnx \
  --checkpoint morpho_v2/checkpoints/apartment_gnn_v3/best.pkl \
  --out-dir morpho_v2/exported

# Live autonomous obstacle avoidance + main 8-step stairs -> upstairs backpack
python -m morpho_v2.scripts.demo_stairs_avoidance

# Climb the north mid-landing staircase -> upstairs chair
python -m morpho_v2.scripts.demo_stairs_avoidance --staircase north --goal-object chair

# Climb the main staircase + elevated loft steps -> potted plant
python -m morpho_v2.scripts.demo_stairs_avoidance --goal-object plant
```

---

## Git Tracking Policy

Source files, MJCF arenas, exported ONNX deployment artifacts (`morpho_v2/exported/policy.onnx`, `policy_meta.json`), and documentation are tracked in Git. Training checkpoints (`*.pkl`, `morpho_v2/checkpoints/`), TensorBoard event logs (`runs/`), `.venv/`, and ROS 2 `build/` / `install/` / `log/` outputs are gitignored.

---

## License

See [LICENSE](./LICENSE).

---

*Research project by Chaitanya Parate — MIT World Peace University, Pune.*
