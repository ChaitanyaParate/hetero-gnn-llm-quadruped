"""Export trained Goal-Free FiLM Neural HLC to pure Opset 17 ONNX (`high_level_hlc.onnx`).

Zero PyTorch / jax2onnx dependencies — constructs the exact computational graph via
`onnx.helper` so CPU `onnxruntime` matches Flax `HlcActorCritic` to `< 1e-5` across
multi-step recurrent rollouts while using `0 MB` VRAM.

Inputs:
  - ego_grid:   [1, 3, 33, 33] float32 (NCHW; Ch0=rel_z/1.5, Ch1=stair, Ch2=obs/unk/free)
  - polar_rays: [1, 1, 36]     float32 (NCL; normalized dist/6.0, 0..350 deg CCW from +X)
  - proprio:    [1, 6]         float32 ([vx, vy, vw, prev_cmd_vx, prev_cmd_vy, prev_cmd_vw])
  - intent:     [1, 9]         float32 ([mode_onehot(5), des_dir_xy(2), des_turn, speed_scale])
  - h_in:       [1, 128]       float32 (GRU hidden state)

Outputs:
  - cmd_vel:     [1, 3]   float32 (vx in [-0.45, 0.85], vy in [-0.40, 0.40], vw in [-0.90, 0.90])
  - affordances: [1, 8]   float32 (sigmoid probabilities: clear F/L/R/B, stair F/L/R, blocked)
  - h_out:       [1, 128] float32 (updated GRU hidden state)

Usage:
    python -m morpho_v2.scripts.export_hlc_onnx \
        --checkpoint morpho_v2/checkpoints/hlc_stage2/best.pkl \
        --out-dir morpho_v2/exported
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from morpho_v2.rl.hlc_env import (
    AFFORDANCE_DIM,
    EGO_GRID_RES,
    EGO_GRID_SIZE,
    HLC_DT,
    INTENT_DIM,
    NUM_POLAR_RAYS,
    POLAR_MAX_RANGE,
    PROPRIO_DIM,
    map_hlc_action,
)
from morpho_v2.rl.hlc_networks import HlcActorCritic
from morpho_v2.rl.hlc_ppo import load_hlc_checkpoint


def _add_init(inits: List[onnx.TensorProto], name: str, arr: np.ndarray) -> str:
    inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=name))
    return name


def _add_dense(
    nodes: List[onnx.NodeProto],
    inits: List[onnx.TensorProto],
    x_name: str,
    layer_params: Dict[str, Any],
    prefix: str,
    use_elu: bool = False,
    use_bias: bool = True,
) -> str:
    w = np.asarray(layer_params["kernel"], dtype=np.float32)
    w_name = _add_init(inits, f"{prefix}_kernel", w)
    mm_out = f"{prefix}_mm"
    nodes.append(helper.make_node("MatMul", [x_name, w_name], [mm_out]))
    cur = mm_out
    if use_bias:
        b = np.asarray(layer_params["bias"], dtype=np.float32)
        b_name = _add_init(inits, f"{prefix}_bias", b)
        add_out = f"{prefix}_add"
        nodes.append(helper.make_node("Add", [cur, b_name], [add_out]))
        cur = add_out
    if use_elu:
        elu_out = f"{prefix}_elu"
        nodes.append(helper.make_node("Elu", [cur], [elu_out], alpha=1.0))
        return elu_out
    return cur


def _add_conv2d(
    nodes: List[onnx.NodeProto],
    inits: List[onnx.TensorProto],
    x_name: str,
    layer_params: Dict[str, Any],
    prefix: str,
    strides: List[int],
    pads: List[int],
) -> str:
    # Flax Conv2D kernel: (KH, KW, Cin, Cout) -> ONNX: (Cout, Cin, KH, KW)
    k = np.transpose(np.asarray(layer_params["kernel"], dtype=np.float32), (3, 2, 0, 1))
    b = np.asarray(layer_params["bias"], dtype=np.float32)
    k_name = _add_init(inits, f"{prefix}_w", k)
    b_name = _add_init(inits, f"{prefix}_b", b)
    c_out = f"{prefix}_conv"
    e_out = f"{prefix}_elu"
    nodes.append(
        helper.make_node(
            "Conv",
            [x_name, k_name, b_name],
            [c_out],
            kernel_shape=[int(k.shape[2]), int(k.shape[3])],
            strides=strides,
            pads=pads,
        )
    )
    nodes.append(helper.make_node("Elu", [c_out], [e_out], alpha=1.0))
    return e_out


def _add_conv1d(
    nodes: List[onnx.NodeProto],
    inits: List[onnx.TensorProto],
    x_name: str,
    layer_params: Dict[str, Any],
    prefix: str,
    strides: List[int],
    pads: List[int],
) -> str:
    # Flax Conv1D kernel: (KL, Cin, Cout) -> ONNX: (Cout, Cin, KL)
    k = np.transpose(np.asarray(layer_params["kernel"], dtype=np.float32), (2, 1, 0))
    b = np.asarray(layer_params["bias"], dtype=np.float32)
    k_name = _add_init(inits, f"{prefix}_w", k)
    b_name = _add_init(inits, f"{prefix}_b", b)
    c_out = f"{prefix}_conv"
    e_out = f"{prefix}_elu"
    nodes.append(
        helper.make_node(
            "Conv",
            [x_name, k_name, b_name],
            [c_out],
            kernel_shape=[int(k.shape[2])],
            strides=strides,
            pads=pads,
        )
    )
    nodes.append(helper.make_node("Elu", [c_out], [e_out], alpha=1.0))
    return e_out


def _add_wrap_pad_1d(
    nodes: List[onnx.NodeProto],
    inits: List[onnx.TensorProto],
    x_name: str,
    length: int,
    pad: int,
    prefix: str,
) -> str:
    axes = _add_init(inits, f"{prefix}_axes", np.array([2], dtype=np.int64))
    l_start = _add_init(inits, f"{prefix}_ls", np.array([length - pad], dtype=np.int64))
    l_end = _add_init(inits, f"{prefix}_le", np.array([length], dtype=np.int64))
    r_start = _add_init(inits, f"{prefix}_rs", np.array([0], dtype=np.int64))
    r_end = _add_init(inits, f"{prefix}_re", np.array([pad], dtype=np.int64))
    left = f"{prefix}_left"
    right = f"{prefix}_right"
    out = f"{prefix}_padded"
    nodes.append(helper.make_node("Slice", [x_name, l_start, l_end, axes], [left]))
    nodes.append(helper.make_node("Slice", [x_name, r_start, r_end, axes], [right]))
    nodes.append(helper.make_node("Concat", [left, x_name, right], [out], axis=2))
    return out


def build_hlc_onnx_model(params: Dict[str, Any], hidden_dim: int = 128) -> onnx.ModelProto:
    """Build Opset 17 ONNX model matching `HlcActorCritic` + `map_hlc_action` + `sigmoid`."""
    p = params["params"] if "params" in params else params
    nodes: List[onnx.NodeProto] = []
    inits: List[onnx.TensorProto] = []

    const_one = _add_init(inits, "const_one", np.array([1.0], dtype=np.float32))
    const_zero = _add_init(inits, "const_zero", np.array([0.0], dtype=np.float32))

    # 1. Spatial CNN on ego_grid [1, 3, 33, 33] -> 17 -> 9 -> 5 -> 3 (all exact symmetric pad=1)
    g = _add_conv2d(nodes, inits, "ego_grid", p["cnn_1"], "cnn_1", [2, 2], [1, 1, 1, 1])
    g = _add_conv2d(nodes, inits, g, p["cnn_2"], "cnn_2", [2, 2], [1, 1, 1, 1])
    g = _add_conv2d(nodes, inits, g, p["cnn_3"], "cnn_3", [2, 2], [1, 1, 1, 1])
    g = _add_conv2d(nodes, inits, g, p["cnn_4"], "cnn_4", [2, 2], [1, 1, 1, 1])
    nodes.append(helper.make_node("Transpose", [g], ["cnn_nhwc"], perm=[0, 2, 3, 1]))
    g_flat_shape = _add_init(inits, "cnn_flat_shape", np.array([1, 576], dtype=np.int64))
    nodes.append(helper.make_node("Reshape", ["cnn_nhwc", g_flat_shape], ["cnn_flat"]))
    g_emb = _add_dense(nodes, inits, "cnn_flat", p["cnn_fc"], "cnn_fc", use_elu=True)

    # 2. Circular wrap-padded 1D-Conv on polar_rays [1, 1, 36]
    r_pad1 = _add_wrap_pad_1d(nodes, inits, "polar_rays", NUM_POLAR_RAYS, 2, "ray_pad1")
    r1 = _add_conv1d(nodes, inits, r_pad1, p["ray_1"], "ray_1", [2], [0, 0])  # [1, 16, 18]
    r_pad2 = _add_wrap_pad_1d(nodes, inits, r1, 18, 1, "ray_pad2")
    r2 = _add_conv1d(nodes, inits, r_pad2, p["ray_2"], "ray_2", [2], [0, 0])  # [1, 32, 9]
    nodes.append(helper.make_node("Transpose", [r2], ["ray_nlc"], perm=[0, 2, 1]))
    r_flat_shape = _add_init(inits, "ray_flat_shape", np.array([1, 288], dtype=np.int64))
    nodes.append(helper.make_node("Reshape", ["ray_nlc", r_flat_shape], ["ray_flat"]))
    r_emb = _add_dense(nodes, inits, "ray_flat", p["ray_fc"], "ray_fc", use_elu=True)

    # 3. Proprioception encoder
    p_emb = _add_dense(nodes, inits, "proprio", p["prop_fc"], "prop_fc", use_elu=True)

    # 4. Multimodal fusion + LayerNorm + ELU
    nodes.append(helper.make_node("Concat", [g_emb, r_emb, p_emb], ["fused_cat"], axis=1))
    fused_lin = _add_dense(nodes, inits, "fused_cat", p["fuse_fc"], "fuse_fc", use_elu=False)
    ln_s = _add_init(inits, "fuse_ln_scale", np.asarray(p["fuse_ln"]["scale"], dtype=np.float32))
    ln_b = _add_init(inits, "fuse_ln_bias", np.asarray(p["fuse_ln"]["bias"], dtype=np.float32))
    nodes.append(
        helper.make_node(
            "LayerNormalization",
            [fused_lin, ln_s, ln_b],
            ["fused_ln"],
            axis=-1,
            epsilon=1.0e-6,
        )
    )
    nodes.append(helper.make_node("Elu", ["fused_ln"], ["fused"], alpha=1.0))

    # 5. FiLM intent modulation: h_mod = (1 + gamma) * fused + beta
    i_emb = _add_dense(nodes, inits, "intent", p["intent_fc"], "intent_fc", use_elu=True)
    gamma = _add_dense(nodes, inits, i_emb, p["film_gamma"], "film_gamma", use_elu=False)
    beta = _add_dense(nodes, inits, i_emb, p["film_beta"], "film_beta", use_elu=False)
    nodes.append(helper.make_node("Add", [const_one, gamma], ["film_scale"]))
    nodes.append(helper.make_node("Mul", ["film_scale", "fused"], ["film_scaled"]))
    nodes.append(helper.make_node("Add", ["film_scaled", beta], ["h_mod"]))

    # 6. Explicit GRU-128 cell matching ExplicitGRUCell identically
    gp = p["gru"]
    ir = _add_dense(nodes, inits, "h_mod", gp["w_ir"], "gru_ir", use_bias=True)
    hr = _add_dense(nodes, inits, "h_in", gp["w_hr"], "gru_hr", use_bias=False)
    nodes.append(helper.make_node("Add", [ir, hr], ["gru_r_pre"]))
    nodes.append(helper.make_node("Sigmoid", ["gru_r_pre"], ["gru_r"]))

    iz = _add_dense(nodes, inits, "h_mod", gp["w_iz"], "gru_iz", use_bias=True)
    hz = _add_dense(nodes, inits, "h_in", gp["w_hz"], "gru_hz", use_bias=False)
    nodes.append(helper.make_node("Add", [iz, hz], ["gru_z_pre"]))
    nodes.append(helper.make_node("Sigmoid", ["gru_z_pre"], ["gru_z"]))

    i_n = _add_dense(nodes, inits, "h_mod", gp["w_in"], "gru_in", use_bias=True)
    hn = _add_dense(nodes, inits, "h_in", gp["w_hn"], "gru_hn", use_bias=False)
    nodes.append(helper.make_node("Mul", ["gru_r", hn], ["gru_rhn"]))
    nodes.append(helper.make_node("Add", [i_n, "gru_rhn"], ["gru_n_pre"]))
    nodes.append(helper.make_node("Tanh", ["gru_n_pre"], ["gru_n"]))

    nodes.append(helper.make_node("Sub", [const_one, "gru_z"], ["gru_1mz"]))
    nodes.append(helper.make_node("Mul", ["gru_1mz", "gru_n"], ["gru_term1"]))
    nodes.append(helper.make_node("Mul", ["gru_z", "h_in"], ["gru_term2"]))
    nodes.append(helper.make_node("Add", ["gru_term1", "gru_term2"], ["h_out"]))

    # 7. Action head + asymmetric tanh mapping -> cmd_vel [1, 3]
    a_h = _add_dense(nodes, inits, "h_out", p["act_fc1"], "act_fc1", use_elu=True)
    act_mean = _add_dense(nodes, inits, a_h, p["act_mean"], "act_mean", use_elu=False)
    nodes.append(helper.make_node("Tanh", [act_mean], ["act_tanh"]))

    ax1 = _add_init(inits, "act_ax1", np.array([1], dtype=np.int64))
    s0 = _add_init(inits, "act_s0", np.array([0], dtype=np.int64))
    s1 = _add_init(inits, "act_s1", np.array([1], dtype=np.int64))
    s2 = _add_init(inits, "act_s2", np.array([2], dtype=np.int64))
    s3 = _add_init(inits, "act_s3", np.array([3], dtype=np.int64))
    c_vx_pos = _add_init(inits, "scale_vx_pos", np.array([0.85], dtype=np.float32))
    c_vx_neg = _add_init(inits, "scale_vx_neg", np.array([0.45], dtype=np.float32))
    c_vy = _add_init(inits, "scale_vy", np.array([0.40], dtype=np.float32))
    c_vw = _add_init(inits, "scale_vw", np.array([0.90], dtype=np.float32))

    nodes.append(helper.make_node("Slice", ["act_tanh", s0, s1, ax1], ["u0"]))
    nodes.append(helper.make_node("Slice", ["act_tanh", s1, s2, ax1], ["u1"]))
    nodes.append(helper.make_node("Slice", ["act_tanh", s2, s3, ax1], ["u2"]))
    nodes.append(helper.make_node("GreaterOrEqual", ["u0", const_zero], ["u0_pos"]))
    nodes.append(helper.make_node("Mul", ["u0", c_vx_pos], ["vx_pos"]))
    nodes.append(helper.make_node("Mul", ["u0", c_vx_neg], ["vx_neg"]))
    nodes.append(helper.make_node("Where", ["u0_pos", "vx_pos", "vx_neg"], ["cmd_vx"]))
    nodes.append(helper.make_node("Mul", ["u1", c_vy], ["cmd_vy"]))
    nodes.append(helper.make_node("Mul", ["u2", c_vw], ["cmd_vw"]))
    nodes.append(helper.make_node("Concat", ["cmd_vx", "cmd_vy", "cmd_vw"], ["cmd_vel"], axis=1))

    # 8. Auxiliary 8-D LLM Spatial Affordance head
    aff_logits = _add_dense(nodes, inits, "h_out", p["aff_head"], "aff_head", use_elu=False)
    nodes.append(helper.make_node("Sigmoid", [aff_logits], ["affordances"]))

    inputs = [
        helper.make_tensor_value_info("ego_grid", TensorProto.FLOAT, [1, 3, EGO_GRID_SIZE, EGO_GRID_SIZE]),
        helper.make_tensor_value_info("polar_rays", TensorProto.FLOAT, [1, 1, NUM_POLAR_RAYS]),
        helper.make_tensor_value_info("proprio", TensorProto.FLOAT, [1, PROPRIO_DIM]),
        helper.make_tensor_value_info("intent", TensorProto.FLOAT, [1, INTENT_DIM]),
        helper.make_tensor_value_info("h_in", TensorProto.FLOAT, [1, hidden_dim]),
    ]
    outputs = [
        helper.make_tensor_value_info("cmd_vel", TensorProto.FLOAT, [1, 3]),
        helper.make_tensor_value_info("affordances", TensorProto.FLOAT, [1, AFFORDANCE_DIM]),
        helper.make_tensor_value_info("h_out", TensorProto.FLOAT, [1, hidden_dim]),
    ]
    graph = helper.make_graph(nodes, "morpho_v2_hlc_actor", inputs, outputs, initializer=inits)
    onnx_model = helper.make_model(
        graph,
        producer_name="morpho_v2_export_hlc_onnx",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    onnx_model.ir_version = 8
    onnx.checker.check_model(onnx_model)
    return onnx_model


def verify_and_benchmark_hlc_onnx(
    onnx_path: str,
    params: Dict[str, Any],
    hidden_dim: int = 128,
    num_rollout_steps: int = 10,
    bench_iters: int = 1000,
) -> Tuple[float, float, float, float]:
    """Verify multi-step recurrent CPU ORT parity vs Flax and benchmark single-thread latency."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

    model = HlcActorCritic(hidden_dim=hidden_dim)
    rng = np.random.default_rng(123)
    h_flax = jnp.zeros((1, hidden_dim), dtype=jnp.float32)
    h_ort = np.zeros((1, hidden_dim), dtype=np.float32)
    priv_dummy = jnp.zeros((1, 6), dtype=jnp.float32)

    max_cmd_err = 0.0
    max_aff_err = 0.0
    max_h_err = 0.0

    last_feed = None
    with jax.default_matmul_precision("highest"):
        for _ in range(num_rollout_steps):
            ego_nhwc = rng.normal(size=(1, EGO_GRID_SIZE, EGO_GRID_SIZE, 3)).astype(np.float32)
            rays_nlc = rng.uniform(0.0, 1.0, size=(1, NUM_POLAR_RAYS, 1)).astype(np.float32)
            prop = rng.normal(size=(1, PROPRIO_DIM)).astype(np.float32)
            intent = np.zeros((1, INTENT_DIM), dtype=np.float32)
            intent[0, int(rng.integers(0, 5))] = 1.0
            intent[0, 5:8] = rng.uniform(-1.0, 1.0, size=(3,))
            intent[0, 8] = float(rng.uniform(0.45, 1.0))

            mean, _, aff_logits, _, h_flax = model.apply(
                params,
                jnp.asarray(ego_nhwc),
                jnp.asarray(rays_nlc),
                jnp.asarray(prop),
                jnp.asarray(intent),
                priv_dummy,
                h_flax,
            )
            cmd_flax = np.asarray(map_hlc_action(mean))
            aff_flax = np.asarray(jax.nn.sigmoid(aff_logits))

            feed = {
                "ego_grid": np.ascontiguousarray(np.transpose(ego_nhwc, (0, 3, 1, 2))),
                "polar_rays": np.ascontiguousarray(np.transpose(rays_nlc, (0, 2, 1))),
                "proprio": np.ascontiguousarray(prop),
                "intent": np.ascontiguousarray(intent),
                "h_in": np.ascontiguousarray(h_ort),
            }
            cmd_ort, aff_ort, h_ort = sess.run(None, feed)
            last_feed = feed

            max_cmd_err = max(max_cmd_err, float(np.max(np.abs(cmd_flax - cmd_ort))))
            max_aff_err = max(max_aff_err, float(np.max(np.abs(aff_flax - aff_ort))))
            max_h_err = max(max_h_err, float(np.max(np.abs(np.asarray(h_flax) - h_ort))))

    # Warmup + benchmark
    for _ in range(50):
        sess.run(None, last_feed)
    t0 = time.perf_counter()
    for _ in range(bench_iters):
        sess.run(None, last_feed)
    t1 = time.perf_counter()
    lat_ms = (t1 - t0) * 1000.0 / bench_iters
    return max_cmd_err, max_aff_err, max_h_err, lat_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Goal-Free Neural HLC to Opset 17 ONNX")
    parser.add_argument("--checkpoint", type=str, default="morpho_v2/checkpoints/hlc_stage2/best.pkl")
    parser.add_argument("--out-dir", type=str, default="morpho_v2/exported")
    parser.add_argument("--hidden-dim", type=int, default=128)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    onnx_path = os.path.join(args.out_dir, "high_level_hlc.onnx")
    meta_path = os.path.join(args.out_dir, "high_level_hlc_meta.json")

    print(f"Building Opset 17 ONNX graph from {args.checkpoint}...")
    ckpt = load_hlc_checkpoint(args.checkpoint)
    params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
    onnx_model = build_hlc_onnx_model(ckpt["params"], hidden_dim=args.hidden_dim)
    onnx.save(onnx_model, onnx_path)
    size_kb = os.path.getsize(onnx_path) / 1024.0
    print(f"Saved & verified ONNX model -> {onnx_path} ({size_kb:.1f} KB)")

    cmd_err, aff_err, h_err, lat_ms = verify_and_benchmark_hlc_onnx(
        onnx_path, params, hidden_dim=args.hidden_dim
    )
    print(f"10-step GRU parity max_err: cmd_vel={cmd_err:.2e}, affordances={aff_err:.2e}, h_out={h_err:.2e}")
    assert max(cmd_err, aff_err, h_err) < 1.0e-5, "ONNX parity exceeded 1e-5!"
    print(f"CPU ORT Latency: {lat_ms:.3f} ms/step ({1000.0 / max(lat_ms, 1e-6):,.0f} Hz) [0 MB VRAM]")

    meta = {
        "checkpoint": args.checkpoint,
        "env_steps": int(ckpt.get("env_steps", 0)),
        "hlc_dt": float(HLC_DT),
        "ego_grid_shape": [1, 3, EGO_GRID_SIZE, EGO_GRID_SIZE],
        "ego_grid_res": float(EGO_GRID_RES),
        "ego_grid_channels": ["rel_z_div_1p5", "stair_mask", "obs_1_unk_0p5_free_0"],
        "polar_rays_shape": [1, 1, NUM_POLAR_RAYS],
        "polar_max_range": float(POLAR_MAX_RANGE),
        "proprio_order": ["vx", "vy", "vw", "prev_cmd_vx", "prev_cmd_vy", "prev_cmd_vw"],
        "intent_order": ["STOP", "MOVE_DIR", "TURN", "CLIMB_STAIRS", "EXPLORE", "des_dx", "des_dy", "des_turn", "speed_scale"],
        "affordance_order": ["clear_F", "clear_L", "clear_R", "clear_B", "stair_F", "stair_L", "stair_R", "blocked"],
        "cmd_vel_bounds": {"vx": [-0.45, 0.85], "vy": [-0.40, 0.40], "vw": [-0.90, 0.90]},
        "hidden_dim": int(args.hidden_dim),
        "cpu_ort_latency_ms": float(lat_ms),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
