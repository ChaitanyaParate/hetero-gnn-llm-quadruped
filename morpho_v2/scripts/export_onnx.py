"""Export trained Morpho-V2 Metric HeteroGNN actor to dynamic-graph ONNX (Opset 17).

Builds a pure `onnx.helper` computational graph without PyTorch or jax2onnx:
- Dynamic joint count `J` and node count `N = 1 + J` so the same `policy.onnx`
  runs ANYmal-C (J=12), a 3-legged damaged ANYmal, or a synthetic Hexapod (J=18)
  with zero re-export.
- Runs on CPU `onnxruntime` (~0.1-0.3 ms/step at 50 Hz) and verifies < 1e-5
  numerical parity against Flax `AsymmetricHeteroGNNActorCritic.act_for_graph`.

Usage:
    python -m morpho_v2.scripts.export_onnx \
        --checkpoint morpho_v2/checkpoints/stairs_gnn_v2/best.pkl \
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
import mujoco
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from morpho_v2.rl import (
    AsymmetricHeteroGNNActorCritic,
    StaticGraphSpec,
    build_graph_from_mj_model,
    load_checkpoint,
    make_synthetic_hexapod_graph,
)
from morpho_v2.rl.terrain_arena import (
    NOMINAL_BASE_Z,
    SCAN_DIM,
    SCAN_DX,
    SCAN_DY,
    SCAN_NX,
    SCAN_NY,
    SCAN_X_MIN,
    SCAN_Y_MIN,
)


def _add_init(inits: List[onnx.TensorProto], name: str, arr: np.ndarray) -> str:
    inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=name))
    return name


def _add_dense(
    nodes: List[onnx.NodeProto],
    inits: List[onnx.TensorProto],
    x_name: str,
    kernel: np.ndarray,
    bias: np.ndarray,
    prefix: str,
    use_elu: bool = False,
) -> str:
    w_name = _add_init(inits, f"{prefix}_kernel", np.asarray(kernel, dtype=np.float32))
    b_name = _add_init(inits, f"{prefix}_bias", np.asarray(bias, dtype=np.float32))
    mm_out = f"{prefix}_mm"
    add_out = f"{prefix}_out"
    nodes.append(helper.make_node("MatMul", [x_name, w_name], [mm_out]))
    nodes.append(helper.make_node("Add", [mm_out, b_name], [add_out]))
    if use_elu:
        elu_out = f"{prefix}_elu"
        nodes.append(helper.make_node("Elu", [add_out], [elu_out], alpha=1.0))
        return elu_out
    return add_out


def _add_layernorm(
    nodes: List[onnx.NodeProto],
    inits: List[onnx.TensorProto],
    x_name: str,
    scale: np.ndarray,
    bias: np.ndarray,
    prefix: str,
    epsilon: float = 1e-6,
) -> str:
    s_name = _add_init(inits, f"{prefix}_scale", np.asarray(scale, dtype=np.float32))
    b_name = _add_init(inits, f"{prefix}_bias", np.asarray(bias, dtype=np.float32))
    out_name = f"{prefix}_out"
    nodes.append(
        helper.make_node(
            "LayerNormalization",
            [x_name, s_name, b_name],
            [out_name],
            axis=-1,
            epsilon=float(epsilon),
        )
    )
    return out_name


def build_gnn_onnx_model(
    actor_params: Dict[str, Any],
    d_model: int = 64,
    num_heads: int = 4,
    num_layers: int = 2,
    history_len: int = 3,
    terrain_dim: int = 63,
) -> onnx.ModelProto:
    """Construct an Opset 17 dynamic-graph ONNX model matching `act_for_graph`."""
    head_dim = d_model // num_heads
    base_dim = history_len * 6 + 3
    joint_feat_dim = history_len * 3 + 12 + 9

    nodes: List[onnx.NodeProto] = []
    inits: List[onnx.TensorProto] = []

    # Constant shapes / axes for Opset 17
    ax0_name = _add_init(inits, "const_axis_0", np.array([0], dtype=np.int64))
    ax1_name = _add_init(inits, "const_axis_1", np.array([1], dtype=np.int64))
    slice_start = _add_init(inits, "const_slice_start", np.array([1], dtype=np.int64))
    slice_end = _add_init(
        inits, "const_slice_end", np.array([9223372036854775807], dtype=np.int64)
    )
    qkv_shape = _add_init(
        inits, "const_qkv_shape", np.array([-1, num_heads, head_dim], dtype=np.int64)
    )
    flat_shape = _add_init(inits, "const_flat_shape", np.array([-1, d_model], dtype=np.int64))
    scale_inv_sqrt = _add_init(
        inits,
        "const_inv_sqrt_d",
        np.array([1.0 / np.sqrt(float(head_dim))], dtype=np.float32),
    )
    neg_inf = _add_init(inits, "const_neg_inf", np.array([-1.0e9], dtype=np.float32))

    # 1. Node encoders
    b_p = actor_params["base_encoder"]
    b_h = _add_dense(
        nodes, inits, "h_base", b_p["Dense_0"]["kernel"], b_p["Dense_0"]["bias"], "base_d0", True
    )
    b_emb = _add_dense(
        nodes, inits, b_h, b_p["Dense_1"]["kernel"], b_p["Dense_1"]["bias"], "base_d1", True
    )

    t_p = actor_params["terrain_encoder"]
    t_h = _add_dense(
        nodes,
        inits,
        "h_terrain",
        t_p["Dense_0"]["kernel"],
        t_p["Dense_0"]["bias"],
        "terr_d0",
        True,
    )
    t_emb = _add_dense(
        nodes, inits, t_h, t_p["Dense_1"]["kernel"], t_p["Dense_1"]["bias"], "terr_d1", False
    )

    nodes.append(helper.make_node("Add", [b_emb, t_emb], ["root_vec"]))
    nodes.append(helper.make_node("Unsqueeze", ["root_vec", ax0_name], ["root_node"]))

    j_p = actor_params["joint_encoder"]
    j_h = _add_dense(
        nodes,
        inits,
        "h_joints",
        j_p["Dense_0"]["kernel"],
        j_p["Dense_0"]["bias"],
        "joint_d0",
        True,
    )
    j_emb = _add_dense(
        nodes, inits, j_h, j_p["Dense_1"]["kernel"], j_p["Dense_1"]["bias"], "joint_d1", True
    )

    nodes.append(helper.make_node("Concat", ["root_node", j_emb], ["x_0"], axis=0))

    # Transpose adj_mask -> (1, N, N) so target rows select valid incoming source cols
    nodes.append(helper.make_node("Transpose", ["adj_mask"], ["adj_T"], perm=[1, 0]))
    nodes.append(helper.make_node("Unsqueeze", ["adj_T", ax0_name], ["adj_mask_3d"]))

    # 2. Relational Graph Attention Layers
    x_cur = "x_0"
    for i in range(num_layers):
        gp = actor_params[f"gat_{i}"]
        pfx = f"gat_{i}"

        h = _add_layernorm(
            nodes,
            inits,
            x_cur,
            gp["attn_norm"]["scale"],
            gp["attn_norm"]["bias"],
            f"{pfx}_attn_ln",
        )

        # Q, K, V -> (H, N, D)
        for qkv_name in ("q", "k", "v"):
            proj = gp[f"{qkv_name}_proj"]
            lin = _add_dense(
                nodes, inits, h, proj["kernel"], proj["bias"], f"{pfx}_{qkv_name}_proj", False
            )
            nodes.append(
                helper.make_node("Reshape", [lin, qkv_shape], [f"{pfx}_{qkv_name}_nhd"])
            )
            nodes.append(
                helper.make_node(
                    "Transpose", [f"{pfx}_{qkv_name}_nhd"], [f"{pfx}_{qkv_name}_hnd"], perm=[1, 0, 2]
                )
            )

        nodes.append(
            helper.make_node("Transpose", [f"{pfx}_k_hnd"], [f"{pfx}_k_hdn"], perm=[0, 2, 1])
        )
        nodes.append(
            helper.make_node("MatMul", [f"{pfx}_q_hnd", f"{pfx}_k_hdn"], [f"{pfx}_qk_raw"])
        )
        nodes.append(
            helper.make_node("Mul", [f"{pfx}_qk_raw", scale_inv_sqrt], [f"{pfx}_qk_scaled"])
        )

        eb_lin = _add_dense(
            nodes,
            inits,
            "edge_attr",
            gp["edge_bias"]["kernel"],
            gp["edge_bias"]["bias"],
            f"{pfx}_edge_bias",
            False,
        )
        nodes.append(helper.make_node("Transpose", [eb_lin], [f"{pfx}_eb_hnn"], perm=[2, 1, 0]))
        nodes.append(
            helper.make_node("Add", [f"{pfx}_qk_scaled", f"{pfx}_eb_hnn"], [f"{pfx}_scores"])
        )
        nodes.append(
            helper.make_node(
                "Where", ["adj_mask_3d", f"{pfx}_scores", neg_inf], [f"{pfx}_scores_masked"]
            )
        )
        nodes.append(
            helper.make_node("Softmax", [f"{pfx}_scores_masked"], [f"{pfx}_alpha"], axis=-1)
        )
        nodes.append(
            helper.make_node("MatMul", [f"{pfx}_alpha", f"{pfx}_v_hnd"], [f"{pfx}_agg_hnd"])
        )
        nodes.append(
            helper.make_node("Transpose", [f"{pfx}_agg_hnd"], [f"{pfx}_agg_nhd"], perm=[1, 0, 2])
        )
        nodes.append(
            helper.make_node("Reshape", [f"{pfx}_agg_nhd", flat_shape], [f"{pfx}_agg_flat"])
        )

        attn_out = _add_dense(
            nodes,
            inits,
            f"{pfx}_agg_flat",
            gp["out_proj"]["kernel"],
            gp["out_proj"]["bias"],
            f"{pfx}_out_proj",
            False,
        )
        x_mid = f"{pfx}_x_mid"
        nodes.append(helper.make_node("Add", [x_cur, attn_out], [x_mid]))

        h2 = _add_layernorm(
            nodes,
            inits,
            x_mid,
            gp["ffn_norm"]["scale"],
            gp["ffn_norm"]["bias"],
            f"{pfx}_ffn_ln",
        )
        f1 = _add_dense(
            nodes, inits, h2, gp["ffn1"]["kernel"], gp["ffn1"]["bias"], f"{pfx}_ffn1", True
        )
        f2 = _add_dense(
            nodes, inits, f1, gp["ffn2"]["kernel"], gp["ffn2"]["bias"], f"{pfx}_ffn2", False
        )
        x_next = f"{pfx}_x_out"
        nodes.append(helper.make_node("Add", [x_mid, f2], [x_next]))
        x_cur = x_next

    # 3. Final norm + joint-node action readout (skip node 0 = base root)
    fn_p = actor_params["final_norm"]
    x_norm = _add_layernorm(nodes, inits, x_cur, fn_p["scale"], fn_p["bias"], "final_ln")

    nodes.append(
        helper.make_node("Slice", [x_norm, slice_start, slice_end, ax0_name], ["joint_nodes"])
    )

    ah_p = actor_params["action_head"]
    ah_h = _add_dense(
        nodes,
        inits,
        "joint_nodes",
        ah_p["Dense_0"]["kernel"],
        ah_p["Dense_0"]["bias"],
        "head_d0",
        True,
    )
    ah_out = _add_dense(
        nodes,
        inits,
        ah_h,
        ah_p["Dense_1"]["kernel"],
        ah_p["Dense_1"]["bias"],
        "head_d1",
        False,
    )
    nodes.append(helper.make_node("Squeeze", [ah_out, ax1_name], ["action_mean"]))

    inputs = [
        helper.make_tensor_value_info("h_base", TensorProto.FLOAT, [base_dim]),
        helper.make_tensor_value_info("h_terrain", TensorProto.FLOAT, [terrain_dim]),
        helper.make_tensor_value_info("h_joints", TensorProto.FLOAT, ["J", joint_feat_dim]),
        helper.make_tensor_value_info("adj_mask", TensorProto.BOOL, ["N", "N"]),
        helper.make_tensor_value_info("edge_attr", TensorProto.FLOAT, ["N", "N", 6]),
    ]
    outputs = [
        helper.make_tensor_value_info("action_mean", TensorProto.FLOAT, ["J"]),
    ]

    graph = helper.make_graph(
        nodes,
        "MorphoV2_MetricHeteroGNN",
        inputs,
        outputs,
        initializer=inits,
    )
    model = helper.make_model(
        graph,
        producer_name="morpho_v2_export_onnx",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def build_onnx_inputs_from_obs(
    obs_flat: np.ndarray,
    graph: StaticGraphSpec,
    history_len: int = 3,
    terrain_dim: int = 63,
) -> Dict[str, np.ndarray]:
    """Slice a single flat actor observation `(obs_dim,)` into ONNX GNN node inputs."""
    J = graph.num_joints
    proprio_dim = history_len * (6 + 3 * J)
    frames = obs_flat[:proprio_dim].reshape(history_len, 6 + 3 * J)
    cmd = obs_flat[proprio_dim : proprio_dim + 3]
    h_terrain = obs_flat[proprio_dim + 3 : proprio_dim + 3 + terrain_dim].astype(np.float32)

    h_base = np.concatenate([frames[:, :6].reshape(-1), cmd], axis=-1).astype(np.float32)

    j_dyn = np.moveaxis(frames[:, 6:].reshape(history_len, 3, J), -1, -3).reshape(
        J, history_len * 3
    )
    j_static = np.asarray(graph.joint_static_feats, dtype=np.float32)
    global_ctx = np.broadcast_to(
        np.concatenate([frames[0, :6], cmd], axis=-1)[None, :], (J, 9)
    )
    h_joints = np.concatenate([j_dyn, j_static, global_ctx], axis=-1).astype(np.float32)

    return {
        "h_base": np.ascontiguousarray(h_base),
        "h_terrain": np.ascontiguousarray(h_terrain),
        "h_joints": np.ascontiguousarray(h_joints),
        "adj_mask": np.asarray(graph.adj_mask, dtype=bool),
        "edge_attr": np.asarray(graph.edge_attr, dtype=np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Morpho-V2 HeteroGNN actor to ONNX")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="morpho_v2/checkpoints/stairs_gnn_v2/best.pkl",
        help="Path to Flax PPO checkpoint (.pkl)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="morpho_v2/exported",
        help="Directory to write policy.onnx and policy_meta.json",
    )
    args = parser.parse_args()

    ckpt = load_checkpoint(args.checkpoint)
    model_cfg = ckpt["model_cfg"]
    env_cfg = ckpt["env_cfg"]
    actor_params = ckpt["params"]["params"]

    d_model = int(model_cfg.get("d_model", 64))
    num_heads = int(model_cfg.get("num_heads", 4))
    num_layers = int(model_cfg.get("num_layers", 2))
    history_len = int(model_cfg.get("history_len", 3))
    terrain_dim = int(model_cfg.get("terrain_dim", SCAN_DIM))

    anymal_graph = StaticGraphSpec.from_dict(model_cfg["graph"])

    print(f"Building Opset 17 ONNX graph from {args.checkpoint}...")
    onnx_model = build_gnn_onnx_model(
        actor_params=actor_params,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        history_len=history_len,
        terrain_dim=terrain_dim,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    onnx_path = os.path.join(args.out_dir, "policy.onnx")
    onnx.save(onnx_model, onnx_path)
    size_kb = os.path.getsize(onnx_path) / 1024.0
    print(f"Saved & verified ONNX model -> {onnx_path} ({size_kb:.1f} KB)")

    # Flax reference model + CPU ONNX Runtime parity check.
    # RTX GPUs default to TF32 (10-bit mantissa) in JAX matmuls whereas CPU ORT uses IEEE FP32;
    # enforce "highest" precision here so parity checks compare true FP32 math.
    jax.config.update("jax_default_matmul_precision", "highest")
    flax_model = AsymmetricHeteroGNNActorCritic(
        graph=anymal_graph,
        history_len=history_len,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        terrain_dim=terrain_dim,
    )
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(42)

    # 1. ANYmal-C parity check (10 random states)
    anymal_obs_dim = history_len * (6 + 3 * 12) + 3 + terrain_dim
    anymal_max_err = 0.0
    for _ in range(10):
        obs = rng.normal(0.0, 0.5, size=(anymal_obs_dim,)).astype(np.float32)
        flax_mean, _ = flax_model.apply(
            ckpt["params"],
            jnp.asarray(obs[None, :]),
            *anymal_graph.to_jax_arrays(),
            method=flax_model.act_for_graph,
        )
        ort_inputs = build_onnx_inputs_from_obs(obs, anymal_graph, history_len, terrain_dim)
        ort_mean = sess.run(["action_mean"], ort_inputs)[0]
        err = float(np.max(np.abs(np.asarray(flax_mean[0]) - ort_mean)))
        anymal_max_err = max(anymal_max_err, err)

    assert anymal_max_err < 1e-5, f"ANYmal-C ONNX parity failed: max_err={anymal_max_err}"
    print(f"ANYmal-C (J=12) parity max_err = {anymal_max_err:.2e} (< 1e-5 PASS)")

    # 2. Zero-shot Synthetic Hexapod parity check (5 random states)
    hex_graph = make_synthetic_hexapod_graph()
    hex_obs_dim = history_len * (6 + 3 * hex_graph.num_joints) + 3 + terrain_dim
    hex_max_err = 0.0
    for _ in range(5):
        obs = rng.normal(0.0, 0.5, size=(hex_obs_dim,)).astype(np.float32)
        flax_mean, _ = flax_model.apply(
            ckpt["params"],
            jnp.asarray(obs[None, :]),
            *hex_graph.to_jax_arrays(),
            method=flax_model.act_for_graph,
        )
        ort_inputs = build_onnx_inputs_from_obs(obs, hex_graph, history_len, terrain_dim)
        ort_mean = sess.run(["action_mean"], ort_inputs)[0]
        err = float(np.max(np.abs(np.asarray(flax_mean[0]) - ort_mean)))
        hex_max_err = max(hex_max_err, err)

    assert hex_max_err < 1e-5, f"Hexapod ONNX parity failed: max_err={hex_max_err}"
    print(f"Hexapod  (J=18) parity max_err = {hex_max_err:.2e} (< 1e-5 PASS)")

    # 3. CPU Latency benchmark (500 single-step inferences)
    bench_inputs = build_onnx_inputs_from_obs(
        np.zeros((anymal_obs_dim,), dtype=np.float32), anymal_graph, history_len, terrain_dim
    )
    for _ in range(20):
        sess.run(["action_mean"], bench_inputs)
    t0 = time.perf_counter()
    for _ in range(500):
        sess.run(["action_mean"], bench_inputs)
    dt = time.perf_counter() - t0
    ms_per_step = (dt / 500.0) * 1000.0
    print(f"CPU ORT Latency: {ms_per_step:.3f} ms/step ({500.0 / dt:,.0f} Hz)")

    # 4. Save policy_meta.json from ANYmal-C XML + checkpoint
    xml_path = "morpho_v2/assets/anybotics_anymal_c/scene_v2.xml"
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    q_nom = d.qpos[7:].astype(float).tolist()
    joint_names = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)
    ]

    # Verify build_graph_from_mj_model matches saved graph
    fresh_graph = build_graph_from_mj_model(m, d.qpos.copy())
    assert fresh_graph.num_joints == anymal_graph.num_joints

    meta = {
        "checkpoint": args.checkpoint,
        "total_steps_trained": int(ckpt.get("env_steps", 0)),
        "env_cfg": {
            "action_scale": float(env_cfg.get("action_scale", 0.5)),
            "action_clip": float(env_cfg.get("action_clip", 2.5)),
            "action_filter_alpha": float(env_cfg.get("action_filter_alpha", 0.6)),
            "decimation": int(env_cfg.get("decimation", 10)),
            "history_len": history_len,
            "enable_terrain": bool(env_cfg.get("enable_terrain", True)),
        },
        "model_cfg": {
            "d_model": d_model,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "history_len": history_len,
            "terrain_dim": terrain_dim,
        },
        "scan_cfg": {
            "nx": SCAN_NX,
            "ny": SCAN_NY,
            "dx": SCAN_DX,
            "dy": SCAN_DY,
            "x_min": SCAN_X_MIN,
            "y_min": SCAN_Y_MIN,
            "nominal_base_z": NOMINAL_BASE_Z,
        },
        "q_nom": q_nom,
        "joint_names": joint_names,
        "anymal_graph": anymal_graph.to_dict(),
    }
    meta_path = os.path.join(args.out_dir, "policy_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
