"""Fast contract verification for Stage 2 closed-loop MJX HLC + pure ONNX Opset 17 export."""

from __future__ import annotations

import os
import tempfile

import jax
import jax.numpy as jnp
import onnx
import optax

from morpho_v2.rl.hlc_env import (
    AFFORDANCE_DIM,
    EGO_GRID_SIZE,
    INTENT_DIM,
    NUM_POLAR_RAYS,
    PRIV_DIM,
    PROPRIO_DIM,
)
from morpho_v2.rl.hlc_mjx_env import HlcMjxEnv, HlcMjxEnvConfig
from morpho_v2.rl.hlc_networks import HlcActorCritic
from morpho_v2.rl.hlc_ppo import HlcPPOConfig, HlcTrainState, load_hlc_checkpoint, make_hlc_train_step
from morpho_v2.scripts.export_hlc_onnx import build_hlc_onnx_model, verify_and_benchmark_hlc_onnx


def main() -> None:
    print("=== 1. HlcMjxEnv Closed-Loop Rollout (8 envs x 10 HLC steps = 50 MJX steps) ===")
    env = HlcMjxEnv(HlcMjxEnvConfig(episode_length=8))  # Short episode exercises auto-reset!
    v_reset = jax.jit(jax.vmap(env.reset))
    v_step = jax.jit(jax.vmap(env.step))
    B = 8
    st = v_reset(jax.random.split(jax.random.PRNGKey(10), B))
    assert st.obs.ego_grid.shape == (B, EGO_GRID_SIZE, EGO_GRID_SIZE, 3)
    assert st.obs.polar_rays.shape == (B, NUM_POLAR_RAYS, 1)
    assert st.obs.proprio.shape == (B, PROPRIO_DIM)
    assert st.obs.intent.shape == (B, INTENT_DIM)
    assert st.obs.priv_state.shape == (B, PRIV_DIM)
    assert st.affordance_target.shape == (B, AFFORDANCE_DIM)
    x0 = st.ll_state.data.qpos[:, 0].copy()

    fwd_act = jnp.tile(jnp.array([[1.2, 0.0, 0.0]], dtype=jnp.float32), (B, 1))
    dones_seen = 0.0
    for _ in range(10):
        st = v_step(st, fwd_act)
        assert bool(jnp.all(jnp.isfinite(st.reward))), "Non-finite reward!"
        assert bool(jnp.all(jnp.isfinite(st.obs.ego_grid))), "Non-finite ego_grid!"
        dones_seen += float(jnp.sum(st.done))
    dx = float(jnp.mean(jnp.abs(st.ll_state.data.qpos[:, 0] - x0)))
    cmd_norm = float(jnp.mean(jnp.abs(st.ll_state.command)))
    print(f"dx_mean={dx:.3f} m | cmd_abs_mean={cmd_norm:.3f} | auto_resets_seen={int(dones_seen)}")
    assert dones_seen >= 1.0, "Expected at least one auto-reset with episode_length=8!"
    print("PASS: Closed-loop MJX env, LLC cmd injection, zero NaNs & auto-reset verified.")

    print("\n=== 2. Mini Stage 2 Recurrent PPO Update (8 envs x T=4, 1 epoch, 2 mb) ===")
    model = HlcActorCritic()
    ckpt = load_hlc_checkpoint("morpho_v2/checkpoints/hlc_stage1/best.pkl")
    params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
    p_before = jax.tree_util.tree_leaves(params)[0].copy()

    cfg = HlcPPOConfig(num_envs=8, rollout_steps=4, num_epochs=1, num_minibatches=2)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1.5e-4))
    es = v_reset(jax.random.split(jax.random.PRNGKey(20), cfg.num_envs))
    ts = HlcTrainState(
        params=params,
        opt_state=opt.init(params),
        env_state=es,
        h_state=jnp.zeros((cfg.num_envs, model.hidden_dim), dtype=jnp.float32),
        prev_done=jnp.zeros((cfg.num_envs,), dtype=jnp.float32),
        rng=jax.random.PRNGKey(21),
        update_idx=jnp.int32(0),
    )
    train_step = jax.jit(make_hlc_train_step(env, model, cfg, opt))
    ts_after, logs = train_step(ts)
    logs_h = {k: float(v) for k, v in logs.items()}
    assert all(jnp.isfinite(v) for v in logs_h.values()), f"Non-finite logs: {logs_h}"
    p_delta = float(jnp.max(jnp.abs(jax.tree_util.tree_leaves(ts_after.params)[0] - p_before)))
    assert p_delta > 0.0, "Parameters did not update!"
    rounded_logs = {k: round(v, 4) for k, v in logs_h.items()}
    print(f"param_max_delta={p_delta:.2e} | logs={rounded_logs}")
    print("PASS: Stage 2 closed-loop PPO update verified.")

    print("\n=== 3. Pure ONNX Opset 17 Export & 10-Step Recurrent CPU ORT Parity ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_onnx = os.path.join(tmpdir, "high_level_hlc.onnx")
        onnx_model = build_hlc_onnx_model(ckpt["params"], hidden_dim=128)
        onnx.save(onnx_model, tmp_onnx)
        size_kb = os.path.getsize(tmp_onnx) / 1024.0
        cmd_err, aff_err, h_err, lat_ms = verify_and_benchmark_hlc_onnx(
            tmp_onnx, params, hidden_dim=128, num_rollout_steps=10, bench_iters=500
        )
        print(
            f"Size={size_kb:.1f} KB | 10-step max_err: cmd={cmd_err:.2e}, aff={aff_err:.2e}, h={h_err:.2e} | "
            f"CPU ORT={lat_ms:.3f} ms/step ({1000.0 / max(lat_ms, 1e-6):,.0f} Hz)"
        )
        assert max(cmd_err, aff_err, h_err) < 1.0e-5, "ONNX parity exceeded 1e-5!"
    print("PASS: Pure ONNX Opset 17 exporter verified with < 1e-5 recurrent parity!")


if __name__ == "__main__":
    main()
