"""Manual verification tests for Day 2 ANYmal-C MJX environment.

Run manually with:
    python -m morpho_v2.scripts.test_env_anymal
Optional visual check in CPU MuJoCo viewer:
    python -m morpho_v2.scripts.test_env_anymal --viewer
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

from morpho_v2.rl import AnymalEnv, EnvConfig, quat_rotate_inv, yaw_to_quat


def check_contract_and_math(env: AnymalEnv) -> None:
    print("=== 1. Contract & Quaternion Math Check ===")
    assert env.actor_obs_dim == 129, f"Expected 129, got {env.actor_obs_dim}"
    assert env.critic_obs_dim == 137, f"Expected 137, got {env.critic_obs_dim}"
    assert env.action_dim == 12
    assert np.isclose(env.control_dt, 0.02)

    # 90 deg yaw: world +X should become -Y in body frame; gravity [0,0,-1] stays [0,0,-1]
    q_90 = yaw_to_quat(jnp.float32(np.pi / 2.0))
    v_world_x = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    v_body = np.asarray(quat_rotate_inv(q_90, v_world_x))
    assert np.allclose(v_body, [0.0, -1.0, 0.0], atol=1e-5), f"Got {v_body}"

    g_body = np.asarray(quat_rotate_inv(q_90, jnp.array([0.0, 0.0, -1.0])))
    assert np.allclose(g_body, [0.0, 0.0, -1.0], atol=1e-5), f"Got {g_body}"

    print(f"actor_obs_dim={env.actor_obs_dim}, critic_obs_dim={env.critic_obs_dim}")
    print(f"foot_geom_ids={env.foot_geom_ids_np.tolist()} (LF, RF, LH, RH)")
    print("q_nom:", np.round(env._q_nom_np, 3))
    print("PASS: Contract and quaternion math verified.\n")


def check_zero_action_standing(env: AnymalEnv) -> None:
    print("=== 2. Zero-Action Standing Stability (1 env, 250 steps = 5.0s) ===")
    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)

    state = jit_reset(jax.random.PRNGKey(0))
    # Force pure stand command [0, 0, 0] for this deterministic stability check
    zero_cmd = jnp.zeros(3, dtype=jnp.float32)
    state = state.replace(
        command=zero_cmd,
        actor_obs=state.actor_obs.at[-3:].set(zero_cmd),
        critic_obs=state.critic_obs.at[env.actor_obs_dim - 3 : env.actor_obs_dim].set(
            zero_cmd
        ),
    )

    zero_act = jnp.zeros(env.action_dim, dtype=jnp.float32)
    total_reward = 0.0
    terminated_count = 0
    for _ in range(250):
        state = jit_step(state, zero_act)
        total_reward += float(state.reward)
        terminated_count += int(float(state.terminated) > 0.5)

    base_z = float(state.data.qpos[2])
    g_b = np.asarray(state.actor_obs[:3])
    print(f"Final base_z={base_z:.3f} m, g_b={np.round(g_b, 3)}")
    print(f"Total 5s reward={total_reward:.3f}, terminations={terminated_count}")

    assert terminated_count == 0, "Robot fell with zero action!"
    assert 0.48 <= base_z <= 0.60, f"Unexpected standing base_z={base_z:.3f}"
    assert g_b[2] < -0.95, f"Robot tilted unexpectedly: g_b={g_b}"
    print("PASS: ANYmal-C stands cleanly for 5.0 s with zero action.\n")


def check_parallel_throughput(env: AnymalEnv, batch_size: int = 2048, steps: int = 200) -> None:
    print(f"=== 3. Parallel Throughput & Auto-Reset ({batch_size} envs x {steps} steps) ===")
    v_reset = jax.jit(jax.vmap(env.reset))
    v_step = jax.jit(jax.vmap(env.step))

    keys = jax.random.split(jax.random.PRNGKey(42), batch_size)
    states = v_reset(keys)
    assert states.actor_obs.shape == (batch_size, env.actor_obs_dim)
    assert states.critic_obs.shape == (batch_size, env.critic_obs_dim)

    def rollout_fn(st, rng):
        def body(carry, _):
            s, k = carry
            k, sub = jax.random.split(k)
            acts = jax.random.uniform(
                sub, (batch_size, env.action_dim), minval=-0.4, maxval=0.4
            )
            ns = v_step(s, acts)
            return (ns, k), (ns.done, ns.terminated, ns.reward)

        (final_s, _), (dones, terms, rews) = jax.lax.scan(
            body, (st, rng), None, length=steps
        )
        return final_s, dones, terms, rews

    jit_rollout = jax.jit(rollout_fn)

    t0 = time.time()
    s1, d1, t_arr1, r1 = jit_rollout(states, jax.random.PRNGKey(1))
    s1.actor_obs.block_until_ready()
    t1 = time.time()

    s2, d2, t_arr2, r2 = jit_rollout(s1, jax.random.PRNGKey(2))
    s2.actor_obs.block_until_ready()
    t2 = time.time()

    dt = t2 - t1
    policy_sps = (batch_size * steps) / dt
    physics_sps = policy_sps * env.cfg.decimation

    assert not bool(jnp.any(jnp.isnan(s2.actor_obs))), "NaN in actor_obs!"
    assert not bool(jnp.any(jnp.isnan(s2.critic_obs))), "NaN in critic_obs!"
    assert not bool(jnp.any(jnp.isnan(r2))), "NaN in rewards!"

    print(f"JIT compile + 1st rollout: {t1 - t0:.2f}s")
    print(f"2nd rollout ({batch_size} x {steps} policy steps): {dt:.2f}s")
    print(f"Throughput: {policy_sps:,.0f} policy steps/s | {physics_sps:,.0f} physics steps/s")
    print(
        f"Auto-resets observed: {int(jnp.sum(d2))} "
        f"(terminations={int(jnp.sum(t_arr2))}), mean step reward={float(jnp.mean(r2)):.5f}"
    )
    print("Sample metrics:", {k: round(float(jnp.mean(v)), 4) for k, v in s2.metrics.items()})
    print("PASS: Parallel vmap rollout + auto-reset clean with zero NaNs.\n")


def run_viewer_sanity(env: AnymalEnv) -> None:
    print("=== 4. Visual Sanity Check in MuJoCo Viewer (close window to exit) ===")
    m = env.mj_model
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    q_nom = env._q_nom_np.copy()
    d.ctrl[:] = q_nom

    with mujoco.viewer.launch_passive(m, d) as viewer:
        t_start = time.time()
        while viewer.is_running():
            step_start = time.time()
            elapsed = step_start - t_start
            # 0-2s: hold nominal stance; >2s: gentle symmetric hip flexion test
            if elapsed < 2.0:
                action = np.zeros(12, dtype=np.float32)
            else:
                phase = 2.0 * np.pi * 1.0 * (elapsed - 2.0)
                s = 0.25 * np.sin(phase)
                action = np.array(
                    [0, s, -s, 0, -s, s, 0, s, -s, 0, -s, s], dtype=np.float32
                )

            d.ctrl[:] = q_nom + env.cfg.action_scale * action
            for _ in range(env.cfg.decimation):
                mujoco.mj_step(m, d)
            viewer.sync()

            rem = env.control_dt - (time.time() - step_start)
            if rem > 0:
                time.sleep(rem)


def check_dr_and_pushes(batch_size: int = 32, steps: int = 20) -> None:
    print(f"=== 4. Day 4 Domain Randomization & Pushes ({batch_size} envs x {steps} steps) ===")
    dr_cfg = EnvConfig(
        enable_dr=True,
        enable_pushes=True,
        obs_noise_scale=1.0,
        push_interval_steps=10,
    )
    dr_env = AnymalEnv(dr_cfg)
    v_reset = jax.jit(jax.vmap(dr_env.reset))
    v_step = jax.jit(jax.vmap(dr_env.step))

    states = v_reset(jax.random.split(jax.random.PRNGKey(7), batch_size))
    frictions = np.asarray(states.dr_friction)
    masses = np.asarray(states.dr_mass_scale)
    kps = np.asarray(states.dr_kp_scale)

    assert np.std(frictions) > 1e-3, "Expected randomized friction across envs!"
    assert np.std(masses) > 1e-3, "Expected randomized mass across envs!"
    assert np.std(kps) > 1e-3, "Expected randomized actuator kp across envs!"
    assert (frictions >= dr_cfg.dr_friction_range[0]).all() and (
        frictions <= dr_cfg.dr_friction_range[1]
    ).all()
    assert (masses >= dr_cfg.dr_mass_scale_range[0]).all() and (
        masses <= dr_cfg.dr_mass_scale_range[1]
    ).all()
    assert (kps >= dr_cfg.dr_kp_scale_range[0]).all() and (
        kps <= dr_cfg.dr_kp_scale_range[1]
    ).all()

    zero_acts = jnp.zeros((batch_size, dr_env.action_dim), dtype=jnp.float32)
    for _ in range(steps):
        states = v_step(states, zero_acts)

    assert not bool(jnp.any(jnp.isnan(states.actor_obs))), "NaN in DR actor_obs!"
    assert not bool(jnp.any(jnp.isnan(states.critic_obs))), "NaN in DR critic_obs!"
    assert not bool(jnp.any(jnp.isnan(states.reward))), "NaN in DR rewards!"
    print(
        f"DR ranges OK: friction=[{frictions.min():.2f}, {frictions.max():.2f}], "
        f"mass_scale=[{masses.min():.2f}, {masses.max():.2f}], "
        f"kp_scale=[{kps.min():.2f}, {kps.max():.2f}]"
    )
    print("PASS: Day 4 DR & push rollouts clean with zero NaNs.\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--viewer", action="store_true", help="Launch CPU MuJoCo viewer check")
    args = parser.parse_args()

    env = AnymalEnv(EnvConfig())
    check_contract_and_math(env)
    check_zero_action_standing(env)
    check_parallel_throughput(env)
    check_dr_and_pushes()
    if args.viewer:
        run_viewer_sanity(env)


if __name__ == "__main__":
    main()
