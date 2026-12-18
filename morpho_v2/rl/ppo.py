"""Pure-JAX Asymmetric Actor-Critic PPO trainer for Morpho-V2."""

from __future__ import annotations

import os
import pickle
import time
from typing import Any, Dict, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from .env_anymal import AnymalEnv, EnvState
from .networks import (
    AsymmetricHeteroGNNActorCritic,
    AsymmetricMLPActorCritic,
    RunningMeanStd,
    gaussian_entropy,
    gaussian_log_prob,
    transfer_flat_params_to_terrain,
)
from .tb_logger import TBLogger


@struct.dataclass
class PPOConfig:
    """PPO training hyperparameters."""

    num_envs: int = 2048
    rollout_steps: int = 24  # 49,152 env steps per PPO update
    total_steps: int = 50_000_000
    num_epochs: int = 5
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0015
    lr_init: float = 8.0e-4
    lr_end: float = 1.0e-4
    max_grad_norm: float = 1.0
    seed: int = 0
    log_interval: int = 20
    save_interval: int = 100
    checkpoint_dir: str = "morpho_v2/checkpoints/flat_mlp"
    tb_log_dir: Optional[str] = None
    resume_from: Optional[str] = None
    warm_start_from: Optional[str] = None
    reset_log_std: Optional[float] = None


@struct.dataclass
class TrainState:
    """Full GPU-resident PPO training state."""

    params: Any
    opt_state: optax.OptState
    actor_rms: RunningMeanStd
    critic_rms: RunningMeanStd
    env_state: EnvState
    rng: jax.Array
    update_idx: jax.Array


def save_checkpoint(path: str, payload: Dict[str, Any]) -> None:
    """Serialize training weights and normalizer stats to disk as portable NumPy arrays."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cpu_payload = jax.tree_util.tree_map(
        lambda x: np.asarray(x) if isinstance(x, jax.Array) else x, payload
    )
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(cpu_payload, f)
    os.replace(tmp_path, path)


def load_checkpoint(path: str) -> Dict[str, Any]:
    """Load a saved checkpoint dictionary."""
    with open(path, "rb") as f:
        return pickle.load(f)


def _compute_gae(
    rewards: jax.Array,
    values: jax.Array,
    last_val: jax.Array,
    term_vals: jax.Array,
    dones: jax.Array,
    terminated: jax.Array,
    truncated: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> Tuple[jax.Array, jax.Array]:
    """Truncation-aware Generalized Advantage Estimation.

    - On `terminated` (fell / unstable): bootstrap value is masked to 0.
    - On `truncated` (time limit): bootstrap uses `V(terminal_critic_obs)` while
      zeroing the GAE carry across episode boundaries (`1 - done`).
    """

    def scan_fn(carry, inputs):
        gae_next, v_next_carry = carry
        rew, val, term_val, done, term, trunc = inputs
        next_v = jnp.where(trunc > 0.5, term_val, v_next_carry)
        delta = rew + gamma * (1.0 - term) * next_v - val
        gae = delta + gamma * gae_lambda * (1.0 - done) * gae_next
        return (gae, val), gae

    init_carry = (jnp.zeros_like(last_val), last_val)
    _, advantages = jax.lax.scan(
        scan_fn,
        init_carry,
        (rewards, values, term_vals, dones, terminated, truncated),
        reverse=True,
    )
    returns = advantages + values
    return advantages, returns


def train_ppo(
    env: AnymalEnv,
    model: Union[AsymmetricMLPActorCritic, AsymmetricHeteroGNNActorCritic],
    cfg: PPOConfig,
) -> TrainState:
    """Train an Asymmetric Actor-Critic policy on MJX with PPO."""
    steps_per_update = cfg.num_envs * cfg.rollout_steps
    num_updates = max(1, cfg.total_steps // steps_per_update)
    total_grad_steps = num_updates * cfg.num_epochs * cfg.num_minibatches

    if (cfg.num_envs * cfg.rollout_steps) % cfg.num_minibatches != 0:
        raise ValueError(
            "num_envs * rollout_steps must be divisible by num_minibatches."
        )

    lr_schedule = optax.linear_schedule(
        init_value=cfg.lr_init,
        end_value=cfg.lr_end,
        transition_steps=total_grad_steps,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(lr_schedule, eps=1e-5),
    )

    rng = jax.random.PRNGKey(cfg.seed)
    rng, k_init, k_env = jax.random.split(rng, 3)

    dummy_a = jnp.zeros((1, env.actor_obs_dim), dtype=jnp.float32)
    dummy_c = jnp.zeros((1, env.critic_obs_dim), dtype=jnp.float32)
    params = model.init(k_init, dummy_a, dummy_c)
    actor_rms = RunningMeanStd.create(env.actor_obs_dim)
    critic_rms = RunningMeanStd.create(env.critic_obs_dim)

    if cfg.resume_from:
        ckpt = load_checkpoint(cfg.resume_from)
        params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
        actor_rms = RunningMeanStd(
            mean=jnp.asarray(ckpt["actor_rms"]["mean"], dtype=jnp.float32),
            var=jnp.asarray(ckpt["actor_rms"]["var"], dtype=jnp.float32),
            count=jnp.float32(ckpt["actor_rms"]["count"]),
        )
        critic_rms = RunningMeanStd(
            mean=jnp.asarray(ckpt["critic_rms"]["mean"], dtype=jnp.float32),
            var=jnp.asarray(ckpt["critic_rms"]["var"], dtype=jnp.float32),
            count=jnp.float32(ckpt["critic_rms"]["count"]),
        )
        print(
            f"[PPO] Resumed weights & RMS from {cfg.resume_from} "
            f"(prev steps={ckpt.get('env_steps', 0):,})"
        )
    elif cfg.warm_start_from:
        ckpt = load_checkpoint(cfg.warm_start_from)
        flat_params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
        params = transfer_flat_params_to_terrain(
            flat_params, params, privileged_dim=env.PRIVILEGED_DIM
        )
        p_cmd_dim = env.actor_obs_dim - env.terrain_dim
        priv_dim = env.PRIVILEGED_DIM
        flat_mean = jnp.asarray(ckpt["critic_rms"]["mean"], dtype=jnp.float32)
        flat_var = jnp.asarray(ckpt["critic_rms"]["var"], dtype=jnp.float32)
        terr_mean = jnp.zeros((env.critic_obs_dim,), dtype=jnp.float32)
        terr_var = jnp.ones((env.critic_obs_dim,), dtype=jnp.float32)
        terr_mean = terr_mean.at[:p_cmd_dim].set(flat_mean[:p_cmd_dim])
        terr_var = terr_var.at[:p_cmd_dim].set(flat_var[:p_cmd_dim])
        priv_s = env.actor_obs_dim
        terr_mean = terr_mean.at[priv_s : priv_s + priv_dim].set(
            flat_mean[p_cmd_dim : p_cmd_dim + priv_dim]
        )
        terr_var = terr_var.at[priv_s : priv_s + priv_dim].set(
            flat_var[p_cmd_dim : p_cmd_dim + priv_dim]
        )
        critic_rms = RunningMeanStd(
            mean=terr_mean,
            var=terr_var,
            count=jnp.float32(ckpt["critic_rms"]["count"]),
        )
        print(
            f"[PPO] Warm-started terrain model from {cfg.warm_start_from} "
            f"(zero-loss Phase 1 -> Phase 2 transfer)"
        )

    if cfg.reset_log_std is not None and isinstance(model, AsymmetricHeteroGNNActorCritic):
        inner = {k: v for k, v in params["params"].items()}
        inner["role_log_std"] = jnp.full((3,), cfg.reset_log_std, dtype=jnp.float32)
        params = {**params, "params": inner}
        print(
            f"[PPO] Reset role_log_std -> {cfg.reset_log_std:.2f} "
            f"(std={float(np.exp(cfg.reset_log_std)):.3f})"
        )

    opt_state = optimizer.init(params)
    total_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    actor_param_tree = {k: v for k, v in params["params"].items() if k != "critic_net"}
    actor_params = sum(x.size for x in jax.tree_util.tree_leaves(actor_param_tree))

    use_actor_rms = not isinstance(model, AsymmetricHeteroGNNActorCritic)

    v_reset = jax.vmap(env.reset)
    v_step = jax.vmap(env.step)
    env_state = v_reset(jax.random.split(k_env, cfg.num_envs))

    train_state = TrainState(
        params=params,
        opt_state=opt_state,
        actor_rms=actor_rms,
        critic_rms=critic_rms,
        env_state=env_state,
        rng=rng,
        update_idx=jnp.int32(0),
    )

    batch_size = cfg.num_envs * cfg.rollout_steps
    mb_size = batch_size // cfg.num_minibatches

    def train_step(ts: TrainState, _=None) -> Tuple[TrainState, Dict[str, jax.Array]]:
        # Snapshot RMS so rollout log_prob and PPO update share identical normalization
        actor_rms = ts.actor_rms
        critic_rms = ts.critic_rms

        def rollout_fn(carry, _):
            e_state, k = carry
            k, k_act = jax.random.split(k)
            norm_a = actor_rms.normalize(e_state.actor_obs)
            norm_c = critic_rms.normalize(e_state.critic_obs)
            mean, log_std, val = model.apply(ts.params, norm_a, norm_c)
            eps = jax.random.normal(k_act, mean.shape)
            action = mean + jnp.exp(log_std) * eps
            log_prob = gaussian_log_prob(action, mean, log_std)

            next_e_state = v_step(e_state, action)
            transition = (
                e_state.actor_obs,
                e_state.critic_obs,
                next_e_state.terminal_critic_obs,
                action,
                log_prob,
                val,
                next_e_state.reward,
                next_e_state.done,
                next_e_state.terminated,
                next_e_state.truncated,
                next_e_state.metrics,
            )
            return (next_e_state, k), transition

        rng_step, k_rollout, k_perm = jax.random.split(ts.rng, 3)
        (next_env_state, _), traj = jax.lax.scan(
            rollout_fn,
            (ts.env_state, k_rollout),
            None,
            length=cfg.rollout_steps,
        )
        (
            actor_obs_b,
            critic_obs_b,
            term_critic_obs_b,
            actions_b,
            old_log_probs_b,
            values_b,
            rewards_b,
            dones_b,
            terminated_b,
            truncated_b,
            env_metrics_b,
        ) = traj

        last_val = model.apply(
            ts.params,
            critic_rms.normalize(next_env_state.critic_obs),
            method=model.value,
        )
        term_vals_b = model.apply(
            ts.params,
            critic_rms.normalize(term_critic_obs_b),
            method=model.value,
        )

        advantages_b, returns_b = _compute_gae(
            rewards=rewards_b,
            values=values_b,
            last_val=last_val,
            term_vals=term_vals_b,
            dones=dones_b,
            terminated=terminated_b,
            truncated=truncated_b,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
        )

        # Flatten (T, B, ...) -> (T * B, ...)
        flat_a_obs = actor_obs_b.reshape(batch_size, env.actor_obs_dim)
        flat_c_obs = critic_obs_b.reshape(batch_size, env.critic_obs_dim)
        flat_actions = actions_b.reshape(batch_size, env.action_dim)
        flat_old_lp = old_log_probs_b.reshape(batch_size)
        flat_adv = advantages_b.reshape(batch_size)
        flat_ret = returns_b.reshape(batch_size)

        def loss_fn(p, mb_a_obs, mb_c_obs, mb_act, mb_old_lp, mb_adv, mb_ret):
            norm_a = actor_rms.normalize(mb_a_obs)
            norm_c = critic_rms.normalize(mb_c_obs)
            mean, log_std, val = model.apply(p, norm_a, norm_c)
            new_lp = gaussian_log_prob(mb_act, mean, log_std)
            ent = jnp.mean(gaussian_entropy(log_std))

            log_ratio = new_lp - mb_old_lp
            ratio = jnp.exp(log_ratio)
            norm_adv = (mb_adv - jnp.mean(mb_adv)) / (jnp.std(mb_adv) + 1e-8)

            pg_loss1 = -norm_adv * ratio
            pg_loss2 = -norm_adv * jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
            pg_loss = jnp.mean(jnp.maximum(pg_loss1, pg_loss2))

            v_loss = 0.5 * jnp.mean(jnp.square(val - mb_ret))
            total_loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent

            approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
            clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > cfg.clip_eps).astype(jnp.float32))
            mean_std = jnp.mean(jnp.exp(log_std))
            return total_loss, (pg_loss, v_loss, ent, approx_kl, clip_frac, mean_std)

        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

        def epoch_fn(carry, epoch_key):
            p, o_state = carry
            perm = jax.random.permutation(epoch_key, batch_size)
            mb_idx = perm.reshape(cfg.num_minibatches, mb_size)

            def mb_fn(mb_carry, idx):
                cur_p, cur_o = mb_carry
                (_, aux), grads = grad_fn(
                    cur_p,
                    flat_a_obs[idx],
                    flat_c_obs[idx],
                    flat_actions[idx],
                    flat_old_lp[idx],
                    flat_adv[idx],
                    flat_ret[idx],
                )
                updates, next_o = optimizer.update(grads, cur_o, cur_p)
                next_p = optax.apply_updates(cur_p, updates)
                return (next_p, next_o), aux

            (p, o_state), aux_mb = jax.lax.scan(mb_fn, (p, o_state), mb_idx)
            return (p, o_state), aux_mb

        epoch_keys = jax.random.split(k_perm, cfg.num_epochs)
        (new_params, new_opt_state), aux_epochs = jax.lax.scan(
            epoch_fn, (ts.params, ts.opt_state), epoch_keys
        )

        # Update observation RMS *after* PPO epochs so rollout vs update ratios stay exact
        # Keep actor_rms at identity (0, 1) for Metric HeteroGNN to preserve physical units
        new_actor_rms = actor_rms.update(flat_a_obs) if use_actor_rms else actor_rms
        new_critic_rms = critic_rms.update(flat_c_obs)

        pg_l, v_l, ent_l, kl_l, clip_l, std_l = [jnp.mean(x) for x in aux_epochs]

        if isinstance(model, AsymmetricHeteroGNNActorCritic):
            role_ls = jnp.clip(
                new_params["params"]["role_log_std"],
                model.min_log_std,
                model.max_log_std,
            )
            std_by_role = jnp.exp(role_ls)
        else:
            joint_ls = jnp.clip(
                new_params["params"]["log_std"],
                model.min_log_std,
                model.max_log_std,
            )
            joint_std = jnp.exp(joint_ls)
            std_by_role = jnp.array(
                [
                    jnp.mean(joint_std[0::3]),
                    jnp.mean(joint_std[1::3]),
                    jnp.mean(joint_std[2::3]),
                ],
                dtype=jnp.float32,
            )

        stats = {
            k: (
                jnp.max(v)
                if k == "torque_max"
                else jnp.mean(v, axis=(0, 1))
            )
            for k, v in env_metrics_b.items()
        }
        stats.update(
            {
                "step_rew": jnp.mean(rewards_b),
                "lin_err": jnp.mean(env_metrics_b["lin_vel_err"]),
                "ang_err": jnp.mean(env_metrics_b["ang_vel_err"]),
                "track_lin": jnp.mean(env_metrics_b["track_lin_vel"]),
                "air_time": jnp.mean(env_metrics_b["feet_air_time"]),
                "term_per_1k": jnp.mean(terminated_b) * 1000.0,
                "crash_per_1k": jnp.mean(env_metrics_b["crashed"]) * 1000.0,
                "fall_per_1k": jnp.mean(env_metrics_b["fell"]) * 1000.0,
                "trunc_per_1k": jnp.mean(truncated_b) * 1000.0,
                "pg_loss": pg_l,
                "v_loss": v_l,
                "entropy": ent_l,
                "kl": kl_l,
                "clip_frac": clip_l,
                "std": std_l,
                "std_by_role": std_by_role,
            }
        )

        next_ts = TrainState(
            params=new_params,
            opt_state=new_opt_state,
            actor_rms=new_actor_rms,
            critic_rms=new_critic_rms,
            env_state=next_env_state,
            rng=rng_step,
            update_idx=ts.update_idx + 1,
        )
        return next_ts, stats

    jit_step = jax.jit(train_step)

    @jax.jit
    def run_chunk(ts: TrainState) -> Tuple[TrainState, Dict[str, jax.Array]]:
        return jax.lax.scan(train_step, ts, None, length=cfg.log_interval)

    print(
        f"Starting Asymmetric PPO | envs={cfg.num_envs}, rollout={cfg.rollout_steps} "
        f"({steps_per_update:,} steps/update) | total={num_updates * steps_per_update:,} steps"
    )
    rms_mode = "Welford" if use_actor_rms else "identity (metric GNN)"
    print(
        f"Actor obs={env.actor_obs_dim}, Critic obs={env.critic_obs_dim}, "
        f"Action={env.action_dim} | Actor params={actor_params:,} (Total={total_params:,}) "
        f"| actor_rms={rms_mode} | Checkpoints -> {cfg.checkpoint_dir}"
    )
    header = (
        f"{'upd':>5} | {'steps':>10} | {'SPS':>8} | {'rew':>7} | {'lin_err':>7} | "
        f"{'ang_err':>7} | {'trk_v':>5} | {'air_t':>6} | {'z':>5} | {'term/1k':>7} | "
        f"{'std':>5} | {'kl':>6} | {'v_loss':>7}"
    )
    if env.cfg.enable_terrain and env.cfg.terminate_on_crash:
        header = f"{header} | {'crsh/1k':>7}"
    if env.cfg.enable_terrain:
        header = f"{header} | {'lvl':>4}"
    print(header)
    print("-" * len(header))

    tb = TBLogger(cfg.tb_log_dir, enabled=cfg.tb_log_dir is not None)
    best_rew = -float("inf")
    updates_done = 0
    t_start = time.time()

    try:
        while updates_done < num_updates:
            t_chunk = time.time()
            if num_updates - updates_done >= cfg.log_interval:
                train_state, chunk_stats = run_chunk(train_state)
                chunk_len = cfg.log_interval
            else:
                train_state, step_stats = jit_step(train_state)
                chunk_stats = {k: v[None] for k, v in step_stats.items()}
                chunk_len = 1

            jax.block_until_ready(train_state.params)
            dt = time.time() - t_chunk
            updates_done += chunk_len
            env_steps = updates_done * steps_per_update
            sps = (chunk_len * steps_per_update) / max(dt, 1e-6)

            tb_metrics = {
                k: np.asarray(
                    jnp.max(v, axis=0) if k == "torque_max" else jnp.mean(v, axis=0)
                )
                for k, v in chunk_stats.items()
            }
            tb_metrics["sps"] = np.asarray(sps, dtype=np.float64)
            tb.log_training_metrics(env_steps, tb_metrics)
            tb.flush()

            m = {k: float(v) for k, v in tb_metrics.items() if v.ndim == 0}
            crash_col = (
                f" | {m['crash_per_1k']:7.2f}"
                if (env.cfg.enable_terrain and env.cfg.terminate_on_crash)
                else ""
            )
            lvl_col = f" | {m['terrain_level']:4.2f}" if env.cfg.enable_terrain else ""
            print(
                f"{updates_done:5d} | {env_steps:10,d} | {sps:8,.0f} | "
                f"{m['step_rew']:7.4f} | {m['lin_err']:7.3f} | {m['ang_err']:7.3f} | "
                f"{m['track_lin']:5.3f} | {m['air_time']:6.3f} | {m['base_z']:5.3f} | "
                f"{m['term_per_1k']:7.2f} | {m['std']:5.3f} | {m['kl']:6.4f} | {m['v_loss']:7.4f}"
                f"{crash_col}{lvl_col}"
            )

            if isinstance(model, AsymmetricHeteroGNNActorCritic):
                model_cfg = {
                    "arch": "asymmetric_heterognn",
                    "history_len": model.history_len,
                    "d_model": model.d_model,
                    "num_heads": model.num_heads,
                    "num_layers": model.num_layers,
                    "terrain_dim": model.terrain_dim,
                    "critic_hidden": model.critic_hidden,
                    "graph": model.graph.to_dict(),
                }
            else:
                model_cfg = {
                    "arch": "asymmetric_mlp",
                    "action_dim": model.action_dim,
                    "actor_hidden": model.actor_hidden,
                    "critic_hidden": model.critic_hidden,
                }

            ckpt_payload = {
                "params": train_state.params,
                "actor_rms": {
                    "mean": train_state.actor_rms.mean,
                    "var": train_state.actor_rms.var,
                    "count": train_state.actor_rms.count,
                },
                "critic_rms": {
                    "mean": train_state.critic_rms.mean,
                    "var": train_state.critic_rms.var,
                    "count": train_state.critic_rms.count,
                },
                "env_cfg": {
                    "xml_path": env.cfg.xml_path,
                    "decimation": env.cfg.decimation,
                    "action_scale": env.cfg.action_scale,
                    "action_clip": env.cfg.action_clip,
                    "action_filter_alpha": env.cfg.action_filter_alpha,
                    "history_len": env.cfg.history_len,
                    "enable_terrain": env.cfg.enable_terrain,
                },
                "model_cfg": model_cfg,
                "env_steps": env_steps,
                "metrics": m,
            }

            if (updates_done % cfg.save_interval == 0) or (updates_done == num_updates):
                save_checkpoint(os.path.join(cfg.checkpoint_dir, "latest.pkl"), ckpt_payload)
                tb.flush()

            best_score = (
                m["step_rew"] * (1.0 + 0.25 * m["terrain_level"])
                if env.cfg.enable_terrain
                else m["step_rew"]
            )
            if m["fall_per_1k"] < 5.0 and best_score > best_rew and updates_done >= cfg.log_interval:
                best_rew = best_score
                save_checkpoint(os.path.join(cfg.checkpoint_dir, "best.pkl"), ckpt_payload)
    finally:
        tb.close()

    elapsed = time.time() - t_start
    print(f"\nTraining complete in {elapsed / 60.0:.2f} min. Best safe step_rew={best_rew:.4f}")
    return train_state
