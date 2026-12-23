"""Pure-JAX Recurrent PPO + Auxiliary Affordance BCE trainer for Stage 1 HLC."""

from __future__ import annotations

import os
import pickle
import time
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from .hlc_env import (
    AFFORDANCE_DIM,
    EGO_GRID_SIZE,
    INTENT_DIM,
    NUM_POLAR_RAYS,
    PRIV_DIM,
    PROPRIO_DIM,
    HlcEnvState,
    HlcSurrogateEnv,
)
from .hlc_networks import HlcActorCritic, apply_hlc_sequence
from .networks import gaussian_entropy, gaussian_log_prob
from .tb_logger import TBLogger


@struct.dataclass
class HlcPPOConfig:
    """Hyperparameters for Stage 1 recurrent HLC PPO training."""

    num_envs: int = 4096
    rollout_steps: int = 32  # 131,072 HLC steps / update
    total_steps: int = 30_000_000
    num_epochs: int = 4
    num_minibatches: int = 8  # Splits envs into 8 x 512 BPTT chunks (all T=32 kept intact)
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    aff_coef: float = 0.5
    ent_coef: float = 0.005
    lr_init: float = 5.0e-4
    lr_end: float = 5.0e-5
    max_grad_norm: float = 1.0
    seed: int = 0
    log_interval: int = 10
    save_interval: int = 50
    checkpoint_dir: str = "morpho_v2/checkpoints/hlc_stage1"
    tb_log_dir: Optional[str] = None
    resume_from: Optional[str] = None
    reset_log_std: Optional[float] = None
    min_best_update: int = 10
    stage_name: str = "Stage 1"
    tb_prefix: str = "hlc_stage1"


@struct.dataclass
class HlcTrainState:
    """Full GPU-resident HLC training state (Stage 1 & Stage 2)."""

    params: Any
    opt_state: optax.OptState
    env_state: Any
    h_state: jax.Array      # (B, 128)
    prev_done: jax.Array    # (B,)
    rng: jax.Array
    update_idx: jax.Array


def save_hlc_checkpoint(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cpu_payload = jax.tree_util.tree_map(
        lambda x: np.asarray(x) if isinstance(x, jax.Array) else x, payload
    )
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(cpu_payload, f)
    os.replace(tmp_path, path)


def load_hlc_checkpoint(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)


def _compute_gae(
    rewards: jax.Array,     # (T, B)
    values: jax.Array,      # (T, B)
    last_val: jax.Array,    # (B,)
    dones: jax.Array,       # (T, B)
    terminated: jax.Array,  # (T, B)
    gamma: float,
    gae_lambda: float,
) -> Tuple[jax.Array, jax.Array]:
    def scan_fn(carry, inputs):
        gae_next, v_next = carry
        rew, val, done, term = inputs
        delta = rew + gamma * (1.0 - term) * v_next - val
        gae = delta + gamma * gae_lambda * (1.0 - done) * gae_next
        return (gae, val), gae

    _, advantages = jax.lax.scan(
        scan_fn,
        (jnp.zeros_like(last_val), last_val),
        (rewards, values, dones, terminated),
        reverse=True,
    )
    return advantages, advantages + values


def _bce_with_logits(logits: jax.Array, targets: jax.Array) -> jax.Array:
    return jnp.maximum(logits, 0.0) - logits * targets + jnp.log1p(jnp.exp(-jnp.abs(logits)))


def make_hlc_train_step(env: Any, model: HlcActorCritic, cfg: HlcPPOConfig, optimizer):
    """Build pure-JAX compiled PPO update step (reusable by tests & train_hlc_stage1.py)."""
    v_step = jax.vmap(env.step)
    env_mb = cfg.num_envs // cfg.num_minibatches

    def train_step(ts: HlcTrainState, _=None) -> Tuple[HlcTrainState, Dict[str, jax.Array]]:
        h_init_rollout = ts.h_state

        def rollout_fn(carry, _):
            e_state, h_cur, d_prev, k = carry
            k, k_act = jax.random.split(k)
            h_masked = h_cur * (1.0 - d_prev[:, None])
            obs = e_state.obs

            act_mean, act_log_std, _, val, h_next = model.apply(
                ts.params,
                obs.ego_grid,
                obs.polar_rays,
                obs.proprio,
                obs.intent,
                obs.priv_state,
                h_masked,
            )
            eps = jax.random.normal(k_act, act_mean.shape)
            raw_act = act_mean + jnp.exp(act_log_std) * eps
            log_prob = gaussian_log_prob(raw_act, act_mean, act_log_std)

            next_e_state = v_step(e_state, raw_act)
            tr = (
                obs.ego_grid,
                obs.polar_rays,
                obs.proprio,
                obs.intent,
                obs.priv_state,
                d_prev,
                e_state.affordance_target,
                raw_act,
                log_prob,
                val,
                next_e_state.reward,
                next_e_state.done,
                next_e_state.terminated,
                next_e_state.metrics,
            )
            return (next_e_state, h_next, next_e_state.done, k), tr

        (end_env, end_h, end_done, rng), traj = jax.lax.scan(
            rollout_fn,
            (ts.env_state, ts.h_state, ts.prev_done, ts.rng),
            None,
            length=cfg.rollout_steps,
        )
        (
            ego_s,
            ray_s,
            prop_s,
            int_s,
            priv_s,
            d_prev_s,
            aff_tgt_s,
            act_s,
            logp_s,
            val_s,
            rew_s,
            done_s,
            term_s,
            m_s,
        ) = traj

        # Bootstrap value at end of rollout
        end_h_masked = end_h * (1.0 - end_done[:, None])
        _, _, _, last_val, _ = model.apply(
            ts.params,
            end_env.obs.ego_grid,
            end_env.obs.polar_rays,
            end_env.obs.proprio,
            end_env.obs.intent,
            end_env.obs.priv_state,
            end_h_masked,
        )
        adv_s, ret_s = _compute_gae(rew_s, val_s, last_val, done_s, term_s, cfg.gamma, cfg.gae_lambda)
        adv_s = (adv_s - jnp.mean(adv_s)) / (jnp.std(adv_s) + 1.0e-8)

        # e_state.affordance_target matches obs_t identically on every step (including terminal steps)
        valid_aff = jnp.ones_like(done_s, dtype=jnp.float32)

        def loss_fn(params, mb_ego, mb_ray, mb_prop, mb_int, mb_priv, mb_dp, mb_h0,
                    mb_aff, mb_act, mb_old_logp, mb_adv, mb_ret, mb_val_aff):
            means, log_stds, aff_logits, vals, _ = apply_hlc_sequence(
                model, params, mb_ego, mb_ray, mb_prop, mb_int, mb_priv, mb_dp, mb_h0
            )
            new_logp = gaussian_log_prob(mb_act, means, log_stds[:, None, :])
            ratio = jnp.exp(new_logp - mb_old_logp)
            pg1 = -mb_adv * ratio
            pg2 = -mb_adv * jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
            pg_loss = jnp.mean(jnp.maximum(pg1, pg2))

            v_loss = 0.5 * jnp.mean(jnp.square(vals - mb_ret))
            ent = jnp.mean(gaussian_entropy(log_stds))

            bce_elem = _bce_with_logits(aff_logits, mb_aff)
            w_mask = mb_val_aff[..., None]
            aff_loss = jnp.sum(bce_elem * w_mask) / jnp.maximum(jnp.sum(w_mask) * AFFORDANCE_DIM, 1.0)
            aff_pred = (aff_logits > 0.0).astype(jnp.float32)
            aff_acc = jnp.sum((aff_pred == mb_aff).astype(jnp.float32) * w_mask) / jnp.maximum(
                jnp.sum(w_mask) * AFFORDANCE_DIM, 1.0
            )

            total_loss = pg_loss + cfg.vf_coef * v_loss + cfg.aff_coef * aff_loss - cfg.ent_coef * ent
            approx_kl = jnp.mean((ratio - 1.0) - (new_logp - mb_old_logp))
            return total_loss, (pg_loss, v_loss, aff_loss, aff_acc, ent, approx_kl, jnp.mean(jnp.exp(log_stds)))

        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

        # Keep full (T=32) temporal chunks intact while shuffling across environment indices
        def epoch_fn(carry, _):
            params, opt_state, k = carry
            k, k_perm = jax.random.split(k)
            perm = jax.random.permutation(k_perm, cfg.num_envs)

            def mb_fn(mb_carry, mb_idx):
                p, os_ = mb_carry
                idx = jax.lax.dynamic_slice_in_dim(perm, mb_idx * env_mb, env_mb)
                (_, aux), grads = grad_fn(
                    p,
                    ego_s[:, idx],
                    ray_s[:, idx],
                    prop_s[:, idx],
                    int_s[:, idx],
                    priv_s[:, idx],
                    d_prev_s[:, idx],
                    h_init_rollout[idx],
                    aff_tgt_s[:, idx],
                    act_s[:, idx],
                    logp_s[:, idx],
                    adv_s[:, idx],
                    ret_s[:, idx],
                    valid_aff[:, idx],
                )
                updates, os_new = optimizer.update(grads, os_, p)
                p_new = optax.apply_updates(p, updates)
                return (p_new, os_new), aux

            (params, opt_state), aux_mb = jax.lax.scan(
                mb_fn, (params, opt_state), jnp.arange(cfg.num_minibatches)
            )
            return (params, opt_state, k), aux_mb

        (new_params, new_opt_state, rng), aux_ep = jax.lax.scan(
            epoch_fn, (ts.params, ts.opt_state, rng), None, length=cfg.num_epochs
        )
        pg_l, v_l, aff_l, aff_a, ent_l, kl_l, std_l = [jnp.mean(x) for x in aux_ep]

        logs = {
            "step_rew": jnp.mean(m_s["reward"]),
            "coll_per_1k": jnp.mean(m_s["collided"]) * 1000.0,
            "new_cell": jnp.mean(m_s["new_cell"]),
            "obs_dist": jnp.mean(m_s["obs_dist"]),
            "on_stair": jnp.mean(m_s["on_stair"]),
            "pg_loss": pg_l,
            "v_loss": v_l,
            "aff_bce": aff_l,
            "aff_acc": aff_a,
            "entropy": ent_l,
            "approx_kl": kl_l,
            "action_std": std_l,
        }
        if "fell" in m_s:
            logs["fell_per_1k"] = jnp.mean(m_s["fell"]) * 1000.0
        new_ts = HlcTrainState(
            params=new_params,
            opt_state=new_opt_state,
            env_state=end_env,
            h_state=end_h,
            prev_done=end_done,
            rng=rng,
            update_idx=ts.update_idx + 1,
        )
        return new_ts, logs

    return train_step


def train_hlc_ppo(env: Any, model: HlcActorCritic, cfg: HlcPPOConfig) -> HlcTrainState:
    steps_per_update = cfg.num_envs * cfg.rollout_steps
    num_updates = max(1, cfg.total_steps // steps_per_update)
    total_grad_steps = num_updates * cfg.num_epochs * cfg.num_minibatches

    if cfg.num_envs % cfg.num_minibatches != 0:
        raise ValueError("num_envs must be divisible by num_minibatches.")

    lr_sched = optax.linear_schedule(cfg.lr_init, cfg.lr_end, total_grad_steps)
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(lr_sched, eps=1.0e-5),
    )

    rng = jax.random.PRNGKey(cfg.seed)
    rng, k_init, k_env = jax.random.split(rng, 3)

    params = model.init(
        k_init,
        jnp.zeros((1, EGO_GRID_SIZE, EGO_GRID_SIZE, 3), dtype=jnp.float32),
        jnp.zeros((1, NUM_POLAR_RAYS, 1), dtype=jnp.float32),
        jnp.zeros((1, PROPRIO_DIM), dtype=jnp.float32),
        jnp.zeros((1, INTENT_DIM), dtype=jnp.float32),
        jnp.zeros((1, PRIV_DIM), dtype=jnp.float32),
        jnp.zeros((1, model.hidden_dim), dtype=jnp.float32),
    )
    if cfg.resume_from:
        ckpt = load_hlc_checkpoint(cfg.resume_from)
        params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
        print(f"[HLC-PPO] Resumed weights from {cfg.resume_from} (prev steps={ckpt.get('env_steps', 0):,})")

    if cfg.reset_log_std is not None:
        inner = dict(params["params"])
        inner["action_log_std"] = jnp.full((model.action_dim,), cfg.reset_log_std, dtype=jnp.float32)
        params = dict(params)
        params["params"] = inner
        print(
            f"[HLC-PPO] Reset action_log_std -> {cfg.reset_log_std:.2f} "
            f"(std={float(jnp.exp(cfg.reset_log_std)):.3f})"
        )

    opt_state = optimizer.init(params)
    env_state = jax.vmap(env.reset)(jax.random.split(k_env, cfg.num_envs))
    has_fell = "fell" in env_state.metrics
    ts = HlcTrainState(
        params=params,
        opt_state=opt_state,
        env_state=env_state,
        h_state=jnp.zeros((cfg.num_envs, model.hidden_dim), dtype=jnp.float32),
        prev_done=jnp.zeros((cfg.num_envs,), dtype=jnp.float32),
        rng=rng,
        update_idx=jnp.int32(0),
    )

    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    train_step = jax.jit(make_hlc_train_step(env, model, cfg, optimizer))
    tb = TBLogger(cfg.tb_log_dir, enabled=cfg.tb_log_dir is not None)

    print(
        f"Starting {cfg.stage_name} HLC Recurrent PPO | envs={cfg.num_envs}, T={cfg.rollout_steps} "
        f"({steps_per_update:,}/upd) | total={num_updates * steps_per_update:,} | params={n_params:,}"
    )
    header = (
        f"{'upd':>5} | {'steps':>10} | {'SPS':>8} | {'rew':>7} | {'coll/1k':>7} | "
        f"{'aff_acc':>7} | {'aff_bce':>7} | {'new_c':>6} | {'std':>5} | {'kl':>6} | {'v_loss':>6}"
    )
    if has_fell:
        header += f" | {'fell/1k':>7}"
    print(header)
    print("-" * len(header))

    best_score = -1.0e9
    t_start = time.time()
    t_win = t_start
    steps_win = 0

    for u in range(1, num_updates + 1):
        ts, logs = train_step(ts)
        steps_win += steps_per_update
        env_steps = u * steps_per_update

        if u % cfg.log_interval == 0 or u == 1 or u == num_updates:
            logs_host = {k: float(v) for k, v in logs.items()}
            now = time.time()
            sps = steps_win / max(now - t_win, 1.0e-6)
            t_win = now
            steps_win = 0
            row = (
                f"{u:5d} | {env_steps:10,d} | {sps:8,.0f} | {logs_host['step_rew']:7.4f} | "
                f"{logs_host['coll_per_1k']:7.2f} | {logs_host['aff_acc']:7.3f} | "
                f"{logs_host['aff_bce']:7.4f} | {logs_host['new_cell']:6.3f} | "
                f"{logs_host['action_std']:5.3f} | {logs_host['approx_kl']:6.4f} | "
                f"{logs_host['v_loss']:6.4f}"
            )
            if has_fell:
                row += f" | {logs_host.get('fell_per_1k', 0.0):7.2f}"
            print(row)
            if tb.active:
                for k, v in logs_host.items():
                    tb._add(f"{cfg.tb_prefix}/{k}", v, env_steps)

            if u >= cfg.min_best_update and logs_host["step_rew"] > best_score:
                best_score = logs_host["step_rew"]
                save_hlc_checkpoint(
                    os.path.join(cfg.checkpoint_dir, "best.pkl"),
                    {"params": ts.params, "env_steps": env_steps, "metrics": logs_host},
                )

        if u % cfg.save_interval == 0 or u == num_updates:
            save_hlc_checkpoint(
                os.path.join(cfg.checkpoint_dir, "latest.pkl"),
                {"params": ts.params, "env_steps": env_steps},
            )

    elapsed_min = (time.time() - t_start) / 60.0
    print(f"\n{cfg.stage_name} complete in {elapsed_min:.2f} min. Best step_rew={best_score:.4f}")
    return ts


train_hlc_stage1 = train_hlc_ppo
