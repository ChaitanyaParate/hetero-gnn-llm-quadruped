"""Flax Dual-Stream CNN + Circular 1D-Conv + FiLM + GRU Actor-Critic for Goal-Free HLC.

Designed with explicit Dense gates inside ExplicitGRUCell so Stage 2 fine-tuning and
pure `onnx.helper` Opset 17 export (`high_level_hlc.onnx`) match 1-to-1 with zero quirks.
"""

from __future__ import annotations

from typing import Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from .hlc_env import AFFORDANCE_DIM


class ExplicitGRUCell(nn.Module):
    """Standard ONNX-compatible GRU cell (`linear_before_reset=1` convention)."""

    hidden_dim: int = 128

    @nn.compact
    def __call__(self, x: jax.Array, h: jax.Array) -> jax.Array:
        d = self.hidden_dim
        r = nn.sigmoid(nn.Dense(d, name="w_ir")(x) + nn.Dense(d, use_bias=False, name="w_hr")(h))
        z = nn.sigmoid(nn.Dense(d, name="w_iz")(x) + nn.Dense(d, use_bias=False, name="w_hz")(h))
        n = nn.tanh(nn.Dense(d, name="w_in")(x) + r * nn.Dense(d, use_bias=False, name="w_hn")(h))
        return (1.0 - z) * n + z * h


class HlcActorCritic(nn.Module):
    """Goal-free, FiLM intent-conditioned Dual-Stream LiDAR + GRU actor-critic."""

    hidden_dim: int = 128
    action_dim: int = 3
    affordance_dim: int = AFFORDANCE_DIM

    @nn.compact
    def __call__(
        self,
        ego_grid: jax.Array,    # (B, 33, 33, 3)
        polar_rays: jax.Array,  # (B, 36, 1)
        proprio: jax.Array,     # (B, 6)
        intent: jax.Array,      # (B, 9)
        priv_state: jax.Array,  # (B, 6)
        h_in: jax.Array,        # (B, 128)
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        # 1. Spatial CNN encoder on 33x33x3 local ego elevation/stair/obstacle grid
        g = nn.elu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", name="cnn_1")(ego_grid))
        g = nn.elu(nn.Conv(32, (3, 3), strides=(2, 2), padding="SAME", name="cnn_2")(g))
        g = nn.elu(nn.Conv(64, (3, 3), strides=(2, 2), padding="SAME", name="cnn_3")(g))
        g = nn.elu(nn.Conv(64, (3, 3), strides=(2, 2), padding="SAME", name="cnn_4")(g))
        g = g.reshape((g.shape[0], -1))  # 3x3x64 = 576
        g_emb = nn.elu(nn.Dense(128, name="cnn_fc")(g))

        # 2. Circular wrap-padded 1D-Conv encoder on 36-ray 360-deg polar LiDAR ring
        r = jnp.pad(polar_rays, ((0, 0), (2, 2), (0, 0)), mode="wrap")
        r = nn.elu(nn.Conv(16, (5,), strides=(2,), padding="VALID", name="ray_1")(r))
        r = jnp.pad(r, ((0, 0), (1, 1), (0, 0)), mode="wrap")
        r = nn.elu(nn.Conv(32, (3,), strides=(2,), padding="VALID", name="ray_2")(r))
        r = r.reshape((r.shape[0], -1))  # 9x32 = 288
        r_emb = nn.elu(nn.Dense(64, name="ray_fc")(r))

        # 3. Proprioception MLP
        p_emb = nn.elu(nn.Dense(32, name="prop_fc")(proprio))

        # 4. Multimodal fusion
        fused = jnp.concatenate([g_emb, r_emb, p_emb], axis=-1)  # 224-D
        fused = nn.elu(nn.LayerNorm(name="fuse_ln")(nn.Dense(self.hidden_dim, name="fuse_fc")(fused)))

        # 5. FiLM intent modulation (zero-init so initial training starts cleanly from identity)
        i_emb = nn.elu(nn.Dense(32, name="intent_fc")(intent))
        gamma = nn.Dense(
            self.hidden_dim,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            name="film_gamma",
        )(i_emb)
        beta = nn.Dense(
            self.hidden_dim,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            name="film_beta",
        )(i_emb)
        h_mod = (1.0 + gamma) * fused + beta

        # 6. Recurrent memory (GRU-128)
        h_new = ExplicitGRUCell(self.hidden_dim, name="gru")(h_mod, h_in)

        # 7. Action head (unconstrained mean + learnable log_std)
        a_h = nn.elu(nn.Dense(64, name="act_fc1")(h_new))
        act_mean = nn.Dense(self.action_dim, name="act_mean")(a_h)
        log_std = self.param(
            "action_log_std",
            lambda rng, shape: jnp.full(shape, -0.3, dtype=jnp.float32),
            (self.action_dim,),
        )
        act_log_std = jnp.clip(log_std, -2.0, 0.5)

        # 8. Auxiliary 8-D LLM Spatial Affordance head (raw logits for numerically stable BCE)
        aff_logits = nn.Dense(self.affordance_dim, name="aff_head")(h_new)

        # 9. Privileged Critic head (training only)
        c_in = jnp.concatenate([h_new, priv_state, intent], axis=-1)
        c_h = nn.elu(nn.Dense(128, name="critic_fc1")(c_in))
        c_h = nn.elu(nn.Dense(64, name="critic_fc2")(c_h))
        value = nn.Dense(1, name="critic_val")(c_h).squeeze(-1)

        return act_mean, act_log_std, aff_logits, value, h_new


def apply_hlc_sequence(
    model: HlcActorCritic,
    params,
    ego_grid_seq: jax.Array,    # (T, B, 33, 33, 3)
    polar_rays_seq: jax.Array,  # (T, B, 36, 1)
    proprio_seq: jax.Array,     # (T, B, 6)
    intent_seq: jax.Array,      # (T, B, 9)
    priv_seq: jax.Array,        # (T, B, 6)
    done_prev_seq: jax.Array,   # (T, B) float32 (1.0 resets GRU hidden state)
    h0: jax.Array,              # (B, 128)
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Unroll HlcActorCritic over a (T, B, ...) rollout chunk with exact episode hidden resets."""

    def step_fn(h_carry, inputs):
        eg, pr, prop, it, pv, d_prev = inputs
        h_masked = h_carry * (1.0 - d_prev[:, None])
        act_mean, act_log_std, aff_logits, value, h_next = model.apply(
            params, eg, pr, prop, it, pv, h_masked
        )
        return h_next, (act_mean, act_log_std, aff_logits, value)

    h_last, (means, log_stds, affs, vals) = jax.lax.scan(
        step_fn,
        h0,
        (ego_grid_seq, polar_rays_seq, proprio_seq, intent_seq, priv_seq, done_prev_seq),
    )
    return means, log_stds, affs, vals, h_last
