"""Flax neural networks and observation normalization for Morpho-V2 Pure-RL."""

from __future__ import annotations

import copy
from typing import Any, Dict, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from .robot_graph import StaticGraphSpec


@struct.dataclass
class RunningMeanStd:
    """Online running mean and variance tracker (parallel Welford update)."""

    mean: jax.Array
    var: jax.Array
    count: jax.Array

    @classmethod
    def create(cls, dim: int) -> "RunningMeanStd":
        return cls(
            mean=jnp.zeros((dim,), dtype=jnp.float32),
            var=jnp.ones((dim,), dtype=jnp.float32),
            count=jnp.float32(1e-4),
        )

    def update(self, batch: jax.Array) -> "RunningMeanStd":
        """Update running statistics with a batch of shape (..., dim)."""
        flat = batch.reshape(-1, self.mean.shape[0]).astype(jnp.float32)
        batch_count = jnp.float32(flat.shape[0])
        batch_mean = jnp.mean(flat, axis=0)
        batch_var = jnp.var(flat, axis=0)

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + jnp.square(delta) * (self.count * batch_count / tot_count)
        new_var = jnp.maximum(m2 / tot_count, 1e-6)

        return RunningMeanStd(mean=new_mean, var=new_var, count=tot_count)

    def normalize(self, x: jax.Array, clip: float = 10.0) -> jax.Array:
        std = jnp.sqrt(jnp.maximum(self.var, 1e-4))
        return jnp.clip((x - self.mean) / std, -clip, clip)


def gaussian_log_prob(
    action: jax.Array, mean: jax.Array, log_std: jax.Array
) -> jax.Array:
    """Diagonal Gaussian log-probability summed over the last (action) dimension."""
    std = jnp.exp(log_std)
    var = jnp.square(std)
    log_p = -0.5 * (
        jnp.square(action - mean) / var + 2.0 * log_std + jnp.log(2.0 * jnp.pi)
    )
    return jnp.sum(log_p, axis=-1)


def gaussian_entropy(log_std: jax.Array) -> jax.Array:
    """Diagonal Gaussian differential entropy summed over the action dimension."""
    return jnp.sum(log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e), axis=-1)


class _MLPBackbone(nn.Module):
    hidden_dims: Tuple[int, ...]
    out_dim: int
    out_scale: float

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        hidden_init = nn.initializers.orthogonal(np.sqrt(2.0))
        out_init = nn.initializers.orthogonal(self.out_scale)
        for h in self.hidden_dims:
            x = nn.Dense(h, kernel_init=hidden_init)(x)
            x = nn.elu(x)
        return nn.Dense(self.out_dim, kernel_init=out_init)(x)


class AsymmetricMLPActorCritic(nn.Module):
    """Asymmetric Actor-Critic MLP baseline (Day 3a sanity check).

    - Actor consumes proprioceptive history + velocity command (129-D).
    - Critic consumes actor_obs + privileged state (137-D).
    """

    action_dim: int = 12
    actor_hidden: Tuple[int, ...] = (256, 128)
    critic_hidden: Tuple[int, ...] = (256, 256, 128)
    init_log_std: float = -0.4
    min_log_std: float = -1.6
    max_log_std: float = 0.5

    def setup(self) -> None:
        self.actor_net = _MLPBackbone(
            hidden_dims=self.actor_hidden,
            out_dim=self.action_dim,
            out_scale=0.01,
        )
        self.critic_net = _MLPBackbone(
            hidden_dims=self.critic_hidden,
            out_dim=1,
            out_scale=1.0,
        )
        self.log_std_param = self.param(
            "log_std",
            nn.initializers.constant(self.init_log_std),
            (self.action_dim,),
        )

    def _clamped_log_std(self) -> jax.Array:
        return jnp.clip(self.log_std_param, self.min_log_std, self.max_log_std)

    def act(self, actor_obs: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Run actor-only forward pass -> (mean_action, log_std)."""
        mean = self.actor_net(actor_obs)
        return mean, self._clamped_log_std()

    def value(self, critic_obs: jax.Array) -> jax.Array:
        """Run critic-only forward pass -> scalar value (squeezed)."""
        return jnp.squeeze(self.critic_net(critic_obs), axis=-1)

    def __call__(
        self, actor_obs: jax.Array, critic_obs: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        mean, log_std = self.act(actor_obs)
        val = self.value(critic_obs)
        return mean, log_std, val


def transfer_flat_params_to_terrain(
    flat_params: Dict[str, Any],
    terrain_params: Dict[str, Any],
    privileged_dim: int = 8,
) -> Dict[str, Any]:
    """Copy Phase 1 flat GNN + Critic weights into a Phase 2 terrain model (zero-loss).

    - Copies `base_encoder`, `joint_encoder`, `gat_*`, `final_norm`, `action_head`,
      and `role_log_std` verbatim from `flat_params`.
    - Keeps `terrain_encoder` zero-initialized so initial actions match Phase 1 identically.
    - Embeds `critic_net/Dense_0/kernel` (e.g., 137 -> 263) with zeros on noisy/clean scan slots
      and copies `Dense_0/bias` plus all remaining critic layers verbatim.
    """
    out = copy.deepcopy(terrain_params)
    src = flat_params["params"]
    dst = out["params"]

    for key in src:
        if key == "critic_net":
            continue
        if key in dst:
            dst[key] = copy.deepcopy(src[key])

    src_critic = src["critic_net"]
    dst_critic = dst["critic_net"]
    for layer_name, src_layer in src_critic.items():
        if layer_name == "Dense_0":
            flat_w = jnp.asarray(src_layer["kernel"])
            terr_w = jnp.asarray(dst_critic["Dense_0"]["kernel"])
            flat_in = flat_w.shape[0]
            terr_in = terr_w.shape[0]
            proprio_cmd_dim = flat_in - privileged_dim
            terrain_dim = (terr_in - flat_in) // 2
            new_w = jnp.zeros_like(terr_w)
            new_w = new_w.at[:proprio_cmd_dim].set(flat_w[:proprio_cmd_dim])
            priv_start = proprio_cmd_dim + terrain_dim
            new_w = new_w.at[priv_start : priv_start + privileged_dim].set(
                flat_w[proprio_cmd_dim:flat_in]
            )
            dst_critic["Dense_0"]["kernel"] = new_w
            dst_critic["Dense_0"]["bias"] = jnp.asarray(src_layer["bias"])
        else:
            dst_critic[layer_name] = copy.deepcopy(src_layer)

    return out


class _NodeEncoder(nn.Module):
    d_model: int

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        w_init = nn.initializers.orthogonal(np.sqrt(2.0))
        x = nn.Dense(self.d_model, kernel_init=w_init)(x)
        x = nn.elu(x)
        x = nn.Dense(self.d_model, kernel_init=w_init)(x)
        return nn.elu(x)


class _EdgeGraphAttentionLayer(nn.Module):
    """Pre-LN Edge-Biased Multi-Head Graph Attention (Body Transformer / Graphormer style).

    Uses pure 4-D batched MatMul/einsum + static 2-D edge bias so RTX 5060 throughput
    stays high and ONNX export uses standard MatMul/Add/Where/Softmax ops only.
    """

    d_model: int = 64
    num_heads: int = 4

    @nn.compact
    def __call__(
        self,
        h: jax.Array,         # (..., N, d_model)
        adj_mask: jax.Array,  # (N, N) bool, adj_mask[src, dst]
        edge_attr: jax.Array, # (N, N, 6), edge_attr[src, dst]
    ) -> jax.Array:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})."
            )
        head_dim = self.d_model // self.num_heads
        lead_shape = h.shape[:-2]
        n_nodes = h.shape[-2]
        w_init = nn.initializers.orthogonal(np.sqrt(2.0))

        # 1. Pre-LN Edge-Biased Attention
        x = nn.LayerNorm(name="attn_norm")(h)
        q = nn.Dense(self.d_model, kernel_init=w_init, name="q_proj")(x).reshape(
            *lead_shape, n_nodes, self.num_heads, head_dim
        )
        k = nn.Dense(self.d_model, kernel_init=w_init, name="k_proj")(x).reshape(
            *lead_shape, n_nodes, self.num_heads, head_dim
        )
        v = nn.Dense(self.d_model, kernel_init=w_init, name="v_proj")(x).reshape(
            *lead_shape, n_nodes, self.num_heads, head_dim
        )
        q = jnp.swapaxes(q, -3, -2)  # (..., H, N_dst, D_h)
        k = jnp.swapaxes(k, -3, -2)  # (..., H, N_src, D_h)
        v = jnp.swapaxes(v, -3, -2)  # (..., H, N_src, D_h)

        # Static edge bias computed once over (N_src, N_dst, 6) -> (H, N_dst, N_src)
        edge_bias = nn.Dense(
            self.num_heads,
            kernel_init=nn.initializers.orthogonal(0.5),
            name="edge_bias",
        )(edge_attr)
        edge_bias = jnp.transpose(edge_bias, (2, 1, 0))

        scores = (
            jnp.einsum("...hid,...hjd->...hij", q, k)
            / jnp.sqrt(jnp.float32(head_dim))
            + edge_bias
        )
        scores = jnp.where(adj_mask.T, scores, -1.0e9)
        alpha = nn.softmax(scores, axis=-1)  # Softmax over source nodes

        agg = jnp.einsum("...hij,...hjd->...hid", alpha, v)
        agg = jnp.swapaxes(agg, -3, -2).reshape(*lead_shape, n_nodes, self.d_model)
        h = h + nn.Dense(self.d_model, kernel_init=w_init, name="out_proj")(agg)

        # 2. Pre-LN Feed-Forward Block
        y = nn.LayerNorm(name="ffn_norm")(h)
        y = nn.Dense(self.d_model, kernel_init=w_init, name="ffn1")(y)
        y = nn.elu(y)
        y = nn.Dense(self.d_model, kernel_init=w_init, name="ffn2")(y)
        return h + y


class _JointActionHead(nn.Module):
    @nn.compact
    def __call__(self, h_joints: jax.Array) -> jax.Array:
        x = nn.Dense(32, kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)))(h_joints)
        x = nn.elu(x)
        x = nn.Dense(1, kernel_init=nn.initializers.orthogonal(0.01))(x)
        return jnp.squeeze(x, axis=-1)


class _TerrainEncoder(nn.Module):
    """Zero-initialized local heightscan encoder for zero-loss flat -> stair warm-start."""

    d_model: int = 64

    @nn.compact
    def __call__(self, heightscan: jax.Array) -> jax.Array:
        x = nn.Dense(64, kernel_init=nn.initializers.orthogonal(np.sqrt(2.0)))(heightscan)
        x = nn.elu(x)
        return nn.Dense(
            self.d_model,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(x)


class AsymmetricHeteroGNNActorCritic(nn.Module):
    """Morphology-agnostic Metric Heterogeneous GNN Actor + Privileged Critic.

    - Base node encoder handles base IMU history + velocity command.
    - Joint node encoder combines per-joint kinematic history + 12-D metric URDF
      features + global IMU/command context (so every joint sees command immediately).
    - Pre-LN Edge-Biased Graph Attention layers pass messages over (self + hub + tree).
    - Role-based log_std shares exploration std across HAA (0), HFE (1), KFE (2).
    """

    graph: StaticGraphSpec
    history_len: int = 3
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 2
    terrain_dim: int = 0
    critic_hidden: Tuple[int, ...] = (256, 256, 128)
    init_log_std: float = -0.4
    min_log_std: float = -1.6
    max_log_std: float = 0.5

    def setup(self) -> None:
        self.base_encoder = _NodeEncoder(d_model=self.d_model, name="base_encoder")
        if self.terrain_dim > 0:
            self.terrain_encoder = _TerrainEncoder(d_model=self.d_model, name="terrain_encoder")
        self.joint_encoder = _NodeEncoder(d_model=self.d_model, name="joint_encoder")
        self.gnn_layers = [
            _EdgeGraphAttentionLayer(
                d_model=self.d_model, num_heads=self.num_heads, name=f"gat_{i}"
            )
            for i in range(self.num_layers)
        ]
        self.final_norm = nn.LayerNorm(name="final_norm")
        self.action_head = _JointActionHead(name="action_head")
        self.critic_net = _MLPBackbone(
            hidden_dims=self.critic_hidden,
            out_dim=1,
            out_scale=1.0,
        )
        self.role_log_std_param = self.param(
            "role_log_std",
            nn.initializers.constant(self.init_log_std),
            (3,),
        )

    def _clamped_role_log_std(self) -> jax.Array:
        return jnp.clip(self.role_log_std_param, self.min_log_std, self.max_log_std)

    def act_for_graph(
        self,
        actor_obs: jax.Array,
        joint_static: jax.Array,
        joint_roles: jax.Array,
        adj_mask: jax.Array,
        edge_attr: jax.Array,
    ) -> Tuple[jax.Array, jax.Array]:
        """Forward pass accepting explicit graph tensors for any joint count J."""
        lead_shape = actor_obs.shape[:-1]
        num_joints = joint_static.shape[0]
        hist = self.history_len

        if self.terrain_dim > 0:
            proprio_cmd = actor_obs[..., : -self.terrain_dim]
            heightscan = actor_obs[..., -self.terrain_dim :]
        else:
            proprio_cmd = actor_obs
            heightscan = None

        cmd = proprio_cmd[..., -3:]
        frames = proprio_cmd[..., :-3].reshape(*lead_shape, hist, 6 + 3 * num_joints)

        base_hist = frames[..., :, :6].reshape(*lead_shape, hist * 6)
        base_in = jnp.concatenate([base_hist, cmd], axis=-1)

        # Broadcast current IMU (g_b, ang_vel_b) + command to every joint node at Layer 0
        curr_imu = frames[..., 0, :6]
        global_ctx = jnp.concatenate([curr_imu, cmd], axis=-1)  # (..., 9)
        global_ctx_b = jnp.broadcast_to(
            global_ctx[..., None, :], (*lead_shape, num_joints, 9)
        )

        # (..., hist, 3, J) -> (..., J, hist, 3) -> (..., J, hist * 3)
        j_dyn = frames[..., :, 6:].reshape(*lead_shape, hist, 3, num_joints)
        j_dyn = jnp.moveaxis(j_dyn, -1, -3).reshape(*lead_shape, num_joints, hist * 3)
        j_static_b = jnp.broadcast_to(
            joint_static, (*lead_shape, num_joints, joint_static.shape[-1])
        )
        joint_in = jnp.concatenate([j_dyn, j_static_b, global_ctx_b], axis=-1)

        h_base = self.base_encoder(base_in)
        if heightscan is not None:
            h_base = h_base + self.terrain_encoder(heightscan)
        h_base = h_base[..., None, :]  # (..., 1, d_model)
        h_joints = self.joint_encoder(joint_in)  # (..., J, d_model)
        h = jnp.concatenate([h_base, h_joints], axis=-2)  # (..., 1 + J, d_model)

        for layer in self.gnn_layers:
            h = layer(h, adj_mask, edge_attr)

        h = self.final_norm(h)
        mean = self.action_head(h[..., 1:, :])  # (..., J)
        log_std = self._clamped_role_log_std()[joint_roles]  # (J,)
        return mean, log_std

    def act(self, actor_obs: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Run actor-only forward pass using the attached training graph."""
        joint_static, joint_roles, adj_mask, edge_attr = self.graph.to_jax_arrays()
        return self.act_for_graph(actor_obs, joint_static, joint_roles, adj_mask, edge_attr)

    def value(self, critic_obs: jax.Array) -> jax.Array:
        """Run critic-only forward pass -> scalar value (squeezed)."""
        return jnp.squeeze(self.critic_net(critic_obs), axis=-1)

    def __call__(
        self, actor_obs: jax.Array, critic_obs: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        mean, log_std = self.act(actor_obs)
        val = self.value(critic_obs)
        return mean, log_std, val


def transfer_flat_params_to_terrain(
    flat_params: Dict[str, Any],
    terrain_params: Dict[str, Any],
    privileged_dim: int = 8,
) -> Dict[str, Any]:
    """Copy Phase 1 flat GNN + Critic weights into a Phase 2 terrain model (zero-loss).

    - Copies `base_encoder`, `joint_encoder`, `gat_*`, `final_norm`, `action_head`,
      and `role_log_std` verbatim from `flat_params`.
    - Keeps `terrain_encoder` zero-initialized so initial actions match Phase 1 identically.
    - Embeds `critic_net/Dense_0/kernel` (e.g., 137 -> 263) with zeros on noisy/clean scan slots
      and copies `Dense_0/bias` plus all remaining critic layers verbatim.
    """
    out = copy.deepcopy(terrain_params)
    src = flat_params["params"]
    dst = out["params"]

    for key in src:
        if key == "critic_net":
            continue
        if key in dst:
            dst[key] = copy.deepcopy(src[key])

    src_critic = src["critic_net"]
    dst_critic = dst["critic_net"]
    for layer_name, src_layer in src_critic.items():
        if layer_name == "Dense_0":
            flat_w = jnp.asarray(src_layer["kernel"])
            terr_w = jnp.asarray(dst_critic["Dense_0"]["kernel"])
            flat_in = flat_w.shape[0]
            terr_in = terr_w.shape[0]
            proprio_cmd_dim = flat_in - privileged_dim
            terrain_dim = (terr_in - flat_in) // 2
            new_w = jnp.zeros_like(terr_w)
            new_w = new_w.at[:proprio_cmd_dim].set(flat_w[:proprio_cmd_dim])
            priv_start = proprio_cmd_dim + terrain_dim
            new_w = new_w.at[priv_start : priv_start + privileged_dim].set(
                flat_w[proprio_cmd_dim:flat_in]
            )
            dst_critic["Dense_0"]["kernel"] = new_w
            dst_critic["Dense_0"]["bias"] = jnp.asarray(src_layer["bias"])
        else:
            dst_critic[layer_name] = copy.deepcopy(src_layer)

    return out
