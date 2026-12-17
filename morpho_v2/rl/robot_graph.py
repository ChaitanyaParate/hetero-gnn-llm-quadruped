"""Metric kinematic graph extraction for Morpho-V2 Heterogeneous GNNs.

Converts a MuJoCo robot model into a frozen, hashable `StaticGraphSpec` using true
physical units (meters, radians, kg/10, N*m/100) with zero per-URDF z-scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np


@dataclass(frozen=True)
class StaticGraphSpec:
    """Hashable static robot morphology graph for Flax nn.Module and ONNX export."""

    num_nodes: int
    num_joints: int
    joint_static_feats: Tuple[Tuple[float, ...], ...]  # (J, 12)
    joint_roles: Tuple[int, ...]  # (J,) in {0, 1, 2}
    adj_mask: Tuple[Tuple[bool, ...], ...]  # (N, N)
    edge_attr: Tuple[Tuple[Tuple[float, ...], ...], ...]  # (N, N, 6)

    def to_jax_arrays(
        self,
    ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Materialize static graph specification as JAX device arrays."""
        joint_static = jnp.asarray(self.joint_static_feats, dtype=jnp.float32)
        joint_roles = jnp.asarray(self.joint_roles, dtype=jnp.int32)
        adj_mask = jnp.asarray(self.adj_mask, dtype=jnp.bool_)
        edge_attr = jnp.asarray(self.edge_attr, dtype=jnp.float32)
        return joint_static, joint_roles, adj_mask, edge_attr

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_nodes": self.num_nodes,
            "num_joints": self.num_joints,
            "joint_static_feats": [list(row) for row in self.joint_static_feats],
            "joint_roles": list(self.joint_roles),
            "adj_mask": [list(row) for row in self.adj_mask],
            "edge_attr": [[list(cell) for cell in row] for row in self.edge_attr],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StaticGraphSpec":
        return cls(
            num_nodes=int(d["num_nodes"]),
            num_joints=int(d["num_joints"]),
            joint_static_feats=tuple(
                tuple(float(v) for v in row) for row in d["joint_static_feats"]
            ),
            joint_roles=tuple(int(v) for v in d["joint_roles"]),
            adj_mask=tuple(tuple(bool(v) for v in row) for row in d["adj_mask"]),
            edge_attr=tuple(
                tuple(tuple(float(v) for v in cell) for cell in row)
                for row in d["edge_attr"]
            ),
        )


def _assemble_graph_spec(
    node_pos_base: np.ndarray,  # (N, 3)
    joint_static: np.ndarray,  # (J, 12)
    joint_roles: List[int],
    parent_nodes: List[int],  # length J, values in 0..N-1
) -> StaticGraphSpec:
    num_joints = len(joint_roles)
    num_nodes = 1 + num_joints

    adj = np.zeros((num_nodes, num_nodes), dtype=bool)
    e_attr = np.zeros((num_nodes, num_nodes, 6), dtype=np.float32)

    def set_edge(src: int, dst: int, is_tree: float, direction: float) -> None:
        adj[src, dst] = True
        delta = node_pos_base[dst] - node_pos_base[src]
        dist = float(np.linalg.norm(delta))
        e_attr[src, dst, 0:3] = delta
        e_attr[src, dst, 3] = dist
        e_attr[src, dst, 4] = is_tree
        e_attr[src, dst, 5] = direction

    # 1. Self-loops
    for i in range(num_nodes):
        set_edge(i, i, is_tree=0.0, direction=0.0)

    # 2. Global hub edges (base <-> every joint)
    for a in range(num_joints):
        j_node = 1 + a
        set_edge(0, j_node, is_tree=0.0, direction=1.0)
        set_edge(j_node, 0, is_tree=0.0, direction=-1.0)

    # 3. Kinematic tree edges (parent <-> child; overrides hub metadata when parent == 0)
    for a, p_node in enumerate(parent_nodes):
        j_node = 1 + a
        set_edge(p_node, j_node, is_tree=1.0, direction=1.0)
        set_edge(j_node, p_node, is_tree=1.0, direction=-1.0)

    return StaticGraphSpec(
        num_nodes=num_nodes,
        num_joints=num_joints,
        joint_static_feats=tuple(tuple(float(v) for v in row) for row in joint_static),
        joint_roles=tuple(int(r) for r in joint_roles),
        adj_mask=tuple(tuple(bool(v) for v in row) for row in adj),
        edge_attr=tuple(
            tuple(tuple(float(v) for v in cell) for cell in row) for row in e_attr
        ),
    )


def build_graph_from_mj_model(
    mj_model: mujoco.MjModel, qpos_nom: np.ndarray
) -> StaticGraphSpec:
    """Extract metric kinematic graph from a MuJoCo model in its nominal pose."""
    d = mujoco.MjData(mj_model)
    d.qpos[:] = qpos_nom
    # Canonicalize base pose at origin with identity orientation for metric offsets
    d.qpos[0:3] = 0.0
    d.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, d)

    # Identify base body from freejoint (fallback to body 1)
    base_body_id = 1
    for j in range(mj_model.njnt):
        if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            base_body_id = int(mj_model.jnt_bodyid[j])
            break

    base_pos = d.xpos[base_body_id].copy()
    base_rot = d.xmat[base_body_id].reshape(3, 3).copy()

    num_joints = int(mj_model.nu)
    num_nodes = 1 + num_joints

    # Map actuated bodies to graph node indices (ordered by actuator index)
    body_to_node: Dict[int, int] = {base_body_id: 0}
    act_jnt_ids: List[int] = []
    act_body_ids: List[int] = []
    for a in range(num_joints):
        j_id = int(mj_model.actuator_trnid[a, 0])
        b_id = int(mj_model.jnt_bodyid[j_id])
        act_jnt_ids.append(j_id)
        act_body_ids.append(b_id)
        body_to_node[b_id] = 1 + a

    # Determine kinematic parent node for each actuated joint
    parent_nodes: List[int] = []
    for a in range(num_joints):
        cur = int(mj_model.body_parentid[act_body_ids[a]])
        while cur > 0 and cur not in body_to_node:
            cur = int(mj_model.body_parentid[cur])
        parent_nodes.append(body_to_node.get(cur, 0))

    # Compute tree depth from base (0 -> HAA, 1 -> HFE, 2 -> KFE)
    depths: List[int] = []
    for a in range(num_joints):
        depth = 0
        p = parent_nodes[a]
        while p != 0:
            depth += 1
            p = parent_nodes[p - 1]
        depths.append(min(depth, 2))

    node_pos_base = np.zeros((num_nodes, 3), dtype=np.float32)
    joint_static = np.zeros((num_joints, 12), dtype=np.float32)

    for a in range(num_joints):
        j_id = act_jnt_ids[a]
        b_id = act_body_ids[a]
        pos_rel = base_rot.T @ (d.xanchor[j_id] - base_pos)
        axis_b = base_rot.T @ d.xaxis[j_id]
        axis_norm = np.linalg.norm(axis_b)
        if axis_norm > 1e-8:
            axis_b = axis_b / axis_norm

        q_nom_j = float(qpos_nom[mj_model.jnt_qposadr[j_id]])
        role_onehot = np.zeros(3, dtype=np.float32)
        role_onehot[depths[a]] = 1.0
        link_mass_scaled = float(mj_model.body_mass[b_id] / 10.0)

        frange = mj_model.actuator_forcerange[a]
        max_f = float(max(abs(frange[0]), abs(frange[1])))
        if not mj_model.actuator_forcelimited[a] or max_f <= 0.0:
            torque_scaled = 1.0
        else:
            torque_scaled = max_f / 100.0

        node_pos_base[1 + a] = pos_rel.astype(np.float32)
        joint_static[a, 0:3] = pos_rel.astype(np.float32)
        joint_static[a, 3:6] = axis_b.astype(np.float32)
        joint_static[a, 6] = q_nom_j
        joint_static[a, 7:10] = role_onehot
        joint_static[a, 10] = link_mass_scaled
        joint_static[a, 11] = torque_scaled

    return _assemble_graph_spec(node_pos_base, joint_static, depths, parent_nodes)


def make_synthetic_hexapod_graph() -> StaticGraphSpec:
    """Create a 19-node (1 base + 18 DOF) hexapod graph to test zero-shot topology transfer."""
    leg_mounts = [
        (0.32, 0.14),   # LF
        (0.32, -0.14),  # RF
        (0.00, 0.16),   # LM
        (0.00, -0.16),  # RM
        (-0.32, 0.14),  # LH
        (-0.32, -0.14), # RH
    ]
    num_joints = len(leg_mounts) * 3
    node_pos = np.zeros((1 + num_joints, 3), dtype=np.float32)
    joint_static = np.zeros((num_joints, 12), dtype=np.float32)
    roles: List[int] = []
    parents: List[int] = []

    for leg_idx, (mx, my) in enumerate(leg_mounts):
        sign_y = 1.0 if my >= 0.0 else -1.0
        base_j = leg_idx * 3
        positions = [
            np.array([mx, my, 0.0], dtype=np.float32),
            np.array([mx, my + 0.08 * sign_y, -0.02], dtype=np.float32),
            np.array([mx, my + 0.12 * sign_y, -0.25], dtype=np.float32),
        ]
        axes = [
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
        ]
        q_noms = [0.0, 0.5, -0.8]
        masses = [0.25, 0.30, 0.08]
        leg_parents = [0, 1 + base_j, 1 + base_j + 1]

        for k in range(3):
            idx = base_j + k
            node_pos[1 + idx] = positions[k]
            joint_static[idx, 0:3] = positions[k]
            joint_static[idx, 3:6] = axes[k]
            joint_static[idx, 6] = q_noms[k]
            joint_static[idx, 7 + k] = 1.0
            joint_static[idx, 10] = masses[k]
            joint_static[idx, 11] = 0.8
            roles.append(k)
            parents.append(leg_parents[k])

    return _assemble_graph_spec(node_pos, joint_static, roles, parents)
