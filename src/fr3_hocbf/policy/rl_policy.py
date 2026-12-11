"""RL policy that replaces (direct) or corrects (residual) the PD nominal controller in front of the hard HOCBF-QP:
its observation and a NumPy forward pass of the trained network. Shared by sim/gym_env.py, train/train_ppo.py and
evaluation/compare_rollout_policies.py (--rl-policy).

    ddq_cmd = DDQ_SCALE * tanh(net(obs))
    u_nom   = ddq_cmd - Kd (I - J+ J) dq (direct; Kd = ns_damping)   or   u_PD + ddq_cmd (residual)
    u_nom  += u_bar(obs)  if the policy has a u_bar network: learned past corrections of the CBF stack (Cheng et al. 2019,
              eq. 15; train/train_ppo.py --ubar)

Observation, fixed scaling (no running statistics), clipped to +-OBS_CLIP:
    q (7, scaled to [-1, 1] over the joint range), dq / dq_max (7),
    goal - ee (3) / 0.5 m, J+ (goal - ee) (7, the same error in joint space; the goal has no joint target),
    per obstacle slot (5 x 14; zeros if absent or hidden):
        capsule centre - ee (3) / 0.5 m, capsule half axis (3) / 0.25 m, velocity (3) / 0.4 m/s, radius / 0.2 m,
        closest surface distance to any link / 0.2 m, unit normal of that closest pair (3, obstacle -> link)
    residual: smoothed PD target - ee (3) / 0.1 m, u_PD / DDQ_SCALE (7).
    direct with obs_target: smoothed goal - ee (3) / 0.1 m (the same filter, no PD).
"""
from __future__ import annotations

import numpy as np
import pinocchio as pin

from fr3_hocbf.policy.features import nominal_ddq_scale_numpy
from fr3_hocbf.sim.qp_data import NUM_ARM_JOINTS, get_joint_limits
from fr3_hocbf.sim.rollout import MAX_OBSTACLES, pair_geometry_terms

VARIANTS = ("residual", "direct")
DDQ_SCALE = nominal_ddq_scale_numpy()
OBS_CLIP = 5.0
ACTION_BOUND = 5.0  # on the network output, before the tanh (PPO samples are clipped to it)
OBS_DIM_PER_OBSTACLE = 14
UBAR_MAX = 80.0  # rad/s^2; policy output and QP solution both lie within +-40
_LIM = get_joint_limits()
_Q_MID = 0.5 * (_LIM["q_max_arm"] + _LIM["q_min_arm"])
_Q_HALF = 0.5 * (_LIM["q_max_arm"] - _LIM["q_min_arm"])


def obs_dim(variant: str, obs_target: bool = False) -> int:
    return (2 * NUM_ARM_JOINTS + 3 + NUM_ARM_JOINTS + MAX_OBSTACLES * OBS_DIM_PER_OBSTACLE
            + (10 if variant == "residual" else 3 if obs_target else 0))


def rl_observation(*, variant, q_arm, dq_arm, ee_pos, J_ee_pos, goal, obstacles, pair_terms, target=None, u_pd=None
                   ) -> np.ndarray:
    """pair_terms: sim.rollout.pair_geometry_terms of this state and these obstacles. target / u_pd: the PD's smoothed
    target and output of this step (residual: both; direct with obs_target: target). J_ee_pos: 3 x 7 position Jacobian of the end effector."""
    e = goal - ee_pos
    out = [(q_arm - _Q_MID) / _Q_HALF, dq_arm / _LIM["dq_max_arm"], e / 0.5, np.linalg.pinv(J_ee_pos, rcond=0.01) @ e]
    slots = np.zeros((MAX_OBSTACLES, OBS_DIM_PER_OBSTACLE))
    for j, ob in enumerate(obstacles):
        pairs = [row[j] for row in pair_terms.obs if row[j] is not None]
        if not pairs:
            continue
        c = min(pairs, key=lambda p: p.dist_surfaces)
        s = slots[j]
        s[0:3] = (0.5 * (ob["pose_start"] + ob["pose_end"]) - ee_pos) / 0.5
        s[3:6] = 0.5 * (ob["pose_end"] - ob["pose_start"]) / 0.25
        s[6:9] = ob["velocity"] / 0.4
        s[9] = ob["radius"] / 0.2
        s[10] = c.dist_surfaces / 0.2
        s[11:14] = c.p_rel / max(float(np.linalg.norm(c.p_rel)), 1e-9)
    out.append(slots.ravel())
    if target is not None:
        out.append((target - ee_pos) / 0.1)
    if u_pd is not None:
        out.append(u_pd / DDQ_SCALE)
    return np.clip(np.concatenate(out), -OBS_CLIP, OBS_CLIP).astype(np.float32)


def action_to_ddq(action) -> np.ndarray:
    """Network output (before the squashing) -> joint acceleration command; 0 maps to exactly 0."""
    return DDQ_SCALE * np.tanh(np.clip(np.asarray(action, dtype=float).reshape(NUM_ARM_JOINTS), -ACTION_BOUND, ACTION_BOUND))


def null_space_damping(J_ee_pos, dq_arm, kd: float) -> np.ndarray:
    """-kd (I - J+ J) dq, the null-space damping of the PD nominal controller (the direct policy has no PD)."""
    N = np.eye(NUM_ARM_JOINTS) - np.linalg.pinv(J_ee_pos, rcond=0.01) @ J_ee_pos
    return -kd * (N @ dq_arm)


def ubar_ddq(ubar_net, obs) -> np.ndarray:
    return np.clip(DDQ_SCALE * np.asarray(ubar_net(obs), dtype=float), -UBAR_MAX, UBAR_MAX)


class NumpyMlp:
    """tanh MLP from a dict of arrays W0, b0, W1, b1, ... (last layer linear; keys after prefix): the mean policy, or
    u_bar (prefix "ubar_")."""

    def __init__(self, weights: dict, prefix: str = ""):
        self.layers = []
        while f"{prefix}W{len(self.layers)}" in weights:
            i = len(self.layers)
            self.layers.append((np.asarray(weights[f"{prefix}W{i}"], dtype=np.float32),
                                np.asarray(weights[f"{prefix}b{i}"], dtype=np.float32)))

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for W, b in self.layers[:-1]:
            x = np.tanh(W @ x + b)
        W, b = self.layers[-1]
        return W @ x + b


class RLNominal:
    """Saved policy (.npz of train_ppo) as the u_nom_fn hook of rollout_one_policy. The variant follows from the input
    size of the network. Same observation and action as sim/gym_env.FR3CbfEnv."""

    def __init__(self, path: str, context: dict):
        z = dict(np.load(path))
        self.net = NumpyMlp(z)
        self.ubar_net = NumpyMlp(z, "ubar_") if "ubar_W0" in z else None
        self.ns_damping = float(z.get("ns_damping", 0.0))
        dims = {obs_dim(v, t): (v, t) for v, t in (("residual", False), ("direct", False), ("direct", True))}
        self.variant, self.obs_target = dims[self.net.layers[0][0].shape[1]]
        self.ctx = context

    def __call__(self, *, data, q_full, dq_full, obstacles, goal, d_margin, target, ddq_nominal, pair_terms):
        c, model = self.ctx, self.ctx["model"]
        if pair_terms is None:
            pair_terms = pair_geometry_terms(model, data, q_full, dq_full, obstacles, c["active_links"],
                                             c["self_collision_link_pair"], d_margin)
        pin.computeJointJacobians(model, data, q_full)
        pin.updateFramePlacements(model, data)
        J = pin.getFrameJacobian(model, data, c["ee_frame_id"], pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        residual = self.variant == "residual"
        obs = rl_observation(variant=self.variant, q_arm=q_full[:NUM_ARM_JOINTS], dq_arm=dq_full[:NUM_ARM_JOINTS],
                             ee_pos=data.oMf[c["ee_frame_id"]].translation.copy(), J_ee_pos=J[:3, :NUM_ARM_JOINTS],
                             goal=goal, obstacles=obstacles, pair_terms=pair_terms,
                             target=target if residual or self.obs_target else None, u_pd=ddq_nominal if residual else None)
        u = action_to_ddq(self.net(obs))
        if residual:
            u = ddq_nominal + u
        elif self.ns_damping > 0.0:
            u = u + null_space_damping(J[:3, :NUM_ARM_JOINTS], dq_full[:NUM_ARM_JOINTS], self.ns_damping)
        return u if self.ubar_net is None else u + ubar_ddq(self.ubar_net, obs)
