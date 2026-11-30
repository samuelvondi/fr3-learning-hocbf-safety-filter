#!/usr/bin/env python3
"""Braking backup for an infeasible hard QP (opt-in, compare_rollout_policies --qp-fail-backup brake).

Two brake-to-rest policies within the joint acceleration / velocity / position box, both with the rollout's update
(q += dq dt + u dt^2 / 2, dq += u dt), as in data/joint_limits/analyze_qpfail_physical.py:
  perjoint : each joint at its full deceleration until dq changes sign (shortest stop under the zero-order hold),
             then one step cancelling the residual; if that leaves the joint's position box, brake exactly to dq = 0
  sync     : u = -dq0 / (n dt) for the smallest n within the acceleration box (all joints stop together, same path)
At rest (dq = 0) both give u = 0, which holds the arm.
"""
from __future__ import annotations

import numpy as np

from fr3_hocbf.sim.rollout import compute_barrier_metrics, update_obstacles

NUM_ARM_JOINTS = 7


def policy_perjoint(q0, dq0, limits: dict, dt: float) -> np.ndarray:
    a = np.abs(np.asarray(limits["ddq_max_arm"], dtype=float))
    m = np.ceil(np.abs(dq0) / (a * dt) - 1e-12).astype(int)
    n = int(m.max()) + 1 if np.any(m) else 0
    U = np.zeros((n, NUM_ARM_JOINTS))
    for i in range(NUM_ARM_JOINTS):
        for overshoot in (True, False):
            q, dq, us = q0[i], dq0[i], []
            for t in range(n):
                if overshoot:
                    u = -np.sign(dq0[i]) * a[i] if t < m[i] else -dq / dt
                else:
                    u = float(np.clip(-dq / dt, -a[i], a[i]))
                q, dq = q + dq * dt + 0.5 * u * dt ** 2, dq + u * dt
                us.append(u)
                if not limits["q_min_arm"][i] - 1e-9 <= q <= limits["q_max_arm"][i] + 1e-9:
                    break
            else:
                U[:, i] = us
                break
        else:
            U[:, i] = us + [0.0] * (n - len(us))  # neither variant stays in the position box (prediction flags it)
    return U


def policy_sync(dq0, limits: dict, dt: float) -> np.ndarray:
    a = np.abs(np.asarray(limits["ddq_max_arm"], dtype=float))
    if np.max(np.abs(dq0)) <= 0.0:
        return np.zeros((0, NUM_ARM_JOINTS))
    n = max(int(np.ceil(np.max(np.abs(dq0) / a) / dt - 1e-9)), 1)
    return np.tile(-np.asarray(dq0, dtype=float) / (n * dt), (n, 1))


def predict_brake(model, data, q_full, dq_full, U, obstacles, active_links, self_collision_link_pair, d_margin,
                  limits: dict, dt: float, move_obstacles: bool) -> tuple[float, bool]:
    """Roll U out from (q_full, dq_full). obstacles are those of the current step (already moved to k+1); later
    steps move them on with their velocity, as the rollout does. Returns (min h over all real pairs, box ok)."""
    n_arm = NUM_ARM_JOINTS
    q, dq = q_full.copy(), dq_full.copy()
    obs = obstacles
    min_h, box_ok = float("inf"), True
    if len(U) == 0:  # at rest: hold; check the current pose against the current obstacles
        m = compute_barrier_metrics(model, data, q, dq, obs, active_links, self_collision_link_pair, d_margin, 1.0)
        return float(m["min_h"]), True
    for k, u in enumerate(U):
        if k > 0 and move_obstacles:
            obs = update_obstacles(obs, dt)
        qa, dqa = q[:n_arm], dq[:n_arm]
        q[:n_arm], dq[:n_arm] = qa + dqa * dt + 0.5 * u * dt ** 2, dqa + u * dt
        box_ok &= bool(np.all(dq[:n_arm] <= limits["dq_max_arm"] + 1e-9) and np.all(dq[:n_arm] >= limits["dq_min_arm"] - 1e-9)
                       and np.all(q[:n_arm] <= limits["q_max_arm"] + 1e-9) and np.all(q[:n_arm] >= limits["q_min_arm"] - 1e-9))
        m = compute_barrier_metrics(model, data, q, dq, obs, active_links, self_collision_link_pair, d_margin, 1.0)
        min_h = min(min_h, float(m["min_h"]))
    return min_h, box_ok


def backup_input(model, data, q_full, dq_full, obstacles, active_links, self_collision_link_pair, d_margin,
                 limits: dict, dt: float, move_obstacles: bool, h_tol: float = 1e-4) -> tuple[np.ndarray, dict]:
    """First input of the safest brake-to-rest policy. Tries perjoint, then sync; if both are predicted to violate
    (min h < -h_tol) or leave the box, applies the one with the larger predicted min h and flags 'unsafe'."""
    q_arm = q_full[:NUM_ARM_JOINTS]
    dq_arm = dq_full[:NUM_ARM_JOINTS]
    cands = []
    for name, U in (("perjoint", policy_perjoint(q_arm, dq_arm, limits, dt)), ("sync", policy_sync(dq_arm, limits, dt))):
        mh, box_ok = predict_brake(model, data, q_full, dq_full, U, obstacles, active_links, self_collision_link_pair,
                                   d_margin, limits, dt, move_obstacles)
        u0 = U[0] if len(U) else np.zeros(NUM_ARM_JOINTS)
        cands.append((name, u0, mh, box_ok))
        if mh >= -h_tol and box_ok:
            return u0.copy(), {"policy": "hold" if not len(U) else name, "pred_min_h": mh, "unsafe": False}
    name, u0, mh, _ = max(cands, key=lambda c: c[2])
    return u0.copy(), {"policy": name, "pred_min_h": mh, "unsafe": True}
