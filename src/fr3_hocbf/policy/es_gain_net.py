"""Gain policy of the ES training (train/train_es.py): numpy MLP, state -> bounded (gamma, beta).

Layout: z (D) -> 64 -> 64 -> 2, tanh hidden. Outputs through a scaled sigmoid:
    gamma = g_lo + (g_hi - g_lo) * sigmoid(o_1),   beta = b_lo + (b_hi - b_lo) * sigmoid(o_2)
The output bias is the anchor logit; with zero last-layer weights the policy is exactly the anchor constant.

Inputs: the 114-D features of policy/features.py (q, dq, u_nom, u_nom/scale, h_all, Lf_h_all), optionally plus
11 extras (per obstacle min h and min Lf_h over its link rows, i.e. the fastest closing rate, and time since start).
Normalised with (mean, std) and clipped to +-feat_clip.
"""

from __future__ import annotations

import numpy as np

from fr3_hocbf.policy.features import nominal_ddq_scale_numpy
from fr3_hocbf.sim.qp_data import NUM_ARM_JOINTS, NUM_PAIR_ROWS
from fr3_hocbf.sim.rollout import MAX_OBSTACLES

BASE_DIM = 4 * NUM_ARM_JOINTS + 2 * NUM_PAIR_ROWS  # 114
EXTRA_DIM = 2 * MAX_OBSTACLES + 1  # 11
N_ROBOT_OBS_ROWS = 8 * MAX_OBSTACLES  # rows j = link * MAX_OBSTACLES + obstacle


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def anchor_logit(target: float, lo: float, hi: float) -> float:
    """Logit b with lo + (hi - lo) * sigmoid(b) == target exactly in float64 (searched around the analytic value)."""
    y = (float(target) - lo) / (hi - lo)
    if not 0.0 < y < 1.0:
        raise ValueError(f"anchor {target} outside ({lo}, {hi})")
    b = float(np.log(y / (1.0 - y)))
    f = lambda x: float(lo + (hi - lo) * sigmoid(np.float64(x)))  # noqa: E731
    for direction in (np.inf, -np.inf):
        x = b
        for _ in range(100000):
            if f(x) == float(target):
                return x
            if (f(x) < target) != (direction > 0):
                break
            x = float(np.nextafter(x, direction))
    raise RuntimeError(f"no float64 logit reproduces {target} exactly")


def raw_features(*, k, q_arm, dq_arm, ddq_nominal, all_pair_terms, dt, extra: bool) -> np.ndarray:
    ddq_nominal = np.asarray(ddq_nominal, dtype=float).reshape(NUM_ARM_JOINTS)
    h = np.asarray(all_pair_terms["h_all"], dtype=float).reshape(NUM_PAIR_ROWS)
    lf = np.asarray(all_pair_terms["Lf_h_all"], dtype=float).reshape(NUM_PAIR_ROWS)
    parts = [np.asarray(q_arm, dtype=float).reshape(NUM_ARM_JOINTS), np.asarray(dq_arm, dtype=float).reshape(NUM_ARM_JOINTS),
             ddq_nominal, ddq_nominal / nominal_ddq_scale_numpy(), h, lf]
    if extra:
        h_o = h[:N_ROBOT_OBS_ROWS].reshape(-1, MAX_OBSTACLES)
        lf_o = lf[:N_ROBOT_OBS_ROWS].reshape(-1, MAX_OBSTACLES)
        parts += [h_o.min(axis=0), lf_o.min(axis=0), np.array([k * dt])]
    return np.concatenate(parts)


class ESGainNet:
    def __init__(self, in_dim: int, hidden: int = 64, gamma_range=(1.0, 80.0), beta_range=(0.05, 15.0),
                 anchor=(40.0, 2.0), feat_clip: float = 5.0):
        self.in_dim, self.hidden = int(in_dim), int(hidden)
        self.g_lo, self.g_hi = map(float, gamma_range)
        self.b_lo, self.b_hi = map(float, beta_range)
        self.anchor = tuple(map(float, anchor))
        self.feat_clip = float(feat_clip)
        H = self.hidden
        self.shapes = [("W1", (self.in_dim, H)), ("b1", (H,)), ("W2", (H, H)), ("b2", (H,)), ("W3", (H, 2)), ("b3", (2,))]
        self.slices, i = {}, 0
        for name, shp in self.shapes:
            n = int(np.prod(shp))
            self.slices[name] = (slice(i, i + n), shp)
            i += n
        self.n_params = i
        self.mean = np.zeros(self.in_dim)
        self.std = np.ones(self.in_dim)

    def init_theta(self, seed: int) -> np.ndarray:
        """Hidden layers: N(0, 1/fan_in), zero biases; W3 = 0; b3 = anchor logits (policy == anchor constant)."""
        rng = np.random.default_rng(seed)
        th = np.zeros(self.n_params)
        for name, (sl, shp) in self.slices.items():
            if name in ("W1", "W2"):
                th[sl] = rng.standard_normal(int(np.prod(shp))) / np.sqrt(shp[0])
        th[self.slices["b3"][0]] = [anchor_logit(self.anchor[0], self.g_lo, self.g_hi),
                                    anchor_logit(self.anchor[1], self.b_lo, self.b_hi)]
        return th

    def bias_index(self) -> np.ndarray:
        """Flat indices of the output bias (the only parameters of --bias-only)."""
        sl = self.slices["b3"][0]
        return np.arange(sl.start, sl.stop)

    def unpack(self, th: np.ndarray) -> dict:
        return {name: th[sl].reshape(shp) for name, (sl, shp) in self.slices.items()}

    def set_stats(self, mean, std):
        self.mean = np.asarray(mean, dtype=float)
        self.std = np.clip(np.asarray(std, dtype=float), 1e-6, None)

    def gains(self, p: dict, z_raw: np.ndarray) -> tuple[float, float]:
        z = np.clip((z_raw - self.mean) / self.std, -self.feat_clip, self.feat_clip)
        a = np.tanh(z @ p["W1"] + p["b1"])
        a = np.tanh(a @ p["W2"] + p["b2"])
        o = a @ p["W3"] + p["b3"]
        return (float(self.g_lo + (self.g_hi - self.g_lo) * sigmoid(o[0])),
                float(self.b_lo + (self.b_hi - self.b_lo) * sigmoid(o[1])))
