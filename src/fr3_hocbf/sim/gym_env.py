"""Gymnasium environment: RL policy + hard HOCBF-QP filter (idea: Cheng et al., AAAI 2019) on the evaluation stack.

One step() is one control step of evaluation/compare_rollout_policies.rollout_one_policy (mode
nn_g12_fallback_recover, constant gains, brake rows, stop on QP fail), built from the same functions; only u_nom comes
from the policy:

    variant "direct"   : u_nom = DDQ_SCALE * tanh(action)          (no PD; optional null-space damping ns_damping)
    variant "residual" : u_nom = u_PD + DDQ_SCALE * tanh(action)   (action 0 = the 40/2 controller, bit for bit)
    use_filter=False   : u = u_nom, no QP (ablation)
    set_ubar(weights)  : u_nom += u_bar(obs), learned past corrections of the stack (train/train_ppo.py --ubar)

Differences to the evaluation, training only: a violation (h < -viol_tol) ends the episode (end_on_violation) and
episodes may be capped below 60 s (max_s). A timeout is a terminal state with reward 0, not a truncation: bootstrapping
with the critic there made its value of deadlocked states self-confirming (+6.4 instead of 0, data/rl_cbf/diag_critic.py)
and training drifted into deadlocks. data/rl_cbf/check_env.py compares the environment with the recorded 40/2 runs.

Reward: w_p * (decrease of the goal distance d in m) + w_near * (increase of exp(-d / near_scale)) - w_c * ||u_safe - u_ref||^2 - w_a * ||ddq_cmd||^2 + terminal.
u_ref = u_nom (corr_ref "nom"), or u_nom clipped to the joint box of the QP (corr_ref "box"): then only the part of the
correction caused by the barrier rows costs, not the clipping to the joint limits. corr_ref "policy": u_ref = u_nom
without u_bar, so u_bar and the QP correction both cost (u_bar cannot hide what the policy itself asks for).
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pinocchio as pin

from fr3_hocbf.evaluation.compare_rollout_policies import (
    apply_brake_rows,
    build_arg_parser,
    reset_direct_qps,
    solve_hard_qp_osqp,
)
from fr3_hocbf.evaluation.gain_policies import g12_check_current, g12_values_hold, minimal_g12_p12_current, pair_scope_mask
from fr3_hocbf.policy.rl_policy import (
    ACTION_BOUND,
    VARIANTS,
    NumpyMlp,
    action_to_ddq,
    null_space_damping,
    obs_dim,
    rl_observation,
    ubar_ddq,
)
from fr3_hocbf.sim.nominal_controller import nominal_controller_js_standalone
from fr3_hocbf.sim.qp_data import NUM_ARM_JOINTS, NUM_PAIR_ROWS, build_full_qp_numpy
from fr3_hocbf.sim.rollout import (
    clone_obstacles,
    compute_all_pair_terms,
    ee_position,
    get_default_initial_state,
    has_spawn,
    load_scenario_yaml,
    make_rollout_context,
    pair_geometry_terms,
    update_obstacles,
)

# The 40/2 full stack of the hard-env runs (data/osqp_direct/run_step2.sh); everything else at the evaluation defaults.
STACK_FLAGS = ("--modes nn_g12_fallback_recover --const-gains 40 2 --recover-beta 200 --joint-limit-mode brake "
               "--brake-margin 0.05 --nominal-ns-damping 20 --qp-fail-backup stop --sim-substeps 1 "
               "--obstacle-timing measured --qp-backend osqp_direct")
OUTCOMES = ("safe_success", "violation", "qp_fail", "timeout")


@dataclass
class RewardCfg:
    w_p: float = 10.0  # per m of progress to the goal
    w_near: float = 0.0  # extra pull close to the goal; paid for getting closer, so hovering near the goal earns nothing
    near_scale: float = 0.1  # m
    w_c: float = 1e-4
    w_a: float = 1e-5
    corr_ref: str = "nom"
    r_success: float = 10.0
    r_qp_fail: float = -10.0
    r_violation: float = -20.0
    viol_tol: float = 1e-4  # on h, as in the outcome tables


class FR3CbfEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, scenarios, variant: str = "residual", use_filter: bool = True, reward: RewardCfg | None = None,
                 end_on_violation: bool = True, track_pd: bool = False, max_s: float | None = None,
                 ns_damping: float = 0.0, ubar_decay: float | None = None, goal_tol: float | None = None,
                 obs_target: bool = False):
        """scenarios: list of YAML paths, drawn uniformly at reset. track_pd: also run the PD in the direct variant
        (only for checks: pd_nominal()). max_s: episode cap in seconds (None: the scenario's 60 s, as the evaluation).
        ns_damping: Kd of the null-space damping, direct variant only (the PD has its own). ubar_decay: if given, step()
        returns info["ubar_target"] = ubar_decay * u_bar + (u_safe - u_nom), the next target of u_bar at this state.
        goal_tol: goal tolerance in m (None: the scenario's 0.02). obs_target: direct variant observes the smoothed goal."""
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        self.scenarios = [str(s) for s in scenarios]
        self.variant, self.use_filter, self.end_on_violation = variant, bool(use_filter), bool(end_on_violation)
        self.rw = reward or RewardCfg()
        if self.rw.corr_ref not in ("nom", "box", "policy"):
            raise ValueError(f"unknown corr_ref {self.rw.corr_ref!r}")
        self.args = build_arg_parser().parse_args(["unused"] + STACK_FLAGS.split())
        self.dt = float(self.args.dt)
        self.max_s = float("inf") if max_s is None else float(max_s)
        self.goal_tol = goal_tol
        self.obs_target = bool(obs_target)
        self._with_pd = variant == "residual" or track_pd
        if ns_damping and variant != "direct":
            raise ValueError("ns_damping is for the direct variant (the PD of the residual variant has its own)")
        self.ns_damping, self.ubar_decay, self.ubar_net = float(ns_damping), ubar_decay, None
        ctx = make_rollout_context()
        self.model, self.ee_id, self.links = ctx["model"], ctx["ee_frame_id"], ctx["active_links"]
        self.self_pairs, self.limits = ctx["self_collision_link_pair"], ctx["joint_limits"]
        self.data = self.model.createData()
        self._cache: dict = {}
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim(variant, self.obs_target),), np.float32)
        self.action_space = gym.spaces.Box(-ACTION_BOUND, ACTION_BOUND, (NUM_ARM_JOINTS,), np.float32)

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        """options: {"scenario": path} for a fixed scenario."""
        super().reset(seed=seed)
        path = (options or {}).get("scenario")
        if path is None:
            path = self.scenarios[int(self.np_random.integers(len(self.scenarios)))]
        if path not in self._cache:
            self._cache[path] = load_scenario_yaml(path)
        sc = self._cache[path]
        if has_spawn(sc["obstacles"]):
            raise ValueError(f"{path}: spawn scenarios are not supported")
        self.scenario_path, self.sc = path, sc
        reset_direct_qps()
        self.data = self.model.createData()
        self.q, self.dq = get_default_initial_state(self.model)
        self.obstacles = clone_obstacles(sc["obstacles"])
        self.goal = np.asarray(sc["goal_ee_pos"], dtype=float)
        self.d_margin = float(sc["d_margin"])
        self.max_steps = int(min(float(sc["max_sim_duration_s"]), self.max_s) / self.dt)
        self.target = ee_position(self.model, self.data, self.ee_id, self.q, self.dq)
        self.dist = float(np.linalg.norm(self.target - self.goal))
        self.k, self.at_goal_timer, self.min_h = 0, 0.0, float("inf")
        self.ep = {"ep_reward": 0.0, "progress": 0.0, "corr": 0.0, "act": 0.0, "corr_norm": 0.0, "cbf_norm": 0.0,
                   "cbf_active": 0, "fallback": 0, "out_of_limits": 0, "ubar_norm": 0.0}
        self.terms = pair_geometry_terms(self.model, self.data, self.q, self.dq, self.obstacles, self.links,
                                         self.self_pairs, self.d_margin)
        self._update_nominal()
        self._obs = self._observation()
        return self._obs, {}

    def _update_nominal(self) -> None:
        if self._with_pd:
            self._u_pd, self._target_next = nominal_controller_js_standalone(
                model=self.model, data=self.data, ee_frame_id=self.ee_id, q_arm_curr=self.q[:NUM_ARM_JOINTS].copy(),
                dq_arm_curr=self.dq[:NUM_ARM_JOINTS].copy(), target_ee_pos_cartesian=self.goal, target=self.target,
                ns_damping=float(self.args.nominal_ns_damping), alpha=None)
        elif self.obs_target:
            self._target_next = (1.0 - 0.01) * self.target + 0.01 * self.goal  # the PD's target filter

    def pd_nominal(self) -> np.ndarray:
        """The PD nominal acceleration of the current state (residual variant or track_pd)."""
        return self._u_pd.copy()

    def _observation(self) -> np.ndarray:
        pin.computeJointJacobians(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        J = pin.getFrameJacobian(self.model, self.data, self.ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        residual = self.variant == "residual"
        if self.ns_damping > 0.0:
            self._damping = null_space_damping(J[:3, :NUM_ARM_JOINTS], self.dq[:NUM_ARM_JOINTS], self.ns_damping)
        return rl_observation(variant=self.variant, q_arm=self.q[:NUM_ARM_JOINTS], dq_arm=self.dq[:NUM_ARM_JOINTS],
                              ee_pos=self.data.oMf[self.ee_id].translation.copy(), J_ee_pos=J[:3, :NUM_ARM_JOINTS],
                              goal=self.goal, obstacles=self.obstacles, pair_terms=self.terms,
                              target=self._target_next if residual or self.obs_target else None, u_pd=self._u_pd if residual else None)

    # ------------------------------------------------------------------ step
    def set_ubar(self, weights: dict | None) -> None:
        self.ubar_net = None if weights is None else NumpyMlp(weights)

    def step(self, action):
        ddq_cmd = action_to_ddq(action)
        u = self._u_pd + ddq_cmd if self.variant == "residual" else ddq_cmd
        if self.ns_damping > 0.0:
            u = u + self._damping
        if self.ubar_net is None:
            return self.step_ddq(u, ddq_cmd)
        ubar = ubar_ddq(self.ubar_net, self._obs)
        return self.step_ddq(u + ubar, ddq_cmd, ubar)

    def _filter(self, u_nom, q_arm, dq_arm):
        """The stack of rollout_one_policy: gains 40/2, G1/G2 fallback, recover, brake rows, hard QP.
        Returns (u_safe, solved, u_nom clipped to the joint box)."""
        a, lim = self.args, self.limits
        pt = compute_all_pair_terms(model=self.model, data=self.data, q_full=self.q, dq_full=self.dq,
                                    obstacles=self.obstacles, active_links=self.links,
                                    self_collision_link_pair=self.self_pairs, d_margin=self.d_margin, terms=self.terms)
        p1, p2 = float(a.const_gains[0]), float(a.const_gains[1])
        g1, g2 = g12_check_current(q_arm=q_arm, dq_arm=dq_arm, all_pair_terms=pt, limits=lim, dt=self.dt, p1=p1, p2=p2,
                                   pair_scope=a.g12_fallback_pair_scope)
        if not g12_values_hold(min_g1=g1, min_g2=g2, tol=a.g12_fallback_tol):
            self.ep["fallback"] += 1
            p1, p2, _, _ = minimal_g12_p12_current(
                q_arm=q_arm, dq_arm=dq_arm, all_pair_terms=pt, limits=lim, dt=self.dt,
                p1_floor=max(float(a.g12_fallback_p1_floor), p1), p2_floor=float(a.g12_fallback_p2_floor),
                pair_scope=a.g12_fallback_pair_scope)
        psi = (np.asarray(pt["Lf_h_all"], dtype=float).reshape(NUM_PAIR_ROWS)
               + float(p1) * np.asarray(pt["h_all"], dtype=float).reshape(NUM_PAIR_ROWS))
        rec = pair_scope_mask(pt["pair_mask"], a.g12_fallback_pair_scope) & (psi < 0.0)
        if np.any(rec):
            p2, p2_scalar = np.full(NUM_PAIR_ROWS, float(p2)), float(p2)
            p2[rec] = max(p2_scalar, float(a.recover_beta))
        u_nom, A, b, _ = build_full_qp_numpy(
            q_arm=q_arm, dq_arm=dq_arm, u_nom=u_nom, h_all=pt["h_all"], Lf_h_all=pt["Lf_h_all"],
            vrel_sq2_all=pt["vrel_sq2_all"], Lg_psi_all=pt["Lg_psi_all"], pair_mask=pt["pair_mask"], p1=p1, p2=p2,
            dt=self.dt, **lim)
        apply_brake_rows(b, q_arm, dq_arm, lim, self.dt, float(a.brake_margin), None, None)
        # Bound rows: 6 blocks of 7 (acc, vel, pos; lo, hi): the joint box [lo, hi] of this QP.
        blocks = b[NUM_PAIR_ROWS:].reshape(6, NUM_ARM_JOINTS)
        u_box = np.clip(u_nom, blocks[[0, 2, 4]].max(axis=0), -blocks[[1, 3, 5]].max(axis=0))
        u_safe, solved, _, _ = solve_hard_qp_osqp(u_nom=u_nom, A_full=A, b_full=b, eps_abs=a.eps_abs, eps_rel=a.eps_rel,
                                                  max_iter=a.max_iter, backend=a.qp_backend, warm_start=a.qp_warm_start)
        return u_safe, solved, u_box

    def step_ddq(self, u_nom, ddq_cmd=None, ubar=None):
        """One control step with the nominal acceleration u_nom (step() after the action mapping); ubar: the part of
        u_nom that comes from u_bar."""
        u_nom = np.asarray(u_nom, dtype=float).reshape(NUM_ARM_JOINTS)
        q_arm, dq_arm = self.q[:NUM_ARM_JOINTS].copy(), self.dq[:NUM_ARM_JOINTS].copy()
        rw, ep = self.rw, self.ep
        act = 0.0 if ddq_cmd is None else rw.w_a * float(np.dot(ddq_cmd, ddq_cmd))
        if self.use_filter:
            u, solved, u_box = self._filter(u_nom, q_arm, dq_arm)
            if not solved:
                self.last = {"u_nom": u_nom, "u_safe": u}
                return self._finish(rw.r_qp_fail, "qp_fail")
        else:
            u, u_box = u_nom, u_nom
        cbf = float(np.linalg.norm(u - u_box))
        if rw.corr_ref == "policy":
            u_ref = u_nom if ubar is None else u_nom - ubar
        else:
            u_ref = u_nom if rw.corr_ref == "nom" else u_box
        corr = rw.w_c * float(np.sum((u - u_ref) ** 2))

        self.dq[:NUM_ARM_JOINTS] = dq_arm + u * self.dt
        self.q[:NUM_ARM_JOINTS] = q_arm + dq_arm * self.dt + 0.5 * u * (self.dt ** 2)
        self.obstacles = update_obstacles(self.obstacles, self.dt)
        self.terms = pair_geometry_terms(self.model, self.data, self.q, self.dq, self.obstacles, self.links,
                                         self.self_pairs, self.d_margin)
        h = min(p.h for row in (*self.terms.obs, self.terms.self) for p in row if p is not None)
        self.min_h = min(self.min_h, h)
        dist = float(np.linalg.norm(ee_position(self.model, self.data, self.ee_id, self.q, self.dq) - self.goal))
        progress = rw.w_p * (self.dist - dist)
        if rw.w_near:
            progress += rw.w_near * float(np.exp(-dist / rw.near_scale) - np.exp(-self.dist / rw.near_scale))
        self.dist = dist
        self.k += 1
        ep["progress"] += progress
        ep["corr"] -= corr
        ep["act"] -= act
        ep["corr_norm"] += float(np.linalg.norm(u - u_nom))
        ep["cbf_norm"] += cbf
        ep["ubar_norm"] += 0.0 if ubar is None else float(np.linalg.norm(ubar))
        ep["cbf_active"] += int(cbf > 1e-2)
        ep["out_of_limits"] += int(np.any(self.q[:7] > self.limits["q_max_arm"] + 1e-6)
                                   or np.any(self.q[:7] < self.limits["q_min_arm"] - 1e-6)
                                   or np.any(np.abs(self.dq[:7]) > self.limits["dq_max_arm"] + 1e-6))
        if self._with_pd or self.obs_target:
            self.target = self._target_next

        self.last = {"u_nom": u_nom, "u_safe": u, "u_box": u_box, "h": h}  # for checks and plots; not in info (pickled every step)
        r = progress - corr - act
        if dist < (float(self.sc["goal_tolerance"]) if self.goal_tol is None else self.goal_tol):
            self.at_goal_timer += self.dt
        else:
            self.at_goal_timer = 0.0
        self._update_nominal()
        self._obs = self._observation()
        if self.end_on_violation and self.min_h < -rw.viol_tol:
            return self._finish(r + rw.r_violation, "violation")
        violated = self.min_h < -rw.viol_tol
        if self.at_goal_timer >= float(self.sc["goal_settle_time_s"]):  # only grows while inside the tolerance
            return self._finish(r + (rw.r_violation if violated else rw.r_success),
                                "violation" if violated else "safe_success")
        if self.k >= self.max_steps:
            return self._finish(r + (rw.r_violation if violated else 0.0), "violation" if violated else "timeout")
        ep["ep_reward"] += r
        info = {}
        if self.ubar_decay is not None:
            target = u - u_nom if ubar is None else self.ubar_decay * ubar + (u - u_nom)
            info["ubar_target"] = target.astype(np.float32)
        return self._obs, float(r), False, False, info

    def _finish(self, r, outcome):
        if outcome == "qp_fail" and self.min_h < -self.rw.viol_tol:
            outcome = "violation"  # disjoint outcomes, violation first
        self.ep["ep_reward"] += r
        n = max(1, self.k)
        info = {"episode_stats": {
            "scenario": self.scenario_path, "outcome": outcome, "steps": self.k, "t_s": self.k * self.dt,
            "min_h": self.min_h, "final_dist": self.dist, **{k: self.ep[k] for k in ("ep_reward", "progress", "corr", "act")},
            "corr_norm_mean": self.ep["corr_norm"] / n, "cbf_norm_mean": self.ep["cbf_norm"] / n,
            "cbf_active_rate": self.ep["cbf_active"] / n, "fallback_rate": self.ep["fallback"] / n,
            "out_of_limits_rate": self.ep["out_of_limits"] / n, "ubar_norm_mean": self.ep["ubar_norm"] / n}}
        return self._obs, float(r), True, False, info

    # ------------------------------------------------------------------ whole episodes (validation)
    def run_episode(self, scenario: str, policy) -> dict:
        """Episode on one scenario with policy(obs) -> action, or the PD alone (policy None, residual variant)."""
        obs, _ = self.reset(options={"scenario": scenario})
        zero = np.zeros(NUM_ARM_JOINTS)
        while True:
            obs, _, term, trunc, info = self.step(zero if policy is None else policy(obs))
            if term or trunc:
                return info["episode_stats"]
