#!/usr/bin/env python3
from __future__ import annotations

"""
Closed-loop rollout comparison for FR3 p12 / BarrierNet policies.

This is the first real closed-loop evaluator:
  - loads scenario YAML(s)
  - simulates q,dq forward from the same initial state
  - recomputes geometry every step
  - computes nominal ddq every step
  - chooses p1,p2 from a policy
  - can compare a pure NN policy against an NN + G12 fallback runtime stack
  - solves the ORIGINAL HARD QP
  - integrates the resulting safe acceleration
  - logs rollout-level metrics, including task completion time

No differentiable QP is used here.
No training slack is used here.

Supported modes:
  original      fixed scenario gamma,beta from YAML
  fixed         fixed --p1-fixed,--p2-fixed
  davide_online Davide-style dynamic gamma,beta update
  nn              trained P12ParamNet, pure prediction without fallback
  nn_g12_fallback trained P12ParamNet protected by an independent minimal G12 fallback
  nn_g12_fallback_hold same, but keeps the fallback gains for --fallback-hold-steps K steps
                       after the last trigger (experimental, not part of the published results)
  nn_g12_fallback_recover same as nn_g12_fallback, plus beta_j = max(beta, --recover-beta) on every step
                       for active rows with psi_j < 0 (experimental)
  nn_pp_beta          trained PerPairBetaNet (shared gamma, per-pair beta_j), no fallback
  nn_pp_beta_fallback PerPairBetaNet with the G12 fallback applied per pair (--pp-model)
  od_hocbf        optimal-decay HOCBF (Zeng et al., ACC 2021, eq. 21): fixed gamma0, beta0 * omega_j with one
                  QP variable omega_j per pair, cost p_omega*(omega_j - 1)^2 (--od-* flags). No NN, no fallback.

Recommended first smoke test:
  python compare_rollout_policies.py \
    ~/davide_fr3_ws/src/cbf_safety_filter/config/generated_scenarios/scenario_0081.yaml \
    --modes original,davide_online,fixed,nn,nn_g12_fallback \
    --p1-fixed 2.0 --p2-fixed 3.0 \
    --model fr3_p12_good200_pipeline_proof.pt \
    --stats fr3_feature_stats_h_lfh_good200.npz \
    --max-steps 300 \
    --out-prefix cmp_smoke_0081
"""

import argparse
import time
from pathlib import Path

import cvxpy as cp
import numpy as np

from fr3_hocbf.common_io import expand_scenario_inputs, write_csv, write_json
from fr3_hocbf.sim.rollout import (
    ee_position,
    NUM_ARM_JOINTS,
    make_rollout_context,
    load_scenario_yaml,
    get_default_initial_state,
    clone_obstacles,
    update_obstacles,
    compute_all_pair_terms,
    compute_barrier_metrics,
    pair_geometry_terms,
    pair_terms_key,
    has_spawn,
    spawn_update,
    compute_pair_extras,
    MAX_OBSTACLES,
)
from fr3_hocbf.sim.backup import backup_input
from fr3_hocbf.sim.osqp_direct import DirectHardQP
from fr3_hocbf.sim.nominal_controller import nominal_controller_js_standalone
from fr3_hocbf.sim.qp_data import (
    NUM_PAIR_ROWS,
    NUM_TOTAL_ROWS,
    build_full_qp_numpy,
)
from fr3_hocbf.evaluation import gain_policies
from fr3_hocbf.evaluation.gain_policies import (
    davide_online_p12_current,
    g12_check_current,
    g12_values_hold,
    load_nn_policy,
    load_pp_pack,
    min_g1_current,
    pair_scope_mask,
    minimal_g12_p12_current,
    pp_g12_fallback_current,
    predict_p12_nn_current,
    predict_pp_current,
)


OPTIMAL_STATUSES = {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}


# ---------------------------------------------------------------------
# hard QP solve
# ---------------------------------------------------------------------
# --qp-backend osqp_direct: persistent solvers, set up on first use in each process (worker) and reused.
# One per call site ("main": the rollout's QP, "check": stop-cause checks), so that with --qp-warm-start the main
# solve only warm-starts from its own previous solution.
_DIRECT_QPS: dict = {}


def _direct_qp(site: str, eps_abs: float, eps_rel: float, max_iter: int, warm_start: bool) -> DirectHardQP:
    key = (site, float(eps_abs), float(eps_rel), int(max_iter), bool(warm_start))
    if key not in _DIRECT_QPS:
        _DIRECT_QPS[key] = DirectHardQP(NUM_TOTAL_ROWS, NUM_ARM_JOINTS, eps_abs=eps_abs, eps_rel=eps_rel,
                                        max_iter=max_iter, warm_start=warm_start)
    return _DIRECT_QPS[key]


def reset_direct_qps() -> None:
    """Clear warm-start state (called at the start of every rollout: results do not depend on the run order)."""
    for solver in _DIRECT_QPS.values():
        solver.reset()


def solve_hard_qp_osqp(
    u_nom: np.ndarray,
    A_full: np.ndarray,
    b_full: np.ndarray,
    eps_abs: float = 1e-5,
    eps_rel: float = 1e-5,
    max_iter: int = 25000,
    backend: str = "cvxpy",
    warm_start: bool = False,
    site: str = "main",
) -> tuple[np.ndarray, bool, str, float]:
    """
    Solve:
        min 0.5 ||u - u_nom||^2
        s.t. A_full u >= b_full

    backend "cvxpy" (default): a new cvxpy problem per call, solved with OSQP.
    backend "osqp_direct": a persistent OSQP solver per process (sim/osqp_direct.py), same OSQP problem and settings;
    warm_start (osqp_direct only) starts from the previous solution of the same site.
    """
    if backend == "osqp_direct":
        return _direct_qp(site, eps_abs, eps_rel, max_iter, warm_start).solve(u_nom, A_full, b_full)
    if backend != "cvxpy":
        raise ValueError(f"unknown QP backend {backend!r}")

    u_nom = np.asarray(u_nom, dtype=float).reshape(NUM_ARM_JOINTS)
    A_full = np.asarray(A_full, dtype=float).reshape(NUM_TOTAL_ROWS, NUM_ARM_JOINTS)
    b_full = np.asarray(b_full, dtype=float).reshape(NUM_TOTAL_ROWS)

    u = cp.Variable(NUM_ARM_JOINTS)
    problem = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(u - u_nom)),
        [A_full @ u >= b_full],
    )

    t0 = time.time()
    status = "not_solved"
    solved = False
    u_star = np.full(NUM_ARM_JOINTS, np.nan, dtype=float)

    try:
        problem.solve(
            solver=cp.OSQP,
            warm_start=True,
            verbose=False,
            eps_abs=eps_abs,
            eps_rel=eps_rel,
            max_iter=max_iter,
        )
        status = str(problem.status)
    except cp.error.SolverError:
        status = "osqp_solver_error"
        try:
            problem.solve(verbose=False)
            status = str(problem.status)
        except Exception as exc:
            status = f"fallback_solver_error:{repr(exc)}"

    solve_time_s = time.time() - t0

    if problem.status in OPTIMAL_STATUSES and u.value is not None:
        u_star = np.asarray(u.value, dtype=float).reshape(NUM_ARM_JOINTS)
        solved = True

    return u_star, solved, status, solve_time_s


def hard_violation_numpy(u: np.ndarray, A_full: np.ndarray, b_full: np.ndarray) -> tuple[float, float]:
    lhs = A_full @ u
    margin = lhs - b_full
    violation = np.maximum(b_full - lhs, 0.0)
    return float(np.max(violation)), float(np.min(margin))


def build_and_solve_hard_qp_for_p12(
    *,
    q_arm: np.ndarray,
    dq_arm: np.ndarray,
    ddq_nominal: np.ndarray,
    all_pair_terms: dict,
    joint_limits: dict,
    p1: float,
    p2: float,
    dt: float,
    eps_abs: float,
    eps_rel: float,
    max_iter: int,
    qp_backend: str = "cvxpy",
    qp_warm_start: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, str, float]:
    """Build the hard FR3 QP for a candidate p1,p2 and solve it once."""
    u_nom, A_full, b_full, mask_full = build_full_qp_numpy(
        q_arm=q_arm,
        dq_arm=dq_arm,
        u_nom=ddq_nominal,
        h_all=all_pair_terms["h_all"],
        Lf_h_all=all_pair_terms["Lf_h_all"],
        vrel_sq2_all=all_pair_terms["vrel_sq2_all"],
        Lg_psi_all=all_pair_terms["Lg_psi_all"],
        pair_mask=all_pair_terms["pair_mask"],
        p1=p1,
        p2=p2,
        dt=dt,
        ddq_min_arm=joint_limits["ddq_min_arm"],
        ddq_max_arm=joint_limits["ddq_max_arm"],
        dq_min_arm=joint_limits["dq_min_arm"],
        dq_max_arm=joint_limits["dq_max_arm"],
        q_min_arm=joint_limits["q_min_arm"],
        q_max_arm=joint_limits["q_max_arm"],
    )

    ddq_safe, qp_solved, qp_status, solve_time_s = solve_hard_qp_osqp(
        u_nom=u_nom,
        A_full=A_full,
        b_full=b_full,
        eps_abs=eps_abs,
        eps_rel=eps_rel,
        max_iter=max_iter,
        backend=qp_backend,
        warm_start=qp_warm_start,
    )
    return u_nom, A_full, b_full, mask_full, ddq_safe, qp_solved, qp_status, solve_time_s


# ---------------------------------------------------------------------
# optimal-decay HOCBF QP (Zeng et al., ACC 2021, eq. 21, one omega per pair)
# ---------------------------------------------------------------------
class OptimalDecayQP:
    """
    Optimal-decay CBF-QP (Zeng, Zhang, Li, Sreenath, ACC 2021, eq. 21) applied to the
    top-order HOCBF row of every pair j, with alpha(psi) = beta0 * psi and omega_0 = 1:

        min_{u, omega}  0.5 ||u - u_nom||^2 + p_omega * sum_j (omega_j - 1)^2      (21a)
        s.t.            Lg psi_j u + Lf psi_j >= -omega_j * beta0 * psi_j            (21b)
                        A_bounds u >= b_bounds                                       (21c)
                        omega_j >= omega_min   (only if omega_min is finite)

    psi_j = Lf h_j + gamma0 h_j with fixed gamma0. The problem has a fixed size
    (NUM_PAIR_ROWS omega variables); a row gets omega coefficient c_j = beta0 * psi_j only if it
    is active and |psi_j| >= psi_eps. Otherwise c_j = 0: the cost pins omega_j = 1 and the row is
    a hard row (inactive rows are 0 >= 0). Built once with cvxpy parameters, so each step only
    updates values and OSQP warm-starts.
    """

    def __init__(self, p_omega: float, omega_min: float, eps_abs: float, eps_rel: float, max_iter: int):
        self.p_omega = float(p_omega)
        self.omega_min = float(omega_min)
        self.eps_abs, self.eps_rel, self.max_iter = eps_abs, eps_rel, max_iter

        self.u = cp.Variable(NUM_ARM_JOINTS)
        self.omega = cp.Variable(NUM_PAIR_ROWS)
        self.A = cp.Parameter((NUM_TOTAL_ROWS, NUM_ARM_JOINTS))
        self.b = cp.Parameter(NUM_TOTAL_ROWS)
        self.c = cp.Parameter(NUM_PAIR_ROWS)
        self.u_nom = cp.Parameter(NUM_ARM_JOINTS)

        lhs_pairs = self.A[:NUM_PAIR_ROWS, :] @ self.u + cp.multiply(self.c, self.omega)
        constraints = [
            lhs_pairs >= self.b[:NUM_PAIR_ROWS],
            self.A[NUM_PAIR_ROWS:, :] @ self.u >= self.b[NUM_PAIR_ROWS:],
        ]
        if np.isfinite(self.omega_min):
            constraints.append(self.omega >= self.omega_min)
        cost = 0.5 * cp.sum_squares(self.u - self.u_nom) + self.p_omega * cp.sum_squares(self.omega - 1.0)
        self.problem = cp.Problem(cp.Minimize(cost), constraints)

    def solve(self, u_nom, A_full, b_full, c):
        self.A.value = np.asarray(A_full, dtype=float)
        self.b.value = np.asarray(b_full, dtype=float)
        self.c.value = np.asarray(c, dtype=float)
        self.u_nom.value = np.asarray(u_nom, dtype=float)

        t0 = time.time()
        try:
            self.problem.solve(
                solver=cp.OSQP,
                warm_start=True,
                verbose=False,
                eps_abs=self.eps_abs,
                eps_rel=self.eps_rel,
                max_iter=self.max_iter,
            )
            status = str(self.problem.status)
        except cp.error.SolverError as exc:
            status = f"osqp_solver_error:{repr(exc)}"
        solve_time_s = time.time() - t0

        if self.problem.status in OPTIMAL_STATUSES and self.u.value is not None:
            return (np.asarray(self.u.value, dtype=float).copy(),
                    np.asarray(self.omega.value, dtype=float).copy(), True, status, solve_time_s)
        return (np.full(NUM_ARM_JOINTS, np.nan), np.full(NUM_PAIR_ROWS, np.nan), False, status, solve_time_s)


_OD_SOLVERS: dict = {}


def _od_solver(args) -> OptimalDecayQP:
    """One compiled optimal-decay QP per (p_omega, omega_min, tolerances), reused across steps."""
    key = (float(args.od_p_omega), float(args.od_omega_min), args.eps_abs, args.eps_rel, args.max_iter)
    if key not in _OD_SOLVERS:
        _OD_SOLVERS[key] = OptimalDecayQP(*key)
    return _OD_SOLVERS[key]


def _od_log_row(scenario_path: str, step: int, od_step: dict, args) -> dict:
    active, has_omega, psi, omega = od_step["active"], od_step["has_omega"], od_step["psi"], od_step["omega"]
    w = omega[has_omega]
    finite = bool(np.all(np.isfinite(w)))
    dev = w - 1.0
    return {
        "scenario": Path(scenario_path).stem,
        "step": step,
        "p_omega": float(args.od_p_omega),
        "omega_min_bound": float(args.od_omega_min),
        "qp_status": od_step["qp_status"],
        "stop_cause": od_step["stop_cause"],
        "n_active": int(np.sum(active)),
        "n_omega_vars": int(np.sum(has_omega)),
        "n_psi_zero": int(np.sum(active & ~has_omega)),
        "n_psi_neg": int(np.sum(active & (psi < 0.0))),
        "n_omega_changed": int(np.sum(np.abs(dev) > 1e-6)) if finite else -1,
        "n_omega_gt1": int(np.sum(dev > 1e-6)) if finite else -1,
        "n_omega_lt1": int(np.sum(dev < -1e-6)) if finite else -1,
        "omega_min": float(np.min(w)) if w.size and finite else float("nan"),
        "omega_max": float(np.max(w)) if w.size and finite else float("nan"),
        "omega_changed": _pair_values_str(omega, has_omega & (np.abs(omega - 1.0) > 1e-6)) if finite else "",
        "psi_changed": _pair_values_str(psi, has_omega & (np.abs(omega - 1.0) > 1e-6)) if finite else "",
    }


def od_stop_cause(*, u_nom, A_full, b_full, active, psi, psi_eps, omega_min, args) -> str:
    """Classify an infeasible optimal-decay QP: box_only, psi_zero, psi_neg_bound, other."""
    A_box = A_full.copy()
    b_box = b_full.copy()
    A_box[:NUM_PAIR_ROWS, :] = 0.0
    b_box[:NUM_PAIR_ROWS] = 0.0
    _, box_ok, _, _ = solve_hard_qp_osqp(u_nom, A_box, b_box, args.eps_abs, args.eps_rel, args.max_iter,
                                         backend=args.qp_backend, warm_start=args.qp_warm_start, site="check")
    if not box_ok:
        return "box_only"
    if np.any(active & (np.abs(psi) < psi_eps)):
        return "psi_zero"
    if np.isfinite(omega_min) and np.any(active & (psi <= -psi_eps)):
        return "psi_neg_bound"
    return "other"


# ---------------------------------------------------------------------
# joint-limit mode (experimental, --joint-limit-mode)
# ---------------------------------------------------------------------

JL_MODES = ("nn_g12_fallback", "nn_g12_fallback_recover")
# Bound rows (after the NUM_PAIR_ROWS collision rows): acc lo, acc hi, vel lo, vel hi, pos lo, pos hi; 7 rows each.
_POS_LO = slice(NUM_PAIR_ROWS + 4 * NUM_ARM_JOINTS, NUM_PAIR_ROWS + 5 * NUM_ARM_JOINTS)
_POS_HI = slice(NUM_PAIR_ROWS + 5 * NUM_ARM_JOINTS, NUM_PAIR_ROWS + 6 * NUM_ARM_JOINTS)
_BRAKE_N = np.arange(0, 101, dtype=float)[:, None]  # braking horizon in steps (peak is reached after < 20)


def brake_ddq_bounds(q_arm, dq_arm, limits: dict, dt: float, margin: float, horizon_n=None, peak: list | None = None
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Per-joint bounds on u such that, after this step, full braking at a = (1 - margin)*|ddq_lim| with the
    rollout's update (q += dq dt + u dt^2/2, dq += u dt) keeps q inside [q_min, q_max] at every later step.

    n braking steps from (q1, dq1): q_n = q1 + n dq1 dt - a dt^2 n^2 / 2, linear in u for each n.
    n = 0 is the existing one-step position box, so these bounds only tighten it.
    """
    q = np.asarray(q_arm, dtype=float).reshape(1, NUM_ARM_JOINTS)
    dq = np.asarray(dq_arm, dtype=float).reshape(1, NUM_ARM_JOINTS)
    n = _BRAKE_N if horizon_n is None else horizon_n  # horizon_n: --brake-horizon-s (steps 0..ceil(H/dt))
    a_up = (1.0 - margin) * np.abs(limits["ddq_min_arm"])  # deceleration while moving towards q_max
    a_dn = (1.0 - margin) * np.abs(limits["ddq_max_arm"])
    den = dt ** 2 * (n + 0.5)
    hi_n = (limits["q_max_arm"] - q - dt * dq * (1.0 + n) + 0.5 * a_up * dt ** 2 * n ** 2) / den
    lo_n = (limits["q_min_arm"] - q - dt * dq * (1.0 + n) - 0.5 * a_dn * dt ** 2 * n ** 2) / den
    if peak is not None:  # logging: steps to the binding braking step (must lie inside the horizon)
        peak.append(int(max(np.max(np.argmin(hi_n, axis=0)), np.max(np.argmax(lo_n, axis=0)))))
    return np.max(lo_n, axis=0), np.min(hi_n, axis=0)


def apply_brake_rows(b_full: np.ndarray, q_arm, dq_arm, limits: dict, dt: float, margin: float, horizon_n=None,
                     peak: list | None = None):
    """Tighten the position rows of b_full in place with brake_ddq_bounds.

    Where no braking-viable u exists inside the old box, the brake bound is clipped to the old box
    (u = strongest braking the box allows), so the brake rows never empty the box on their own.
    Returns (n joints where the brake bound cuts into the old box, n joints clipped).
    """
    b = b_full[NUM_PAIR_ROWS:].reshape(6, NUM_ARM_JOINTS)
    old_lo = b[[0, 2, 4]].max(axis=0)
    old_hi = (-b[[1, 3, 5]]).min(axis=0)
    lo, hi = brake_ddq_bounds(q_arm, dq_arm, limits, dt, margin, horizon_n, peak)
    clip = (hi < old_lo) | (lo > old_hi)
    hi = np.maximum(hi, old_lo)
    lo = np.minimum(lo, old_hi)
    tight = (hi < old_hi) | (lo > old_lo)  # brake bound cuts into the old box
    b_full[_POS_LO] = np.maximum(b_full[_POS_LO], lo)
    b_full[_POS_HI] = np.maximum(b_full[_POS_HI], -hi)
    return int(np.sum(tight)), int(np.sum(clip))


def jl_stop_cause(*, u_nom, A_full, b_full, b_unbraked, args) -> str:
    """Classify an infeasible hard QP: box_only (joint rows alone, incl. brake rows), brake_vs_hocbf
    (feasible without the brake tightening), hocbf_rows (collision rows vs. joint box)."""
    b = b_full[NUM_PAIR_ROWS:].reshape(6, NUM_ARM_JOINTS)
    if np.any(b[[0, 2, 4]].max(axis=0) > (-b[[1, 3, 5]]).min(axis=0)):
        return "box_only"
    if b_unbraked is not None:
        _, ok, _, _ = solve_hard_qp_osqp(u_nom, A_full, b_unbraked, args.eps_abs, args.eps_rel, args.max_iter,
                                         backend=args.qp_backend, warm_start=args.qp_warm_start, site="check")
        if ok:
            return "brake_vs_hocbf"
    return "hocbf_rows"


# ---------------------------------------------------------------------
# per-pair step log helpers
# ---------------------------------------------------------------------


def _pairs_str(mask: np.ndarray) -> str:
    return ";".join(str(int(j)) for j in np.flatnonzero(mask))


def _pair_values_str(values: np.ndarray, mask: np.ndarray) -> str:
    return ";".join(f"{int(j)}:{float(values[j]):.6g}" for j in np.flatnonzero(mask))


# ---------------------------------------------------------------------
# rollout simulation
# ---------------------------------------------------------------------


def rollout_one_policy(
    context: dict,
    scenario_path: str,
    mode: str,
    args,
    nn_pack=None,
    pp_pack=None,
    pp_log: list[dict] | None = None,
    od_log: list[dict] | None = None,
    jl_log: list[dict] | None = None,
    obs_log: list[dict] | None = None,
    pair_log: list[dict] | None = None,
    gain_fn=None,
    u_nom_fn=None,
) -> tuple[dict, list[dict]]:
    # gain_fn (opt-in, default None = unchanged): callable(k=, q_arm=, dq_arm=, ddq_nominal=, joint_limits=,
    # all_pair_terms=, dt=) -> (gamma, beta) used as the "NN" output of the shared-gain NN modes (instead of
    # --const-gains / --model); fallback, recover and brake act on top as for the NN. Used by train/train_es.py.
    # u_nom_fn (opt-in, default None = unchanged): replaces the PD nominal acceleration before everything that uses it
    # (QP, intervention_l2, ddq_nom columns); see policy/rl_policy.RLNominal (--rl-policy).
    model = context["model"]
    data = model.createData()
    reset_direct_qps()
    ee_frame_id = context["ee_frame_id"]
    active_links = context["active_links"]
    self_collision_link_pair = context["self_collision_link_pair"]
    joint_limits = context["joint_limits"]

    scenario = load_scenario_yaml(scenario_path)
    dt = float(args.dt)

    q_full, dq_full = get_default_initial_state(model)
    q0_arm = q_full[:NUM_ARM_JOINTS].copy()

    obstacles = clone_obstacles(scenario["obstacles"])
    goal = np.asarray(scenario["goal_ee_pos"], dtype=float)
    d_margin = float(scenario["d_margin"])
    initial_gamma = float(scenario["gamma"])
    initial_beta = float(scenario["beta"])

    max_steps_from_scenario = int(float(scenario["max_sim_duration_s"]) / dt)
    max_steps = args.max_steps if args.max_steps is not None else max_steps_from_scenario
    max_steps = min(int(max_steps), max_steps_from_scenario)

    # target smoothing starts from current EE position, matching fr3_hocbf/sim/rollout.py.
    target_prev = ee_position(model, data, ee_frame_id, q_full, dq_full)
    initial_dist_to_goal = float(np.linalg.norm(target_prev - goal))

    at_goal_timer = 0.0
    success = False
    final_status = "MAX_STEPS"

    rows: list[dict] = []
    path_length_q = 0.0
    qp_fail_count = 0
    fallback_count = 0
    hold_left = 0  # nn_g12_fallback_hold: remaining hold steps
    hard_viol_max_overall = 0.0
    min_h_overall = float("inf")
    min_psi_overall = float("inf")
    min_dist_overall = float("inf")
    sum_intervention = 0.0
    sum_solve_time = 0.0
    jerk_sq_values: list[float] = []
    prev_ddq_safe = None
    jl_brake = args.joint_limit_mode == "brake" and mode in JL_MODES
    jl_brake_steps = 0  # steps where a brake bound is tighter than the one-step position box
    jl_brake_joints = 0
    jl_clip_steps = 0  # steps where no braking-viable u existed inside the box (bound clipped)
    jl_stop = ""
    # env modes: the spawn update is behaviour of spawn scenarios only; the rest is opt-in logging.
    spawn = has_spawn(obstacles)
    if spawn and not args.move_obstacles:
        raise ValueError(f"{scenario_path}: spawned obstacles need --move-obstacles (the obstacle clock).")
    # Opt-in plant options: --sim-substeps N (robot ZOH on u and obstacles at dt/N; barrier metrics = min over the
    # substeps) and --obstacle-timing measured (rows use the obstacle state at t_k instead of t_{k+1}).
    n_sub = int(args.sim_substeps)
    legacy_timing = args.obstacle_timing == "legacy"
    if spawn and (n_sub > 1 or not legacy_timing):
        raise ValueError(f"{scenario_path}: spawn scenarios support only --sim-substeps 1 --obstacle-timing legacy.")
    spawn_info = {"spawn_step": -1, "spawn_dist": float("nan"), "spawn_h": float("nan"), "spawn_psi": float("nan"),
                  "spawn_status": "", "spawn_candidate": -1}
    revealed: list[int] = []
    argmin_rec: dict = {}
    n_gain_steps = n_override_steps = n_recover_steps = 0  # --const-gains logging
    use_backup = args.qp_fail_backup == "brake" and mode in JL_MODES  # --qp-fail-backup brake
    n_backup_steps = n_backup_episodes = n_backup_unsafe = 0
    prev_backup = False
    # dt-independent options (opt-in): nominal target smoothing time constant, brake horizon in seconds
    nom_alpha = None if args.nominal_target_tau is None else float(1.0 - np.exp(-dt / float(args.nominal_target_tau)))
    brake_n = (None if args.brake_horizon_s is None
               else np.arange(0, int(np.ceil(float(args.brake_horizon_s) / dt - 1e-9)) + 1, dtype=float)[:, None])
    brake_peaks: list | None = [] if brake_n is not None else None

    t_rollout_start = time.time()
    # (key, terms) of the last post-state: with --obstacle-timing measured the next step's rows see exactly this
    # state (same q, dq, obstacles), so its pair geometry is reused instead of computed twice. Reused only on a
    # bitwise key match; otherwise (legacy timing, spawn, backup) computed as before.
    geom_cache = None

    for k in range(max_steps):
        step_t0 = time.time()

        q_arm = q_full[:NUM_ARM_JOINTS].copy()
        dq_arm = dq_full[:NUM_ARM_JOINTS].copy()

        # Match fr3_hocbf/sim/rollout.py convention: move obstacles before geometry/QP.
        next_obstacles = update_obstacles(obstacles, dt) if args.move_obstacles else clone_obstacles(obstacles)
        if spawn:
            revealed = spawn_update(next_obstacles, model, data, q_full, active_links, dt,
                                    float(args.spawn_min_dist), float(args.spawn_defer_max_s))
        # legacy: rows see the obstacles at t_{k+1} (moved first); measured: at t_k (what a sensor gives).
        row_obstacles = next_obstacles if legacy_timing else obstacles

        cached = geom_cache is not None and geom_cache[0] == pair_terms_key(q_full, dq_full, row_obstacles, d_margin)
        all_pair_terms = compute_all_pair_terms(
            model=model,
            data=data,
            q_full=q_full,
            dq_full=dq_full,
            obstacles=row_obstacles,
            active_links=active_links,
            self_collision_link_pair=self_collision_link_pair,
            d_margin=d_margin,
            terms=geom_cache[1] if cached else None,
        )

        ddq_nominal, target_next = nominal_controller_js_standalone(
            model=model,
            data=data,
            ee_frame_id=ee_frame_id,
            q_arm_curr=q_arm,
            dq_arm_curr=dq_arm,
            target_ee_pos_cartesian=goal,
            target=target_prev,
            ns_damping=float(args.nominal_ns_damping),
            alpha=nom_alpha,
        )
        if u_nom_fn is not None:
            ddq_nominal = u_nom_fn(data=data, q_full=q_full, dq_full=dq_full, obstacles=row_obstacles, goal=goal,
                                   d_margin=d_margin, target=target_next, ddq_nominal=ddq_nominal,
                                   pair_terms=geom_cache[1] if cached else None)

        h_feat_all = all_pair_terms["h_all"].copy()
        Lf_h_feat_all = all_pair_terms["Lf_h_all"].copy()

        max_gamma_required = float("nan")
        max_beta_required = float("nan")
        fallback_used = False
        fallback_reason = ""
        p1_nn = float("nan")
        p2_nn = float("nan")
        p1_fallback = float("nan")
        p2_fallback = float("nan")
        min_g1_candidate = float("nan")
        min_g2_candidate = float("nan")
        pp_step = None

        if mode == "original":
            p1 = initial_gamma
            p2 = initial_beta
        elif mode == "fixed":
            p1 = float(args.p1_fixed)
            p2 = float(args.p2_fixed)
        elif mode == "od_hocbf":
            # gamma0 defines psi_j; beta0 is the nominal decay that omega_j scales (logged as p2).
            p1 = float(args.od_gamma)
            p2 = float(args.od_beta)
        elif mode == "davide_online":
            p1, p2, max_gamma_required, max_beta_required = davide_online_p12_current(
                q_arm=q_arm,
                dq_arm=dq_arm,
                all_pair_terms=all_pair_terms,
                limits=joint_limits,
                dt=dt,
                initial_gamma=initial_gamma,
                initial_beta=initial_beta,
                pair_scope=args.online_pair_scope,
            )
            if p1 > initial_gamma or p2 > initial_beta:
                fallback_used = True
                fallback_count += 1
                fallback_reason = "G1_raised" if p1 > initial_gamma else "G2_sup_raised"
        elif mode in ("nn", "nn_g12_fallback", "nn_g12_fallback_hold", "nn_g12_fallback_recover"):
            if gain_fn is not None:
                p1, p2 = gain_fn(k=k, q_arm=q_arm, dq_arm=dq_arm, ddq_nominal=ddq_nominal, joint_limits=joint_limits,
                                 all_pair_terms=all_pair_terms, dt=dt)
            elif args.const_gains is not None:
                # --const-gains: constant "NN" output, network skipped (fallback/recover/brake unchanged).
                p1, p2 = float(args.const_gains[0]), float(args.const_gains[1])
            else:
                if nn_pack is None:
                    raise RuntimeError("NN modes require --model")
                nn_model, feat_mean, feat_std = nn_pack
                p1, p2 = predict_p12_nn_current(
                    model=nn_model,
                    feat_mean=feat_mean,
                    feat_std=feat_std,
                    q_arm=q_arm,
                    dq_arm=dq_arm,
                    ddq_nominal_arm=ddq_nominal,
                    joint_limits=joint_limits,
                    h_all=h_feat_all,
                    Lf_h_all=Lf_h_feat_all,
                )
            p1_nn = float(p1)
            p2_nn = float(p2)

            if mode in ("nn_g12_fallback", "nn_g12_fallback_hold", "nn_g12_fallback_recover") and args.nn_g12_fallback:
                # Analytic pre-QP check of the NN gains (paper Sec. II-D).
                min_g1_candidate, min_g2_candidate = g12_check_current(
                    q_arm=q_arm,
                    dq_arm=dq_arm,
                    all_pair_terms=all_pair_terms,
                    limits=joint_limits,
                    dt=dt,
                    p1=p1,
                    p2=p2,
                    pair_scope=args.g12_fallback_pair_scope,
                )
                nn_holds = g12_values_hold(
                    min_g1=min_g1_candidate,
                    min_g2=min_g2_candidate,
                    tol=args.g12_fallback_tol,
                )

                hold = mode == "nn_g12_fallback_hold"
                if not nn_holds or (hold and hold_left > 0):
                    fallback_used = True
                    fallback_count += 1
                    if nn_holds:
                        # Check passed, but the brake is held after a recent trigger.
                        fallback_reason = "hold"
                        hold_left -= 1
                    else:
                        if hold:
                            hold_left = int(args.fallback_hold_steps)
                        if np.isfinite(min_g1_candidate) and min_g1_candidate < -float(args.g12_fallback_tol):
                            fallback_reason = "G1_negative"
                        else:
                            fallback_reason = "G2_sup_negative"

                    # Independent fallback: compute minimal current-state p1,p2
                    # from G1/G2, without using scenario gamma/beta as floors.
                    # gamma_final = max(gamma_NN, gamma_req). beta is conservative:
                    # beta_final = beta_req (+ buffer), which may lie below beta_NN,
                    # so psi may only decrease slowly and the robot brakes earlier.
                    p1_floor = max(float(args.g12_fallback_p1_floor), p1_nn)
                    p2_floor = float(args.g12_fallback_p2_floor)
                    p1, p2, max_gamma_required, max_beta_required = minimal_g12_p12_current(
                        q_arm=q_arm,
                        dq_arm=dq_arm,
                        all_pair_terms=all_pair_terms,
                        limits=joint_limits,
                        dt=dt,
                        p1_floor=p1_floor,
                        p2_floor=p2_floor,
                        pair_scope=args.g12_fallback_pair_scope,
                    )
                    p1_fallback = float(p1)
                    p2_fallback = float(p2)
        elif mode in ("nn_pp_beta", "nn_pp_beta_fallback"):
            if pp_pack is None:
                raise RuntimeError("Per-pair modes require --pp-model")
            gamma_nn, beta_nn = predict_pp_current(
                pp_pack=pp_pack,
                q_arm=q_arm,
                dq_arm=dq_arm,
                ddq_nominal_arm=ddq_nominal,
                joint_limits=joint_limits,
                all_pair_terms=all_pair_terms,
                dt=dt,
            )
            pp_step = {
                "gamma": gamma_nn,
                "beta": beta_nn,
                "fb_pairs": np.zeros(NUM_PAIR_ROWS, dtype=bool),
                "lowered_pairs": np.zeros(NUM_PAIR_ROWS, dtype=bool),
                "beta_cap_pairs": np.zeros(NUM_PAIR_ROWS, dtype=bool),
                "gamma_cap_hit": False,
            }
            if mode == "nn_pp_beta_fallback":
                pp_step = pp_g12_fallback_current(
                    q_arm=q_arm,
                    dq_arm=dq_arm,
                    all_pair_terms=all_pair_terms,
                    limits=joint_limits,
                    dt=dt,
                    gamma_nn=gamma_nn,
                    beta_nn=beta_nn,
                    pair_scope=args.g12_fallback_pair_scope,
                    tol=args.g12_fallback_tol,
                    p1_floor=args.g12_fallback_p1_floor,
                    p2_floor=args.g12_fallback_p2_floor,
                    reduce=args.pp_fallback_reduce,
                    unflagged=args.pp_unflagged,
                )
                fallback_used = pp_step["fallback_used"]
                fallback_reason = pp_step["fallback_reason"]
                min_g1_candidate = pp_step["min_g1_candidate"]
                min_g2_candidate = pp_step["min_g2_candidate"]
                max_gamma_required = pp_step["max_gamma_required"]
                max_beta_required = pp_step["max_beta_required"]
                if fallback_used:
                    fallback_count += 1
            p1 = float(pp_step["gamma"])
            p2 = pp_step["beta"]  # (43,): HOCBF row j uses beta_j
            p1_nn = float(gamma_nn)
            if fallback_used:
                p1_fallback = p1
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Scalar beta for the step log; per-pair modes log the mean over active pairs
        # (all pairs if none is active) and write beta_j to the separate pp step log.
        if np.ndim(p2) == 0:
            p2_log = float(p2)
        else:
            pair_active_pre = np.asarray(all_pair_terms["pair_mask"]) > 0.5
            p2_log = float(np.mean(p2[pair_active_pre])) if np.any(pair_active_pre) else float(np.mean(p2))
            p2_nn = (
                float(np.mean(beta_nn[pair_active_pre])) if np.any(pair_active_pre) else float(np.mean(beta_nn))
            )
            if fallback_used:
                p2_fallback = p2_log

        # nn_g12_fallback_recover: rows that already have psi_j < 0 get a large beta, so that
        # psi_dot_j >= -beta*psi_j forces psi_j back up (beta ~ 0 would only stop it falling).
        # p2 stays scalar in the step log; the QP gets the per-row vector.
        if revealed:
            # Spawn step: h / psi of the new obstacle's link rows with this step's gamma (logging).
            j = revealed[0]
            r = np.arange(len(active_links)) * MAX_OBSTACLES + j
            h_sp = np.asarray(all_pair_terms["h_all"], dtype=float)[r]
            spawn_info.update(spawn_step=k, spawn_dist=float(next_obstacles[j]["spawn_dist"]),
                              spawn_candidate=int(next_obstacles[j]["spawn_candidate"]),
                              spawn_h=float(np.min(h_sp)),
                              spawn_psi=float(np.min(np.asarray(all_pair_terms["Lf_h_all"], dtype=float)[r]
                                                     + float(p1) * h_sp)))
        p2_qp = p2
        recover_rows = 0
        if mode == "nn_g12_fallback_recover":
            psi_pre = (np.asarray(all_pair_terms["Lf_h_all"], dtype=float).reshape(NUM_PAIR_ROWS)
                       + float(p1) * np.asarray(all_pair_terms["h_all"], dtype=float).reshape(NUM_PAIR_ROWS))
            rec = pair_scope_mask(all_pair_terms["pair_mask"], args.g12_fallback_pair_scope) & (psi_pre < 0.0)
            recover_rows = int(np.sum(rec))
            if recover_rows:
                p2_qp = np.full(NUM_PAIR_ROWS, float(p2))
                p2_qp[rec] = max(float(p2), float(args.recover_beta))
        if args.const_gains is not None and mode in ("nn", "nn_g12_fallback", "nn_g12_fallback_hold",
                                                     "nn_g12_fallback_recover"):
            n_gain_steps += 1
            n_override_steps += int(float(p1) != float(args.const_gains[0]) or np.ndim(p2) != 0
                                    or float(p2) != float(args.const_gains[1]))
            n_recover_steps += int(recover_rows > 0) if mode == "nn_g12_fallback_recover" else 0

        od_step = None
        if mode == "od_hocbf" and not args.od_freeze_omega:
            # Rows with p2 = 0: b_coll = -Lf psi. The omega column is c_j = beta0 * psi_j.
            u_nom, A_full, b_full, mask_full = build_full_qp_numpy(
                q_arm=q_arm,
                dq_arm=dq_arm,
                u_nom=ddq_nominal,
                h_all=all_pair_terms["h_all"],
                Lf_h_all=all_pair_terms["Lf_h_all"],
                vrel_sq2_all=all_pair_terms["vrel_sq2_all"],
                Lg_psi_all=all_pair_terms["Lg_psi_all"],
                pair_mask=all_pair_terms["pair_mask"],
                p1=p1,
                p2=0.0,
                dt=dt,
                ddq_min_arm=joint_limits["ddq_min_arm"],
                ddq_max_arm=joint_limits["ddq_max_arm"],
                dq_min_arm=joint_limits["dq_min_arm"],
                dq_max_arm=joint_limits["dq_max_arm"],
                q_min_arm=joint_limits["q_min_arm"],
                q_max_arm=joint_limits["q_max_arm"],
            )
            psi = (np.asarray(all_pair_terms["Lf_h_all"], dtype=float).reshape(NUM_PAIR_ROWS)
                   + p1 * np.asarray(all_pair_terms["h_all"], dtype=float).reshape(NUM_PAIR_ROWS))
            od_active = mask_full[:NUM_PAIR_ROWS] > 0.5
            psi_eps = float(args.od_psi_eps)
            has_omega = od_active & (np.abs(psi) >= psi_eps)
            c = np.where(has_omega, float(args.od_beta) * psi, 0.0)
            # Rows without omega (|psi| < eps) are hard with omega_j = 1.
            b_full[:NUM_PAIR_ROWS] = np.where(
                od_active & ~has_omega, b_full[:NUM_PAIR_ROWS] - float(args.od_beta) * psi, b_full[:NUM_PAIR_ROWS]
            )
            ddq_safe, omega, qp_solved, qp_status, solve_time_s = _od_solver(args).solve(u_nom, A_full, b_full, c)
            if qp_solved:
                omega = np.where(has_omega, omega, 1.0)
                # Effective row b so hard_violation_numpy, min_g2 and qp_margin keep their meaning.
                b_full[:NUM_PAIR_ROWS] = b_full[:NUM_PAIR_ROWS] - c * omega
            od_step = {
                "active": od_active,
                "has_omega": has_omega,
                "psi": psi,
                "omega": omega,
                "stop_cause": "" if qp_solved else od_stop_cause(
                    u_nom=u_nom, A_full=A_full, b_full=b_full, active=od_active, psi=psi,
                    psi_eps=psi_eps, omega_min=float(args.od_omega_min), args=args,
                ),
                "qp_status": qp_status,
            }
        elif jl_brake:
            u_nom, A_full, b_full, mask_full = build_full_qp_numpy(
                q_arm=q_arm,
                dq_arm=dq_arm,
                u_nom=ddq_nominal,
                h_all=all_pair_terms["h_all"],
                Lf_h_all=all_pair_terms["Lf_h_all"],
                vrel_sq2_all=all_pair_terms["vrel_sq2_all"],
                Lg_psi_all=all_pair_terms["Lg_psi_all"],
                pair_mask=all_pair_terms["pair_mask"],
                p1=p1,
                p2=p2_qp,
                dt=dt,
                ddq_min_arm=joint_limits["ddq_min_arm"],
                ddq_max_arm=joint_limits["ddq_max_arm"],
                dq_min_arm=joint_limits["dq_min_arm"],
                dq_max_arm=joint_limits["dq_max_arm"],
                q_min_arm=joint_limits["q_min_arm"],
                q_max_arm=joint_limits["q_max_arm"],
            )
            b_unbraked = b_full.copy()
            n_tight, n_clip = apply_brake_rows(b_full, q_arm, dq_arm, joint_limits, dt, float(args.brake_margin),
                                               brake_n, brake_peaks)
            jl_brake_steps += int(n_tight > 0)
            jl_brake_joints += n_tight
            jl_clip_steps += int(n_clip > 0)
            ddq_safe, qp_solved, qp_status, solve_time_s = solve_hard_qp_osqp(
                u_nom=u_nom, A_full=A_full, b_full=b_full,
                eps_abs=args.eps_abs, eps_rel=args.eps_rel, max_iter=args.max_iter,
                backend=args.qp_backend, warm_start=args.qp_warm_start,
            )
            if not qp_solved:
                jl_stop = jl_stop_cause(u_nom=u_nom, A_full=A_full, b_full=b_full, b_unbraked=b_unbraked, args=args)
        else:
            (
                u_nom,
                A_full,
                b_full,
                mask_full,
                ddq_safe,
                qp_solved,
                qp_status,
                solve_time_s,
            ) = build_and_solve_hard_qp_for_p12(
                q_arm=q_arm,
                dq_arm=dq_arm,
                ddq_nominal=ddq_nominal,
                all_pair_terms=all_pair_terms,
                joint_limits=joint_limits,
                p1=p1,
                p2=p2_qp,
                dt=dt,
                eps_abs=args.eps_abs,
                eps_rel=args.eps_rel,
                max_iter=args.max_iter,
                qp_backend=args.qp_backend,
                qp_warm_start=args.qp_warm_start,
            )
            if not qp_solved and mode in JL_MODES:
                jl_stop = jl_stop_cause(u_nom=u_nom, A_full=A_full, b_full=b_full, b_unbraked=None, args=args)

        if not qp_solved and mode in JL_MODES and args.dump_failed_qp:
            # Debug dump of the infeasible QP (logging only, no effect on the rollout).
            Path(args.dump_failed_qp).mkdir(parents=True, exist_ok=True)
            np.savez(
                Path(args.dump_failed_qp) / f"{Path(scenario_path).stem}_{mode}.npz",
                step=k, stop_cause=jl_stop, u_nom=u_nom, A_full=A_full, b_full=b_full, mask_full=mask_full,
                b_unbraked=b_unbraked if jl_brake else b_full, p1=float(p1), p2=float(p2),
                p2_qp=np.broadcast_to(np.asarray(p2_qp, dtype=float), (NUM_PAIR_ROWS,)).copy(),
                recover_rows=recover_rows, fallback_used=bool(fallback_used), q=q_arm, dq=dq_arm,
                prev_ddq_safe=prev_ddq_safe if prev_ddq_safe is not None else np.full(NUM_ARM_JOINTS, np.nan),
                **{key: np.asarray(all_pair_terms[key], dtype=float)
                   for key in ("h_all", "Lf_h_all", "vrel_sq2_all", "Lg_psi_all", "pair_mask")},
            )

        if args.log_pair_rows and pair_log is not None:
            # Logging only: active pair rows (and the argmin-h pair) of this step's QP.
            ex = compute_pair_extras(model, data, q_full, dq_full, row_obstacles, active_links, self_collision_link_pair)
            h_r = np.asarray(all_pair_terms["h_all"], dtype=float)
            lf_r = np.asarray(all_pair_terms["Lf_h_all"], dtype=float)
            beta_r = np.broadcast_to(np.asarray(p2_qp, dtype=float), (NUM_PAIR_ROWS,))
            slack = (A_full[:NUM_PAIR_ROWS] @ ddq_safe - b_full[:NUM_PAIR_ROWS]) if qp_solved else np.full(NUM_PAIR_ROWS, np.nan)
            real = np.isfinite(ex["dist_all"])
            j_min = int(np.flatnonzero(real)[np.argmin(h_r[real])]) if np.any(real) else -1
            for j in np.flatnonzero(real & ((mask_full[:NUM_PAIR_ROWS] > 0.5) | (np.arange(NUM_PAIR_ROWS) == j_min))):
                pair_log.append({
                    "scenario": Path(scenario_path).stem, "mode": mode, "step": k, "row": int(j),
                    "obs": int(j % MAX_OBSTACLES) if j < NUM_PAIR_ROWS - len(self_collision_link_pair) else -1,
                    "active": bool(mask_full[j] > 0.5), "argmin": bool(j == j_min), "qp_solved": bool(qp_solved),
                    "h": float(h_r[j]), "Lf_h": float(lf_r[j]), "psi": float(lf_r[j] + float(p1) * h_r[j]),
                    "gamma": float(p1), "beta": float(beta_r[j]), "slack": float(slack[j]),
                    "dist": float(ex["dist_all"][j]), "closing_speed": float(ex["closing_all"][j]),
                    "obs_vn": float(ex["obs_vn_all"][j]),
                })
        if od_step is not None and od_log is not None:
            od_log.append(_od_log_row(scenario_path, k, od_step, args))

        if qp_solved:
            hard_viol, min_qp_margin = hard_violation_numpy(ddq_safe, A_full, b_full)

            # Signed QP margins:
            # margin >= 0 means the row constraint is satisfied.
            qp_margin = A_full @ ddq_safe - b_full

            # First NUM_PAIR_ROWS rows are HOCBF/collision rows.
            pair_active = mask_full[:NUM_PAIR_ROWS] > 0.5
            if np.any(pair_active):
                min_g2 = float(np.min(qp_margin[:NUM_PAIR_ROWS][pair_active]))
            else:
                min_g2 = float("nan")

            # Remaining rows are joint acceleration / velocity / position bound rows.
            bound_active = mask_full[NUM_PAIR_ROWS:] > 0.5
            if np.any(bound_active):
                min_bound_margin = float(np.min(qp_margin[NUM_PAIR_ROWS:][bound_active]))
            else:
                min_bound_margin = float("nan")

            next_dq_arm = dq_arm + ddq_safe * dt
            next_q_arm = q_arm + dq_arm * dt + 0.5 * ddq_safe * (dt ** 2)

        elif use_backup:
            # --qp-fail-backup brake: apply the first input of the safest brake-to-rest instead of stopping;
            # the QP is tried again next step. Obstacles are those of this step (moved to k+1).
            ddq_safe, binfo = backup_input(
                model, data, q_full, dq_full, next_obstacles, active_links, self_collision_link_pair, d_margin,
                joint_limits, dt, bool(args.move_obstacles),
            )
            n_backup_steps += 1
            n_backup_episodes += int(not prev_backup)
            n_backup_unsafe += int(binfo["unsafe"])
            hard_viol = min_qp_margin = min_g2 = min_bound_margin = float("nan")
            next_dq_arm = dq_arm + ddq_safe * dt
            next_q_arm = q_arm + dq_arm * dt + 0.5 * ddq_safe * (dt ** 2)

        else:
            # Infeasible hard QP: terminate immediately, no recovery hold
            # (paper Sec. III-C).
            qp_fail_count += 1
            final_status = "QP_FAIL"
            break
        backup_now = use_backup and not qp_solved
        prev_backup = backup_now

        next_q_full = q_full.copy()
        next_dq_full = dq_full.copy()
        next_q_full[:NUM_ARM_JOINTS] = next_q_arm
        next_dq_full[:NUM_ARM_JOINTS] = next_dq_arm

        # Metrics on the post-state and next obstacle state.
        post_terms = pair_geometry_terms(model, data, next_q_full, next_dq_full, next_obstacles, active_links,
                                         self_collision_link_pair, d_margin)
        geom_cache = (pair_terms_key(next_q_full, next_dq_full, next_obstacles, d_margin), post_terms)
        metrics = compute_barrier_metrics(
            model=model,
            data=data,
            q_full=next_q_full,
            dq_full=next_dq_full,
            obstacles=next_obstacles,
            active_links=active_links,
            self_collision_link_pair=self_collision_link_pair,
            d_margin=d_margin,
            gamma=p1,
            terms=post_terms,
        )

        ee_pos = ee_position(model, data, ee_frame_id, next_q_full, next_dq_full)
        dist_to_goal = float(np.linalg.norm(ee_pos - goal))

        min_h = float(metrics["min_h"])
        min_psi = float(metrics["min_psi"])
        min_dist = float(metrics["min_dist"])
        # Episode metrics: end of step, or with --sim-substeps the min over the substeps t_k + i*dt/N, i = 1..N
        # (robot exact under ZOH on the applied input, obstacles at constant velocity; i = N is the end of step).
        sub_metrics, sub_h, sub_psi, sub_dist, sub_of_min = metrics, min_h, min_psi, min_dist, n_sub
        for i in range(1, n_sub):
            tau = dt * i / n_sub
            q_s, dq_s = q_full.copy(), dq_full.copy()
            q_s[:NUM_ARM_JOINTS] = q_arm + dq_arm * tau + 0.5 * ddq_safe * tau ** 2
            dq_s[:NUM_ARM_JOINTS] = dq_arm + ddq_safe * tau
            obs_s = update_obstacles(next_obstacles, tau - dt) if args.move_obstacles else next_obstacles
            m_s = compute_barrier_metrics(model=model, data=data, q_full=q_s, dq_full=dq_s, obstacles=obs_s,
                                          active_links=active_links, self_collision_link_pair=self_collision_link_pair,
                                          d_margin=d_margin, gamma=p1)
            sub_psi = min(sub_psi, float(m_s["min_psi"]))
            sub_dist = min(sub_dist, float(m_s["min_dist"]))
            if float(m_s["min_h"]) < sub_h:
                sub_metrics, sub_h, sub_of_min = m_s, float(m_s["min_h"]), i

        if args.log_obstacles and sub_h < min_h_overall:
            argmin_rec = {"min_h_step": k, **{key: sub_metrics[key] for key in (
                "min_h_link", "min_h_obs", "min_h_link_vn", "min_h_obs_vn", "min_h_obs_speed")}}
        if args.log_obstacles and obs_log is not None:
            for j, ob in enumerate(next_obstacles):
                obs_log.append({
                    "scenario": Path(scenario_path).stem, "mode": mode, "step": k, "obs": j,
                    "visible": bool(ob.get("visible", True)), "radius": float(ob["radius"]),
                    **{f"p0_{a}": float(ob["pose_start"][i]) for i, a in enumerate("xyz")},
                    **{f"p1_{a}": float(ob["pose_end"][i]) for i, a in enumerate("xyz")},
                })
        min_h_overall = min(min_h_overall, sub_h)
        min_psi_overall = min(min_psi_overall, sub_psi)
        min_dist_overall = min(min_dist_overall, sub_dist)
        if np.isfinite(hard_viol):
            hard_viol_max_overall = max(hard_viol_max_overall, hard_viol)

        intervention_l2 = float(np.linalg.norm(ddq_safe - ddq_nominal)) if qp_solved else float("nan")
        if np.isfinite(intervention_l2):
            sum_intervention += intervention_l2
        sum_solve_time += solve_time_s
        path_length_q += float(np.linalg.norm(next_q_arm - q_arm))

        if prev_ddq_safe is not None and qp_solved:
            jerk_sq_values.append(float(np.mean(((ddq_safe - prev_ddq_safe) / dt) ** 2)))
        if qp_solved:
            prev_ddq_safe = ddq_safe.copy()

        active_pairs = int(np.sum(all_pair_terms["pair_mask"] > 0.5))
        min_g1_pre = min_g1_current(
            all_pair_terms=all_pair_terms,
            p1=p1,
            pair_scope=args.g12_fallback_pair_scope,
        )
        step_elapsed_s = time.time() - step_t0

        rows.append(
            {
                "scenario_path": scenario_path,
                "scenario": Path(scenario_path).stem,
                "mode": mode,
                "step": k,
                "time": k * dt,
                "qp_solved": bool(qp_solved),
                "qp_status": qp_status,
                "p1": float(p1),
                "p2": p2_log,
                "p1_nn": p1_nn,
                "p2_nn": p2_nn,
                "p1_fallback": p1_fallback,
                "p2_fallback": p2_fallback,
                "fallback_used": bool(fallback_used),
                "fallback_reason": fallback_reason,
                "min_g1_candidate": min_g1_candidate,
                "min_g2_candidate": min_g2_candidate,
                "max_gamma_required": max_gamma_required,
                "max_beta_required": max_beta_required,
                "min_g1_pre": min_g1_pre,
                "min_h": min_h,
                "min_psi": min_psi,
                "min_dist": min_dist,
                "dist_to_goal": dist_to_goal,
                "hard_qp_violation": hard_viol,
                "min_qp_margin": min_qp_margin,
                "min_g2": min_g2,
                "min_bound_margin": min_bound_margin,
                "intervention_l2": intervention_l2,
                "ddq_nom_norm": float(np.linalg.norm(ddq_nominal)),
                "ddq_safe_norm": float(np.linalg.norm(ddq_safe)) if qp_solved else float("nan"),
                "solve_time_s": solve_time_s,
                "step_elapsed_s": step_elapsed_s,
                "active_pairs": active_pairs,
                # pre-state, post-state, and controls for validation against saved rollout NPZ
                "q_pre0": float(q_arm[0]),
                "q_pre1": float(q_arm[1]),
                "q_pre2": float(q_arm[2]),
                "q_pre3": float(q_arm[3]),
                "q_pre4": float(q_arm[4]),
                "q_pre5": float(q_arm[5]),
                "q_pre6": float(q_arm[6]),
                "dq_pre0": float(dq_arm[0]),
                "dq_pre1": float(dq_arm[1]),
                "dq_pre2": float(dq_arm[2]),
                "dq_pre3": float(dq_arm[3]),
                "dq_pre4": float(dq_arm[4]),
                "dq_pre5": float(dq_arm[5]),
                "dq_pre6": float(dq_arm[6]),
                "q_post0": float(next_q_arm[0]),
                "q_post1": float(next_q_arm[1]),
                "q_post2": float(next_q_arm[2]),
                "q_post3": float(next_q_arm[3]),
                "q_post4": float(next_q_arm[4]),
                "q_post5": float(next_q_arm[5]),
                "q_post6": float(next_q_arm[6]),
                "dq_post0": float(next_dq_arm[0]),
                "dq_post1": float(next_dq_arm[1]),
                "dq_post2": float(next_dq_arm[2]),
                "dq_post3": float(next_dq_arm[3]),
                "dq_post4": float(next_dq_arm[4]),
                "dq_post5": float(next_dq_arm[5]),
                "dq_post6": float(next_dq_arm[6]),
                "ddq_nom0": float(ddq_nominal[0]),
                "ddq_nom1": float(ddq_nominal[1]),
                "ddq_nom2": float(ddq_nominal[2]),
                "ddq_nom3": float(ddq_nominal[3]),
                "ddq_nom4": float(ddq_nominal[4]),
                "ddq_nom5": float(ddq_nominal[5]),
                "ddq_nom6": float(ddq_nominal[6]),
                "ddq_safe0": float(ddq_safe[0]),
                "ddq_safe1": float(ddq_safe[1]),
                "ddq_safe2": float(ddq_safe[2]),
                "ddq_safe3": float(ddq_safe[3]),
                "ddq_safe4": float(ddq_safe[4]),
                "ddq_safe5": float(ddq_safe[5]),
                "ddq_safe6": float(ddq_safe[6]),
                **({"backup_used": bool(backup_now), "backup_policy": binfo["policy"] if backup_now else "",
                    "backup_pred_min_h": float(binfo["pred_min_h"]) if backup_now else float("nan")}
                   if use_backup else {}),
                **({"min_h_substep": sub_h, "substep_of_min": int(sub_of_min)} if n_sub > 1 else {}),
            }
        )

        if pp_step is not None and pp_log is not None:
            pair_active_pre = np.asarray(all_pair_terms["pair_mask"]) > 0.5
            pp_log.append(
                {
                    "scenario": Path(scenario_path).stem,
                    "mode": mode,
                    "step": k,
                    "gamma": float(p1),
                    "gamma_nn": p1_nn,
                    "fallback_used": bool(fallback_used),
                    "gamma_raised": bool(p1 > p1_nn),
                    "gamma_cap_hit": bool(pp_step["gamma_cap_hit"]),
                    "n_active": int(np.sum(pair_active_pre)),
                    "n_fb_pairs": int(np.sum(pp_step["fb_pairs"])),
                    "fb_pairs": _pairs_str(pp_step["fb_pairs"]),
                    "n_lowered_pairs": int(np.sum(pp_step["lowered_pairs"])),
                    "lowered_pairs": _pairs_str(pp_step["lowered_pairs"]),
                    "n_beta_cap_pairs": int(np.sum(pp_step["beta_cap_pairs"])),
                    "beta_cap_pairs": _pairs_str(pp_step["beta_cap_pairs"]),
                    "beta_active": _pair_values_str(p2, pair_active_pre),
                    "beta_nn_active": _pair_values_str(beta_nn, pair_active_pre),
                }
            )

        if dist_to_goal < float(scenario["goal_tolerance"]):
            at_goal_timer += dt
            if at_goal_timer >= float(scenario["goal_settle_time_s"]):
                success = True
                final_status = "SUCCESS"
                q_full = next_q_full
                dq_full = next_dq_full
                obstacles = next_obstacles
                target_prev = target_next
                break
        else:
            at_goal_timer = 0.0

        q_full = next_q_full
        dq_full = next_dq_full
        obstacles = next_obstacles
        target_prev = target_next

    num_steps = len(rows)
    task_completion_time_s = float(num_steps * dt) if success else float("nan")
    final_q_arm = q_full[:NUM_ARM_JOINTS].copy()
    direct_q_dist = float(np.linalg.norm(final_q_arm - q0_arm))
    path_inefficiency = float(path_length_q / max(direct_q_dist, 1e-12))
    mean_squared_jerk = float(np.mean(jerk_sq_values)) if jerk_sq_values else 0.0
    mean_intervention = float(sum_intervention / max(1, num_steps - qp_fail_count - n_backup_steps))
    mean_solve_time = float(sum_solve_time / max(1, num_steps))

    if not success and qp_fail_count > 0:
        final_status = "QP_FAIL_OR_MAX_STEPS"

    rollout_elapsed_s = time.time() - t_rollout_start

    if jl_log is not None and mode in JL_MODES:
        jl_log.append({
            "scenario": Path(scenario_path).stem,
            "mode": mode,
            "joint_limit_mode": args.joint_limit_mode,
            "brake_margin": float(args.brake_margin) if jl_brake else float("nan"),
            "steps": int(len(rows)),
            "stop_cause": jl_stop,
            "brake_steps": jl_brake_steps,
            "brake_joint_steps": jl_brake_joints,
            "brake_clip_steps": jl_clip_steps,
        })

    final_ee_pos = ee_position(model, data, ee_frame_id, q_full, dq_full)
    final_dist_to_goal = float(np.linalg.norm(final_ee_pos - goal))

    summary = {
        "scenario_path": scenario_path,
        "scenario": Path(scenario_path).stem,
        "mode": mode,
        "status": final_status,
        "success": bool(success),
        "steps": int(num_steps),
        "sim_time_s": float(num_steps * dt),
        "task_completion_time_s": task_completion_time_s,
        "rollout_elapsed_s": rollout_elapsed_s,
        "fallback_count": int(fallback_count),
        "fallback_rate": float(fallback_count / max(1, num_steps)),
        "qp_fail_count": int(qp_fail_count),
        "qp_fail_rate": float(qp_fail_count / max(1, num_steps)),
        "min_h": float(min_h_overall),
        "min_psi": float(min_psi_overall),
        "min_dist": float(min_dist_overall),
        "max_hard_qp_violation": float(hard_viol_max_overall),
        "final_dist_to_goal": final_dist_to_goal,
        "goal_tolerance": float(scenario["goal_tolerance"]),
        "path_length_q": float(path_length_q),
        "path_inefficiency": path_inefficiency,
        "mean_squared_jerk": mean_squared_jerk,
        "mean_intervention_l2": mean_intervention,
        "mean_solve_time_s": mean_solve_time,
        "p1_mean": float(np.mean([r["p1"] for r in rows])) if rows else float("nan"),
        "p1_max": float(np.max([r["p1"] for r in rows])) if rows else float("nan"),
        "p2_mean": float(np.mean([r["p2"] for r in rows])) if rows else float("nan"),
        "p2_max": float(np.max([r["p2"] for r in rows])) if rows else float("nan"),
        "initial_gamma": initial_gamma,
        "initial_beta": initial_beta,
        "d_margin": d_margin,
    }
    if n_sub > 1 or not legacy_timing:
        summary.update({"sim_substeps": n_sub, "obstacle_timing": args.obstacle_timing})
    if brake_n is not None:
        summary.update({"brake_horizon_steps": int(brake_n.shape[0] - 1),
                        "brake_peak_steps_max": int(max(brake_peaks)) if brake_peaks else -1})
    if args.nominal_target_tau is not None:
        summary["nominal_alpha"] = float(nom_alpha)
    if use_backup:
        summary.update({"backup_steps": int(n_backup_steps), "backup_episodes": int(n_backup_episodes),
                        "backup_unsafe": int(n_backup_unsafe)})
    if args.const_gains is not None and n_gain_steps:
        summary.update({
            "const_gamma": float(args.const_gains[0]),
            "const_beta": float(args.const_gains[1]),
            # steps where the applied gamma/beta differ from the constant (the fallback overrides it)
            "gain_override_rate": float(n_override_steps / n_gain_steps),
            # steps with at least one recover row (beta_j = recover_beta on rows with psi_j < 0)
            "recover_step_rate": float(n_recover_steps / n_gain_steps),
        })
    if gain_fn is not None:
        summary["initial_dist_to_goal"] = initial_dist_to_goal
        summary["max_sim_duration_s"] = float(scenario["max_sim_duration_s"])
    if args.log_obstacles:
        env = scenario.get("env") or {}
        if spawn:
            sp = next(ob for ob in obstacles if "spawn_time_s" in ob)
            spawn_info["spawn_status"] = sp["spawn_status"]
            if sp["spawn_status"] == "skipped":
                spawn_info["spawn_dist"] = float(sp["spawn_dist"])
        summary.update({
            "env_mode": env.get("mode", "default"),
            "n_obstacles": len(scenario["obstacles"]),
            "min_h_step": argmin_rec.get("min_h_step", -1),
            "min_h_link": argmin_rec.get("min_h_link", ""),
            "min_h_obs": argmin_rec.get("min_h_obs", ""),
            "min_h_link_vn": argmin_rec.get("min_h_link_vn", float("nan")),
            "min_h_obs_vn": argmin_rec.get("min_h_obs_vn", float("nan")),
            "min_h_obs_speed": argmin_rec.get("min_h_obs_speed", float("nan")),
            **spawn_info,
        })

    return summary, rows


# ---------------------------------------------------------------------
# main
# ---------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenarios", nargs="+", help="Scenario YAML(s), directories, globs, or txt files")
    parser.add_argument("--modes", type=str, default="original,davide_online,fixed", help="Comma-separated modes. Valid: original,fixed,davide_online,nn,nn_g12_fallback,nn_g12_fallback_hold,nn_g12_fallback_recover,nn_pp_beta,nn_pp_beta_fallback,od_hocbf")

    parser.add_argument("--p1-fixed", type=float, default=2.0)
    parser.add_argument("--p2-fixed", type=float, default=3.0)

    parser.add_argument("--model", type=str, default=None, help="NN checkpoint for modes nn and nn_g12_fallback")
    parser.add_argument("--const-gains", type=float, nargs=2, default=None, metavar=("GAMMA", "BETA"),
                        help="Modes nn, nn_g12_fallback(_hold/_recover): skip the network and use these constant gains "
                             "as its output (fallback, recover, brake and damping unchanged). --model is then not needed.")
    parser.add_argument("--stats", type=str, default=None, help="Feature stats .npz for NN modes. Optional if checkpoint contains feat_mean/feat_std")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--p1-floor", type=float, default=1e-3)
    parser.add_argument("--p2-floor", type=float, default=1e-3)

    parser.add_argument(
        "--online-pair-scope",
        choices=["obstacle", "all"],
        default="all",
        help="Pair rows used by the Davide online (Fixed + Fallback) gain update.",
    )
    parser.add_argument(
        "--nn-g12-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For mode nn_g12_fallback, test the NN candidate with current G1/G2 and fall back to independent minimal G12 gains if it fails. Pure mode nn never uses fallback.",
    )
    parser.add_argument(
        "--g12-fallback-pair-scope",
        choices=["obstacle", "all"],
        default="all",
        help="Pair rows monitored and used by the independent NN G12 fallback.",
    )
    parser.add_argument(
        "--g12-fallback-tol",
        type=float,
        default=1e-9,
        help="Tolerance for NN G12 fallback. Fallback if min G1 or min G2 is below -tol.",
    )
    parser.add_argument("--g12-fallback-p1-floor", type=float, default=1e-3)
    parser.add_argument(
        "--recover-beta",
        type=float,
        default=25.0,
        help="Mode nn_g12_fallback_recover: beta used on active rows with psi_j < 0.",
    )
    parser.add_argument(
        "--fallback-hold-steps",
        type=int,
        default=5,
        help="Mode nn_g12_fallback_hold: after a trigger, keep the fallback gains (recomputed each step) "
        "for this many further steps even if the NN gains pass the check.",
    )
    parser.add_argument("--g12-fallback-p2-floor", type=float, default=1e-3)

    parser.add_argument(
        "--pp-model",
        type=str,
        default=None,
        help="PerPairBetaNet checkpoint for modes nn_pp_beta and nn_pp_beta_fallback. An old P12ParamNet "
        "checkpoint is broadcast to beta_j = beta_NN (sanity check).",
    )
    parser.add_argument(
        "--pp-fallback-reduce",
        choices=["per_pair", "scalar"],
        default="per_pair",
        help="nn_pp_beta_fallback: per_pair applies beta_req_j to the flagged pairs only; scalar reproduces the "
        "existing fallback (max over pairs, applied to all pairs).",
    )
    parser.add_argument(
        "--pp-unflagged",
        choices=["keep", "lower_pair", "cap_old"],
        default="keep",
        help="nn_pp_beta_fallback, per_pair: beta of pairs that pass the G2 re-check on fallback steps. "
        "keep: beta_NN_j; lower_pair: min(beta_NN_j, beta_req_j + buffer); "
        "cap_old: min(beta_NN_j, existing scalar fallback beta).",
    )

    parser.add_argument("--od-gamma", type=float, default=10.0, help="od_hocbf: fixed gamma0 (defines psi_j).")
    parser.add_argument("--od-beta", type=float, default=15.0, help="od_hocbf: nominal beta0, scaled per pair by omega_j.")
    parser.add_argument(
        "--od-p-omega",
        type=float,
        default=1.0,
        help="od_hocbf: weight p_omega in 0.5||u-u_nom||^2 + p_omega*sum_j (omega_j-1)^2 (Zeng et al. 2021, eq. 21a).",
    )
    parser.add_argument(
        "--od-omega-min",
        type=float,
        default=0.0,
        help="od_hocbf: lower bound on omega_j; -inf leaves omega unbounded (Zeng et al. 2021, Remark 6).",
    )
    parser.add_argument("--od-psi-eps", type=float, default=1e-9, help="od_hocbf: rows with |psi_j| below this stay hard (omega_j = 1).")
    parser.add_argument(
        "--od-freeze-omega",
        action="store_true",
        help="od_hocbf debug: fix omega_j = 1 and solve with the existing hard-QP path (must equal fixed with --p1-fixed/--p2-fixed = --od-gamma/--od-beta).",
    )

    parser.add_argument(
        "--joint-limit-mode",
        choices=("box", "brake"),
        default="box",
        help="nn_g12_fallback(_recover) only. box: one-step joint box (default, unchanged). brake: the position rows "
             "also require that full braking at (1 - brake margin)*|ddq_lim| after this step keeps every joint "
             "inside its limits (exact discrete update).",
    )
    parser.add_argument("--nominal-ns-damping", type=float, default=0.0,
                        help="Experimental, all modes: null-space velocity damping Kd in the nominal controller, "
                             "ddq_nom -= Kd * (I - J+ J) dq. 0 (default) leaves the nominal unchanged.")
    parser.add_argument("--dump-failed-qp", type=str, default=None,
                        help="Debug: directory for an .npz dump of every infeasible QP (nn_g12_fallback(_recover) only).")
    parser.add_argument("--rl-policy", type=str, default=None,
                        help="All modes: policy .npz of train/train_ppo.py that replaces the PD nominal u_nom (direct "
                             "policy) or adds to it (residual policy; recognised by the network's input size).")
    parser.add_argument("--nominal-target-tau", type=float, default=None,
                        help="Nominal target smoothing as a time constant tau (s): alpha = 1 - exp(-dt/tau) per step. "
                             "Default: alpha = 0.01 per step (time constant depends on dt; 1.990 s at dt = 0.02).")
    parser.add_argument("--brake-horizon-s", type=float, default=None,
                        help="brake mode: braking horizon in seconds (steps 0..ceil(H/dt)). Default: 100 steps.")
    parser.add_argument("--brake-margin", type=float, default=0.05,
                        help="brake: fraction of the acceleration limit held back when computing the braking set.")

    parser.add_argument("--dt", type=float, default=1.0 / 50.0)
    parser.add_argument("--max-steps", type=int, default=None, help="Debug cap. Default uses scenario max_sim_duration_s")
    parser.add_argument("--limit-scenarios", type=int, default=None)
    parser.add_argument("--move-obstacles", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sim-substeps", type=int, default=1,
                        help="Plant substeps per controller step (ZOH on u). Barrier metrics (min h, min dist, "
                             "violation) are the min over the substeps. Default 1 = check at the end of each step.")
    parser.add_argument("--obstacle-timing", choices=("legacy", "measured"), default="legacy",
                        help="legacy: obstacles are moved before the rows are built (rows see t_{k+1}). "
                             "measured: rows use the obstacle state at t_k, then robot and obstacles move to t_{k+1}.")
    parser.add_argument("--log-obstacles", action="store_true",
                        help="Logging only: env/argmin/spawn summary columns and a per-step obstacle CSV "
                             "(<out-prefix>_obstacles.csv).")
    parser.add_argument("--qp-fail-backup", choices=("stop", "brake"), default="stop",
                        help="nn_g12_fallback(_recover) only. stop (default): an infeasible hard QP ends the run. brake: "
                             "apply the first input of a brake-to-rest (per-joint max deceleration, else synchronized stop, "
                             "checked against all pairs) and retry the QP next step.")
    parser.add_argument("--log-pair-rows", action="store_true",
                        help="Logging only: per step, the active HOCBF pair rows and the argmin-h pair (h, Lf_h, psi, "
                             "beta, row slack, surface distance, closing speed, obstacle normal speed) to <out-prefix>_pairs.csv.")
    parser.add_argument("--spawn-min-dist", type=float, default=0.10,
                        help="Spawned obstacles (env mode spawn): defer the spawn while the surface distance to a "
                             "link is below this (m).")
    parser.add_argument("--spawn-defer-max-s", type=float, default=1.0,
                        help="Spawned obstacles: skip the spawn after this much deferral (s).")

    parser.add_argument("--eps-abs", type=float, default=1e-5)
    parser.add_argument("--eps-rel", type=float, default=1e-5)
    parser.add_argument("--max-iter", type=int, default=25000)
    parser.add_argument("--qp-backend", choices=("cvxpy", "osqp_direct"), default="cvxpy",
                        help="Hard QP solver. cvxpy (default): a new cvxpy problem per call, solved with OSQP. "
                             "osqp_direct: one persistent OSQP solver per process, only updated per call (faster; the "
                             "same OSQP problem and settings as cvxpy builds, agrees to round-off, not bitwise). "
                             "The od_hocbf QP stays on cvxpy.")
    parser.add_argument("--qp-warm-start", action="store_true",
                        help="osqp_direct only: warm-start each hard QP from the previous step's solution (reset at "
                             "the start of every rollout). Default off: every solve starts cold, as with cvxpy.")

    parser.add_argument("--out-prefix", type=str, default="closed_loop_compare")

    parser.add_argument("--p1-max", type=float, default=200.0,
                        help="Maximum p1/gamma used by Davide online and G12 fallback.")
    parser.add_argument("--p2-max", type=float, default=250.0,
                        help="Maximum p2/beta used by Davide online and G12 fallback.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    if args.sim_substeps < 1:
        raise ValueError("--sim-substeps must be >= 1")
    if args.qp_warm_start and args.qp_backend != "osqp_direct":
        raise ValueError("--qp-warm-start needs --qp-backend osqp_direct")
    if args.qp_backend != "cvxpy":
        print(f"hard QP backend = {args.qp_backend}, warm start = {args.qp_warm_start}")

    # The fallback caps live in gain_policies; set them on that module.
    gain_policies.GAMMA_MAX_LIMIT = float(args.p1_max)
    gain_policies.BETA_MAX_LIMIT = float(args.p2_max)

    scenario_paths = expand_scenario_inputs(args.scenarios)
    if args.limit_scenarios is not None:
        scenario_paths = scenario_paths[: int(args.limit_scenarios)]
    if not scenario_paths:
        raise RuntimeError("No scenario YAML files found.")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    valid_modes = {"original", "fixed", "davide_online", "nn", "nn_g12_fallback", "nn_g12_fallback_hold", "nn_g12_fallback_recover", "nn_pp_beta", "nn_pp_beta_fallback", "od_hocbf"}
    for m in modes:
        if m not in valid_modes:
            raise ValueError(f"Unknown mode {m}. Valid: {sorted(valid_modes)}")

    nn_pack = None
    if args.const_gains is not None and any(m in modes for m in ("nn_pp_beta", "nn_pp_beta_fallback")):
        raise ValueError("--const-gains applies to the shared-gain NN modes only, not to nn_pp_beta(_fallback)")
    if args.const_gains is not None:
        print(f"constant gains instead of the NN: gamma = {args.const_gains[0]}, beta = {args.const_gains[1]}")
    elif any(m in modes for m in ("nn", "nn_g12_fallback", "nn_g12_fallback_hold", "nn_g12_fallback_recover")):
        if args.model is None:
            raise ValueError("NN modes require --model")
        nn_pack = load_nn_policy(
            model_path=args.model,
            stats_path=args.stats,
            hidden_dim=args.hidden_dim,
            p1_floor=args.p1_floor,
            p2_floor=args.p2_floor,
        )
        print(f"loaded NN model = {args.model}")
        print(f"loaded NN stats = {args.stats}")

    pp_pack = None
    if any(m in modes for m in ("nn_pp_beta", "nn_pp_beta_fallback")):
        if args.pp_model is None:
            raise ValueError("Modes nn_pp_beta and nn_pp_beta_fallback require --pp-model")
        pp_pack = load_pp_pack(args.pp_model, args.stats, args)
        print(f"loaded per-pair model = {args.pp_model} ({pp_pack[0]})")
        print(f"pp fallback reduce = {args.pp_fallback_reduce}, unflagged = {args.pp_unflagged}")

    print(f"num_scenarios = {len(scenario_paths)}")
    for p in scenario_paths[:10]:
        print("  ", p)
    if len(scenario_paths) > 10:
        print("  ...")
    print("modes =", modes)

    context = make_rollout_context()
    u_nom_fn = None
    if args.rl_policy is not None:
        from fr3_hocbf.policy.rl_policy import RLNominal

        u_nom_fn = RLNominal(args.rl_policy, context)
        print(f"RL policy = {args.rl_policy} ({u_nom_fn.variant})")

    all_summaries: list[dict] = []
    all_rows: list[dict] = []
    all_pp_rows: list[dict] = []
    all_od_rows: list[dict] = []
    all_jl_rows: list[dict] = []
    all_obs_rows: list[dict] = []
    all_pair_rows: list[dict] = []

    total_t0 = time.time()
    for scen_i, scenario_path in enumerate(scenario_paths):
        for mode in modes:
            print(f"\n[{scen_i + 1}/{len(scenario_paths)}] {Path(scenario_path).name} | mode={mode}")
            summary, rows = rollout_one_policy(
                context=context,
                scenario_path=scenario_path,
                mode=mode,
                args=args,
                nn_pack=nn_pack,
                pp_pack=pp_pack,
                pp_log=all_pp_rows,
                od_log=all_od_rows,
                jl_log=all_jl_rows,
                obs_log=all_obs_rows,
                pair_log=all_pair_rows,
                u_nom_fn=u_nom_fn,
            )
            all_summaries.append(summary)
            all_rows.extend(rows)
            print(
                f"  status={summary['status']} success={summary['success']} "
                f"steps={summary['steps']} t_task={summary['task_completion_time_s']:.2f}s "
                f"qp_fail={summary['qp_fail_count']} fallback={summary['fallback_count']} "
                f"min_h={summary['min_h']:.3e} min_psi={summary['min_psi']:.3e} "
                f"goal_err={summary['final_dist_to_goal']:.3e} "
                f"p1_mean={summary['p1_mean']:.3e} p2_mean={summary['p2_mean']:.3e}"
            )

    elapsed_s = time.time() - total_t0

    summary_csv = f"{args.out_prefix}_summary.csv"
    rows_csv = f"{args.out_prefix}_steps.csv"
    summary_json = f"{args.out_prefix}_summary.json"

    write_csv(summary_csv, all_summaries)
    write_csv(rows_csv, all_rows)
    if all_pp_rows:
        pp_rows_csv = f"{args.out_prefix}_pp_steps.csv"
        write_csv(pp_rows_csv, all_pp_rows)
        print(f"wrote pp step CSV:  {pp_rows_csv}")
    if all_od_rows:
        od_rows_csv = f"{args.out_prefix}_od_steps.csv"
        write_csv(od_rows_csv, all_od_rows)
        print(f"wrote od step CSV:  {od_rows_csv}")
    if all_pair_rows:
        pair_rows_csv = f"{args.out_prefix}_pairs.csv"
        write_csv(pair_rows_csv, all_pair_rows)
        print(f"wrote pair-row CSV: {pair_rows_csv}")
    if all_obs_rows:
        obs_rows_csv = f"{args.out_prefix}_obstacles.csv"
        write_csv(obs_rows_csv, all_obs_rows)
        print(f"wrote obstacle CSV: {obs_rows_csv}")
    if all_jl_rows:
        jl_rows_csv = f"{args.out_prefix}_jl.csv"
        write_csv(jl_rows_csv, all_jl_rows)
        print(f"wrote joint-limit CSV: {jl_rows_csv}")
    write_json(
        summary_json,
        {
            "elapsed_s": elapsed_s,
            "elapsed_min": elapsed_s / 60.0,
            "num_scenarios": len(scenario_paths),
            "modes": modes,
            "summaries": all_summaries,
        },
    )

    print("\n=== CLOSED-LOOP COMPARISON DONE ===")
    print(f"elapsed_min = {elapsed_s / 60.0:.2f}")
    print(f"wrote summary CSV:  {summary_csv}")
    print(f"wrote step CSV:     {rows_csv}")
    print(f"wrote summary JSON: {summary_json}")


if __name__ == "__main__":
    main()