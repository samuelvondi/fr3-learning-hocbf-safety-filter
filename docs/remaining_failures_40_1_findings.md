# What tuned gains do not fix: deadlocks and QP fails with constant 40/1

2026-11-30. Constant γ = 40, β = 1 with the full stack (recover B = 200, brake 0.05, K_d = 20): on the 460 benchmark 94.3 % safe success, 0 % violations, 1.1 % QP fail (5), 4.6 % timeout (21).
- Held-out env modes: default 91 %, bounds_dist 75 %, bounds_size 95 %, moving 91 % safe success.
- This document classifies what is left, tests a braking backup for the QP fails (Part B), and discusses deadlocks (Part C) and the backup CBF (Part D).

**Files** (in `data/remaining_40_1/`)
- `analyze_part_a.py`, `part_a.md`, `part_a_timeouts.csv`;
- QP dumps and the physical classification: `qpdump/<set>/`;
- backup runs: `backup/`, `analyze_backup.py`, `backup.md`;
- deadlock plot: `plot_deadlock.py`, `plots/`.

**Fix in an analysis script:** `data/joint_limits/analyze_qpfail_physical.py` loaded every scenario from `config/generated_scenarios/`, which is wrong for the held-out and env-mode sets. It now takes the scenario path from the run's step log. The earlier findings (`qpfail_physical_findings.md`) used benchmark scenarios only and are not affected.

## Part A: what is left with 40/1

| Set | Failure | % of runs | Class | Also fails with the NN stack |
|---|---|---|---|---|
| 460 | timeout | 4.6 % (21) | limit_push 6, deadlock 4 (+3 combined), unclear 5, near_goal 3 | 21 of 21 |
| 460 | QP fail | 1.1 % (5) | stoppable 3, solver failure (Clarabel solves it) 1, all-fail set (stoppable) 1 | 1 of 5 |
| default | timeout | 7.0 % (7) | deadlock 3 (+2 with limit_push), limit_push 1, unclear 1 | 7 of 7 |
| default | QP fail | 2.0 % (2) | stoppable 2 | 1 of 2 |
| bounds_dist | timeout | 21.0 % (21) | deadlock 14 (+3 combined), limit_push 2, unclear 2 | 20 of 21 |
| bounds_dist | QP fail | 4.0 % (4) | stoppable 3, solver failure (margin exactly 0) 1 | 4 of 4 |
| bounds_size | timeout | 4.0 % (4) | deadlock 1 (+1 with limit_push), near_goal 1, unclear 1 | 4 of 4 |
| bounds_size | QP fail | 1.0 % (1) | stoppable 1 | 1 of 1 |
| moving | timeout | 1.0 % (1) | unclear | 1 of 1 |
| moving | QP fail | 7.0 % (7) | moving obstacle (stoppability test not valid) | 6 of 7 |
| moving | violation | 1.0 % (1) | joint4 vs. moving obstacle 4 | 1 of 1 |

- **Classes:** timeouts are classified over the last 5 s by `classify_timeouts.py` (categories can combine). QP fails are classified by `analyze_qpfail_physical.py` on reruns with `--dump-failed-qp`; all 19 stops were reproduced.
- **The timeouts are the bulk of what is left, and gains do not touch them.** 53 of the 54 timeouts of 40/1 are failures of the NN stack too. 40/1 only removes failures of other kinds (the QP fails on the 460; most of the NN's violations in moving).
- **All 12 static QP fails are physically stoppable** from the failing state:
  - 9 by braking, 1 in the all-fail set but also brakeable;
  - 2 are not infeasible at all: in 0539 the QP is clearly feasible and OSQP fails on its own (Clarabel solves it); in 0026 the max-margin is exactly 0.
  - Only 7 of these 12 are also failures of the NN stack, so 40/1 trades some NN QP fails for new ones.
- **Overlap per set** (failures of the NN that 40/1 solves): 460: 12; default: 1; bounds_dist: 4; bounds_size: 3; moving: 29.

## Part B: braking backup on QP infeasibility (`--qp-fail-backup brake`)

**How it works**
- New flag in `compare_rollout_policies` (`nn_g12_fallback(_recover)` only; default `stop` = unchanged); code in `src/fr3_hocbf/sim/backup.py`.
- When the hard QP is infeasible, the run continues with the first input of a brake-to-rest:
  1. the per-joint maximum brake (policy 1 of `analyze_qpfail_physical.py`);
  2. if it is predicted to violate h or leave the joint box, the synchronized stop;
  3. if both fail, the one with the larger predicted min h, logged as `backup_unsafe`.
- The prediction rolls the brake out to rest against all real pairs, self-collision included, with moving obstacles propagated. The next step tries the QP again; at rest the backup holds (u = 0).
- **Logging:** per step `backup_used`, `backup_policy`, `backup_pred_min_h`; per run `backup_steps`, `backup_episodes`, `backup_unsafe`.

**Checks**
- Flag off: bit-identical to the archived 460 runs on 3 scenarios × 2 modes. `verify.sh eval` passed; `verify.sh quick` gives the same result as HEAD (only the pre-existing `tables_values.csv` check fails).
- **Method:** a run diverges from its `stop` run only at its first infeasible QP, so only the runs that ended as QP fail can change. Only those were rerun (5 + 13 + 14); every other run is unchanged by construction.

| Set | Backup | Safe succ | Viol | QP fail | Timeout | Runs with backup | Runs with backup unsafe | Task time [s] |
|---|---|---|---|---|---|---|---|---|
| 460, 40/1 | stop | 94.3 % | 0.0 % | 1.1 % | 4.6 % | – | – | 8.60 |
| 460, 40/1 | brake | **94.8 %** | 0.0 % | 0.0 % | 5.2 % | 1.1 % (5) | 2 | 8.63 |
| 460, NN stack | stop | 92.6 % | 0.0 % | 2.8 % | 4.6 % | – | – | 8.54 |
| 460, NN stack | brake | **94.3 %** | 0.0 % | 0.0 % | 5.7 % | 2.8 % (13) | 6 | 8.56 |
| held-out default, 40/1 | stop / brake | 91 / 92 % | 0 / 0 % | 2 / 0 % | 7 / 8 % | 2 % (2) | 0 | 8.57 / 8.56 |
| held-out bounds_dist, 40/1 | stop / brake | 75 / 76 % | 0 / 0 % | 4 / 0 % | 21 / 24 % | 4 % (4) | 1 | 8.92 / 9.16 |
| held-out bounds_size, 40/1 | stop / brake | 95 / 95 % | 0 / 0 % | 1 / 0 % | 4 / 5 % | 1 % (1) | 0 | 8.53 |
| held-out moving, 40/1 | stop / brake | 91 / 92 % | **1 / 6 %** | 7 / 0 % | 1 / 2 % | 7 % (7) | 5 | 8.33 |

- **With static obstacles the backup removes every QP fail without a single new violation.** About half become safe successes (2 of 5 for 40/1 on the 460, 8 of 13 for the NN stack), the rest timeouts.
  - Most need only 1–10 backup steps before the QP is feasible again.
  - Two 40/1 runs (0505, 0747) end at rest with a joint at its position limit next to an obstacle: the QP stays infeasible at rest, so they hold until the timeout. Two NN runs (0505, 0848) also hold at rest until the timeout; the cause was not checked for these.
- **The NN stack gains the most:** with the backup it reaches 94.3 % on the 460, level with 40/1 without backup. The backup helps independently of the gains.
- **With moving obstacles braking is not a safe backup.** 5 of the 7 QP fails in moving become real collisions (min h down to −3.6·10⁻²): the obstacle runs into the braking or stopped arm.
  - The prediction flagged these in advance (`backup_unsafe` on most of their backup steps), but every brake-to-rest collides.
  - A backup for moving obstacles has to evade, not stop (see Part D).
- **Joint limits:** in 13 of 32 backup runs a joint ends up past its position limit, by at most 7.6 mrad (0.4°). The brake cannot always stop the joint within the box at its current speed. This is not counted as a violation (h only) but would be a fault on the real robot.

## Part C: deadlocks (analysis only)
- **Share:** deadlocks (arm at rest, possibly combined with a joint at its limit) are 31 of the 54 timeouts of 40/1. That is 1.5 % of the 460 (7), 5 % of default (5), 17 % of bounds_dist (17) and 2 % of bounds_size (2).
- **Typical geometry:**
  - The arm rests on the barrier of one or more obstacles (median 13 active pairs), and the QP cancels the nominal completely (‖u − u_nom‖ / ‖u_nom‖ ≈ 1.00).
  - The goal direction points into the blocking obstacle (median angle 38° to the inward normal), median 0.13 m from the goal. The straight EE→goal segment is blocked in only 7 of 31, so most deadlocks are local minima of nominal + barrier, not walls.
  - Example: `plots/deadlock_bounds_dist_0093.png`, the EE stuck in front of an obstacle cluster 0.35 m short of the goal.
- **Why the safety filter cannot resolve them:**
  - The QP only removes the component of u_nom that would violate a barrier. When the nominal points into the obstacle, the projection of u_nom onto the safe set is the zero input, and that is an equilibrium of nominal + filter.
  - The filter has no notion of progress or of a way around, and it adds no tangential motion. More time does not help either: the goal distance stays constant.
- **Two options from the literature (not implemented):**
  1. A tangential or circulation term in the nominal, e.g. rotating the nominal force about the obstacle normal near the barrier (circulation or vortex fields, potential fields with escape terms; references still to be collected). It needs a choice of side (consistent across pairs) and gains, and it does not guarantee convergence with several obstacles.
  2. Planner-level replanning: a sampling- or optimisation-based path (RRT*, CHOMP / TrajOpt, MPC) that gives the nominal a collision-free reference, with the CBF only as a filter. It needs a planner in the loop and a trigger (e.g. no progress for 1 s); this is the standard fix for local minima.

## Part D: backup CBF (reading only, van Wijk et al. 2025, closed-form backup CBF)
- **Idea:**
  - A backup CBF needs a backup controller k_b and a small controlled-invariant backup set C_B.
  - The safe set is defined implicitly as all states from which the backup flow φ_b stays safe for a horizon T and ends in C_B: C_I = {x : h(φ_b(τ, x)) ≥ 0 ∀τ ∈ [0, T], h_b(φ_b(T, x)) ≥ 0}.
  - Enforcing ḣ along the backup flow (bCBF-QP) keeps the QP feasible under input bounds by construction, because u = k_b always satisfies the rows.
  - The paper's contribution is the "optimally interpolated" controller u = (1 − μ)k_p + μk_b, with μ ∈ [0, 1] in closed form (max over the discretised flow points of −a_i/b_i). It needs no QP solver, only 3n ODEs instead of n + n², and respects the input bounds whenever k_p and k_b do.
- **Applied here:**
  - k_b is the Part B brake. For the theory it must be smooth (Lipschitz, differentiable for the sensitivities Φ_b), so not the bang-bang per-joint brake but e.g. a saturated u = −K·dq or the synchronized stop.
  - C_B = {dq = 0, all h ≥ 0}, i.e. at rest and collision-free. That is invariant only for static obstacles.
  - Horizon: stopping from 3 rad/s at about 38 rad/s² takes ≈ 0.1 s; with a smooth k_b (K ≈ 10/s) about 0.3–0.5 s, so T ≈ 0.5 s, 25 points at dt 0.02.
- **Rows it adds:** for every flow point τ_i (≈ 25) and every active pair j (≤ 43), one row ∇h_j(φ_b(τ_i, x))·Φ_b(τ_i, x)(f + g u) ≥ −α(h_j(φ_b(τ_i, x))), plus one row for h_b at T. That is up to about 1000 rows plus the sensitivity integration (n = 14 states, so 210 ODEs). The OI variant replaces the QP by a closed-form scalar μ and needs 42 ODEs, at the price of only mixing the nominal and k_b.
- **What it would fix:** the static QP fails. These are exactly the states inside C_I (all brakeable, Part A), where the current HOCBF rows are more conservative than the physics. A backup CBF never becomes infeasible there and brakes smoothly instead of stopping the run. Part B is a crude, non-smooth version of this; it already gets most of the benefit.
- **Moving obstacles are not covered by the paper.** Its constraints are time-invariant. For moving obstacles h(φ_b(τ, x), t + τ) would have to include the predicted obstacle motion, and C_B = "at rest" is not invariant when an obstacle moves towards the resting arm, which is exactly the 5 collisions in Part B. That needs an evasive backup policy (e.g. retreat along the obstacle normal) and a backup set defined relative to the obstacle.
- The guarantees are continuous-time; at 50 Hz the discretisation (and the obstacle-update offset, see `low_beta_mechanism_findings.md`) still needs a margin.

## For the supervisor
- **Gains are done.** What is left with 40/1 is mostly deadlocks and limit pushes (timeouts), which are the same scenarios as for the NN stack. They need a change in the nominal or a planner, not a different safety filter.
- **A braking backup removes all static QP fails** without new violations. On the 460 it lifts the NN stack from 92.6 to 94.3 % and 40/1 from 94.3 to 94.8 %; the rest become timeouts.
- **With moving obstacles stopping is not safe** (5 of 7 QP fails become collisions), so a proper backup CBF would need an evasive backup policy and obstacle-relative backup sets.
