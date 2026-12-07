# Why so many QP fails on the hard env?

Goal: explain the QP fails of the best constant 40/2 on the hard env (S1, set A, 24 % of runs). On the real robot an infeasible QP leaves no valid command, so these are the safety-relevant failures (timeouts/deadlocks are not). Controller: `nn_g12_fallback_recover --const-gains 40 2 --recover-beta 200 --joint-limit-mode brake --brake-margin 0.05 --nominal-ns-damping 20 --qp-fail-backup stop --sim-substeps 1 --obstacle-timing measured`. Data in `data/qpfail_hard/`.

## Step 1a: the failing QPs

- The 48 QP-fail runs of 40/2 on set A re-run with `--dump-failed-qp --log-pair-rows --log-obstacles` (logging only): identical outcomes and step counts; 48 dumps.
- Existing stop label (`jl_stop_cause`): 47 `hocbf_rows` (collision rows vs. joint rows), 1 `brake_vs_hocbf`, 0 `box_only`.

## Step 1b: which rows conflict (`iis.py`)

- Method: per dump, rows normalised by ‖A_i‖ (slack in rad/s² along the row); s* = min_u max_i (b_i − A_i u) over the active rows (LP); a minimal infeasible subset (IIS) by a deletion filter on LP feasibility. One IIS per failure (others may exist).
- All 48 are truly infeasible, none a solver artefact: s* median 1.7 rad/s² (p10 0.23, p90 9.7).
- Every IIS holds ≥ 2 collision rows (2: 28, 3: 10, 4–6: 10). No failure is one obstacle row against the joint limits. Joint rows are in 46/48 IIS (acceleration and/or the one-step velocity rows; brake-tightened position rows in 6).
- Mechanism (obstacles in the IIS, % of the 48 QP fails):

| mechanism | QP fails | % | median t_fail (s) |
|---|---|---|---|
| moving vs. static/big obstacle (squeeze) | 22 | 46 | 1.6 |
| one moving obstacle against several links (2 also self-collision) | 14 | 29 | 2.0 |
| two moving obstacles | 5 | 10 | 1.4 |
| static/big obstacles only | 7 | 15 | 6.5–8.4 |

- 41/48 (85 %) involve a moving obstacle; they fail early (1–3 s, during the crossing). The moving pairs in the IIS are 13 cm away (p10 7, p90 17 cm) and close at 0.22 m/s (median).
- The 7 static-only fails come late (6–9 s), with the arm pressed against static/big obstacles near the goal.

## Step 1e: what if the robot brakes on QP fail? (`--qp-fail-backup brake`, set A)

| set A (200), % of runs | safe success | violation | QP fail | timeout |
|---|---|---|---|---|
| stop on QP fail (40/2) | 60.0 | 0.5 | 24.0 | 15.5 |
| brake to rest on QP fail | 68.5 | 12.0 | 0 | 19.5 |

- Of the 48 QP fails: 23 become collisions (48 %), 17 safe successes, 8 timeouts.
- All 23 collisions are with a moving obstacle (it runs into the braking/stopped arm; surface penetration median 9 cm, max 16 cm). The backup's own prediction flagged them (`backup_unsafe` on most backup steps).
- By mechanism: squeeze 15/22 collide, two moving 3/5, one moving vs. several links 5/14 (+0/2 with self), static-only 0/7.
- Real-robot reading: on the hard env, 11.5 % of all runs end in a QP fail from which braking does not avoid a collision. Static-only fails are harmless with a brake (as on the default env, `remaining_failures_40_1_findings.md` Part B).

## Step 1c: physically avoidable? (`physical_moving.py`)

- Method: from the failing state x_k and from x_{k−5}, x_{k−10}, x_{k−25} (0.1 / 0.2 / 0.5 s earlier, step logs), search for an escape: an acceleration sequence within the acc / vel / pos box (same dt and update as the rollout) that keeps h ≥ −10⁻⁴ on all 43 pairs for 3 s, comes to rest and holds, with every moving obstacle receding at the end (then the arm at rest stays safe for ever: the obstacles move on straight lines). Obstacles at their true future positions (oracle). Candidates in order: per-joint max brake, synchronized stop, retreat along ∇h then brake, then a sequential LP on linearised h (rest after 1 or 2 s) from the best candidate.
- Checks: x_k from the step log = dump; h at x_k with the obstacles at t_k (measured timing) = dumped h; the rebuilt constraint vector = dumped b (exact).
- The necessary-condition certificate of `qpfail_physical_findings.md` is not valid for moving obstacles: it assumes the closing direction persists. Example scenario_0015: certified "unavoidable" at d 0.27 m, v_n 0.28 m/s, yet the obstacle passes with h ≥ 0.086 while the arm brakes. Used for static / self pairs only (0 certified).

| class (% of the 48 QP fails) | QP fails | % |
|---|---|---|
| escape exists at the failing state | 43 | 90 |
|   by braking (per-joint or synchronized) | 14 | 29 |
|   only by evading (retreat or optimised trajectory) | 29 | 60 |
| escape only from an earlier state (0.1 s: 2, 0.5 s: 3) | 5 | 10 |
| no escape found from any tested state | 0 | 0 |

- None of the 48 QP fails is physically unavoidable within 0.5 s before the fail: the robot within its limits could always have avoided the collision.
- Consistent with step 1e: where braking escapes (14), the brake backup never collides (0/14); all 23 backup collisions are runs that need evasion (18) or were no longer escapable at the fail (5).
- The 5 "too late" cases: 4 squeeze, 1 one moving obstacle vs. several links; all moving. The 7 static-only fails all escape at the fail.
- Caveats: the oracle knows the obstacles' future; with a sensor-based prediction "avoidable" is optimistic. The search is not exhaustive, but it found an escape everywhere, so no case depends on that.

## Step 1d: is the robot's input limit the bottleneck?

- The dumped QP with larger limits (acc rows scaled, brake rows recomputed; velocity rows rebuilt), LP feasibility:

| limits | QP feasible (of 48) |
|---|---|
| acc ×1.5 | 19 (40 %) |
| acc ×2 | 24 (50 %) |
| acc ×2 and vel ×2 | 30 (62 %) |

- Even with doubled acceleration and velocity limits, 18/48 (38 %) of the QPs stay infeasible, while an escape exists at the actual limits in 43/48. The infeasibility is mostly in the HOCBF rows, not in the robot.
- Escape at x_k with acc ×2 where none at ×1: 2 of 5.

## Summary: why so many QP fails

- The QP fails are not a physical limit: an escape within the robot's limits exists for every one of the 48 (90 % even at the failing state, the rest 0.1–0.5 s earlier).
- They come from the formulation: per pair, one HOCBF row ψ̇ ≥ −β ψ that only constrains the next acceleration. With a fast moving obstacle, the rows of 2+ pairs (moving vs. big static, or one obstacle vs. several links) demand incompatible accelerations within the joint box; the filter has no notion of "move away now to have room later" and no fallback when the rows conflict.
- 60 % of the fails need an evasive manoeuvre (braking is not enough); this is why a brake backup turns half of them into collisions. A fix needs a backup that evades, or anticipation (predictive/backup CBF, MPC over the obstacle's motion), not other gains.
- Data: `data/qpfail_hard/` (`physical.csv`, `physical_classes.csv`, `physical.log`).

## Relation to predictive CBF literature (read 2026-12-07)

- Wabersich & Zeilinger 2023 (TAC, predictive control barrier functions): a predictive safety filter checks that a trajectory to a terminal safe set exists, instead of one step. Step 1c is this check offline (terminal set: at rest with every moving obstacle receding, oracle obstacle motion); it is feasible at 90 % of the failing states where the one-step HOCBF QP is not. Their soft-constrained recovery problem is always feasible and returns the system to the feasible set: a principled replacement for stop / brake on QP fail. Limits here: moving obstacles need an obstacle prediction in the model; a nonconvex MPC over 7 joints and 43 pairs at 50 Hz.
- Didier et al. 2023 (approximate PCBF with a neural network): learn the predictive barrier value offline, then a one-step filter on the learned barrier (horizon-independent cost). Each per-pair HOCBF here is a CBF on its own, but their conjunction under the joint box is not, which is why the QP can become infeasible; a predictive barrier is valid for all constraints and the input limits together. This is what learning should target instead of the gains. Limits: ~50-D state (joints + obstacle states) vs. their 4-D car (8.9 M samples), guarantees only up to the approximation error.
- Charitidou & Dimarogonas 2023 (receding-horizon online barrier design, STL): tunes barrier parameters online through a horizon problem (model-based counterpart to learned gains); linear multi-agent systems, ~6 s per solve. Related work only.
- Possible next experiment (not run): the step 1c escape search as an oracle backup on QP fail (set A), to bound what a predictive filter could save vs. stop (24 % QP fail) and brake (12 % collisions).
