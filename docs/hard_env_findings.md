# Hard environment mode: findings

Goal (meeting 2026-12-01): one hard env mode (big static + fast moving + normal static obstacles) where constant 40/1 + stack drops to 50–70 % safe success, then the gain grid on it. Controller unless stated: `nn_g12_fallback_recover --const-gains 40 1 --recover-beta 200 --joint-limit-mode brake --brake-margin 0.05 --nominal-ns-damping 20 --qp-fail-backup stop`. Data in `data/hard_env/`.

## Part 0: plant substeps and obstacle timing (opt-in)

- `--sim-substeps N` (default 1): between two QPs (dt 0.02) the robot (ZOH on u, exact) and the obstacles are evaluated at t_k + i·dt/N; min h, min distance and the violation flag are the min over the N substeps. The end-of-step state is the same as with N = 1, so N only adds checks. Step log: `min_h_substep`, `substep_of_min`.
- `--obstacle-timing measured` (default `legacy`): rows at step k use the obstacle state at t_k (sensor reading), then robot and obstacles move to t_{k+1}. Legacy builds the rows with the obstacles already at t_{k+1} (the v_o·dt offset of `low_beta_mechanism_findings.md`).
- Spawn scenarios are refused with non-default values (spawn logic is tied to the legacy obstacle clock).
- Checks (`data/hard_env/p0/`):
  - defaults: 3 scenarios × 2 modes identical to `runs460/brake05_ns20` (summary, steps, jl; all columns except timing); `verify.sh eval` PASSED; `verify.sh quick` all ok except `tables_values.csv`, which already fails at HEAD (the baseline predates the `outcome_*` columns; all shared values identical)
  - static, 10 default scenarios, 40/1: N = 10 (legacy and measured) gives the same outcome and step count as N = 1 in 10/10; |Δ min h| ≤ 5e-6 (dt² = 4e-4)
  - 1D follow model: measured (= "consistent") timing gives no gap below −1 µm for β ∈ [0.5, 50], v_o up to 1 m/s; legacy up to −4 mm
  - FR3, the 23 held-out moving runs where 12.3/2.2 violated (outcomes as % of the 23):

| γ / β | legacy N = 1: viol / QP fail | measured N = 10: viol / QP fail | worst gap legacy → measured (mm) |
|---|---|---|---|
| 12.3 / 0.5 | 0 / 4 | 0 / 4 | 0.00 → 0.00 |
| 12.3 / 1 | 4 / 0 | 0 / 0 | −0.88 → −0.07 |
| 12.3 / 2.2 | 100 / 0 | 0 / 9 | −2.19 → −0.37 |
| 12.3 / 5 | 83 / 13 | 0 / 17 | −2.57 → −0.13 |
| 12.3 / 15 | 87 / 13 | 0 / 22 | −2.49 → −0.32 |

- Measured timing removes the follow violations at every β; a sub-mm negative gap remains (within the 1e-4 h tolerance; discretisation of the Euler step, not the offset). Some former violations become QP fails at high β.
- 12.3/2.2 legacy N = 10 vs. N = 1: same 23/23 violations, worst gap unchanged (−2.19 mm) → at the current obstacle speeds (≤ 0.25 m/s) the end-of-step check missed nothing; the substeps matter for the faster obstacles of the hard mode.

## Part 1: generator mode `hard`

- `--env-mode hard`: always 5 obstacles, in this order: `--hard-n-big` (2) big static on the path (`path` dist, s ∈ [0.2, 0.8], σ 0.10, radius `--hard-big-radius` [0.15, 0.25], capsule ≤ `--hard-big-max-length` 0.5, goal surface clearance ≥ 0.10), `--hard-n-moving` (2) moving (straight constant-velocity pass ⟂ start→goal, `--hard-speed-range`, default radii), the rest normal static (default rules).
- Aim (`--hard-aim`, default on): per goal one obstacle-free nominal rollout (nominal with Kd 20 null-space damping, ddq clipped to ±40, dt 0.02); t_EE(s) = first time the EE projection on start→goal passes s. The crossing point is the nominal EE position at t_EE(s) (not the straight segment), t_c = t_EE(s) + U(−0.5, 0.5) s. `--no-hard-aim`: crossing point on the segment, t_c ~ U(1, 4) s (as `moving`).
- Fast obstacles may start outside the workspace box (at 1 m/s and t_c ≈ 2 s the start is ~2 m away); the box check is done on the crossing shape. All swept checks kept (base 60 s, robot frozen 0–1 s); the moving goal check runs over the whole 60 s with 0.10 m surface clearance.
- YAML `env:` block: params, per obstacle kind / s / t_EE / t_c / speed / radius, nominal t_EE(s) on s = 0, 0.05, …, 1 and nominal end time.
- `--hard-motion` has only `straight` so far; `shuttle` (cycloidal back and forth, needs a time-varying obstacle model in the rollout) only if Part 2 shows `straight` is not hard enough.
- Checks: default, bounds (size/dist), moving and spawn YAMLs byte-identical to `config/env_eval/*` (first 15 of seed 20260520); `check_env.py static` unchanged on the 6 existing presets (0 issues each); 10 hard scenarios at 0.36–0.44 m/s: 0 issues (kinds, radii, lengths, box at t_c, robot at Q_INITIAL, goal clearances, swept base/robot/goal, speed, |t_c − t_EE| ≤ 0.5), plot `data/hard_env/p1/smoke_s04_scenarios.png`. Generation ~0.8 s per scenario (nominal rollout).

## Part 2: calibration sweep

- Per cell 300 candidates (seed 20260520), PD-only, first 50 PD-failed, 40/1 + stack with `--sim-substeps 10 --obstacle-timing measured` (`data/hard_env/run_cell.sh`, table by `data/hard_env/analyze_cells.py`, data in `data/hard_env/p2/`). Speed per cell ±10 %. 50 runs ⇒ ±14 points.

| Cell | speed (m/s) | big static | aim | PD-fail % | Safe succ | Viol | QP fail | Timeout | Obstacle-driven viol | Deadlock timeouts | Mean intervention ‖u − u_nom‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 0.05–0.25 | on | on | 100 | 74 | 0 | 8 | 18 | 0 | 16 | 124 |
| **S1** | **0.4** | on | on | 100 | **62** | 0 | 30 | 8 | 0 | 6 | 87 |
| S2 | 0.6 | on | on | 100 | 42 | 0 | 52 | 6 | 0 | 6 | 77 |
| S3 | 0.8 | on | on | 100 | 42 | 0 | 52 | 6 | 0 | 6 | 62 |
| S4 | 1.0 | on | on | 100 | 30 | 0 | 68 | 2 | 0 | 2 | 69 |
| S1, big off | 0.4 | off (r 0.05–0.15, ≤ 0.4) | on | 100 | 70 | 0 | 28 | 2 | 0 | 2 | 84 |
| S1, aim off | 0.4 | on | off (t_c ~ U(1, 4) s) | 99 | 48 | 0 | 46 | 6 | 0 | 2 | 79 |

- No violations in any cell: with measured timing and substeps every failure is a QP fail or a timeout. Speed turns timeouts (deadlocks at big static obstacles, S0) into QP fails.
- The QP fails are encounters with the moving obstacles, even though the obstacle nearest to the arm at the fail is mostly a big static one (the run's argmin of min h therefore blames big static). At the failing QP a moving obstacle is within 20 cm and closing in 14/15 (S1), 26/26 (S2), 26/26 (S3), 33/34 (S4) QP fails; the arm is then 1–6 cm from a big static obstacle, so moving away from the fast obstacle pushes into the static one (incompatible rows). The fail typically happens 1–2 s into the run, with the moving obstacle 10–18 cm away.
- Avoidability (obstacle speed along n vs. the largest normal speed the link point can reach under the dq limits, at the fail state; optimistic since it ignores the acceleration needed): S1 7/15 QP fails "unavoidable" (37 % of the 19 failures), S2 11/26, S3 10/26, S4 11/34.
- **Chosen setting: S1 = 0.4 m/s (±10 %), big static on, aim on.** Lowest speed with 40/1 safe success ≤ 70 % (62 %); 0 obstacle-driven violations; failures are moving-obstacle encounters and not mostly unavoidable (37 %). S0 (74 %) is just above the target and the difference S0–S1 is within noise; S2–S4 are below the target band.
- Ablations at 0.4 m/s (±14 points each): big static off 70 % (+8 points vs. S1, timeouts 8 → 2 %); aim off 48 % (−14 points: random crossing times in 1–4 s hit the arm while it is still near the big static obstacles early in the run, where it has the least room). Speed is the main knob (74 → 30 % from S0 to S4); big static obstacles add timeouts and the wall the QP fails press against; the aiming does not make it harder.
- Timing alone (S1, same 50 scenarios): legacy N = 1 66 % safe / 26 % QP fail vs. measured N = 10 62 % / 30 %; paired, 2 runs safe under legacy become QP fails under measured, no run changes the other way (the legacy rows see the obstacle one step ahead, a small prediction).
- `--hard-motion shuttle` not needed (straight reaches the target).
