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

## Part 3: trajectory check (S1)

- `data/hard_env/plot_traj.py` (outputs in `data/hard_env/p3/S1/`): per run, per obstacle the argmin-h link pair (surface distance, closing speed), EE speed, ‖u − u_nom‖/‖u_nom‖ with ‖u_nom‖, fallback steps; 3D snapshots at start / first < 5 cm / min h / end. PD-only is re-simulated with the `run_pd_only_scenarios` loop (matches the PD-only summary in steps and min h on 50/50). Plots for 14 runs (5 QP fail, all 4 timeouts, 5 safe success), GIFs for scenario_0003 (QP fail) and scenario_0000 (safe success); shares over all 50 runs.
- Moving obstacles reach the arm: under PD-only every run (100 %) has a moving obstacle < 5 cm and every PD-only collision includes a moving obstacle (moving only 24 %, moving + big static 54 %, moving + big static + static 22 %). Big static < 5 cm under PD-only: 94 %.
- Under 40/1 the controller keeps the moving obstacles away: < 5 cm in only 14 % of runs (target ≥ 70 % not met at 5 cm), < 10 cm in 66 %, < 15 cm in 96 %, < 20 cm in 100 %. Big static < 5 cm: 90 %. So the encounters are real, but the HOCBF reacts at 10–15 cm (γ = 40 with the obstacle closing at 0.4 m/s), and a 5 cm threshold measures the controller, not the scenario.
- Failure classes:
  - QP fail (30 %): the arm is pressed against a big static obstacle (1–6 cm) while a moving obstacle closes at 0.2–0.5 m/s from 5–18 cm (median 9.5 cm at the run's closest approach); the QP becomes infeasible 1–3 s into the run, often after fallback chatter (e.g. scenario_0003, 0020). ‖u_nom‖ grows to 100–500 during the squeeze (the smoothed PD target keeps moving), and the filter cancels almost all of it (ratio ≈ 1).
  - Timeout (8 %): the moving obstacles pass in the first 2–3 s; the arm then stops at h ≈ 0 against a static or big static obstacle near the goal (deadlock, e.g. scenario_0001). Not caused by the moving obstacles.
- Bug flags (50 runs): violation at step 0–1: 0; obstacle at the goal: 0 (min goal surface clearance 0.07 m, EE radius 0.03 m included); substep violations missed by the step check: 0; base contact: 8 runs, all static obstacles (big static or normal static) overlapping link0/link1 (segment z 0–0.333, radius 0.09 assumed) from t = 0. The base is not an active collision link, so the sim and the generator do not see it. Pre-existing in the normal static rules: 3/460 default scenarios (`config/generated_scenarios`), 74/460 `config/env_eval`, 36/300 hard S1 candidates (22 normal static, 18 big static). Does not change any outcome; a hard-mode-only base check would change the S1 set.

## Part 4: const-gain grid (S1, N = 1, measured timing)

- Sets: new seed 20261204, 440 S1 candidates (0 check_env issues), all 440 PD-failed; A = first 200, B = next 200 (disjoint from each other and from the Part 2/3 set). 25 cells γ ∈ {10, 20, 40, 80, 120} × β ∈ {0.5, 1, 2, 5, 15}, otherwise the 40/1 stack, `--sim-substeps 1` (`data/hard_env/run_p4.sh`, `analyze_p4.py`, data, tables and heatmaps in `data/hard_env/p4/`). ±7 points per cell and set.
- Safe success A+B (%; QP fail is most of the rest, violations ≤ 4 %):

| γ \ β | 0.5 | 1 | 2 | 5 | 15 |
|---|---|---|---|---|---|
| 10 | 43 | 50 | 60 | 59 | 47 |
| 20 | 44 | 51 | **62** | 60 | 39 |
| 40 | 43 | 51 | 61 | **62** | 33 |
| 80 | 38 | 43 | 57 | 58 | 10 |
| 120 | 4 | 5 | 4 | 4 | 1 |

- β matters, γ hardly (10–40): β = 2–5 gives 59–62 % in every row up to γ = 80, β = 1 gives 50–51 %, β = 0.5 43–44 %; β = 15 loses to QP fails and the first violations (2–4 %). β ≤ 2 never violates.
- γ = 120 collapses (96–99 % QP fail, median fail at 1.1 s, fallback on 17 % of steps vs. 2 % at γ = 40); likely γ·dt = 2.4 > 2 (the discrete first-order condition overshoots), not checked.
- Stable between the sets: Spearman ρ = 0.96 over the 25 cells (A vs B).
- vs. 40/1 (50.8 % on A+B): best on A (40/2, 60 %) tested on B: 62 % vs 50 %, McNemar 30 vs 6 discordant runs, p = 7e-5. Best on B (40/5, 66 %) tested on A: 57 % vs 52 %, 36 vs 25, p = 0.2. On the hard env 40/1 is about 10 points below the β = 2 cells, and that gain holds out of sample.
- 40/1 timing only (A, N = 1): legacy 51 / 0 / 33 / 16 vs. measured 52 / 0 / 31 / 16 (safe / viol / QP fail / timeout); 0 vs 2 discordant runs, p = 0.5. With N = 1 the timing change makes no difference here.
- 40/1 here 51 % (N = 1, 400 runs) vs. 62 % in Part 2 (N = 10, 50 runs, ±14): within the noise of the 50-run cell; not a separate check of N.
