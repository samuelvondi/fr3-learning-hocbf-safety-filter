# Strongest constant-gain baseline per environment mode (γ/β grid)

2026-11-30. **Question:** does the best constant (γ, β) differ between environment modes?
- If it does, state-dependent gains (an NN) have room to help.
- If one constant wins everywhere, that constant is the baseline any NN has to beat.

No NN training in this step.

**Setup**
- **Controller:** the best configuration so far, `nn_g12_fallback_recover`, recover B = 200, brake 0.05, K_d = 20. The NN output is replaced by a constant via the new flag `--const-gains G B`. Fallback, recover, brake and damping are unchanged.
- **Grid:** γ ∈ {4, 8, 12.3, 20, 40} × β ∈ {0.5, 1, 2.2, 5, 15}, 25 points, later extended past the γ edge (see below).
- **Modes:** default, moving, bounds_dist, bounds_size.
- **Tuning set:** the 100 PD-failed scenarios per mode from the environment-mode evaluation (seed 20260520), 10 000 runs in total.
- **Held-out set:** 100 new PD-failed scenarios per mode (seed 20261130, same pipeline, `config/env_holdout/`), run with:
  - each mode's best grid point;
  - the global best;
  - 20/1 (tied with the global best);
  - 12.3/2.2;
  - the published NN.
- **Outcomes** are disjoint (violation > QP fail > safe success > timeout, tolerance 10⁻⁴). Task time is the mean over safe successes.
- **Paired comparisons** on the same held-out scenarios: exact McNemar test on the discordant runs. The 95 % interval is the Wald interval of the paired difference, which is approximate for small discordant counts; when the two disagree, the McNemar p is the one to trust.
- **Files:** scripts `data/const_grid/run_grid.sh` and `analyze_grid.py`; heat maps (darker = better) in `data/const_grid/plots/`; tables `grid.md`, `grid.csv`, `holdout.md`.

## `--const-gains`
- **The flag reproduces the const checkpoint.** On 3 scenarios, `--const-gains 12.3 2.2` gives the same outcomes and step counts as `const_12.3_2.2.pt`.
  - The trajectories differ by ≤ 10⁻¹², because the checkpoint's β is 2.2 + 8.9·10⁻¹⁶ (float rounding of the sigmoid output); its γ is exactly 12.3.
  - With β = 2.200000000000001 the flag is bit-identical to the checkpoint.
- **Logging, only with the flag:** `const_gamma`, `const_beta`, `gain_override_rate` (steps where the fallback replaced the constant) and `recover_step_rate`.
- **Defaults unchanged:** `verify.sh eval` passed; `verify.sh quick` gives the same result as HEAD (only the pre-existing `tables_values.csv` mismatch).

## Grid (tuning set, 100 runs per point)

| Mode | Best (γ, β) | Safe succ | Range over the grid | Points within 3 of the best | 12.3/2.2 |
|---|---|---|---|---|---|
| default | 40, 0.5 | 95 % | 86–95 % | 17 / 25 | 94 % |
| moving | 20, 1 | 92 % | 28–92 % | 2 / 25 | 80 % |
| bounds_dist | 4, 0.5 | 84 % | 73–84 % | 14 / 25 | 83 % |
| bounds_size | 40, 0.5 | 91 % | 85–91 % | 13 / 25 | 90 % |

- **Static modes are flat:** most points are within noise of the best. Only β = 15 is clearly worse, mainly through QP fails (up to 12–20 %). In bounds_dist, low β trades QP fails for deadlocks (β ≤ 1: 0–7 % QP fail, 12–18 % timeouts); the sum barely moves.
- **moving is the only mode with structure, and β decides it:**
  - β ≤ 1 gives 78–92 %; β = 5 gives 41–67 %; β = 15 gives 28–58 %. γ matters much less.
  - Violations rise from 0–5 % (β ≤ 1) to 21–50 % (β = 15).
- **The grazing violations in moving depend on the gains.** 421 of the 439 violations over the grid follow the earlier pattern: the link follows an obstacle that is moving away, at |closing speed| < 0.05 m/s and min h > −10⁻³. They almost vanish at β ≤ 1, so they are not only a time-step effect: a high β lets the arm close in on a receding obstacle too fast.
- **Every mode prefers low β (0.5–1) and medium to high γ.**
- **Global best** (mean safe success over the 4 modes): **γ = 40, β = 1** (89.2 %), then 20/1 (89.0 %), 40/0.5 (88.5 %). 12.3/2.2 ranks 6th (86.8 %), held back by moving.
- **The fallback hides part of the gain effect.** It overrides the constant in 0.4–22 % of steps, most at low γ / high β; at the global best it is ≤ 1 %.
- **Task time** varies little: within 0.3 s in default and bounds_size, 0.7 s in moving and 1.2 s in bounds_dist. In bounds_dist, low β is the slowest.

### Extension past the grid edge
40/1 sits on the γ edge of the grid, so the grid was extended to γ ∈ {80, 160} × β ∈ {0.25, 0.5, 1} plus 40/0.25: 7 points × 4 modes × 100 runs on the tuning set. No held-out runs, because no new point beat 40/1.
- **γ = 160 breaks down in every mode:** safe success 5–46 %, almost entirely through QP fails (52–93 %).
- **γ = 80 matches 40 but is not better:** 80/1 has a mean safe success of 89.0 % against 89.2 % for 40/1 (default 95 %, moving 88 %, bounds_dist 83 %, bounds_size 90 %).
- **β = 0.25 is worse than 0.5–1:** more QP fails (moving 30–34 %) and slower runs (default 9.2 s against 8.4 s).
- **40/1 is the middle of a plateau** (γ ≈ 20–80, β ≈ 0.5–1), not the start of a trend. The global best is unchanged.

## Held-out (new scenarios, paired)

| Mode | Best (γ, β) | Safe succ | Global best (40, 1) in this mode | 12.3/2.2 | Published NN | Δ per-mode vs. global (95 % CI, paired) |
|---|---|---|---|---|---|---|
| default | 40, 0.5 | 90 % | 91 % | 90 % | 91 % | −1 (−5 to +3), p = 1.0 |
| moving | 20, 1 | 86 % | 91 % | 64 % | 63 % | −5 (−9 to −1), p = 0.06 |
| bounds_dist | 4, 0.5 | 76 % | 75 % | 73 % | 72 % | +1 (−7 to +9), p = 1.0 |
| bounds_size | 40, 0.5 | 95 % | 95 % | 90 % | 92 % | 0 (−3 to +3), p = 1.0 |

Task time on the held-out set (mean of safe successes, s) for per-mode best / 40/1 / 12.3/2.2 / NN:
- default: 8.75 / 8.57 / 8.58 / 8.54
- moving: 8.29 / 8.33 / 8.24 / 8.16
- bounds_dist: 9.75 / 8.92 / 9.27 / 9.29
- bounds_size: 8.44 / 8.53 / 8.49 / 8.50

**40/1 against the alternatives, paired, held-out:**

| 40/1 vs. | default | moving | bounds_dist | bounds_size | Pooled (400 runs) |
|---|---|---|---|---|---|
| Published NN | 0 | **+28** (p = 6·10⁻⁸) | +3 | +3 | **+8.5 (+5.5 to +11.5), p = 2·10⁻⁸** |
| 12.3/2.2 | +1 | **+27** (p = 5·10⁻⁷) | +2 | +5 (p = 0.06) | **+8.8 (+5.7 to +11.8), p = 3·10⁻⁸** |
| 20/1 | 0 | +5 (p = 0.06) | 0 | +1 | +1.5 (+0.1 to +2.9), p = 0.07 |

- **No mode's own best beats the global constant on the held-out set.** In moving it is even 5 points worse (20/1 vs. 40/1), so the grid's per-mode winners were partly chosen by noise.
- **In moving,** 40/1 has 1 % violations, against 23 % for 12.3/2.2 and 20 % for the NN.
- **12.3/2.2 is within noise of 40/1 in the static modes, but not in moving** (−27 points).

## 460 benchmark

Constant 40/1 with the same stack on the original 460 scenarios, compared with the existing runs of the published NN (`data/joint_limits/runs460/brake05_ns20`) and of 12.3/2.2 (`data/train_stab/eval_fixed_12.3_2.2_best`). Script: `data/const_grid/bench460_compare.py`.

| Controller | Safe success | Violation | QP fail | Timeout | Task time [s] (safe successes) | Runs with fallback | Mean intervention |
|---|---|---|---|---|---|---|---|
| Constant 40 / 1 | **94.3 %** (434) | 0.0 % | 1.1 % (5) | 4.6 % (21) | 8.60 ± 1.64 | 3.9 % | 25.5 |
| Published NN | 92.6 % (426) | 0.0 % | 2.8 % (13) | 4.6 % (21) | 8.54 ± 1.42 | 34.3 % | 15.5 |
| Constant 12.3 / 2.2 | 92.0 % (423) | 0.0 % | 3.0 % (14) | 5.0 % (23) | 8.52 ± 1.41 | 31.5 % | 18.9 |

- **Paired on the same 460 scenarios:**
  - vs. the published NN: +1.7 points (+0.0 to +3.4), McNemar p = 0.08 (12 runs safe only with 40/1, 4 only with the NN);
  - vs. 12.3/2.2: +2.4 points (+0.6 to +4.1), p = 0.01.
- **The gain comes from QP fails:** 9 of the NN's 13 QP fails become safe successes; 4 NN successes become QP fails. Timeouts are unchanged (21 each, 18 of them the same scenarios).
- **Task time is equal:** +0.08 s on the 422 scenarios both solve.
- **The fallback is almost never needed** (3.9 % of runs instead of 34 %), because 40/1 rarely fails the G1/G2 check.
- **Higher intervention:** the safety filter changes the nominal command more on average (25.5 vs. 15.5), the price of the larger γ.
- **Mean intervention, definition:** per step, ‖ddq_safe − ddq_nom‖₂ (rad/s², 7 joints). Per run, the mean over the steps with a solved QP (`mean_intervention_l2`). The table shows the mean over the runs.
- **The gain on the benchmark is smaller than on the environment modes,** because the benchmark has no moving obstacles.

## For the supervisor
- **One constant is enough.** γ = 40, β = 1 is the best or within noise of the best in every mode on new scenarios. The per-mode optima do not beat it in any mode. The gain direction is the same everywhere: low β (0.5–1), medium to high γ.
- **The published NN does not beat this constant; the constant beats the NN by 8.5 points pooled.** The whole gap comes from moving, where the NN behaves like 12.3/2.2 (high violations from following receding obstacles). In the static modes NN, 12.3/2.2 and 40/1 are within noise.
- **Recommendation: no-go for NN training against the current baseline.** Any new NN has to beat constant γ = 40, β = 1 with the same fallback/recover/brake/damping stack: on held-out sets 91 / 91 / 75 / 95 % safe success in default / moving / bounds_dist / bounds_size, with near-equal task times. The grid shows little room in the static modes. The remaining failures in bounds_dist (about 20 % timeouts and QP fails) look like deadlocks and infeasibility, which gains alone barely move.
