# ES gain training on the hard env: findings

Goal: learn state-dependent γ(s), β(s) on the hard env (S1) with evolution strategies, using the evaluation rollout itself (hard QP, no slack, G1/G2 fallback, recover B200, brake 0.05, Kd 20, stop on QP fail; N = 1, measured timing). Start point and baseline: constant 40/2, the best cell on set A in Part 4 (`hard_env_findings.md`). Data in `data/es_train/`.

## Part 0: hook into the eval rollout

- `rollout_one_policy(..., gain_fn=None)`: if given, `gain_fn(k, q_arm, dq_arm, ddq_nominal, joint_limits, all_pair_terms, dt) -> (γ, β)` replaces the NN / `--const-gains` output of the shared-gain NN modes; fallback, recover and brake act on top unchanged. With a hook, the summary also gets `initial_dist_to_goal` and `max_sim_duration_s`.
- `compare_rollout_policies.build_arg_parser()`: the CLI parser, split out of `main()` so that the trainer uses the exact eval defaults.
- The summary already had what the reward needs: status, task time, final goal distance, min h over the substeps, fallback count.
- Checks:
  - `verify.sh quick`: all ok except `tables_values.csv`, which already failed before this change (the baseline predates the `outcome_*` columns; all shared values identical)
  - the initial ES policy (40/2) through the hook reproduces the Part 4 run `--const-gains 40 2` on set A bit-identically: 200 summaries (30 shared columns) and 152 435 step rows (73 columns) (`data/es_train/check_anchor.py`)

## Part 1: method

- Policy `policy/es_gain_net.py`: numpy MLP 114 → 64 → 64 → 2, tanh; γ = 1 + 79·σ(o₁), β = 0.05 + 14.95·σ(o₂). Last layer weights 0 and bias = anchor logits, chosen so that the output is exactly 40.0 / 2.0 in float64. 11 650 parameters. Inputs: the 114-D features normalised with the stats of 48 anchor runs on the training set (40 550 steps) and clipped to ±5. `--extra-features` adds per obstacle min h, min L_f h and t (+11; not used yet).
- Script `train/train_es.py`: OpenAI-ES, 8 antithetic pairs (16 candidates) × 12 training scenarios per iteration (common to all candidates, new batch each iteration), centered ranks (ties averaged), Adam lr 0.02, σ 0.05, weight decay 0.005 (not on the output bias, so the decay does not pull the gains away from the anchor). Workers regenerate ε from (seed, iteration, pair) and load the center θ from disk once per iteration.
- Reward: violation −10, QP fail −2, safe success 1 + (60 − T_goal)/60, timeout 0.5·clip(1 − d_final/d₀, 0, 1). Violation runs are not cut short (as in eval).
- Training set: 1000 new hard S1 candidates, seed 20261207. All 1000 fail under PD alone. None duplicates a scenario (or a goal) of the 2540 in `config/hard_env/*` (`check_disjoint.py`).
- Validation: a fixed random 100 of set A (`val_list.txt`), center only, every 5 iterations. Set B not used.

## Part 2: pilot (10 iterations, defaults, 14 workers)

Center on the 100 validation runs (% of runs):

| iteration | reward | safe success | violation | QP fail | timeout | γ p5–p95 | β p5–p95 |
|---|---|---|---|---|---|---|---|
| 0 (= 40/2) | 0.68 | 63 | 1 | 22 | 14 | 40 | 2.00 |
| 5 | 1.00 | 68 | 0 | 16 | 16 | 34–45 | 1.5–3.3 |
| 10 | 0.96 | 68 | 0 | 18 | 14 | 30–52 | 1.2–4.0 |

- Iteration 0 equals the 40/2 runs on the same 100 scenarios (reward and every outcome).
- Paired against 40/2, safe success on the 100: iteration 5: 8 runs safe only with ES, 3 only with 40/2 (McNemar p = 0.23); iteration 10: 9 vs 4 (p = 0.27). All the changes are QP fail ↔ safe success, plus 1 violation → QP fail (and 1 → timeout). Not significant on 100 runs.
- The center moves through state dependence, not through the constant: the gains at zero last-layer weights stay at 40.1/2.16, while ‖W₃‖ grows 0 → 0.87 and the γ/β spread widens every iteration.
- The batch dominates the training fitness (mean 0.30–1.51 over the iterations: some batches are mostly QP fails, others mostly successes), so the fitness curve is not a progress signal; the val reward is.
- Wall time per iteration: 130–271 s without validation (mean 205 s), +~105 s with validation. The longest job (a 3000-step timeout) takes 55–65 s; pool utilisation ~90 %.
- Extrapolated 200 iterations: 200 × 205 s + 40 × 105 s ≈ 12.5 h.

## Training horizon cap (`--train-max-s`, for the next run)

- `--train-max-s T` stops the training rollouts (candidates) at T s; a run still going at T counts as timeout (progress reward at the cap). Validation, stats and `--eval-theta` keep the 60 s scenario horizon. Default off (unchanged). The log gets `cand_capped` (% of candidate runs stopped by the cap).
- Run time follows the step count, and timeouts run all 3000 steps. On the 200 runs of 40/2 on set A:

| cap | outcomes that would change | steps vs. 60 s |
|---|---|---|
| 40 s | 0 | 80 % |
| 30 s | 0 | 69 % |
| 20 s | 2 (1 success after 20 s, 1 violation after 20 s) | 59 % |
| 15 s | 5 (4 successes, 1 violation) | 53 % |

- 30 s: no outcome change at 40/2 and ~30 % less training time per iteration. Below that, late violations would be scored as timeouts instead of −10. Watch `cand_capped`: if it grows, the policy got slower and the cap starts to matter.

## Pilot continued to iteration 35, then stopped

- Same out-dir, no cap. Val (100 runs, R / safe / viol / QP fail / timeout): it 15 1.06 / 70 / 0 / 15 / 15 (best), it 20 0.73 / 65 / 1 / 21 / 13, it 25 0.80 / 64 / 0 / 22 / 14, it 30 0.82 / 64 / 0 / 21 / 15, it 35 0.64 / 62 / 1 / 23 / 14 → flat at the 40/2 level (0.68 / 63 / 1 / 22 / 14) from it 20 on. Stopped after it 35.
- Outcome per val scenario across the 6 ES checkpoints (5–30): 55 always safe, 27 never safe, 18 flip between checkpoints with no trend → the val movement is noise on a small gain-sensitive subset (`pilot/plots/2_outcome_per_scenario.png`).
- The training fitness is set by the batch: r = 0.93 with the share of safe successes in the iteration's 12 scenarios (`5_fitness_is_batch.png`).
- Successful runs did not get faster: paired with 40/2, ~75 % of the successes take exactly the same number of steps; the rest split evenly faster/slower (p > 0.5 at every checkpoint). 1 s faster on all successes is only +0.012 in R.
- Headroom on set A from the Part 4 grid (γ ≤ 80, 20 constants): 120/200 safe with 40/2, 155/200 with at least one constant, 45/200 with none (40/2: 23 QP fail, 22 timeout). The 35 runs that some constant solves but 40/2 does not are mostly solved by only 1–5 of the 20 constants (fragile).
- Plots: `data/es_train/plot_pilot.py` → `pilot/plots/`.

## Step 2: is the best ES policy (it 15) better, and is it state-dependent?

Set A, safe success / violation / QP fail / timeout (% of runs). 40/2.45 = the step-weighted mean of the it 15 gains on these runs (γ 40.0, β 2.45), as a constant, same stack.

| runs | it 15 | 40/2 | 40/2.45 |
|---|---|---|---|
| val 100 (used to select it 15) | 70 / 0 / 15 / 15 | 63 / 1 / 22 / 14 | 66 / 1 / 19 / 14 |
| other 100 (not used) | 56 / 1 / 26 / 17 | 57 / 0 / 26 / 17 | 61 / 0 / 22 / 17 |
| all 200 | 63 / 0 / 20 / 16 | 60 / 0 / 24 / 16 | 64 / 0 / 20 / 16 |

- The val gain was selection luck: on the other 100, it 15 = 40/2 (3 runs safe only with it 15, 4 only with 40/2, p = 1).
- The state dependence adds nothing: it 15 vs its own mean constant on all 200: 8 vs 9 runs safe only with one of them (p = 1). 40/2.45 vs 40/2: 11 vs 4 (p = 0.12).
- The gains do vary with the state: half the variance of γ and β is within runs (50 % / 47 %), half between runs.
- The within-run part is mostly a drift over time: Spearman ρ with the step index, within runs: γ +0.81, β −0.65 (time is not an input; the net infers it from the state). The higher γ of timeout runs (`4_gains_by_outcome.png`) is this drift: timeouts last 60 s.
- Other within-run correlations are weak (|ρ| ≤ 0.13: min h, min L_f h, |dq|, |u_nom|). Pooled over runs, γ is higher when min h is small (ρ −0.47), mostly a between-run effect.
- Ablation (input group set to its mean, 20k steps): h and L_f h move γ most (mean |Δγ| 5.0 and 4.3, |Δβ| 0.55 and 0.30), q / dq / u_nom 1–2.4 (γ std 12.3, β std 0.84).
- Data: `data/es_train/step2/` (it 15 summary, steps, features npz; 40/2.45 runs), `step2_analysis.py`.
