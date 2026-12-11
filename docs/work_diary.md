# Work diary

High-level log of what was done. Results and findings are in the topic documents:
`per_pair_beta_findings.md` (experiments and analyses), `fallback_findings.md` (runtime fallback), `od_hocbf_findings.md` (optimal-decay controller), `dev_notes.md` (environment, tooling, verification),
`paper_alignment.md` (the 2026-10 alignment of the code with the paper), `joint_limit_findings.md` (joint-box infeasibility), `remaining_failures_findings.md` (QP fails and timeouts left after brake), `training_stability_findings.md` (why the training does not converge), `qpfail_physical_findings.md` (are the remaining QP fails physically unavoidable), `env_modes_findings.md` (environment modes bounds / moving / spawn), `const_gain_grid_findings.md` (best constant gains per environment mode), `dt_sweep_findings.md` (time-step dependence of the γ plateau), `low_beta_mechanism_findings.md` (why low β avoids the moving-obstacle violations), `remaining_failures_40_1_findings.md` (what is left with constant 40/1; braking backup), `hard_env_findings.md` (one hard environment mode and its calibration), `es_training_findings.md` (ES gain training on the hard env), `qpfail_hard_findings.md` (why the hard env has so many QP fails).

## 2026-12-10/11 — RL policy in front of the CBF-QP filter

- New gym environment on the evaluation stack (`sim/gym_env.py`, checked bit for bit against the recorded 40/2 runs), policy code (`policy/rl_policy.py`), PPO trainer (`train/train_ppo.py`, stable-baselines3) and an opt-in `--rl-policy` flag in `compare_rollout_policies.py`.
- Trained PD + NN (two runs) and a pure NN with a second network for past CBF corrections (u_bar), then a near-goal reward stage and a tuning stage; found and fixed a trainer error in the timeout handling.
- Imitation learning of 40/2 (`train/train_imitation.py`, DAgger, four versions) as a start for PPO; PPO from it with three learning rates, a random-change control and a check of the PPO gradient signal.
- Analyses in `data/rl_cbf/` (reward scale, critic, deadlocks, u_bar forgetting, wait-then-go baseline). Sets A and B untouched.
- Findings in `rl_cbf_findings.md`.

## 2026-12-07 — Hard env: why learned gains do not help, and the causes of the QP fails

- Continued the ES pilot to iteration 35 and stopped it; added per-run validation CSVs, `--train-max-s` (training-only horizon cap) and `--eval-features` to `train_es.py`; pilot plots (`data/es_train/plot_pilot.py`).
- Checked the best ES checkpoint on the held-out half of set A and against its own mean as a constant; analysed its state dependence (variance split, correlations, input ablation; `data/es_train/step2_analysis.py`).
- Analysed the room for gains on set A from the Part 4 grid: per-scenario oracle, β preference groups vs. scenario features (`beta_groups.py`), and a hand-made β schedule through the hook (`beta_schedule.py`).
- QP fails of 40/2 on set A (`data/qpfail_hard/`): re-ran them with dumps and pair logs, minimal conflicting row sets (`iis.py`), a brake-on-QP-fail run, an oracle escape search from the failing and earlier states extended to moving obstacles, and an input-limit counterfactual (`physical_moving.py`).
- Read three papers on predictive CBFs and related them to the findings.
- Findings in `es_training_findings.md` and `qpfail_hard_findings.md`. Set B still untouched.

## 2026-12-07 — ES gain training on the hard env: hook, script, pilot

- Added an opt-in `gain_fn` hook to `rollout_one_policy` (default unchanged) and split the CLI parser into `build_arg_parser()`; checked bit-identity of the 40/2 anchor through the hook against Part 4 on set A, and ran `verify.sh quick`.
- New `policy/es_gain_net.py` (numpy MLP, bounded γ/β, initialised exactly at 40/2) and `train/train_es.py` (antithetic OpenAI-ES on the eval rollout, common scenarios per iteration, multiprocessing, per-iteration θ, validation on 100 runs of set A, eval mode for saved policies).
- Generated 1000 new hard S1 training scenarios (seed 20261207, PD-filtered, disjoint from all other hard-env sets; `data/es_train/run_es.sh`).
- 10-iteration pilot; set B untouched.
- Findings in `es_training_findings.md`.

## 2026-12-02/04 — Hard environment, Part 0: plant substeps and obstacle timing

- Added two opt-in plant flags to `compare_rollout_policies.py`: `--sim-substeps N` (robot under ZOH on u and obstacles evaluated at dt/N between two QPs; min h / min distance / violation = min over the substeps; step log `min_h_substep`, `substep_of_min`) and `--obstacle-timing {legacy,measured}` (measured: rows use the obstacle state at t_k, removing the v_o·dt offset). Defaults bit-identical.
- Checks: bit-identity vs. `runs460/brake05_ns20`, `verify.sh quick`/`eval`, static N = 1 vs. 10, the 1D follow model, and the 23 FR3 follow-violation runs (γ = 12.3, β sweep) under both timings (`data/hard_env/p0/`).
- Added generator mode `--env-mode hard` (big static on the path, fast moving obstacles aimed at the arm via an obstacle-free nominal rollout, one normal static; `--hard-*` flags) and extended `data/env_smoke/check_env.py` (hard checks, 3D plot with nominal EE path and time marks). Existing modes byte-identical.
- Calibration sweep of the hard mode (speed 0.05–1 m/s, ablations big static / aim off, timing-only check) with 40/1 + stack; QP fails attributed at the failing QP (`data/hard_env/run_cell.sh`, `analyze_cells.py`).
- Trajectory check on S1 (`data/hard_env/plot_traj.py`): per-obstacle distance/closing speed, PD-only re-simulation, encounter shares, failure classes and bug flags (base overlap by static obstacles, pre-existing).
- Part 4: 5×5 const-gain grid on two disjoint sets of 200 PD-failed S1 scenarios at N = 1 (`data/hard_env/run_p4.sh`, `analyze_p4.py`, `p4_progress.sh`): β = 2–5 beats 40/1 by ~10 points, stable across sets; γ = 120 collapses.
- Findings in `hard_env_findings.md`.

## 2026-11-30 — Remaining failures with 40/1 and a braking backup

- Classified the remaining timeouts and QP fails of constant 40/1 on the 460 and the held-out env modes (`data/remaining_40_1/`). Fixed `analyze_qpfail_physical.py` to load the run's own scenario file.
- Added the opt-in flag `--qp-fail-backup {stop,brake}` (`src/fr3_hocbf/sim/backup.py`): on an infeasible QP, brake to rest (per-joint maximum brake, else synchronized stop, predicted against all pairs) and retry the QP instead of ending the run. Flag off bit-identical; ran it on all QP-fail runs of 40/1 and of the NN stack.
- Deadlock analysis (geometry, one 3D plot) and a reading of van Wijk et al. 2025 (closed-form backup CBF).
- Findings in `remaining_failures_40_1_findings.md`.

## 2026-11-30 — Mechanism of the low-β advantage

- Added the logging-only flag `--log-pair-rows` (per-step active pair rows with h, ψ, slack, distance, closing and obstacle speed). Defaults unchanged.
- 1D model of a robot following a receding obstacle with the rollout's timing (`data/low_beta/sim1d_follow.py`), FR3 reruns of the held-out moving set with 12.3/2.2 and 40/1 with pair logging, and dt 0.01 reruns of 5 violating scenarios.
- Findings in `low_beta_mechanism_findings.md`: the moving-obstacle violations come from the obstacle being updated before the row is built (offset v_o·dt); high β drives the arm onto the barrier within an encounter, low β does not.

## 2026-11-30 — dt sweep of the constant gains

- Added the opt-in flags `--nominal-target-tau` (nominal target smoothing as a time constant instead of per step; also in `run_pd_only_scenarios`) and `--brake-horizon-s` (brake horizon in seconds), so runs at different dt are comparable. Defaults unchanged (bit-identical on 3 scenarios, `verify.sh` as HEAD).
- 1D model of the barrier row (`data/dt_sweep/sim1d_sweep.py`) and FR3 runs at dt 0.02 / 0.01 (default, γ = 40 / 80 / 160) and dt 0.02 / 0.01 / 0.005 (moving, 40/1 and 12.3/2.2).
- Findings in `dt_sweep_findings.md`.

## 2026-11-30 — Constant-gain baseline per environment mode

- Added `--const-gains G B` to the shared-gain NN modes of `compare_rollout_policies` (constant instead of the NN output; fallback, recover, brake and damping unchanged; with the flag, the override and recover step shares are logged). It reproduces the const checkpoint; defaults unchanged (`verify.sh`).
- Added the mean task completion time over the safe successes to the outcome table of `make_final_metric_tables` (at Samuel's request, so performance is not judged only by the binary outcome).
- Ran a 5 × 5 γ/β grid with the best controller stack on 100 PD-failed scenarios in each of default, moving, bounds_dist and bounds_size, then compared the per-mode bests, the global best, 12.3/2.2 and the published NN on a held-out set (new seed) with paired tests.
- Findings in `const_gain_grid_findings.md`.

## 2026-11-30 — Environment modes (bounds / moving / spawn), smoke tests

- From the 2026-11-24 meeting: added opt-in environment modes to the scenario generator (`--env-mode bounds|moving|spawn` with flags; `env:` block in the YAML). The default stays byte-identical.
- Loader: error for more than 5 obstacles; optional `spawn_time_s`. Spawn runtime: hidden obstacles are treated as padded slots until spawn, with a spawn guard. Guards in the training / differentiable path. Logging-only `--log-obstacles` (argmin pair, spawn columns, per-step obstacle CSV).
- Checked that default is unchanged: YAMLs byte-identical, 3 benchmark scenarios bit-identical, `verify.sh quick/eval` same result as HEAD.
- Smoke pipeline in `data/env_smoke/` (static checks, 3D plots, finite-difference check, PD-only, 20 PD-failed runs per preset with constant gains).
- Found a pre-existing bug in the generator's segment distance; the new modes use the exact sim distance, default is unchanged.
- Spawn placement changed to the static-obstacle rules, with 20 candidates per scenario tried in order at spawn time (the first version on the EE path was almost always skipped by the spawn guard). Spawn statistics count only runs where the obstacle spawned.
- Findings in `env_modes_findings.md`.
- Fixed the generator distance bug in default mode too (exact sim distance). Default generation changes; the verify generation baseline was re-recorded, the old one kept. The unfixed generator is kept as `generate_candidate_scenarios_legacy.py` (reproduces the fullpool candidates exactly; checked by `verify.sh quick`). Reran the default smoke preset. `config/env_smoke/` added to `.gitignore`.
- Evaluated the best controller (published NN, recover B = 200, brake 0.05, K_d = 20) on 100 PD-failed scenarios per environment mode (`data/env_eval/`); results in `env_modes_findings.md`.

## 2026-11-30 — Physical feasibility of the remaining QP fails

- For the supervisor meeting on 2026-12-01: classified each QP-fail stop of the best configuration (recover + brake 0.05 + damping 20) as solver failure, all-fail scenario, physically stoppable, certified unstoppable or undetermined. Offline, from the existing dumps (`data/joint_limits/analyze_qpfail_physical.py`).
- Stoppability test: three braking backup policies (per-joint maximum brake, synchronized stop, short trajectory optimisation), simulated with the rollout's integration within the joint limits. Certificate test: a per-pair necessary condition (closing speed vs. maximum distance deceleration). Both repeated at earlier states and with scaled acceleration limits.
- Recomputed the 18 scenarios in which all four original controllers stop with a QP fail (`data/joint_limits/all_fail18.txt`).
- Findings in `qpfail_physical_findings.md`.

## 2026-11-23 — Training stability

- Measured the training gradients: they explode with the rollout horizon (up to 10⁶⁸ at 50 steps), so about every seventh update of the published training was a random step at maximum size.
- Added opt-in training flags: parallel mini-batches, truncated backprop, per-segment clipping, cosine LR, EMA, fixed validation set. Default stays bit-identical (`verify.sh quick`).
- Pilot (10 epochs, 3 variants): the training is stable with truncated backprop, but the training loss barely distinguishes networks (untrained ≈ published).
- Findings in `training_stability_findings.md`.

## 2026-11-23 — Joint-limit infeasibility, Part A (offline)

- Classified every QP-fail stop of NN + FB, recover B = 200 and the Fixed rerun with an analytic per-joint box test (`data/joint_limits/analyze_box.py`). It agrees with `od_stop_cause` on 30/30 OD stops and gives 29/31 `box_only` for Fixed.
- `box_only` stops are 6.7 % of runs for NN + FB and 6.3 % for recover. Almost all are the position limit against the acceleration limit, and the joint becomes unrecoverable only 0–1 steps before the stop.
- Ceiling for joint-limit CBFs: 4.3 % (NN + FB) and 6.3 % (recover) of runs.
- Part B: added `--joint-limit-mode brake` (exact discrete braking-set bound on the position rows, `--brake-margin`) to `nn_g12_fallback(_recover)`. `box` reproduces HEAD bit-identically on 3 scenarios.
- Swept box vs. brake (margin 0 / 0.05 / 0.2) on 20 hard scenarios, then on all 460. Safe success: NN + FB 80.4 → 83.0 %, recover B = 200 86.7 → 90.0 %. All `box_only` stops gone; other runs unchanged. `cbf` mode not implemented.
- Findings in `joint_limit_findings.md`.
- Analysed the remaining QP fails and timeouts of recover + brake 0.05. Added the logging-only flag `--dump-failed-qp`, reran the 28 scenarios with a QP stop and computed an IIS and counterfactuals per failure. Classified the timeouts from the step logs.
- Findings in `remaining_failures_findings.md`.
- Added `--nominal-ns-damping Kd` (null-space velocity damping in the nominal; 0 = unchanged, bit-identical on 3 scenarios). Pre-run on 24 hard scenarios: removes the joint-7 spin, recover safe successes 4 → 12.
- Full 460 run of the damping with brake 0.05: recover 90.0 → 92.6 % safe success (K_d = 20, 0 % violations), NN + FB 83.0 → 85.2 % (K_d = 10, violations 12.2 → 9.8 %).

## 2026-11-17 — Optimal-decay HOCBF controller

- Added the standalone controller mode `od_hocbf` (Zeng et al., ACC 2021, eq. 21, one decay variable ω_j per pair, fixed γ₀/β₀; flags `--od-*`). It is built once as a parameterized QP. The existing modes are unchanged.
- Checked it: frozen ω reproduces `fixed` 10/15 bit-identically; p_ω = 10⁸ gives the same outcomes as Fixed on 20 scenarios.
- Swept p_ω ∈ {10⁻², 1, 10², 10⁴, 10⁶, 10⁸} × ω ≥ 0 / unbounded on the 460 benchmark, plus a Fixed rerun.
- Analysed why the QP stops remain: they come from the joint bounds being infeasible on their own, outside the scope of Zeng's Theorem 1. Noted joint-limit CBFs with a braking-distance velocity bound as a possible next step.
- Findings in `od_hocbf_findings.md`.

## 2026-11-17 — Training behaviour, outcome table, fallback analysis

**Training behaviour**
- Added `train/plot_gain_evolution.py`: mean γ, β and loss per epoch (training and validation) for any set of training logs, with the selected checkpoints marked. Plotted the published run and the four per-pair seeds (`data/plots/gain_evolution.png`).
- Finding: the training does not converge. The loss is lowest around epoch 1 and never trends down. γ and β swing by one to two orders of magnitude up to the last epoch, β collapses to about 0 in phases, and seeds 0 and 3 diverge late. Checkpoint selection therefore effectively picks one of many similar, partly random networks.

**Result tables**
- Added table "0. Outcome" to `evaluation/make_final_metric_tables.py`: disjoint categories (safe success / violation / QP fail / timeout) that sum to 100 %, plus `outcome_*` columns in the values CSV. The existing tables are unchanged. Before, overlapping flags summed to 101.2 % for NN + Fallback.

**Fallback analysis**
- Analysed what happens after the fallback fires, and added the experimental mode `nn_g12_fallback_hold` (`--fallback-hold-steps K`). Checked it against the existing fallback with K = 0 and swept K = 3, 5, 10 on the 460 benchmark.
- Added the experimental mode `nn_g12_fallback_recover` (`--recover-beta B`): large β on rows with ψ_j < 0. Checked it with B = 0 and swept B = 10–200. At B = 200: 86.7 % safe success, 0 % violations (reference 80.4 / 11.5), at the cost of more QP-fail stops (10.7 vs. 6.5 %).
- Findings in `fallback_findings.md`.

## 2026-11-15/16 — Per-pair β experiment, code reorganisation

**Per-pair β controller**
- Explored the training and evaluation code and planned a per-pair β variant of the NN gains: shared γ, one β per collision pair from a small shared-weight network.
- Implemented the network, the per-pair feature statistics, the training path and the controller modes `nn_pp_beta` / `nn_pp_beta_fallback`, with three variants of the per-pair fallback.
- Checked that the new code path reproduces the existing NN and NN + fallback controllers exactly when every pair gets the shared β.
- Analysed how the existing runtime fallback actually triggers (G1/G2 checks).
- Trainings, all with the published hyperparameters (README §5.5):
  - smoke training (2 epochs on 14 rollouts) to test the pipeline end to end;
  - main training, seed 0, 50 epochs;
  - three more seeds (1–3), run in parallel, to separate method effects from seed luck;
  - short verification trainings (a few segments) after each code change, compared bit for bit with a baseline.
- Evaluated all four seeds on the 460-scenario benchmark under two checkpoint-selection rules.
- Regenerated the 966 training/validation rollouts locally (they were not archived).

**Training speed**
- Profiled a training segment and asked whether a GPU (or another machine) would help.
- Added an analytic fast-kinematics option for training (opt-in, `--fast-kinematics`).

**Reorganisation of the code**
- Moved all scripts from the flat `src/` folder into the package `src/fr3_hocbf/` (`sim`, `differentiable`, `dataset`, `policy`, `train`, `evaluation`); scripts now run as `python -m fr3_hocbf.<stage>.<script>`.
- Split the two large scripts (training, controller comparison) into focused modules, merged duplicated helpers, merged the two training scripts (`--policy shared|per_pair`) and the two feature-stats scripts (`--kind`), gave `build_fullpool_split` a CLI instead of a hardcoded path, removed the superseded legacy split scripts and unused imports.
- Updated README, Docker script and docs; added `requirements-dev.txt` (pyflakes).
- Rebuilt the uncommitted work as small commits, one logical change each.

**Testing**
- Recorded baselines before the reorganisation and verified every commit against them: bit-identical trainings, identical tables/plots/reports, the four published controllers identical to the reference results on 20 benchmark scenarios.
- Final smoke test of every pipeline entry point (data generation, training, all 7 controllers, tables, plots, `reproduce_tables.sh`) on minimal input.

**Documentation**
- `docs/per_pair_beta_findings.md`, `docs/dev_notes.md`, this diary.
