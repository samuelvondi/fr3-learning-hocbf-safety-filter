# Direct OSQP backend for the hard QP

Goal: replace the per-call cvxpy build of the hard QP in the evaluation/ES rollout with a persistent `osqp` solver, to make ES, grid and RL runs faster without changing results. Opt-in flag `--qp-backend osqp_direct` (default `cvxpy` unchanged; also in `train_es.py`). Afterwards, two bitwise-identical speed-ups of the collision geometry (both backends, no flag). Controller for all numbers: `nn_g12_fallback_recover --const-gains 40 2 --recover-beta 200 --joint-limit-mode brake --brake-margin 0.05 --nominal-ns-damping 20 --qp-fail-backup stop --sim-substeps 1 --obstacle-timing measured`, hard env set A. Data in `data/osqp_direct/`.

## Step 0: profile (set A scenario_0043, 408 steps, safe success)

- Rollout 3.25 s = 8.0 ms per step (no profiler). The hard QP (`solve_hard_qp_osqp`) is about 62 % of it, Pinocchio/geometry (pair terms, barrier metrics) 30–35 %, the rest about 5 %.
- Inside the QP (cProfile): cvxpy canonicalisation about 62 %, OSQP about 30 % (new solver object + setup about 1 ms per call, the iterations themselves about 0.1 ms), other cvxpy overhead about 8 %.

## Step 1: implementation (`src/fr3_hocbf/sim/osqp_direct.py`)

- `DirectHardQP`: one OSQP solver per process and call site (main solve, stop-cause checks), set up once with a dense pattern for A_full; each call only updates values and solves. Same settings as the cvxpy path (eps_abs/eps_rel/max_iter from the args, polishing on), the same status strings, and the same cvxpy fallback on a solver error.
- Final form: exactly the OSQP problem cvxpy builds (checked against `get_problem_data`): x = [t, u] with t = u − u_nom, P = diag(I, 0), q = 0, equality rows −t + u = u_nom, inequality rows −A_full u ≤ −b_full. A first version used the plain 7-variable form from the spec (P = I, q = −u_nom); it failed Step 2 (below).
- Warm start off (default): every solve behaves like a freshly set-up solver (cold start, rho reset). With `--qp-warm-start`: start from the previous step's solution, reset at the start of every rollout.
- Results depend on the current QP only, not on the run order in a worker: the same QPs solved in sequence, reversed, or each on a new solver give bit-identical results, and the ES anchor eval reproduces the CLI run bitwise. Two OSQP pitfalls are handled in the code: a matrix update recomputes the cost scaling from the stored q, and `warm_start()` silently switches warm starting on.
- Not bitwise equal to cvxpy, which drops the zero entries of A_full and so factorises in a different order. On 824 recorded QPs: same status 824/824, |Δu| ≤ 4e-12, 77 % bit-identical.
- Default path unchanged: `verify.sh eval` passed; the set A cvxpy rerun is bit-identical to the Part 4 run (200 runs, 152 435 step rows).

## Step 2: validation (set A, 200 runs, same scenarios)

Outcome share of the 200 runs (%):

| backend | safe success | violation | QP fail | timeout | same outcome as cvxpy | flips | new violations |
|---|---|---|---|---|---|---|---|
| cvxpy (reference) | 60.0 | 0.5 | 24.0 | 15.5 | – | – | – |
| **direct (lifted form)** | 60.0 | 0.0 | 24.5 | 15.5 | **98.5 %** | 3 | 0 |
| direct (lifted form), warm start | 60.5 | 0.0 | 24.5 | 15.0 | 97.5 % | 5 | 0 |
| direct, 7-variable form | 48.5 | 0.0 | 48.0 | 3.5 | 75.5 % | 49 | 0 |
| direct, 7-variable form, warm start | 51.5 | 0.5 | 45.5 | 2.5 | 78.5 % | 43 | 0 |
| direct, 7-variable form, eps 1e-6 | 47.0 | 0.0 | 50.0 | 3.0 | 73.5 % | 53 | 0 |

- Pass criterion (≥ 98 % same outcome, no new violations): met by the lifted form with warm start off. With warm start on it is 0.5 points short.
- Divergence of the lifted form (first step with q differing by > 1e-6): 32 of the 200 runs diverge, median step 384 (IQR 304–448); with warm start 53 runs, median step 224. 8 runs (warm: 5) are bit-identical throughout.
- |Δu| per step up to and including the first divergence (all runs pooled): lifted max 0.39, p99 5e-4 (warm: max 1.0, p99 6e-4). This includes steps whose state already differs by up to 1e-6, where an active-set change moves u. On steps whose state is still bit-identical to the cvxpy run, |Δu| ≤ 4e-14 (96 % exactly equal); with the 7-variable form it was up to 3e-8 and never exactly equal.
- QP fails of the lifted form are genuine: all 49 failing QPs are infeasible for direct, cvxpy and Clarabel alike. With warm start: 48 infeasible, plus 1 that both OSQP forms (warm and cold) leave at max_iter while Clarabel solves it.

Flipped runs (lifted form):

| scenario | cvxpy | direct | first divergence (step) | 40/2.45 | constants safe (of 20) |
|---|---|---|---|---|---|
| scenario_0035 | QP fail (431) | timeout | 300 | safe success | 11 |
| scenario_0076 | violation (1326) | QP fail | 364 | violation | 2 |
| scenario_0112 | timeout | QP fail (467) | 249 | timeout | 0 |

- With warm start: 0035, 0039 (timeout → QP fail), 0046 (QP fail → safe), 0076, 0079 (timeout → QP fail).
- The flips are gain-sensitive runs: they diverge hundreds of steps before the outcome, and in the Part 4 grid they are safe under a median of 2 of the 20 constants (γ ≤ 80), vs. 10.5 for all runs. For scale, β 2 → 2.45 changes the outcome of 21/200 runs (4 categories; 15 counted as safe vs. not safe in `es_training_findings.md`). The backend changes 3/200.

Why the 7-variable form failed: on 47 of its 48 extra QP fails, OSQP stopped at max_iter (25 000), while cvxpy's lifted form and Clarabel solve the same QP (one was truly infeasible). These QPs are not borderline: the normalised feasibility margin is about 20 rad/s² (median). Tighter eps (1e-6) and warm start do not help. The only difference is the formulation: u_nom enters through q in the 7-variable form, but through equality rows in the lifted one.

## Speed

| | ms per step | QP ms | s per run | set A wall (10 jobs) |
|---|---|---|---|---|
| one process, idle (scenario_0043, 3 repeats): cvxpy | 7.7 | 4.5 | 3.1 | – |
| one process, idle: direct | 3.1 | 0.20 | 1.3 | – |
| set A, 10 parallel jobs: cvxpy | 14.2 | 7.95 | 10.9 | 267 s |
| set A, 10 parallel jobs: direct | 6.0 | 0.57 | 4.6 | 122 s |
| set A, 10 parallel jobs: direct, warm start | 6.0 | 0.39 | 4.4 | 115 s |

- About 2.4× per rollout; the QP itself is about 20× faster. Geometry/Pinocchio (about 2.5–3 ms per step) is now the main cost, which caps the speed-up near 2.5× (addressed in the next section).
- Warm start saves about 1 % per step and agrees less (97.5 %): not worth it.

## Geometry speed-ups (after the QP change)

With the direct backend, the collision geometry took about 80 % of a rollout (cProfile, scenario_0043: pair terms 0.84 s + barrier metrics 0.79 s of 2.0 s); the QP about 5 %. Two changes, both bitwise-identical, so no flag; they apply to both backends:

1. **Geometry once per step** (cd524ac). `compute_barrier_metrics` (end of step k) and `compute_all_pair_terms` (rows of step k+1) each ran the kinematics and all 43 pair geometries. With measured timing both see the same q, dq and obstacles. The rollout now keeps the end-of-step pair values (`pair_geometry_terms`) and passes them to the next step's rows (`terms=`) when the inputs match bitwise. Legacy timing, substeps, spawn and backup steps recompute as before.
2. **Batched pair geometry** (a4b871b). All pairs of a state at once in NumPy (`closest_points_between_segments_batch`, `dot3_rows` in `sim/geometry.py`; `_pair_terms_from_data` in `sim/rollout.py`, the per-pair loop kept as `_pair_terms_from_data_loop`). Same operations in the same order: the closest-point branches as masks; 3-vector dots summed as `np.dot` (BLAS) sums them, starting from 0.0 (otherwise a zero sum came out as −0.0); J·dq as a batched `matmul`, i.e. the same BLAS call per pair. This relies on the NumPy/BLAS build: rerun the check below after a library upgrade.

Checks (for each change):
- Set A, 200 runs, both backends, vs the previous code: summaries and all step rows bitwise-identical (cvxpy 152 435, direct 152 098 rows), so the cvxpy run still equals the Part 4 run.
- Old vs new code on the paths set A does not use: substeps (N = 10) with pair-row and obstacle logging, legacy timing, the brake backup, `od_hocbf`: identical.
- `verify.sh eval` passed. `verify.sh quick` is unchanged: it fails only `tables_values.csv`, which fails without these changes too (the `outcome_*` table columns were added after its baseline was recorded).
- Batched vs loop on every state of real rollouts (`data/dev_tools/check_pair_terms.py`; hard env with substeps, default env, spawn scenarios with hidden obstacles): 267 035 pair evaluations, all bitwise-identical.

| ms per step (set A wall time) | cvxpy | direct |
|---|---|---|
| one process, idle (scenario_0043, 3 repeats): QP change only | 7.7 | 3.1 |
| + geometry once per step | 6.5 | 1.9 |
| + batched geometry | 5.6 | 1.15 |
| set A, 10 parallel jobs: QP change only | 14.2 (267 s) | 6.0 (122 s) |
| + geometry once per step | 12.1 (230 s) | 3.85 (80 s) |
| + batched geometry | 10.6 (204 s) | 2.3 (53 s) |

- Direct backend with both geometry changes vs the original cvxpy path: 7.7 → 1.15 ms per step idle (6.7×), 14.2 → 2.3 ms per step with 10 jobs (6.1×), set A 267 → 53 s (5.0×; the wall time is set by the slowest shard, mostly 3000-step timeouts).
- The cvxpy default also gains about 1.4× (7.7 → 5.6 ms per step), with bitwise-identical results.

## Status

- QP backend default unchanged (`cvxpy`); the geometry changes apply to every run and change no result. For ES/grid runs, the direct backend (lifted form, warm start off) agrees with cvxpy to round-off per QP and on 98.5 % of outcomes. It does not reproduce existing cvxpy results bit for bit, so comparisons should not mix backends: rerun the baseline with the same backend.
- Scripts: `data/osqp_direct/run_step2.sh` (runs), `compare_backends.py` (agreement table), `step2_analysis.py` (flip context), `step2_qp_diag.py` and `step2_qpfail_check.py` (failing QPs), `profile/` (Step 0); geometry checks and timings in `geomcache/` (once per step) and `geomvec/` (batched), `oldnew.sh` there (old vs new code), `data/dev_tools/check_pair_terms.py` (batched vs loop).
