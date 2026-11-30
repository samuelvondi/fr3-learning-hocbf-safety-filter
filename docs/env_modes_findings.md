# Environment modes (bounds / moving / spawn): smoke tests

2026-11-30. Follow-up to the 2026-11-24 meeting: changed obstacle bounds, moving obstacles and an unexpected obstacle spawn. Each is a separate opt-in environment mode. No NN training was done.

All runs use constant gains: the const checkpoint `data/train_stab/const_12.3_2.2.pt` with recover B = 200, brake 0.05 and K_d = 20. 20 runs per preset, so one run is 5 % and the noise is about ±10 points. **These runs look for bugs; they do not compare performance.**

Scripts and outputs are in `data/env_smoke/`:
- `run_smoke.sh <preset>`: the whole pipeline;
- `check_env.py`: static checks, 3D plots, finite-difference check;
- `analyze_smoke.py`: smoke lists and the report (`report.md`).

Scenarios are in `config/env_smoke/<preset>/`, 60 per preset, seed 20260520.

## What was added

- **Generator:** `--env-mode {default,bounds,moving,spawn}` plus mode flags. Flags of another mode are an error.
  - Non-default modes write a top-level `env:` block (mode, seed, params; for `moving` also the crossing point and time).
  - `default` takes the unchanged code path.
- **Loader:**
  - A scenario with more than `MAX_OBSTACLES` (5) obstacles is now an error. Before, the QP silently ignored the extra obstacles while the metrics counted them.
  - `spawn_time_s` is read; obstacle dicts get spawn keys only when it is > 0.
- **Spawn runtime:**
  - A hidden obstacle is treated exactly like a padded slot (zero row, mask 0, same slot index) in `compute_all_pair_terms`, `compute_barrier_metrics`, `compute_critical_pair_features` and the sim QP.
  - `spawn_update` checks the obstacle time (k+1)·dt and tries the spawn candidates in order; the first that passes the guard (`--spawn-min-dist` 0.10 m) is revealed. If none passes, it retries next step and skips after `--spawn-defer-max-s` 1 s. It runs in `compare_rollout_policies` (all modes) and `run_pd_only_scenarios`.
- **Guards:** spawned obstacles raise an error in `train_rollout`, `differentiable/geometry` and `sim.rollout_episode`.
- **`--log-obstacles` (logging only):**
  - summary columns `env_mode`, `n_obstacles`, the argmin pair at the overall min h (`min_h_step/link/obs`, link and obstacle normal velocity, obstacle speed) and `spawn_*`;
  - a per-step obstacle CSV.

## Default unchanged by the env modes

- Before the generator fix below: 60 default YAMLs (seed 20260520) and the seed-123 set of `verify.sh` are byte-identical to HEAD. Default writes no new keys.
- 3 benchmark scenarios × 2 modes (best config, published model) are bit-identical to `runs460/brake05_ns20` in all columns except timing, with and without `--log-obstacles`.
- `verify.sh eval`: PASSED, same as HEAD.
- `verify.sh quick`: same result as HEAD. Everything passes except `tables_values.csv`, and that fails at HEAD too: the baseline predates the 8 outcome columns of 2026-11-17, and all shared columns are identical.

## Bug found in the generator (pre-existing, fixed 2026-11-30)

- **The generator's distance check is wrong.** `get_closest_points_between_segments` in `generate_candidate_scenarios.py` does not return the closest points.
  - Against brute force it is off by more than 1 mm for 18 % of random segment pairs, by up to 0.45 m.
  - For a point segment the parameter is not clamped, so it can report too small a distance.
  - It drives the initial-collision, relevance and goal checks.
- **Effect (before the fix):** default candidate scenario_0033 starts with obstacle 1 inside `link2_base` (h = −0.013). Recover stops with a QP fail at step 0. NN + FB is in violation from step 0.
  - That is 1 of 60 default candidates.
  - The 460 benchmark is not affected: none starts in collision and no goal lies inside an obstacle (checked with the exact distance).
- **The new modes use the exact sim distance** (`sim.geometry.closest_points_between_segments`, which matches brute force), as does `check_env.py`. A first round of smoke runs used the faulty check; all new-mode presets were regenerated and rerun.
- **Fixed in default as well (2026-11-30, separate commit):** `get_closest_points_between_segments` now delegates to the exact sim function. This intentionally changes default generation.
  - With seed 20260520, 59 of the first 60 default YAMLs differ, because the random stream shifts after the first changed decision. The env-mode YAMLs are unchanged.
  - Over 300 default scenarios: start in collision 1 → 0 (old: −3.9 cm). The smallest start distance is now 4.5 cm, the margin the generator intends. The number of obstacles and the goal clearance are unchanged in distribution.
  - Existing pools on disk (benchmark, fullpool candidates) are not regenerated.
  - **The old generator is kept** as `fr3_hocbf.dataset.generate_candidate_scenarios_legacy` (the file of commit a9f3771, with a header describing the bug). It reproduces the 1500 fullpool candidates and the old seeded YAMLs byte for byte. `config/generated_scenarios` (the 1000-scenario pool behind the 460 benchmark) predates even that file and is not reproduced by it. `verify.sh quick` checks the legacy output against `refactor_baseline/scen_pre_distfix/`.
  - The `verify.sh quick` generation baseline (`refactor_baseline/scen`, 4 of 5 files changed) was re-recorded; the old files are kept in `refactor_baseline/scen_pre_distfix/`.
  - The default smoke preset was rerun with the fixed generator (table below).

## Results (recover, % of 20 runs)

| Preset | PD-fail % of candidates | Safe succ | Viol | QP fail | Timeout | Bugs found / fixed |
|---|---|---|---|---|---|---|
| default | 45 | 90 | 0 | 5 | 5 | generator distance / fixed (before the fix: the QP fail was the colliding start 0033) |
| bounds_size | 47 | 90 | 0 | 0 | 10 | – |
| bounds_dist | 95 | 75 | 0 | 10 | 15 | – |
| bounds_qty | 48 | 100 | 0 | 0 | 0 | – |
| moving | 97 | 80 | 5 | 15 | 0 | generator distance / fixed (env modes) |
| spawn | 50 | 100 | 0 | 0 | 0 | false positive in the spawn-step check (fixed in the script) |

- **All runs:** no exceptions, the outcomes sum to 100 %, and the metrics are finite. (Before the fix, the step-0 QP stop of 0033 had no steps and non-finite metrics.)
- **Timeouts are all deadlocks** (no progress over the last 30 s). In none is an obstacle at the goal: the smallest obstacle–goal clearance in a timeout is 0.10 m.
- **default:** 90 / 0 / 5 / 5 % against the 460 reference of 92.0 / 0.0 / 3.0 / 5.0 %, within the noise.
- **Plain NN + FB cross-check (same flags):** violations default 20 %, bounds_size 5 %, bounds_dist 35 %, bounds_qty 25 %, moving 35 %, spawn 15 %. They are small (|min h| ≤ 4·10⁻³), as on the benchmark.

### bounds
- **Static checks (radii, lengths, n ≤ 5, collisions, goal clearance, workspace box):** 0 issues in all three presets.
- **`path` distribution:** the median obstacle–path surface distance is 0.08 m, against 0.24 m in default. 20 % of obstacles lie on the path (1 % in default). PD fails in 95 % of candidates (53 % in default).
- **bounds_size:** 2 timeouts, both deadlocks 0.29 m from the goal. The default goal check keeps only about 5 cm of surface clearance at r = 0.25 m, so large obstacles can sit close to the goal. No smoke run was affected by this.
- **Quantity above 5 is blocked** by the fixed slot layout (43 pair rows, NN input of 114) and is now a loader error. Raising `MAX_OBSTACLES` means new feature stats and retraining every NN, including the const checkpoint. Not done.

### moving
- **Generation checks pass for all 60:**
  - at t = 0, inside the box and no collision;
  - over 0–10 s, goal clearance ≥ r + 0.10 m;
  - robot frozen at Q_INITIAL for 0–1 s, clearance ≥ 0.10 m;
  - base clearance ≥ 0.05 m.
- **The unmodelled base** (`fr3_link0/1`, not in `LINKS_DEF`) is a capsule (0,0,0)–(0,0,0.333) (joint-1 height from the URDF) with radius 0.11 m. The radius is assumed, because the collision meshes are not in the repo. The base sweep covers the whole 60 s episode.
- **Obstacle velocity reaches the HOCBF rows.** Robot frozen, 3 scenarios: forward-difference (h_{k+1} − h_k)/dt − Lf_h ≤ 8·10⁻⁴ against |Lf_h| ≤ 0.26, within the expected O(dt) bound of 1.3·10⁻³. The central difference is ≤ 2·10⁻⁴. Static rows have Lf_h = 0.
- **The obstacle moves before the geometry is computed:** logged positions equal p₀ + v·(k+1)·dt to 5·10⁻¹⁴.
- **Recover:**
  - 1 violation (5 %): min h = −1.7·10⁻⁴, just past the tolerance. It is controller-driven: the link follows an obstacle that moves away.
  - 3 QP fails (15 %): all at a moving obstacle, while the link already retreats at roughly the obstacle's speed (the robot is being pushed).
- **NN + FB:** 4 of its 7 violations are obstacle-driven (the link moves away at about the obstacle's speed).

### spawn
- **Placement:** the generator writes K = 20 random candidates per scenario (`--spawn-candidates`), each placed by the static-obstacle rules: uniform in the workspace box, no collision with the robot at Q_INITIAL (same margin as static obstacles), relevance and goal checks (exact distances).
  - The main obstacle entry is candidate 0; the others are in `spawn_candidates`. All share one spawn time, drawn in [1, 4] s.
  - At spawn time the runtime tries the candidates in order and reveals the first whose surface distance to every link is ≥ 0.10 m. The candidates are in the YAML, so a scenario still fully defines its environment.
- **Why not constrain the generator to valid spawns only:** validity depends on where the arm is at the spawn time, and that depends on the controller. The generator can only guarantee the static rules; the arm distance is decided at runtime.
- **Earlier versions:**
  - On the EE start→goal segment (s ∈ [0.4, 0.8]): 95 % skipped, because that is where the arm is at 1–4 s.
  - One obstacle with the static rules: 45 % skipped.
- **Static checks** (all 19 alternates of every scenario included): 0 issues.
- **Statistics count only runs where the obstacle spawned.** Now that is every run: 0 % skipped in PD (60/60) and in both controllers (20/20). Candidate used: the first in 60 % of runs, the 2nd–4th in the rest.
- **Hiding works.** Before the spawn step the obstacle is invisible and does not change min h: recomputed without it, min h is identical, with 0 problems.
- **The spawn timing is consistent.** The spawn step is identical across both controllers (20/20). No obstacle spawned inside a link (smallest h at spawn 0.045).
  - A first version of the script flagged "violation at the spawn step" in one plain-fallback run. That run was already in a small violation (−1.9·10⁻⁴) at a static obstacle; the check now uses the spawned obstacle's own h.
- **Recover:** 100 % safe success (20 of 20). Plain fallback: 15 % violations, all at static obstacles.
- **ψ < 0 at spawn in 0 %.** With the 0.10 m guard, γ·h ≥ 0.56 at spawn, while |Lf_h| ≤ 0.10 (smallest ψ at spawn 0.56). ψ < 0 would need a closing speed of about 1.5 m/s, more than the arm reaches. So the mode tests an obstacle appearing in the workspace, not recovery from ψ < 0. That needs a much smaller guard (a few cm).
- **The unmodelled base is not checked by the static rules.** 8 % of default static obstacles (16 of 207) overlap the assumed base capsule, so spawn candidates can as well. Contact there is never detected as a violation. This is the same as in default.

## Evaluation of the best controller (100 runs per mode)

2026-11-30. Best controller so far: the published NN with recover B = 200, brake 0.05 and K_d = 20 (92.6 % safe success on the 460 benchmark).
- **Scenarios:** per mode 250 candidates (seed 20260520, fixed generator); the first 100 PD-failed are run.
- **Files:** `data/env_eval/run_eval.sh`, statistics `data/env_eval/stats.py` (`stats.md`, `stats.csv`). Scenarios are in `config/env_eval/`.
- **Static checks:** 0 issues in all modes.
- **Spawn:** only runs where the obstacle spawned are counted (99 of 100).
- **Noise:** with 100 runs the 95 % interval of a share around 90 % is roughly ±6 points.

| Mode | Runs | Safe success (95 % CI) | Violation | QP fail | Timeout | Runs with fallback | Fallback steps | Mean intervention | Mean task time, safe successes (s) |
|---|---|---|---|---|---|---|---|---|---|
| default | 100 | 93 % (86–97) | 0 % | 3 % | 4 % | 31 % | 4.2 % | 18.5 | 8.5 |
| bounds_size | 100 | 88 % (80–93) | 0 % | 6 % | 6 % | 34 % | 3.5 % | 28.7 | 8.5 |
| bounds_dist | 100 | 82 % (73–88) | 1 % | 8 % | 9 % | 60 % | 5.6 % | 49.3 | 10.0 |
| bounds_qty | 100 | 97 % (92–99) | 0 % | 2 % | 1 % | 32 % | 3.3 % | 9.8 | 8.4 |
| moving | 100 | 74 % (65–82) | 15 % | 11 % | 0 % | 51 % | 2.4 % | 31.8 | 8.4 |
| spawn | 99 | 97 % (91–99) | 0 % | 1 % | 2 % | 29 % | 1.2 % | 10.0 | 8.7 |
| 460 benchmark (reference) | 460 | 92.6 % | 0 % | 2.8 % | 4.6 % | – | – | – | – |

- **default reproduces the benchmark** (93 vs. 92.6 %), so the fixed generator and the new pipeline give comparable numbers.
- **bounds_dist (obstacles on the path) is the hardest static mode:** 82 % safe success, 60 % of runs use the fallback, and the intervention is 2.7× default. Failures are QP fails and deadlocks at static obstacles. One violation is at h = −1.3·10⁻⁴, just past the tolerance.
- **bounds_size:** 88 %, slightly below default (within the noise). **bounds_qty** (always 5 obstacles): 97 %, as good as default or better. With uniform placement, more obstacles do not make the task harder; their position does.
- **moving is the only mode with real violations: 15 %.** All 15 are at a moving obstacle, and all of these runs still reach the goal.
  - The pattern is the same in all 15: the obstacle moves away from the link, and the link follows it at nearly the same speed (closing speed −0.007 to +0.04 m/s).
  - So the arm grazes a receding obstacle at the barrier boundary on its way to the goal, by at most 0.5 mm (h ≥ −4.7·10⁻⁴).
  - It is controller-driven, not the obstacle hitting a resting arm (0 obstacle-driven). A likely cause is the discrete-time step with a moving obstacle, but that is not yet checked.
  - 9 of the 11 QP fails are at a moving obstacle as well (the other 2 at static ones).
- **spawn:** 97 %. It spawned in 99 of 100 runs; the first candidate was used in 49 % and up to the 10th was needed. ψ < 0 at spawn in 0 % (see above). The 3 failures (1 QP fail at a static obstacle, 2 deadlock timeouts) all happen after the spawn.

## Not done
- No full 460-style run and no NN training.
- `MAX_OBSTACLES` is not raised.
