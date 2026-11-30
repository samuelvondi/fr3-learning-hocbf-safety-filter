# dt sweep: is the γ plateau a property of the robot or of the time step?

2026-11-30. Follow-up to `const_gain_grid_findings.md`. At dt = 0.02, safe success is flat for γ ≈ 20–80 at β ≈ 0.5–1 and collapses at γ = 160 (QP fails).
- **Hypothesis:** the upper edge is a discrete-time limit, so 40/1 is tied to the 50 Hz step.
- **Alternative:** the edge comes from the acceleration limit and does not depend on dt.

Analysis and runs only; no new controller.

**Setup**
- **Stack:** `nn_g12_fallback_recover --const-gains G B --recover-beta 200 --joint-limit-mode brake --brake-margin 0.05 --nominal-ns-damping 20`, with the Step 0 flags below at every dt.
- **Scenarios:** the first 50 of the default (and moving) tuning lists of the environment-mode evaluation.
- **Files:** scripts `data/dt_sweep/run_sweep.sh`, `analyze_dt.py`, `sim1d_sweep.py`; tables `dt_default.md`, `dt_moving.md`, `sim1d.md`; plots in `data/dt_sweep/plots/`.

## Step 0: dt confounds removed (opt-in flags, defaults unchanged)
- **`--nominal-target-tau τ`** (`compare_rollout_policies`, `run_pd_only_scenarios`). The nominal target smoothing becomes α = 1 − exp(−dt/τ) per step instead of a fixed α = 0.01 per step; τ = −0.02 / ln 0.99 = 1.98998 s matches α = 0.01 at dt 0.02.
- **`--brake-horizon-s H`.** The brake rows look H seconds ahead instead of 100 steps; H = 2 s matches 100 steps at dt 0.02.
- **Checks:**
  - Flags off: bit-identical to the archived 460 runs on 3 scenarios × 2 modes.
  - Flags on at dt 0.02: same outcomes and step counts; trajectories differ by ≤ 10⁻⁶ in min h because α differs from the literal 0.01 in the last bit.
  - Same outcome as the existing constant-gain grid in 50 / 50 scenarios for γ = 40, 80 and 160.
  - `verify.sh eval` passed; `verify.sh quick` gives the same result as HEAD (only the pre-existing `tables_values.csv` check fails).
- **The braking peak stays inside the horizon** at every dt: at most 26 / 53 / 106 steps at dt 0.02 / 0.01 / 0.005 (about 0.5 s), with horizons of 100 / 200 / 400 steps.
- **Other per-step quantities in the rollout path:**
  - `--fallback-hold-steps` (mode `nn_g12_fallback_hold` only): in steps, not changed, not used here.
  - Recover β = 200 is a rate, so B·dt = 4 / 2 / 1 at dt 0.02 / 0.01 / 0.005. The share of steps with recover rows rises at smaller dt: default γ = 40, 6 % → 10 %; moving, 0.4 → 2 %.
  - Everything else already scales with dt: joint box rows, the G1/G2 kinematic bounds, obstacle motion, goal settle time and spawn deferral (both in seconds), and the episode length. The HOCBF rows contain no dt.
- **Sanity (20 default scenarios, 12.3/2.2):** 90 / 0 / 5 / 5 % at all three dt. Task time 8.14 / 8.16 / 8.17 s, so the nominal is no longer faster at smaller dt.
  - PD-only fails in 100 / 90 / 85 % of these (PD-failed at dt 0.02). A few PD runs that only just touch an obstacle no longer violate at a finer step. This only affects the scenario selection.

## Step 1: 1D prediction
Point at distance x from the centre of a sphere (h = x² − R², R = 0.1 m), the same row ψ = ḣ + γh, ψ̇ ≥ −βψ, the rollout's update, |u| ≤ 10 m/s², nominal pulling in at 5 m/s², β = 1, 3 s. Table: share of starts that end infeasible / violating.

| Start | dt | γ = 20 | 40 | 80 | 160 | 320 | 640 |
|---|---|---|---|---|---|---|---|
| at rest, 5 cm–1 m | 0.02 | 0 | 0 | 0 | **100** | 100 | 100 |
| | 0.01 | 0 | 0 | 0 | 0 | **100** | 100 |
| | 0.005 | 0 | 0 | 0 | 0 | 0 | **100** |
| already approaching (0.05–1 m/s, 2–30 cm) | 0.02 | 37 | 66 | 79 | 100 | 100 | 100 |
| | 0.01 | 37 | 66 | 79 | 86 | 100 | 100 |
| | 0.005 | 37 | 66 | 79 | 86 | 89 | 100 |

- **From rest, the edge is purely a time-step limit:** all dt collapse onto one curve against γ·dt (edge between γ·dt = 1.6 and 3.2). The mechanism:
  - the row acts like a velocity feedback u ≈ −(γ + β)·v;
  - with the explicit update v⁺ = v + u·dt this gives v⁺ ≈ (1 − (γ + β)·dt)·v, which oscillates with growing amplitude once **(γ + β)·dt > 2**, i.e. γ ≈ 99 / 199 / 399 at dt 0.02 / 0.01 / 0.005.
- **Already approaching, there is a physical part too:** the share of infeasible starts grows with γ in the same way at every dt (a larger γ demands more braking for the same approach speed than the input limit gives). The same time-step collapse sits on top of it.

## Step 2: FR3 (default, β = 1, 50 scenarios; safe success, QP fail in brackets)

| dt | γ = 40 | 80 | 160 | γ_edge (first γ > 5 points below the best) | γ_edge·dt |
|---|---|---|---|---|---|
| 0.02 | 92 % (2) | 94 % (0) | 42 % (54) | 160 | 3.2 |
| 0.01 | 94 % (0) | 94 % (0) | 92 % (2) | none up to 160 | – |

- **Decisive cell: γ = 160 at dt 0.01 recovers to the plateau** (92 %, against 42 % at dt 0.02, with the same γ·dt as γ = 80 at dt 0.02). **The upper edge is a time-step limit**, as the 1D model predicts from rest; (γ + β)·dt = 3.2 at the collapse, against 1.6 where it works.
- **At the edge, the failures are QP fails, not violations:** 0 % violations in every cell. At γ = 160, dt 0.02, 27 QP stops: 25 `hocbf_rows`, 2 `brake_vs_hocbf`. The fallback overrides the constant in 26.5 % of steps there, against 0 % at dt 0.01.
- **The result was unambiguous,** so no γ = 320 or dt 0.005 runs for default.
- **Task time at γ = 40:** 8.54 s (dt 0.02) and 8.56 s (dt 0.01).

**Moving (β as given, 50 scenarios):**

| dt | 40 / 1: safe (QP fail), viol | 12.3 / 2.2: safe (QP fail), viol (grazing) |
|---|---|---|
| 0.02 | 86 % (14), 0 % | 76 % (10), 14 % (6 of 7 runs) |
| 0.01 | 86 % (14), 0 % | 78 % (10), 12 % (6 of 6) |
| 0.005 | 84 % (16), 0 % | 84 % (10), 6 % (3 of 3) |

- **40/1 has no violations at any dt.** Its QP fails (14–16 %, almost all `hocbf_rows`) do not shrink with dt, so they are physical (a moving obstacle pushing the arm), not a time-step effect.
- **The grazing violations at 12.3/2.2 shrink with smaller dt** (14 → 6 %, worst min h −3.6 → −2.1·10⁻⁴) but remain at dt 0.005. They are partly a time-step effect; a low β removes them at every dt.
- **Task time in moving** is about 0.2 s longer at dt ≤ 0.01 (8.25 → 8.46 s at 40/1).

## For the supervisor
- **The upper end of the γ plateau is a time-step effect,** not a property of the robot. The update becomes unstable once (γ + β)·dt > 2, i.e. γ ≈ 100 at 50 Hz, 200 at 100 Hz, about 2000 at 1 kHz. γ = 160 works at dt 0.01 as well as 40 does at dt 0.02.
- **40/1 is not tied to 50 Hz.** It sits well below the time-step edge and gives the same results at dt 0.02, 0.01 and 0.005 (default 92–94 %, moving 84–86 %, task times unchanged). On the real FR3 at 1 kHz, γ = 40 is safely inside the stable range, and higher γ would no longer be limited by the step. Whether it helps there would have to be measured; at dt 0.01, γ = 80–160 is no better than 40.
- **The failures at the edge are QP fails (infeasibility), not violations.** The QP fails that remain at 40/1 (moving 14–16 %) do not depend on dt.
