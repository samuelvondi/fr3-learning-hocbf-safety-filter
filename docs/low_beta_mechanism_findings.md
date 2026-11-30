# Why low β wins: mechanism of the constant 40/1

2026-11-30. Follow-up to `const_gain_grid_findings.md`. Constant 40/1 beats the published NN (≈ 12.3/2.2) by 8.5 points pooled, all of it from `moving`: the NN has 20 % violations there, 40/1 has 1 %. The question is why low β avoids these "follow a receding obstacle" violations. Analysis only; no new controller.

**Files**
- 1D model: `data/low_beta/sim1d_follow.py` (`sim1d_follow.md`, `plots/sim1d_*.png`).
- FR3: `run_fr3.sh`, `analyze_fr3.py` (`fr3.md`, `plots/fr3_<scenario>.png`).
- New logging-only flag `--log-pair-rows` in `compare_rollout_policies`: per step, the active pair rows and the argmin-h pair (h, Lf_h, ψ, β, row slack, surface distance, closing speed, obstacle speed along the normal) go to `<prefix>_pairs.csv`.
  - With the flag off or on, 3 scenarios × 2 modes are bit-identical to the archived 460 runs, and the held-out reruns reproduce the earlier outcomes in 100 % of runs.
  - `verify.sh quick` gives the same result as HEAD (only the pre-existing `tables_values.csv` check fails).

## The mechanism (one sentence)
The rollout moves the obstacle **before** it builds the QP row, but checks h against that same obstacle position **after** the robot step. For an obstacle that moves away from the link, the row therefore protects a gap that is v_o·dt larger than the one that is checked. An arm sitting on the barrier ends up about v_o·dt inside it, and **high β drives the arm onto the barrier within the encounter, low β does not.**

- **The row:** at step k it uses the robot state x_k and the obstacle position y_{k+1}. Its ḣ contains the obstacle velocity, so it effectively predicts the gap to y_{k+2}.
- **The violation check** uses (x_{k+1}, y_{k+1}). For a receding obstacle the predicted gap is larger by v_o·dt; for an approaching obstacle the row is conservative.
- **β sets how fast ψ may be used up** (ψ̇ ≥ −βψ, slow pole 1/β): 1 s at β = 1, 0.07 s at β = 15. A moving obstacle passes the arm in a few seconds, so with low β the arm never reaches the barrier while the obstacle is close.

## Part A: 1D (robot behind a receding obstacle)
- **Model:** a point following an obstacle that moves away at v_o, starting 0.5 m behind it at rest. The nominal tracks 0.3 m/s towards a goal behind the obstacle (≤ 5 m/s²), with |u| ≤ 10 m/s² and r = 0.15 m.
- **Same row and update as the FR3,** in two timings:
  - FR3 timing: obstacle moved first;
  - consistent timing: the row and the check use the same obstacle position.
- **Both barrier forms:** squared (h = p² − r²) and plain distance.

Minimum surface gap (mm) over 10 s, squared form, FR3 timing, dt 0.02 (γ = 40; γ = 12.3 is within 0.1 mm):

| v_o | β = 0.5 | 1 | 2.2 | 5 | 15 |
|---|---|---|---|---|---|
| 0.05 m/s | +8.0 | −0.93 | −1.00 | −1.00 | −1.00 |
| 0.1 m/s | +7.2 | −1.91 | −2.00 | −2.00 | −2.00 |
| 0.2 m/s | +8.3 | −3.53 | −4.00 | −4.00 | −4.00 |
| gap after 3 s, v_o = 0.1 | 190 | 73 | 17 | 0.9 | −2.0 |

- **Every run that reaches the barrier ends exactly v_o·dt inside it:** −1 / −2 / −4 mm. The distance form gives the same.
- **With consistent timing there are no violations** at any β, γ or v_o (at most one step at −10⁻⁶ mm).
- **β decides whether the barrier is reached in time.** At β = 0.5 the robot stays ≥ 7 mm away for 10 s. At β = 1 it reaches the barrier only after about 7 s of uninterrupted following (still 73 mm after 3 s). At β ≥ 5 it is there as soon as it has caught up with the obstacle (about 3 s). γ makes almost no difference.
- **H1** (high β lets the robot sit closer to the boundary, then a discrete overshoot): **half right.** High β does bring the robot onto the barrier quickly, but the penetration is not an overshoot from hard braking. It is the constant one-step obstacle offset v_o·dt, independent of β once the robot is on the barrier.
- **H2** (low β keeps ψ well above 0 while following): **confirmed.** ψ decays at rate β, so it stays large during a short encounter.
- **H3** (vanishes as dt → 0): **confirmed.** The penetration scales exactly with dt: −2.00 / −1.00 / −0.50 mm at dt 0.02 / 0.01 / 0.005 (v_o = 0.1, β = 15). It is a time-step effect of the obstacle-update order, not a flaw of the continuous-time HOCBF.

## Part B: FR3 (held-out moving, 100 runs each)
- **Outcomes:** 12.3/2.2 has 64 % safe success, 23 % violations, 11 % QP fail; 40/1 has 91 %, 1 %, 7 %. 12.3/2.2 violates and 40/1 is safe in 22 runs.
- **All 23 violations of 12.3/2.2 are at a moving obstacle that moves away from the link.**
  - The penetration never exceeds the obstacle's one-step offset: the gap at min h lies between −v_n·dt and 0, and is usually close to it (e.g. −2.05 vs. −2.11 mm, −2.19 vs. −2.28 mm, −0.79 vs. −0.82 mm).
  - One step before, ψ ≈ 0 (≤ 6·10⁻³) in all 23, so the arm is on the barrier.
- **While a moving-obstacle row is active:**

| Gains | Median ψ | Median gap | Steps with ψ < 0.1·γh | Steps with gap < 5 mm |
|---|---|---|---|---|
| 12.3 / 2.2 | 0.36 | 88 mm | 0.7 % | 4.3 % |
| 40 / 1 | 1.50 | 107 mm | 0.0 % | 0.7 % |

- **Example `plots/fr3_scenario_0016.png`** (hand vs. obstacle 3): the row is active in both runs for about 2 s.
  - 12.3/2.2 uses up ψ within that time and reaches the barrier (−2 mm).
  - 40/1 keeps ψ ≥ 0.2 and a gap ≥ 18 mm until the obstacle has passed.
- **H3 on the FR3** (5 violating scenarios with 12.3/2.2 at dt 0.01, plus the dt flags of `dt_sweep_findings.md`): min h shrinks by a factor of 2–3 in all of them, and 4 of 5 stay within the 10⁻⁴ tolerance. The remaining one is at −1.4 mm instead of −2.1 mm.

## Part C: static modes (grid data, no new runs)
- **The static surface is flat in β ≤ 5** because no obstacle moves: there is no one-step offset, so violations are 0 at every grid point.
- **What remains is the band result:** a larger β demands harder braking late (peak deceleration grows with γβ), so more approaches exceed the acceleration limit.
- **QP fails at β = 15 against β = 1** (mean over γ 4–40): default 7.8 vs. 3.0 %, bounds_dist 15.4 vs. 2.2 %, bounds_size 8.0 vs. 5.2 %.
- **At low β, timeouts take their place** (bounds_dist 15.8 vs. 6.4 %): the arm brakes earlier and stalls more often, so safe success barely moves.

## Summary table

| β | 1D min gap, v_o = 0.1 (gap after 3 s) | FR3 moving violations (grid, γ = 40) | FR3 median ψ while a moving row is active |
|---|---|---|---|
| 0.5 | +7.2 mm (190 mm) | 0 % | – |
| 1 | −1.9 mm (73 mm) | 0 % | 1.50 (40/1) |
| 2.2 | −2.0 mm (17 mm) | 9 % | 0.36 (12.3/2.2) |
| 5 | −2.0 mm (0.9 mm) | 43 % | – |
| 15 | −2.0 mm (−2.0 mm) | 50 % | – |

## For the supervisor
- **Mechanism:** the rollout updates the obstacle before building the QP row but checks h against the same updated position, so for a receding obstacle the barrier sits v_o·dt (≤ 2.5 mm here) too far ahead. High β lets the arm drain ψ and sit on the barrier within an encounter; low β (slow pole 1/β ≈ 1 s) keeps ψ well above 0 until the obstacle has passed. 1D figures: `plots/sim1d_min_gap.png`, `plots/sim1d_timeseries.png`; FR3: `plots/fr3_scenario_0016.png`.
- **It is a time-step effect, not a flaw of the HOCBF:** the penetration equals v_o·dt, halves with dt, and disappears with consistent timing. Part of the 40/1 advantage in moving is therefore an artefact of the simulation's update order. On the real robot (1 kHz, measured obstacle positions) the effect would be about 20× smaller.
- **Possible fix (not done):** build the row with the obstacle at time k instead of k + 1, or add a margin of |v_o|·dt to h. Either would remove these violations for every β and make the comparison of gains in moving fair. It changes the benchmark, so it needs a decision.
