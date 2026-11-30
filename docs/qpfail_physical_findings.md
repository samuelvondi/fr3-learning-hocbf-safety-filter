# Are the remaining QP fails physically unavoidable?

2026-11-30, for the supervisor meeting on 2026-12-01. Best configuration: recover B = 200 + `--joint-limit-mode brake --brake-margin 0.05 --nominal-ns-damping 20`. Over the 460 runs: 92.6 % safe success / 0 % violation / 2.8 % QP fail (13) / 4.6 % timeout. Percentages are of the 460 runs.

The analysis is offline, from the existing failed-QP dumps and step logs (`data/joint_limits/qpfail_dump_ns20/`). Script: `data/joint_limits/analyze_qpfail_physical.py`. Output: `physical_nn_g12_fallback_recover_tol*.json` in the dump folder.

## Method

- **Each stop gets exactly one class:**
  - (a) solver failure: the max-margin LP or Clarabel finds the dumped QP feasible;
  - (d) infeasible or colliding start: min h < 0 at the start, a stop within the first 5 steps, or the scenario is in the all-fail set;
  - then (b) physically stoppable, (c) certified unstoppable, or (e) undetermined.
- **Stoppable (b):** some braking input brings the arm to rest within the joint limits without collision.
  - Limits: acceleration ±40 rad/s² (the input limit), plus the velocity and position box.
  - Same dt (0.02 s) and update as the rollout. h is checked on all real pairs, self-collision included, at every step until rest. Obstacles are static in all 13 scenarios, so the arm stays safe once at rest.
  - Collision means h < −10⁻⁴, the benchmark's violation tolerance. A second run with strict h ≥ 0 gives the same classes.
  - Backup policies, tried in this order:
    1. per-joint maximum deceleration;
    2. synchronized stop;
    3. trajectory optimization over N = 25 / 50 steps (sequential LP on linearised h, maximising min h, dq_N = 0).
- **Certificate (c):** a necessary condition, checked per pair. A collision is unavoidable if v_n² / (2 a_n,max) is larger than the distance left until h = −tol.
  - v_n is the closing speed.
  - a_n,max = max over the acceleration box of n·(J u + J̇ dq) + |v_t|²/r, taken at x_k. Treating it as constant along the stop is an assumption.
- **Earlier states:** the same tests are repeated from x_{k−1}, x_{k−5} and x_{k−10}. Those states come from the step logs, and x_k is checked against the dump.
- **Input-limit counterfactual:** the acceleration rows are scaled ×1.5 or ×2 and the brake rows are recomputed with the new limit. The QP is then checked again for feasibility.
- **All-fail set:** recomputed from the archived 460 runs of the four original controllers (`out/shards`: davide_online, fixed, nn, nn_g12_fallback). In 18 scenarios all four controllers stop with a QP fail. List: `data/joint_limits/all_fail18.txt`.

## Result

| Class | % of 460 | Conflicting rows (typical) | acc ×2 feasible | Overlap with the 18 |
|---|---|---|---|---|
| (a) solver failure | 0 % | – | – | – |
| (b) physically stoppable | 2.2 % (10) | 2–4 obstacle rows (+ self-collision row in 2) plus the joint box: acc 6, vel 6, pos 6 | 0.7 % (3) | 0 |
| (c) certified unstoppable | 0 % | – | – | – |
| (d) all-fail scenario | 0.7 % (3) | obstacle rows, self-collision 2, acc 2, pos 1, brake 1 | 0.2 % (1) | 3 |
| (e) undetermined | 0 % | – | – | – |

- **(b): which policy stops the arm from x_k.** Per-joint maximum brake: 5. Synchronized stop: 3. Trajectory optimisation, N = 25: 2 (scenarios 0502 and 0850).
- **No tested state is unstoppable.** All 13 stops can still be braked to rest from x_k, x_{k−1}, x_{k−5} and x_{k−10}. So the state did not become physically unrecoverable in the tested window, and not even at the failing step itself.
- **No pair comes close to the certificate.** The most demanding pair needs at most 0.5 m/s² of distance deceleration (v_n ≤ 0.18 m/s). The joints can deliver 9–24 m/s² along that normal, so at most about 5 % of the available deceleration is needed.
- **The input limit is not binding physically.** With the acceleration limit ×1.5 the QP becomes feasible in 3 of 13 stops, with ×2 in 4 of 13. So the infeasibility comes from the HOCBF rows: ψ = ḣ + γh with γ ≈ 10–30, several pairs active at once, and the joint box. The physical stopping problem is not what fails.
- **(d) are not colliding starts.**
  - All 13 start with min h ≥ 0.012, and every stop happens at step 75 or later.
  - The 18 all-fail scenarios fail at step 63–462 for the original controllers. In the best config, 12 of them are safe successes, 3 time out and 3 are QP fails (0340, 0343, 0514).
  - Those 3 are also physically stoppable: per-joint brake for 2 of them, synchronized stop for 1.
- **Fallback and recover at the failing step:** the fallback is active in 9 of 13 stops (6 of the 10 in (b), all 3 in (d)). Recover rows are active in 1 (0850).
- **Caveats:**
  - Kinematic model: double integrator with ±40 rad/s² as the only input limit (no torque or jerk limits).
  - h is checked at the sample times only, as in the benchmark.
  - "Stoppable" means safe, not task success. A stopped arm could still end in a deadlock, like the timeouts.

## For the supervisor

- **Physically impossible: 0 % of 460.** All 13 remaining QP-fail stops (2.8 %) start from states where a simple brake within the joint limits avoids every collision. At most 5 % of the available deceleration is needed.
- **Input limits are not the cause.** No stop is physically limited by the ±40 rad/s² box. Doubling it makes only 0.9 % (4) of the QPs feasible. The infeasibility is in the HOCBF constraint itself: it is more conservative than the physics.
- **Avoidable by acting earlier or differently: 2.8 % (all 13).** A braking backup (per-joint maximum brake or synchronized stop in 11 of 13, a short optimised stop in 2) would work even at the failing step. This argues for a backup CBF or backup policy that switches to braking when the HOCBF QP becomes infeasible.
