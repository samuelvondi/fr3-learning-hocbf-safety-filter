# RL policy in front of the CBF-QP filter: findings

Goal: can a learned nominal (idea: Cheng et al., AAAI 2019) beat the PD nominal on the hard env (S1)? The filter is always the 40/2 full stack: `nn_g12_fallback_recover --const-gains 40 2 --recover-beta 200 --joint-limit-mode brake --brake-margin 0.05 --nominal-ns-damping 20 --qp-fail-backup stop`, N = 1, measured timing, `--qp-backend osqp_direct`. Data and scripts in `data/rl_cbf/`. Status 2026-12-11.

Numbers are safe success / violation / QP fail / timeout in % of runs. One seed per run. Sets A and B have not been used.

## Summary

- **No learned policy beats 40/2 so far.** Reference on val (150 runs): 40/2 = 61 / 0 / 20 / 19 (60 s cap), 60 / 0 / 19 / 21 (30 s cap).

| Run | Nominal u_nom | Steps | Val at the end |
|---|---|---|---|
| B, discount 0.998 | PD + NN | 10M | 52 / 0 / 15 / 33 |
| B, discount 0.9995 | PD + NN | 7M (stopped) | 39 / 0 / 17 / 45 |
| A + u_bar | NN + u_bar | 4M (stopped) | 3 / 0 / 13 / 84 |
| A + u_bar, stage 1 | NN + u_bar | 4M → 14M | 15 / 0 / 22 / 63 |
| A, stage 2 | NN | 14M → 16.2M (stopped) | 10 / 0 / 22 / 68 |

- **Both B runs are invalid as a test of PD + NN:** a trainer error made deadlocks look valuable (Part 3).
- **The pure NN learns to approach but not to finish.** After stage 1, 82 of its 95 stuck runs reach the goal when 40/2 takes over after 30 s.
- **Stage 2 stalled because its updates were too few and too small**, so it says little about its reward (Part 6).
- **The bar is above 40/2:** holding still for 2 s and then running 40/2 gives 66 / 0 / 15 / 19 (Part 7).

## Part 1: environment and check

- `sim/gym_env.py`: one `step()` = one control step of `rollout_one_policy`, built from the same functions; only u_nom comes from the policy. Variant `direct` (A): u_nom = 40·tanh(NN), optionally minus the null-space damping. Variant `residual` (B): u_nom = u_PD + 40·tanh(NN).
- Check (`check_env.py`): with the PD as nominal, both variants reproduce the recorded 40/2 runs bit for bit on all 200 scenarios of set A (400 runs, 304 196 steps).
- Eval CLI: opt-in `--rl-policy X.npz`. Default path bit-identical on 10 scenarios; with a policy it equals the env bit for bit (`check_cli_policy.py`).
- Observation (94-D; 104-D for B): q, dq, goal error (Cartesian and J⁺e), per obstacle the position, half axis, velocity, radius, closest surface distance and normal. Fixed scaling. B also gets the smoothed target error and u_PD.
- Scenarios: the 1000 ES training scenarios, 850 for training and 150 held out as val (fixed split).
- Speed: ~1800–2000 steps/s with 12 workers (the fastest count), i.e. ~1.5 h per 10M steps. The simulation takes ~85 % of the time.

## Part 2: reward

- Used: 10 per m of progress, −w_c‖u_safe − u_ref‖², −w_a‖ddq_cmd‖², success +10, QP fail −10, violation −20, timeout 0.
- The spec's w_c = 1e-4 makes standing still optimal: mean val return 40/2 −2191, standing still −4. With w_c = w_a = 1e-6, and w_c only on the barrier part, it is +7 against −4. For the pure NN, w_c is charged on everything between the NN's own request and u_safe, so that u_bar costs too.
- Discount 0.998 values a success at 8 s at +4.4 but an early QP fail at −8.3; 0.9995 from the second run on.
- Training and val episodes are capped at 30 s from the second run on (40/2: about half instead of 65 % of the steps are spent in deadlocked runs).

## Part 3: variant B (PD + NN), and a trainer error

| Steps | B, discount 0.998 | B, discount 0.9995 |
|---|---|---|
| 0 | 61 / 0 / 19 / 19 | 61 / 0 / 19 / 21 |
| 2.0M | 56 / 1 / 21 / 22 | 55 / 0 / 15 / 29 |
| 5.0M | 58 / 0 / 17 / 25 | 57 / 1 / 16 / 27 |
| 7.1M | 57 / 0 / 17 / 26 | 39 / 0 / 17 / 45 |
| 10.0M | 52 / 0 / 15 / 33 | – |

- QP fails turn into deadlocks. First run at 10M against 40/2: 10 runs gained, 23 lost; 20 of the lost runs go from success to timeout. In those 20, switching the NN off after 30 s lets 14 reach the goal, leaving it on none (`diag_B_deadlocks.py`).
- The filter does not cancel the NN: a median 93 % of the residual reaches the robot (`diag_B.py`).
- **Cause (`diag_critic.py`):** the trainer treated a timeout as a cut-off episode and filled in the critic's own estimate, although the spec says timeout = 0. That estimate confirmed itself: in stuck runs the critic predicts +6.4 right up to the cap (really ~0), against +8.3 two seconds before a success. Fixed: a timeout is now a terminal state with reward 0.

## Part 4: variant A (pure NN) with u_bar

- u_nom = NN + u_bar − 20·(I − J⁺J)·dq. u_bar is a second network with the past corrections of the stack, refitted after every PPO iteration to decay·u_bar + (u_safe − u_nom). Cheng et al. sum them without forgetting (decay 1).
- **Decay 1 drives the arm into deadlocks.** Test with a fixed goal-seeking policy, 36 training scenarios, 10 s, after 15 refits (`check_ubar_decay.py`):

| | no u_bar | decay 0.5 | 0.8 | 0.9 | 1.0 (Cheng) |
|---|---|---|---|---|---|
| safe successes of 36 | 21 | 22 | 11 | 15 | 0 |
| mean ‖u_bar‖ (rad/s²) | 0 | 23 | 29 | 32 | 76 |

  Likely reason: the QP only corrects away from obstacles, so a pure sum never shrinks again. The counts vary by several runs between refits; decay 0.5 was used.
- After 4M steps: val 3 / 0 / 13 / 84. The mean goal distance at the end fell from 85 to 19 cm, but most runs park ~13 cm short (`diag_A.py`): the last 11 cm pay +1.1, a QP fail costs −10, and with exploration noise training sees almost no success (0 of 60 test runs; 5 without noise).

## Part 5: stage 1 (from 4M)

Changes: near-goal bonus 8·(increase of exp(−d / 0.1 m)), and 5 cm counts as the goal in training. Val keeps 2 cm.

| Steps | Train success (5 cm) | Train QP fail | Val (2 cm) |
|---|---|---|---|
| 4.0M | – | – | 3 / 0 / 13 / 84 |
| 6.0M | 36 | 13 | 7 / 0 / 13 / 79 |
| 8.1M | 44 | 12 | 3 / 0 / 14 / 83 |
| 10.1M | 45 | 16 | 7 / 0 / 21 / 71 |
| 12.1M | 50 | 18 | 16 / 0 / 18 / 66 |
| 14.0M | 53 | 20 | 15 / 0 / 22 / 63 |

- It works in part: with the 5 cm goal the final policy solves 49 % of val. From 11M on, fewer timeouts mostly mean more QP fails.
- What the 95 val timeouts are stuck on (`diag_stage1_end.py`):
  - 41 have no active barrier: typically 5 cm from the goal, where the NN (26 rad/s²) and u_bar (17) hold each other in balance.
  - 54 press against an obstacle: typically 14 cm from the goal.
  - If 40/2 takes over after 30 s: 82 succeed, 10 time out, 2 QP fail, 1 violation. So most are not trapped; the NN lacks the final approach.
- u_bar has no clear benefit: val without it 10 / 1 / 24 / 65. ‖u_bar‖ grew from 12 to 23 rad/s².
- QP fails come early: quartiles 1.1 / 1.2 / 1.7 s.

## Part 6: stage 2 (from stage 1), and why it did not work

Changes, all at once: no u_bar; 2 cm goal in training; near-goal bonus 12·(increase of exp(−d / 0.05 m)), taken back on a QP fail or violation; GAE λ 0.95 → 0.99; 4× more steps per update (49 152) and batch 4096; learning rate 3e-4 → 1e-4; noise std 0.23 → 0.10 (±9 → ±4 rad/s²). Stopped after 2.2M of 5M steps:

| Steps | Train success (2 cm) | Train QP fail | Train timeout | Train reward | Val |
|---|---|---|---|---|---|
| 14.0M | – | – | – | – | 10 / 1 / 24 / 65 |
| 14.6M | 19 | 23 | 57 | 5.9 | 9 / 0 / 23 / 68 |
| 15.1M | 15 | 26 | 59 | 4.5 | 9 / 0 / 24 / 67 |
| 15.7M | 18 | 22 | 61 | 5.9 | 10 / 0 / 23 / 67 |
| 16.2M | 16 | 24 | 60 | 5.3 | 10 / 0 / 22 / 68 |

- **The policy hardly changed.** Its output moved by 3.9 rad/s² on average over 2.2M steps, against 17.1 over the last 1.9M steps of stage 1 (output size ~39 in both).
- **Too few updates:** 44 in 2.2M steps; stage 1's settings would have made 176.
- **Too small updates:** the KL per update was 0.012 (stage 1: mostly 0.02–0.03). KL is measured relative to the noise, so 2.3× less noise also makes the same KL a 2.3× smaller change of the output. Together with the lower learning rate this gives roughly 3× smaller steps.
- It also started lower (10 instead of 15 % safe success), because the NN had been trained together with u_bar.
- **What this does not show:** that the new reward, the 2 cm goal or the longer credit window are wrong. The changes were made together and the policy barely trained on them.
- Next time: keep the update size up (learning rate 3e-4, at most 2× more steps per update, less noise reduction) and change fewer things at once.
- The run data was deleted on 2026-12-11; this table is what remains. The code changes are not in the stage 1 commit (2a49c75).

## Part 7: trivial baseline "wait, then 40/2"

Hold still behind the same stack for T seconds, then 40/2. Val, 60 s cap (`diag_wait.py`):

| T | Val | Gained / lost vs 40/2 | McNemar p |
|---|---|---|---|
| 0 (40/2) | 61 / 0 / 20 / 19 | – | – |
| 2 s | 66 / 0 / 15 / 19 | 16 / 8 | 0.15 |
| 4 s | 65 / 1 / 15 / 19 | 14 / 7 | 0.19 |

- The moving obstacles pass once and never come back, so a policy can gain just by waiting. A learned policy that only reaches ~66 % may have learned no more than that.
- Even standing still, 17 of 150 runs end in a QP fail within 4 s.

## Next step (agreed in outline, not started)

- Imitation: train the NN on successful 40/2 runs of the training scenarios, let it drive and have 40/2 label the states it drifts into, then improve it with PPO (critic first, with the policy fixed).
- The NN's ±40 rad/s² limit is no obstacle: 40/2 with that limit on the imitation target has the same outcome in 149 of 150 val runs (`diag_imit_target.py`).
- Still open from the spec: evaluation on sets A and B, trajectory plots, the no-filter ablation.
