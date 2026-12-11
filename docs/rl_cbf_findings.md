# RL policy in front of the CBF-QP filter: findings

Goal: can a learned nominal (idea: Cheng et al., AAAI 2019) beat the PD nominal on the hard env (S1)? The filter is always the 40/2 full stack: `nn_g12_fallback_recover --const-gains 40 2 --recover-beta 200 --joint-limit-mode brake --brake-margin 0.05 --nominal-ns-damping 20 --qp-fail-backup stop`, N = 1, measured timing, `--qp-backend osqp_direct`. Data and scripts in `data/rl_cbf/`. Status 2026-12-11.

Numbers are safe success / violation / QP fail / timeout in % of runs. One seed per run. Sets A and B have not been used.

## Summary

- **No learned policy beats 40/2. Recommendation: stop the RL line.** Reference on val (150 runs): 40/2 = 61 / 0 / 20 / 19 (60 s cap), 60 / 0 / 19 / 21 (30 s cap).

| Run | Nominal u_nom | Steps | Val at the end |
|---|---|---|---|
| B, discount 0.998 | PD + NN | 10M | 52 / 0 / 15 / 33 |
| B, discount 0.9995 | PD + NN | 7M (stopped) | 39 / 0 / 17 / 45 |
| A + u_bar | NN + u_bar | 4M (stopped) | 3 / 0 / 13 / 84 |
| A + u_bar, stage 1 | NN + u_bar | 4M → 14M | 15 / 0 / 22 / 63 |
| A, stage 2 | NN | 14M → 16.2M (stopped) | 10 / 0 / 22 / 68 |
| Imitation of 40/2 | NN | – | 57 / 0 / 15 / 29 (rounds 1–5: 51–57 % safe) |
| PPO from the imitation, lr 3e-4 | NN | 2.1M (stopped itself) | 4 / 1 / 25 / 70 |
| PPO from the imitation, lr 3e-5 | NN | 1.5M | 53 / 1 / 16 / 30 |
| PPO from the imitation, lr 1e-5 | NN | 1.5M | 51 / 0 / 17 / 32 |

- **Both B runs are invalid as a test of PD + NN:** a trainer error made deadlocks look valuable (Part 3).
- **The pure NN learns to approach but not to finish.** After stage 1, 82 of its 95 stuck runs reach the goal when 40/2 takes over after 30 s.
- **Stage 2 stalled because its updates were too few and too small**, so it says little about its reward (Part 6).
- **Imitation works:** a pure NN that copies 40/2 comes close to it, not significantly worse (Part 8).
- **PPO cannot improve that NN, because it gets no measurable learning signal** (Part 9): its updates do as much damage as random changes of the same size, and the gradients of two independent batches do not agree.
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

## Part 8: imitation of 40/2

Goal: give the pure NN a good start for PPO. Script: `train/train_imitation.py`.

- Round 0: 40/2 drives on the 850 training scenarios; only its successes are kept (561 runs, 66 %). Rounds 1+ (DAgger): the NN drives, and the expert's answer is recorded at every state it visits. All data is pooled and the NN fitted again after each round.
- Four versions, each adding one change to the one before (the last one continues from the third one's NN):

| Version | Val safe success, last round (best) |
|---|---|
| Copies what 40/2 applies (u_safe) | 33 % (37 %) |
| + smoothed goal as an input (97-D observation) | 49 % (49 %) |
| + copies what the PD asks for, before the QP | 51 % (55 %) |
| + practice runs of 30 s instead of 12 s | 51 % (57 %) |

- **Copying alone fails:** 0 % after round 0 in the first two versions, 35 % in the third, although the error on the expert's own steps is only ~1 rad/s². Small errors add up and the NN leaves the states it knows.
- **The smoothed goal matters:** 34 val runs safe only with it, 11 only without (p = 0.001). The PD's command depends on it.
- **The PD command is easier to copy than u_safe:** average error 1.3 instead of ~5 rad/s². u_safe changes abruptly near obstacles.
- **Why 30 s practice runs:** with 12 s the NN was rarely corrected where it gets stuck. Its error there was 22–26 rad/s², against 1.3 on average; 19 of the 45 stuck val runs succeed when 40/2 takes over (`diag_imit_near.py`).
- **The differences between later rounds are noise:** on the 850 training scenarios rounds 2–5 all reach 66.7–67.6 %. On val they range from 57 to 51 % (round 5 alone is significantly below 40/2: 7 gained, 20 lost, p = 0.02), but 125 of the 150 val scenarios have the same result in rounds 1–5 (`diag_imit_rounds.py`).
- NN used from here on: round 2 of the last version (`data/rl_cbf/imit/target_pd_30s/policy_round_2.npz`), which has no violation in either set:

| | Val (150) | Training scenarios (850, seen in training) |
|---|---|---|
| 40/2 | 60 / 0 / 19 / 21 | 66.0 / 0.2 / 20.2 / 13.5 |
| imitated NN | 57 / 0 / 15 / 29 | 67.6 / 0.0 / 17.8 / 14.6 |

  On val: 11 runs gained, 16 lost, p = 0.44. Val is not unusually hard: 40/2 gets 60–61.5 % on val, set A and set B.

## Part 9: PPO from the imitated NN, and why it does not work

Setup: 0.5M steps with the policy fixed, to train the critic; then PPO with GAE λ 0.98, 24 600 steps (~40 episodes) per update, noise std 0.15 (±6 rad/s²), no near-goal bonus, no u_bar.

**Learning rate 3e-4: collapse.** Val 57 → 5 % safe within 0.5M steps. The imitated NN reacts much more strongly to a weight change than the stage 1 NN (about 14× the KL for one step), so the updates overshot their KL limit 3–4×. Its output moved by 38 rad/s², more than its own size (32) (`diag_ppo_step.py`).

**Learning rates 3e-5 and 1e-5: slow decline.** 1M steps each. Mean policies on the 850 training scenarios, with a control whose weights were changed randomly, by the same output change as under PPO (3.4 rad/s²) (`diag_ppo_850.py`, `diag_ppo_random.py`):

| | Safe / violation / QP fail / timeout | Safe vs start: gained / lost |
|---|---|---|
| start | 67.6 / 0.0 / 17.8 / 14.6 | – |
| PPO, lr 3e-5 | 62.4 / 0.0 / 18.7 / 18.9 | 26 / 71 |
| PPO, lr 1e-5 | 62.8 / 0.1 / 18.6 / 18.5 | 14 / 55 |
| random change 1 | 61.3 / 0.2 / 19.5 / 18.9 | 6 / 60 |
| random change 2 | 62.0 / 0.4 / 18.8 / 18.8 | 13 / 61 |

- All four are worse than the start (p < 0.001), through new deadlocks. PPO is no better than chance.
- The policy wanders: successive 0.25M-step changes of its output are uncorrelated (cosine −0.20 to +0.07; `diag_ppo_drift.py`).

**There is no measurable signal in the gradient** (`check_gradient.py`). The NN runs unchanged for 492 000 steps (895 episodes). Agreement = cosine between the policy gradients of the first and second half:

| | Agreement |
|---|---|
| PPO as used (GAE 0.98) | −0.11 |
| GAE 0.95 | −0.07 |
| GAE 1.0 | +0.04 |
| control without signal (advantages shuffled) | +0.11 |
| control with a clear signal (smaller commands) | +0.90 |

- Signal-to-noise ratio per update: −0.007 ± 0.009. Even at the upper end (+0.01), 10× more data per update would only bring the agreement to ~0.1.
- Reading: around this NN, small random changes of the acceleration do not measurably change whether a run succeeds. The outcome depends mostly on the scenario, so PPO has nothing to learn from.
- Limits: this holds for this starting point and this kind of exploration (independent noise at every step, ±6 rad/s²). It does not show that no better policy exists.

## Open from the spec

- Evaluation on sets A and B: not run, because nothing beats 40/2 on val. Both sets are still unused by the RL work.
- Trajectory plots, and the no-filter ablation (only a 60 000-step test: every run ends in a violation).
