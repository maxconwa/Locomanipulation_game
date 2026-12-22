# 5. Learner: Isaac (skrl RewardShareMAPPO) against the port (ppo.py, train.py)

**Result: I found no learner difference that could stop walking.** Every rule I compared reads the same. The remaining
differences are rounding, logging and random numbers. The logs separate before the learner has made one update: in the
first rollout the port already has 2.2x the leg e-stop trips. That points to the environment, not the learner.

Labels: [read] = seen in code; [measured] = from logs or checkpoints; [inferred] = my conclusion.
Isaac code is at 8620115. `T/` = source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/,
`M/` = source/locomanipulation_mjx/. skrl's mappo, memory base, scaler, KL scheduler and gaussian files are
byte-identical in both venvs [measured]. The runs' agent.yaml differ only in log paths and close_environment_at_exit.

## Differences, by likely effect on walking

### 1. The two learners see different data, from the first rollout on (cause outside the learner)
All [measured], one run each.

| what | when | Isaac | port |
|---|---|---|---|
| leg e-stop trip starts per env step | rollout 1, before any update | 0.00047 (~93 events) | 0.00105 (~206) |
| the same | 0.5k-7k | 0.0093 -> 0.0044 | 0.0109 -> 0.0058 (x1.15-1.3) |
| ankle pitch velocity, std (rad/s, true, critic dims 57, 63) | 0-9.6k | 1.43, 1.40 | 2.43, 2.32 |
| the same | 9.6-19.2k | 1.33, 1.33 | 2.56, 2.40 |
| right elbow, mean / std from default (rad, critic dim 49) | 0-9.6k | 0.10 / 0.47 | 0.29 / 0.67 |
| the same | 9.6-19.2k | 0.25 / 0.72 | 0.65 / 1.03 |
| left elbow (dim 42) | 9.6-19.2k | 0.25 / 0.73 | 0.30 / 0.72 |
| knees, mean from default (rad) | 9.6-19.2k | +0.14 | -0.10 (straighter) |

- Isaac's rollout-1 trips are nearly all position trips (10.0 envs tripped per step, against 0.46 for velocity). The
  port does not log the kind.
- The right elbow: the arms' actor is frozen, with tiny outputs, in both runs. So the left/right asymmetry must come from
  the base arm controller, the goals or the right arm's plant [inferred].
- The brief calls the legs' scaler at 9.6k "close". It is for most inputs (median std ratio 0.996), not for the ankle
  pitch velocities (1.70x, 1.65x).
- Could stop walking: maybe. Noisy ankles and more trip penalties make moving dearer. Real: high for the velocities and
  the elbow; medium for the rollout-1 trips, since each run has its own random initial actor. Matters: medium, not shown.
- Cheapest test: one fixed initial actor in both simulators, 48 steps, 4096 envs; compare trips by kind and joint, and
  ankle velocity std.

### 2. The reference is a fast run: "cos at 30k" is a weak pass mark
Isaac's cos [measured, means over 1000 steps]:

| run | 20k | 30k | 40k | 50k | 60k | 80k |
|---|---|---|---|---|---|---|
| PaperV3_100Hz (baseline; brief for 30k, 50k; my table for 40k) | 0.15 | 0.78 | 0.91 | 0.88 | - | - |
| V4_ArmsIKOnly, 100 Hz | 0.05 | 0.21 | 0.44 | 0.74 | 0.81 | 0.69 |
| V4_ArmsFastResidual, 100 Hz | 0.19 | 0.10 | 0.24 | 0.33 | 0.45 | 0.79 |
| PaperV3_200Hz | -0.12 | -0.19 | -0.11 | -0.06 | 0.03 | 0.72 |
| PaperV3_HeightHeelToe, 500 Hz | -0.02 | -0.15 | -0.08 | -0.04 | 0.01 | 0.62 |
| PaperV2 gait_sym_v2 | 0.11 | 0.78 | 0.89 | 0.84 | 0.80 | 0.84 |

- V4_ArmsIKOnly's env.yaml differs from the baseline's in two arm settings only (curriculum_drop, residual_gain). The
  arm residual is off through the warm start [inferred from its ramp], so it is close to a repeat. I did not check which
  commit it ran.
- All six Isaac runs MOVE by 25k (speed_ratio 0.61-0.97). The port's is 0.16 from 20k on. So timing alone does not
  explain the port, and speed_ratio at 15-25k is the better early mark.
- Real: high. Matters for judging any fix: high. Not a cause.

### 3. Random keys shared between observation noise and reset draws (port only)
- M/locomanipulation_mjx/env.py `_observe` uses fold_in(key, 1); the next `_step` uses split(key, 7)[1] as k_reset. In
  jax 0.10.2 with threefry_partitionable (default True) split(key, n)[i] equals fold_in(key, i) (random/threefry2x32.py)
  [read]. `_observe` then takes split(., 5) and `_episode` split(., 8), so five subkeys coincide.
- Effect: an env's noise at step t is tied to its new-episode draw at t+1, used only if it resets then. The noise keeps
  its distribution, and the action keys come from a separate branch. Isaac: one torch stream.
- Walking: no. Real: high from code, not run. Matters: very low. Test: compare the two keys on the CPU.

### 4. Scalers in single precision
- Isaac: float64 mean, variance, count (skrl running_standard_scaler.py). Port: float32 (ppo.py `scaler`, `fit`).
- Same batch statistics through both for 2500 batches (synthetic): mean off by at most 3e-5 std, std by 8e-7 relative
  [measured, numpy; not XLA's own sums]. In the checkpoints the only trace is the count: 39321600 against 39321601.
- Walking: no. Real: high. Matters: very low.

### 5. Matrix precision
- Isaac: set_float32_matmul_precision("high") (scripts/skrl/train.py), so TF32 is allowed, and a hand-written LSTM in
  the update (recurrent.py's own note: about 1e-4 on gradients). Port: JAX's default; I did not check what XLA picks.
- Walking: no. Matters: very low. Test: the single-precision test below.

### 6. Logging only
- Isaac logs std before clamping the parameter to its bound, the port after: 0.603 against 0.600 early on.
- Episode length: Isaac's tracker averages recent episodes, the port those ending in the rollout. They agree within 5 %
  to 6k.
- The port cannot stop on a non-finite action as Isaac does; it treats a non-finite state as a fall.

## Which statistic diverges first [measured]
Each column is the mean over the window ending at that step (starts: 240, 480, 1008, 3024, 5040, 7008, 9024, 11040).
Isaac does not log KL or gradient norm; neither run logs explained variance.

| to step | 480 | 1008 | 2016 | 4032 | 6000 | 8016 | 10032 | 12000 |
|---|---|---|---|---|---|---|---|---|
| legs own-head loss, Isaac | 7.06 | 2.73 | 1.87 | 1.29 | 1.17 | 1.29 | 1.70 | 0.65 |
| port | 9.85 | 5.02 | 1.96 | 1.46 | 1.37 | 1.13 | 1.15 | 1.45 |
| legs policy loss x1000, Isaac | -4.01 | -3.97 | -4.12 | -4.70 | -5.00 | -4.95 | -4.07 | -4.84 |
| port | -3.86 | -3.59 | -3.77 | -4.06 | -4.18 | -4.50 | -5.11 | -4.32 |
| symmetry loss x1000, Isaac | 2.25 | 1.52 | 1.52 | 2.36 | 3.02 | 3.51 | 4.43 | 3.96 |
| port | 2.30 | 1.50 | 1.45 | 2.21 | 2.84 | 3.22 | 3.39 | 3.79 |
| leg trips x1000, Isaac | 9.3 | 8.5 | 7.2 | 6.2 | 5.0 | 3.8 | 2.0 | 1.3 |
| port | 10.9 | 10.0 | 8.7 | 7.2 | 6.4 | 5.3 | 3.5 | 2.0 |
| episode, s, Isaac | 1.55 | 1.77 | 1.85 | 1.98 | 2.16 | 2.48 | 4.22 | 10.0 |
| port | 1.53 | 1.76 | 1.86 | 1.97 | 2.06 | 2.35 | 2.86 | 4.28 |
| speed_ratio, Isaac | 1.70 | 1.65 | 1.57 | 1.55 | 1.48 | 1.07 | 0.46 | 0.35 |
| port | 1.73 | 1.72 | 1.63 | 1.58 | 1.57 | 1.43 | 0.91 | 0.35 |
| cos, Isaac | -0.004 | -0.002 | 0.002 | 0.016 | 0.026 | 0.023 | 0.050 | 0.053 |
| port | -0.014 | -0.016 | -0.011 | 0.009 | 0.016 | 0.024 | 0.041 | 0.019 |

Order of divergence:
1. Rollout 1: leg trip starts (environment, no update yet).
2. About 430-1200 steps: the legs' own-head value loss, up to 2.8x Isaac's in 200-step means, back to about 1.1x by 1.4k.
   First learner statistic to part. More trip penalties may explain it [inferred]. One seed each, and it is spiky.
3. 0.5k-8k: the legs' policy loss is 4-25 % smaller; cos rises about half as fast from 3k to 7k.
4. From 5k: episodes are shorter; learning to stand comes 1-3k steps late.
5. At 12k both are at speed_ratio 0.35. Then Isaac's rises (0.49 at 14.4k, 0.78 at 19.2k) and the port's keeps falling
   (0.21, then 0.18). The port stands still.

Not diverging before 12k: the learning rate (0.000132, 0.0001, then the 0.001 cap from update 4 in both; update 3 differs
by one factor of 1.5), entropy (within 1.2 %), std (0.60 and 0.59). At 12-31k the rate is 0.00075-0.001 in both. The
first update takes no legs step in the port; Isaac's zero losses there show the same. The legs' scaler counts give the
first-epoch batches skipped by the early stop: 3 and 3 by 9.6k, 6 and 8 by 19.2k, 9 and 11 by 28.8k (Isaac, port).

## Same on both sides
[read], and covered by the 3-update test where marked (t):
- 48-step rollouts, 5 epochs, 4 minibatches of 1024 whole env sequences, fixed env order, no shuffling (t: order, N=16)
- Gaussian policy; the learner keeps the unclipped action and its log-prob; the env clips at 10; mean action to the env
- initial std 0.60 legs, 0.1 arms; per-agent log std bounds applied after each update (t: the bounds)
- entropy summed over actions, 0.01 legs, 0 arms (t); ratio and value clip 0.2, value loss scale 1, heads summed (t)
- GAE 0.995 / 0.975, legs cut at falls and time-outs, arms at falls only; advantages normalized over the whole batch per
  agent; combined value V_own + lambda x the other's V_track, last lambda from the state after the rollout (t)
- time-out bootstrap: value of the post-reset state (both, a shared flaw), ending episode's lambda; critics have no memory
- raw returns (no value scaler), no reward scaling
- observation and state scalers fitted in epoch 1 only, per minibatch, before use; clip 5, epsilon 1e-8 (t)
- LSTM: stored first state, zeroed after an episode's last step, cell cap 1 after each step, skip connection (t)
- initial weights: torch's default ranges for linear and LSTM layers; arms' last layer x0.01 with zero bias
- gradient norm 1.0 over actor and critic together, per agent; Adam 0.9 / 0.999 / 1e-8 (t)
- KL per minibatch, rate step per epoch, factors 2 and 1.5, limits per agent, start 0.001; early stop at 0.03, legs only (t)
- warm start: arms' actor and std frozen, rate held, critic and scalers still train (t). Checkpoints agree: arms' actor
  weight norms are constant from 9.6k to 28.8k in both runs
- symmetry loss: mirror maps from Isaac's own function, weight 0.25, zero start memory, raw observations mirrored before
  scaling, std term 0.5 (t)

## What the 3-update test does not cover, and what I found there by reading
- Initial weights: same distributions (a separate test checks ranges and spread). The draws differ despite seed 42.
- Action sampling: mean + std x normal, a new key per iteration, step and agent. No reuse found, except item 3.
- Hand-over in train.py: obs, memory and value from before the step are stored with that step's action, reward, done and
  lambda; `first` is the memory before step 0; last obs and lambda come from after step 47. No off-by-one.
- Donated buffers: `learn` donates only the learner state; the step donates only env state and rollout. None is read
  after donation.
- env.py's bootstrap inputs: lambda is read before the reset, lambda_next after it, critic state after it, as in Isaac.
  A fall and a time-out in one step set both flags in both. Isaac's terrain-edge time-outs do not exist in the port
  (0.01 at 25k in Isaac's Episode_Termination log, 0 before 16k).

## Test to build (not run): one batch through both learners in single precision
1. Take a real rollout: 48 steps x 4096 envs from the port, with the learner state before the update and last_states,
   last_lambda and warm. One batch from the warm start, one from about 10k.
2. Load the same weights and scalers into RewardShareMAPPO through ppo.to_torch, with fresh optimizers in both. Fill skrl's
   memory through record_transition, giving it the stored actions, log-probs and values.
3. Run in float32 on the GPU, fused LSTM and TF32 on, as training did. Repeat Isaac's side in float64 as the reference.
4. Compare, in this order: targets and advantages; per-minibatch losses, KL and unclipped gradients per layer (cosine and
   relative norm); weights after 1 minibatch, 1 epoch, 1 update; scalers; rate.
5. Pass: the port's distance from the float64 reference is no larger than Isaac float32's own distance from it.

The existing test already compares, in float64 on the CPU, for 16 envs and random inputs: acting means and log-probs; the
legs' losses; weights, scalers and rates of both agents after each of 3 updates; frozen and released arms; cut epochs. New
here: float32, the GPU paths (fused LSTM, TF32), 4096 envs, real data, the arms' losses, gradients seen directly, and the
rollout exactly as train.py builds it.

## Not checked
- Nothing was run on the GPU or compiled in JAX. The same-in-code claims outside (t) rest on reading.
- Whether the rollout-1 trip gap survives equal initial weights.
- One seed per side: the divergence order could change with another seed.

I briefly kept a script and a cache of the TensorBoard values in the scratchpad, against the one-file rule; both are deleted.
