# Observations and state: port against Isaac

Port at 83310b9; Isaac at 8620115 (`I/` = source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/,
`P/` = source/locomanipulation_mjx/locomanipulation_mjx/). Read = read in code; measured = computed from saved files.
No simulation was run. main's later commit 510f090 does not touch the observation files.

**Result: one real bug, the hip rolls' reported angle and speed are one step old while the drive is rigid, i.e. for every env
through the whole warm start. I rate it "maybe, probably not alone" as the cause. No sign error, permutation or other shift found.**

## 1. Rigid hip rolls are reported one step (10 ms) late: REAL BUG

- Isaac: I/hip_roll_drive.py:146-150 `reported()` returns the rotor only where `placed & ~rigid`, **the link's current
  state otherwise**. Used by mdp/observations.py:58, 69 and by the velocity low-pass (locomanip_marl_env.py:507).
- Port: P/env.py `_reported` returns `rotor.pos/vel` for **every** env. In P/actuation.py `HipRollDrive.__call__` a rigid env's
  rotor is set to the q, dq it was *called with*: the link **before** the physics step. `_step` stores that
  (`"rotor": {x: drive[x] ...}`) and `_observe` reads it after the step. Same path in `_sample` (the 20 Hz filter's input).
- Which envs: `warm_start_rigid: True`, so all envs until the gate passes (Isaac logs rigid_prob 1.0 to at least 28.8k). The
  port's gate never passes if walking never starts, so its legs train on it throughout. After it: the 20 % rigid envs.
- What is affected: `joint_pos` and `joint_vel` of left/right_hip_roll in BOTH actors (4 of 94 legs inputs). Not affected:
  the critic (reads the link), rewards, the PD, elastic envs, the first observation after a reset (rotor = link there).
- Why the tests pass: test_observations.py stubs `reported` with a rotor for every env and feeds Readings by hand;
  test_actuation.py compares only `_integrate_rotors`. Nothing tests `_reported`.
- Size, measured on Isaac's recorded walking (scratchpad/replay.npz: agent_124800, 256 envs, rigid), RMS:

  | hip roll | moving | standing |
  |---|---|---|
  | angle error from one step | 0.0044 rad (encoder noise: +-0.003 uniform, 0.0017 RMS) | 0.0006 rad |
  | filtered speed, error to the true speed: Isaac's / with the extra step | 0.089 / 0.190 rad/s | 0.019 / 0.038 rad/s |
  | speed noise, 0.6 x abs(dq), for scale | 0.26 rad/s | 0.036 rad/s |

  The 20 Hz filter alone lags about 11 ms (computed); the port's hip-roll speed lags about 21 ms.
- Could it stop walking? **Maybe.** Mechanism (inferred): hip roll is the lateral balance joint, so its damping feedback gets
  about twice the lag. joint_noise.py says policies lean on this lagged signal and that it rings.
  Against it being the whole cause: the speed error is below the recipe's own noise, and Isaac's policy still walks here
  (cos 0.87-0.88 with "all off"). That probe also ran with this bug: "drive off" means rigid, so the bug is in 100 % of its
  envs. No probe so far has been free of it.
- Confidence: real 99 % (read on both sides); matters for take-off about 15-20 %.
- Fix: in `_reported`, use the rotor only where `~rigid`, else d.qpos/d.qvel (needs e["rigid"] passed in).
- Cheapest test: a unit test that steps once with rigid=True and requires reported == d.qpos[hips]. Then rerun
  `probe_policy.py` before/after (minutes), and one training run to 30k.

## 2. Small differences, not causes

| Difference | Isaac | Port | Matters |
|---|---|---|---|
| Noise on projected_gravity | drawn anew for each group (lowstate_imu.py:123-127, called per term) | one draw shared by legs and arms (`_observe`) | no, 0.05 deg |
| First arm goal's age | 0.01 s | 0 | no (in DIFFERENCES.md) |
| Arm goals from slots | all served at once | 96 a step | no: `Peaks/waiting_max_s` is 0 to 48k in the failed run |

## 3. Scaler check for signs, permutations and statistics (measured)

Compared means as well as spreads, agent_9600 and agent_19200, all 94 / 119 / 140 inputs.
- Correlation of the means over inputs: legs 0.963, arms 0.987, critic 0.975 at 9.6k; legs 0.907 at 19.2k. No pattern of a
  sign flip or a permutation. Limits: this cannot see a swap of inputs with near-zero means, nor a time shift. Isaac's policy
  walking in the port is separate evidence against a sign error or permutation in the actors' inputs.
- The inputs that do differ look like behaviour or plant, not observation errors (inferred: actor and critic show the same
  numbers, and the critic reads the simulator directly):
  - **Ankle-pitch speed is 1.7x Isaac's at 9.6k** (std 2.84 vs 1.67 rad/s), 1.8x at 19.2k, about 2x in the 38-48k window
    (3.1 vs 1.5). Present before either run walks. For the physics/actuation readers.
  - **Knees**: mean over each 9.6k window, relative to the default pose: 9.6-19.2k Isaac +0.14, port -0.10 rad; 19.2-28.8k
    +0.24 vs -0.08. The port stands on straighter knees, and its knee action mean is -0.56 against about -0.02.
  - Right elbow std 1.43x at 9.6k (0.675 vs 0.472 rad). Not explained.
- Commands: the port observes "stand" more often (28.8-48k: 0.28 vs Isaac 0.22). A simulation of the command process with the
  port's own fall rate gives 0.27, with Isaac's 0.23: more falls, hence more pre-pose starts that stand. Consequence, not cause.

## 4. Same on both sides (read)

- Config: the resolved env.yaml of the two runs is equal except paths, viewer and log_dir: same terms, order, noise, 100 Hz,
  decimation 1.
- Order of a step: action and target rate, physics, counters +1, dones, gate, rewards, resets, pushes, velocity command, arm
  command, observations. Rewards read the command from BEFORE this step's resample, the next observation the one after; both
  sides alike. The arm command sees the new velocity command on both.
- Body state: poses and velocities are recomputed from the post-step qpos/qvel, not MuJoCo's one-step-old xpos. Linear velocity
  is the pelvis centre of mass's, in the pelvis frame; gyro and gravity are the torso IMU's.
- Gait clock: episode step x dt mod 0.7 s, runs on while standing but reads phase 0 for both legs, restarts at reset.
- Command observed is the low-passed one (tau 0.5 s), zeroed at reset, then one filter step before the first observation.
- Last action: legs, the bounded undelayed target in action units (the measured pose after a reset); arms, the residual.
- IMU: bias, lag (0 at 100 Hz), vibration from the target rate, 8 Hz filter; one sample per step; at a reset it restarts on
  the new state with target rate 0. The 20 Hz speed filter: same joints, same restart (its hip-roll input: section 1).
- Encoder offset: added to the reading, subtracted from the target, drawn per reset. Position noise uniform, speed noise
  after the filter, both per step.
- Critic: no noise, link states, true goals, both raw lambdas, computed at the same moment as the actors' observations.
- Terminal steps: `next_states` is the state AFTER the reset on both sides, and the time-out bootstrap uses it on both.
- The mirror spec used by the symmetry loss is main's own file and matches the term order and joint order.

## 5. Not checked

- Closed-loop effect of the hip-roll lag (needs a simulation).
- The arm goal's distribution and solver beyond what the observation reads; reward terms; physics.
- PhysX's values just after a reset were read in code only, not compared numerically.
- My earlier python calls: most had the CPU pinning but not OMP_NUM_THREADS=1, and two short config reads had no prefix.
