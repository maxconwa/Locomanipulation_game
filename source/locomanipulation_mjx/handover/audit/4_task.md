# Task logic: Isaac (8620115) against the port (83310b9)

**Result.** I found no task-logic difference (reward, clip, commands, curricula, resets, terminations) that explains the
failure. The logs show why it is not there: terms that depend on the task logic more than on contact match from the
first steps, while a few joint- and foot-level terms are 2-3x apart from step 100, with a near-untrained policy.
**Stepping separates at 6-10k**, long before the direction cos (20k), before any kernel stage moves (Isaac 16.2k) and
before the warm start ends (Isaac 39.7k). So look for the cause at or before 5-10k, in the plant or the learner.

Labels: READ = read in code. LOG = computed from the two runs' logs. INFER = my inference.

## 1. The legs' reward terms, Isaac / port (LOG)

Weighted, per second, mean over the 1000 steps up to each column. Terms at zero in both are left out (sport_gait, and
action_accel, feet_heel_toe, feet_touchdown_pitch, feet_impact_vel, walk_height, all x action_accel_scale = 0 here).
Isaac's value is the term's Episode_Reward over `arms/alive`'s, times 0.15 (alive pays exactly 0.15/s). This avoids the
300 s / mean-length step; the lengths it implies agree with the logged ones to about 7 %.
Caveat: Isaac's numbers are means over episodes that ended, so they lag by up to an episode (1.5-4 s to 10k, 28 s at 15k,
44 s at 20k, 95 s at 30k) and can over-weight falling envs. The port's are instantaneous over all envs. Up to 10k the
lag is negligible.

| term | 1k | 5k | 7.5k | 10k | 15k | 20k | 25k | 30k |
|---|---|---|---|---|---|---|---|---|
| track_lin_vel_xy | 1.503 / 1.531 | 1.443 / 1.443 | 1.446 / 1.450 | 1.467 / 1.492 | 1.499 / 1.560 | 1.383 / 1.441 | 1.300 / 1.237 | 1.297 / 1.252 |
| track_ang_vel_z | 1.421 / 1.434 | 1.427 / 1.428 | 1.428 / 1.430 | 1.419 / 1.430 | 1.396 / 1.414 | 1.378 / 1.327 | 1.352 / 1.231 | 1.299 / 1.224 |
| pose_target | 0.183 / 0.203 | 0.154 / 0.161 | 0.140 / 0.155 | 0.089 / 0.134 | 0.025 / 0.053 | 0.021 / 0.035 | 0.024 / 0.038 | 0.025 / 0.043 |
| pose_target_linear | -0.226 / -0.204 | -0.249 / -0.227 | -0.229 / -0.223 | -0.226 / -0.209 | -0.189 / -0.148 | -0.178 / -0.132 | -0.184 / -0.138 | -0.163 / -0.140 |
| heading_hold | 0.148 / 0.148 | 0.140 / 0.147 | 0.144 / 0.143 | 0.124 / 0.137 | 0.090 / 0.134 | 0.098 / 0.128 | 0.096 / 0.125 | 0.099 / 0.124 |
| feet_swing_height_tracking | 0.449 / 0.365 | 0.460 / 0.429 | 0.499 / 0.454 | 0.547 / 0.462 | 0.719 / 0.488 | 1.586 / 0.487 | 2.201 / 0.486 | 2.676 / 0.489 |
| contact | 0.670 / 0.611 | 0.653 / 0.615 | 0.656 / 0.633 | 0.656 / 0.656 | 0.649 / 0.647 | 0.719 / 0.645 | 0.776 / 0.646 | 0.814 / 0.646 |
| feet_pass | 0.032 / 0.027 | 0.035 / 0.035 | 0.042 / 0.036 | 0.068 / 0.037 | 0.146 / 0.047 | 0.186 / 0.046 | 0.208 / 0.039 | 0.220 / 0.040 |
| feet_distance | 0.420 / 0.394 | 0.478 / 0.463 | 0.472 / 0.468 | 0.477 / 0.477 | 0.493 / 0.491 | 0.482 / 0.497 | 0.476 / 0.493 | 0.468 / 0.483 |
| knee_distance | 0.448 / 0.419 | 0.489 / 0.468 | 0.490 / 0.469 | 0.483 / 0.473 | 0.481 / 0.478 | 0.482 / 0.495 | 0.485 / 0.493 | 0.479 / 0.480 |
| knee_standing | 0.507 / 0.523 | 0.513 / 0.500 | 0.469 / 0.417 | 0.334 / 0.350 | 0.238 / 0.275 | 0.224 / 0.243 | 0.236 / 0.256 | 0.223 / 0.271 |
| feet_stagger_standing | 0.382 / 0.392 | 0.443 / 0.470 | 0.434 / 0.458 | 0.348 / 0.452 | 0.206 / 0.260 | 0.184 / 0.223 | 0.205 / 0.241 | 0.198 / 0.259 |
| feet_load_balance_standing | 0.209 / 0.214 | 0.211 / 0.207 | 0.204 / 0.220 | 0.183 / 0.237 | 0.103 / 0.167 | 0.095 / 0.149 | 0.109 / 0.157 | 0.105 / 0.162 |
| orientation | -1.112 / -0.995 | -0.887 / -0.892 | -0.727 / -0.705 | -0.400 / -0.539 | -0.089 / -0.215 | -0.081 / -0.156 | -0.090 / -0.224 | -0.102 / -0.283 |
| lin_vel_z | -0.059 / -0.071 | -0.097 / -0.068 | -0.154 / -0.105 | -0.187 / -0.113 | -0.066 / -0.050 | -0.056 / -0.031 | -0.047 / -0.041 | -0.040 / -0.041 |
| ang_vel_xy | -0.247 / -0.224 | -0.199 / -0.196 | -0.187 / -0.196 | -0.137 / -0.154 | -0.050 / -0.054 | -0.048 / -0.035 | -0.047 / -0.042 | -0.045 / -0.044 |
| ang_vel_xy_standing | -3.172 / -2.802 | -2.470 / -2.427 | -2.296 / -2.442 | -1.560 / -1.875 | -0.324 / -0.449 | -0.227 / -0.214 | -0.239 / -0.267 | -0.169 / -0.274 |
| torques | -0.175 / -0.171 | -0.167 / -0.164 | -0.172 / -0.166 | -0.189 / -0.162 | -0.199 / -0.165 | -0.219 / -0.164 | -0.231 / -0.172 | -0.245 / -0.181 |
| ankle_torque | -0.025 / -0.026 | -0.030 / -0.032 | -0.032 / -0.034 | -0.035 / -0.037 | -0.024 / -0.032 | -0.025 / -0.038 | -0.025 / -0.041 | -0.026 / -0.043 |
| dof_vel | -0.047 / -0.048 | -0.048 / -0.052 | -0.047 / -0.053 | -0.047 / -0.051 | -0.038 / -0.045 | -0.040 / -0.043 | -0.038 / -0.044 | -0.039 / -0.046 |
| dof_acc | -0.247 / -0.238 | -0.220 / -0.238 | -0.218 / -0.248 | -0.202 / -0.242 | -0.160 / -0.228 | -0.160 / -0.221 | -0.146 / -0.224 | -0.151 / -0.228 |
| energy | -0.574 / -0.556 | -0.561 / -0.574 | -0.561 / -0.588 | -0.568 / -0.564 | -0.490 / -0.503 | -0.516 / -0.490 | -0.496 / -0.509 | -0.514 / -0.527 |
| action_rate | -0.003 / -0.003 | -0.020 / -0.023 | -0.030 / -0.035 | -0.048 / -0.054 | -0.063 / -0.100 | -0.074 / -0.116 | -0.081 / -0.117 | -0.090 / -0.128 |
| ankle_action_rate | -0.0005 / -0.0006 | -0.002 / -0.003 | -0.003 / -0.004 | -0.004 / -0.007 | -0.006 / -0.017 | -0.009 / -0.025 | -0.011 / -0.025 | -0.013 / -0.029 |
| standing_action_rate | -0.005 / -0.005 | -0.031 / -0.035 | -0.044 / -0.052 | -0.056 / -0.077 | -0.043 / -0.084 | -0.045 / -0.078 | -0.051 / -0.086 | -0.052 / -0.104 |
| standing_ankle_vel | -0.068 / -0.141 | -0.073 / -0.145 | -0.066 / -0.150 | -0.062 / -0.148 | -0.027 / -0.093 | -0.022 / -0.072 | -0.021 / -0.080 | -0.018 / -0.086 |
| dof_pos_limits | -0.031 / -0.038 | -0.015 / -0.022 | -0.009 / -0.020 | -0.004 / -0.015 | -0.001 / -0.002 | -0.0006 / -0.0006 | -0.0004 / -0.0005 | -0.0003 / -0.001 |
| target_near_bounds | -0.803 / -0.776 | -0.856 / -0.812 | -0.844 / -0.854 | -0.862 / -0.864 | -0.638 / -0.836 | -0.527 / -0.676 | -0.488 / -0.720 | -0.465 / -0.947 |
| action_beyond_clip | -0.001 / -0.001 | -0.001 / -0.001 | -0.001 / -0.001 | -0.001 / -0.001 | -0.0008 / -0.001 | -0.0007 / -0.001 | -0.0006 / -0.001 | -0.0006 / -0.002 |
| feet_contact_forces | -0.0008 / -0.001 | -0.001 / -0.003 | -0.001 / -0.004 | -0.005 / -0.004 | -0.011 / -0.003 | -0.015 / -0.004 | -0.014 / -0.004 | -0.015 / -0.004 |
| self_collision | -0.002 / -0.004 | -0.0002 / -0.0009 | -0.0002 / -0.0008 | -0.0004 / -0.0007 | -0.0002 / -0.0002 | -2e-05 / -0.0005 | -0.0002 / -0.0004 | -0.0003 / -0.0004 |
| knee_valgus | -0.049 / -0.059 | -0.091 / -0.077 | -0.082 / -0.099 | -0.060 / -0.084 | -0.018 / -0.018 | -0.027 / -0.012 | -0.023 / -0.030 | -0.020 / -0.038 |
| golem_position | -0.467 / -0.540 | -0.268 / -0.330 | -0.165 / -0.295 | -0.076 / -0.217 | -0.014 / -0.034 | -0.009 / -0.008 | -0.005 / -0.007 | -0.003 / -0.011 |
| golem_position_standing | -0.017 / -0.018 | -0.011 / -0.012 | -0.007 / -0.010 | -0.003 / -0.007 | -0.0003 / -0.0009 | -0.0001 / -0.0002 | -0.0002 / -0.0001 | -6e-05 / -0.0002 |
| golem_velocity | -0.0005 / -0.0003 | -0.0007 / -0.0007 | -0.0007 / -0.001 | -0.001 / -0.0009 | -0.001 / -0.0005 | -0.001 / -0.0004 | -0.001 / -0.0008 | -0.0009 / -0.0007 |
| golem_torque | -2e-05 / -2e-05 | -4e-05 / -1e-05 | -5e-05 / -3e-05 | -0.0001 / -6e-05 | -0.0004 / -3e-05 | -0.001 / -2e-05 | -0.002 / -3e-05 | -0.002 / -5e-05 |
| ankle_roll_margin | -3.173 / -3.785 | -0.375 / -0.466 | -0.254 / -0.432 | -0.199 / -0.283 | -0.115 / -0.153 | -0.144 / -0.079 | -0.114 / -0.146 | -0.107 / -0.213 |
| stance_height | 0.301 / 0.325 | 0.366 / 0.417 | 0.346 / 0.420 | 0.316 / 0.469 | 0.376 / 0.463 | 0.382 / 0.426 | 0.408 / 0.444 | 0.396 / 0.466 |
| stance_symmetry | -0.474 / -0.520 | -0.211 / -0.200 | -0.186 / -0.202 | -0.163 / -0.176 | -0.059 / -0.079 | -0.053 / -0.053 | -0.051 / -0.050 | -0.042 / -0.056 |
| standing_torque_symmetry | -0.458 / -0.457 | -0.423 / -0.431 | -0.395 / -0.428 | -0.347 / -0.394 | -0.189 / -0.222 | -0.168 / -0.168 | -0.171 / -0.180 | -0.165 / -0.198 |
| stance_pitch | 0.173 / 0.239 | 0.248 / 0.273 | 0.272 / 0.346 | 0.325 / 0.423 | 0.350 / 0.346 | 0.352 / 0.370 | 0.384 / 0.393 | 0.377 / 0.410 |

### What diverges first

1. **From steps 100-400 (policy still near its initial one), and constant until ~10k:**

| term | Isaac / port, 100-400 | ratio | 1-2.5k | 5-7.5k |
|---|---|---|---|---|
| legs standing_ankle_vel | -0.061 / -0.141 | 2.3 | 2.1 | 2.2 |
| arms near_goal_torso (torso speed^2 near a goal) | -0.095 / -0.021 | 0.22 | 0.34 | 0.29 |
| arms near_goal_velocity | -0.643 / -0.231 | 0.36 | 0.53 | 0.41 |
| arms dof_acc | -0.023 / -0.010 | 0.43 | 0.47 | 0.55 |
| legs feet_swing_height_tracking | 0.524 / 0.387 | 0.74 | 0.88 | 0.90 |
| legs contact | 0.688 / 0.605 | 0.88 | 0.94 | 0.96 |
| for comparison: track_lin, track_ang, orientation, ang_vel_xy(_standing), torques, energy, legs dof_acc, action_beyond_clip | | 0.93-1.03 | 0.93-1.01 | 0.97-1.12 |

   Isaac's *trained* policy run in the port shows the same signs (scratchpad/isaac_here.log: near_goal_torso
   -0.43 / -0.13, near_goal_velocity -2.64 / -1.24, standing_ankle_vel -0.015 / -0.132; that log predates the friction
   fix). Policy-independent, so INFER: plant. The ankles move more in the port; the torso and arms move less.
2. **6-10k: stepping.** Against each run's own 1.5-5k level (4 sd, sustained): feet_pass leaves at 6.0k in Isaac;
   swing height at 7.5k. In the port feet_pass creeps from 10.5k (0.037 -> 0.05, Isaac 0.22) and swing height only settles
   (0.41 -> 0.48).
3. **The same at equal balance**, matched on mean time between falls:

| time between falls | step I / P | swing height | feet_pass | lin_vel_z | mean-action rate | standing_ankle_vel |
|---|---|---|---|---|---|---|
| 2.2 s | 6.25k / 7.25k | 0.49 / 0.46 | 0.039 / 0.036 | -0.13 / -0.10 | -0.027 / -0.035 | -0.069 / -0.150 |
| 3 s | 9k / 10k | 0.51 / 0.46 | 0.054 / 0.037 | -0.21 / -0.11 | -0.040 / -0.055 | -0.065 / -0.147 |
| 5 s | 10.25k / 11.75k | 0.58 / 0.47 | 0.081 / 0.043 | -0.17 / -0.09 | -0.053 / -0.080 | -0.060 / -0.130 |
| 12 s | 12.25k / 14.5k | 0.64 / 0.47 | 0.114 / 0.047 | -0.11 / -0.05 | -0.062 / -0.102 | -0.044 / -0.096 |
| 30 s | 15k / 17.75k | 0.72 / 0.48 | 0.144 / 0.052 | -0.06 / -0.03 | -0.063 / -0.111 | -0.026 / -0.072 |

   Isaac's robots learn balance while moving up and down and stepping; the port's learn it with planted feet. "Both learn
   to stand with similar curves" is true of falls, not of the feet.
4. **The port's plateau is standing still.** Two feet held at the rest height earn 0.52/s on the swing term (computed,
   75 % moving commands); the port sits at 0.48-0.49 from 13k to 30k. Isaac is at 1.59 by 20k.
5. **24k on, a second decline.** Port falls rise 0.024 -> 0.033 per env-second (Isaac falls to 0.011), orientation
   -0.16 -> -0.28, term sum 3.7 -> 2.7. It starts as both kernels reach stage 2 (23.9k). Consequence, not cause: see 2.1.

## 2. Differences, ranked by likely effect on walking taking off

### 2.1 Kernel curriculum: same rule, different standing point when it tightens - maybe a lock-in, not the first cause
- READ: velocity.py `_end_segments` = commands.py `_end_segments` + `_judge_kernels`; same thresholds and order.
- LOG: lin stage 1/2/3/4 at 16.2/21.1/26.0/30.9k in Isaac; 1/2 at 19.2/24.0k in the port, then none. ang 1/2/3 at
  19.0/26.0/32.9k against 17.1/23.9/30.4k. The port was promoted with cos 0.02 and turn_sense 0.55: a segment passes on
  |error| < std, which a standing robot meets for most commands (mean moving command 0.27 m/s). Isaac was already stepping
  (swing 1.6-2.0) when stage 2 came.
- Real: high (it is the recipe's behaviour, not a port error). Matters to take-off: low; it moves after the split. It may
  make the port's failure permanent.
- Test: rerun the port to 30k with both stages held at 0. If swing height still stays at 0.48, it is not the kernels.

### 2.2 The arms' base controller is a later version than the baseline's - no
- Isaac 8620115 mdp/actions.py `_wrist_and_jacobian` and the 15-DoF integral use PhysX's Jacobian at the
  payload-shifted centre of mass. Port arm_action.py:66 uses the URDF's (`jacobian_at(q, self.com)`), as main since 91a5567
  (2026-12-21 13:54, ten hours after the baseline started). The tests compare with the newer code, so they cannot show it.
- Affects only the arms' pose integral, once arrived, in the half of hands with a payload (0-1 kg at 0.23 m). Not
  measured. Real: high. Matters: low (the arms' residual is off and the torso integral is clamped at 0 in the warm start).
- Not in DIFFERENCES.md. Test: none needed for walking; note it there.

### 2.3 Terrain past the flat row - no
- Isaac scene_cfg.py `TERRAINS_ROUGH_CFG`: 8 m tiles, row 0 flat (bumps round to 0), row 1 about +-5 mm, rising by row. An
  env that wanders off row 0 meets bumps. The port has an endless plane; DIFFERENCES.md lists only the edge time-out.
- LOG: terrain_out_of_bounds is 0.1 % of episode ends at 20k, 1.1 % at 30k. Real: high. Matters: no; robots must walk
  first, and it makes Isaac harder.

### 2.4 One-step differences - no
- A new episode's first goal has age 0, not 0.01 s (known), and on the reset step the port's pushes see `arm_mode` False
  where Isaac's see the new goal (env.py `_step`, pushes before goals.step). One step in an episode, 2-15 N at the hand.

## 3. Compared and found the same (READ unless marked)

- **Sum and clip**: weight x value x dt, summed, floored at 0 per body; then termination -20 and e-stop -1 (first step of a
  trip) outside the floor, not times dt. The other body's task terms are floored separately before lambda. dt 0.01 in both.
- **The floor binds early in the port** (LOG: legs' own reward after it, less the sum before it: +7.2/s at 1k, +2.6 at 10k,
  +0.6 at 15k, +0.25 at 20k, +0.5 at 30k). Same code in Isaac, but the port's negative sum is larger there (-6.3 against
  -5.4 at 10k), so more of its steps may pay a flat 0. Isaac's own figure is not logged.
- **Lambda**: U(0,1) per episode; only the legs' is ramped (0 in the warm start), so the legs are paid their own terms alone
  until 39.7k. The arms' differences cannot reach the legs through the reward. LOG: the port never left the warm start.
- **Term inputs**: contact history 1 step in both at 100 Hz (checked in the baseline's env.yaml); force of the step just
  simulated; root and foot velocities at the centre of mass after it; low-passed command; gait phase from the episode clock
  after its increment; the last step's command, not the new one; legs' smoothness on the policy mean, 0 after a reset.
- **Term memory** clears after the reward, on done.
- **Terminations**: pelvis contact > 1 N without the robot's own links, roll 0.8, pitch 1.0, off while the gantry carries.
  Time-outs U(90, 300) s. **No random initial episode phase in either.**
- **Commands**: ranges, modes, 25 % stands, 4-8 s, tau 0.5 s, stand at pre-pose starts. LOG: port mean commanded speed
  0.18-0.19 m/s at 20-30k; I expect about 0.18. track_lin and track_ang within 1-3 % of Isaac to 10k.
- **Warm start**: gate thresholds, 3 checks in a row every 100 steps, no deadline; accel scale, delay (0) and rigid hip
  rolls until it ends. Goal level 1 in both.
- **Resets, pre-pose, gantry, pushes**: same draws and order; pushes from the first step, only while a goal is held.
- **Arm-goal queue**: LOG: no env waited in any of the 15 windows I sampled to 50k.
- **Settings**: baseline env.yaml against data/paper_v0_100hz.json: only paths, seed, viewer and log_dir differ.

## 4. Where I would look next (INFER, outside this part)

1. Squared ankle speed while standing (2.1-2.3x) and squared torso speed near a goal (0.2-0.3x) with a near-initial policy. This needs no training:
   run both simulators with the untrained policy, or zero actions plus the same noise, and compare per-joint velocity
   and foot height over 1-2 s. The replay check (0.5 s, nominal plant, a trained gait) had friction, noise and
   randomization off, so it does not cover this. Candidates: joint friction (Coulomb/viscous) and foot contact.
2. If those match, the learner: the port's mean-action rate is 1.1-1.4x Isaac's to 10k and 1.6-1.8x at equal balance later.
3. A cheap early stop for any trial: at 12.5k Isaac has feet_pass 0.12 and swing 0.65; the port had 0.045 and 0.475. That
   reads the outcome in 12k steps instead of 30k.

## 5. Not checked

- The kernel windows' shares in the port (not logged) and Isaac's reward after the floor.
- Whether PhysX and MuJoCo apply the same joint friction; foot rest height in each. 2 mm lower costs 12 % of the standing
  swing term (computed), so a contact-depth difference would show there.
- The step-to-step noise of these ratios across seeds: one seed each.
- No simulation was run. The tests were read, not run.

Method note: helper scripts and a parsed copy of the logs were put next to this report and removed afterwards.
