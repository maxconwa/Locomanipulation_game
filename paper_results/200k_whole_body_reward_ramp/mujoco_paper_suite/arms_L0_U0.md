# Arms scorecard (mujoco): 2026-12-03_23-23-47_wb_ramp @ 200016

125 envs x 8 arm goals of 4 s; hold = the last 2 s; mean actions; 6 standing goals with a fall.
Legs: legs policy /home/max/Locomanipulation_game/logs/evals/2026-12-03_23-23-47_wb_ramp/mujoco/exports/export_200016.
Reference: none (no IK-only scorecard under these conditions yet).
Code 53e06b0, conditions dbb81d238c.

### Standing goals, on the stance frame at goal level 10 (the legs policy balancing)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.006 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.766 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.061 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 15.16 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 6.09 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 6.13 |  | ≤ 5 | **no** |
| Position error over the hold, mean (mm) | 16.95 |  |  |  |
| Time to within 5 cm, median (s) | 0.92 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 0.62 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.120 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 14.44 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 42.20 |  |  |  |
| Variance: error sd within a hold (mm) | 3.73 |  |  |  |
| Variance: end error p90 across holds (mm) | 40.04 |  |  |  |
| Goals with a fall | 6 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.043 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.052 |  |  |  |

### Goals while the legs walk (riding on the pelvis)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.001 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.698 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 23.41 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 18.59 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 9.12 |  | ≤ 5 | **no** |
| Position error over the hold, mean (mm) | 24.55 |  |  |  |
| Time to within 5 cm, median (s) | 0.89 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 1.99 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.341 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 24.33 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 66.79 |  |  |  |
| Variance: error sd within a hold (mm) | 8.00 |  |  |  |
| Variance: end error p90 across holds (mm) | 41.36 |  |  |  |
| Goals with a fall | 1 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.256 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.348 |  |  |  |

A goal with a fall counts as not reached in every reached share (shares of all goals) and is left out of the errors, times, vibration, wobble and variance.
Per wrist (left / right): end error 15.7 / 14.7 mm, vibration 0.6 / 0.6 mm, wobble 14.6 / 14.3 mm.

Run overrides: `(none)`
