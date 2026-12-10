# Arms scorecard (mujoco): 2026-12-04_01-30-28_wb_legdims @ 200016

125 envs x 8 arm goals of 4 s; hold = the last 2 s; mean actions; 8 standing goals with a fall.
Legs: legs policy /home/correlllab/Locomanipulation_game/logs/evals/2026-12-04_01-30-28_wb_legdims/mujoco/exports/export_200016.
Reference: none (no IK-only scorecard under these conditions yet).
Code 9069b18, conditions dbb81d238c.

### Standing goals, on the stance frame at goal level 10 (the legs policy balancing)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.008 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.832 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.046 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 13.39 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 6.58 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 6.21 |  | ≤ 5 | **no** |
| Position error over the hold, mean (mm) | 15.15 |  |  |  |
| Time to within 5 cm, median (s) | 0.93 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 0.86 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.151 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 21.37 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 61.85 |  |  |  |
| Variance: error sd within a hold (mm) | 4.38 |  |  |  |
| Variance: end error p90 across holds (mm) | 32.76 |  |  |  |
| Goals with a fall | 8 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.058 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.076 |  |  |  |

### Goals while the legs walk (riding on the pelvis)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.002 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.694 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 22.48 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 18.02 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 8.92 |  | ≤ 5 | **no** |
| Position error over the hold, mean (mm) | 23.41 |  |  |  |
| Time to within 5 cm, median (s) | 0.89 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 2.02 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.332 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 29.24 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 82.84 |  |  |  |
| Variance: error sd within a hold (mm) | 8.24 |  |  |  |
| Variance: end error p90 across holds (mm) | 41.08 |  |  |  |
| Goals with a fall | 2 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.273 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.357 |  |  |  |

A goal with a fall counts as not reached in every reached share (shares of all goals) and is left out of the errors, times, vibration, wobble and variance.
Per wrist (left / right): end error 13.0 / 13.7 mm, vibration 0.9 / 0.9 mm, wobble 21.4 / 21.4 mm.

Run overrides: `(none)`
