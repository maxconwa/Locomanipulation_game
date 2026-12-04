# Arms scorecard (mujoco): 2026-12-03_23-23-47_wb_ramp @ 200016

125 envs x 8 arm goals of 4 s; hold = the last 2 s; zero arms actions (the base controller alone); 185 standing goals with a fall.
Legs: legs policy /home/max/Locomanipulation_game/logs/evals/2026-12-03_23-23-47_wb_ramp/mujoco/exports/export_200016.
Reference: none (no IK-only scorecard under these conditions yet).
Code 53e06b0, conditions bbeeb25fca.

### Standing goals, on the stance frame at goal level 10 (the legs policy balancing)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.185 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.387 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.051 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 35.35 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 22.69 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 6.86 |  | ≤ 5 | **no** |
| Position error over the hold, mean (mm) | 34.99 |  |  |  |
| Time to within 5 cm, median (s) | 0.93 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 3.17 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.525 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 40.74 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 117.11 |  |  |  |
| Variance: error sd within a hold (mm) | 17.22 |  |  |  |
| Variance: end error p90 across holds (mm) | 85.19 |  |  |  |
| Goals with a fall | 185 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.119 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.123 |  |  |  |

### Goals while the legs walk (riding on the pelvis)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.163 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.175 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.001 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 46.87 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 40.12 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 7.84 |  | ≤ 5 | **no** |
| Position error over the hold, mean (mm) | 45.56 |  |  |  |
| Time to within 5 cm, median (s) | 0.89 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 4.39 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.643 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 53.61 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 151.49 |  |  |  |
| Variance: error sd within a hold (mm) | 21.13 |  |  |  |
| Variance: end error p90 across holds (mm) | 87.15 |  |  |  |
| Goals with a fall | 163 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.302 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.355 |  |  |  |

A goal with a fall counts as not reached in every reached share (shares of all goals) and is left out of the errors, times, vibration, wobble and variance.
Per wrist (left / right): end error 34.9 / 35.8 mm, vibration 3.2 / 3.1 mm, wobble 43.0 / 38.5 mm.

Run overrides: `(none)`
