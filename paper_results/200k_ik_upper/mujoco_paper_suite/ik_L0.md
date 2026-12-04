# Arms scorecard (mujoco): 2026-12-03_14-57-35_ik_upper @ 200016

125 envs x 8 arm goals of 4 s; hold = the last 2 s; zero arms actions (the base controller alone); 0 standing goals with a fall.
Legs: legs policy /home/correlllab/Locomanipulation_game/logs/evals/2026-12-03_14-57-35_ik_upper/mujoco/exports/export_200016.
Reference: none (no IK-only scorecard under these conditions yet).
Code bfd4017, conditions bbeeb25fca.

### Standing goals, on the stance frame at goal level 10 (the legs policy balancing)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.000 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.892 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.592 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.178 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 6.79 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 0.71 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 2.35 |  | ≤ 5 | yes |
| Position error over the hold, mean (mm) | 7.49 |  |  |  |
| Time to within 5 cm, median (s) | 0.91 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 0.23 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.056 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 5.04 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 16.48 |  |  |  |
| Variance: error sd within a hold (mm) | 1.56 |  |  |  |
| Variance: end error p90 across holds (mm) | 19.41 |  |  |  |
| Goals with a fall | 0 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.023 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.021 |  |  |  |

### Goals while the legs walk (riding on the pelvis)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.000 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.718 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 18.63 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 10.29 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 5.56 |  | ≤ 5 | **no** |
| Position error over the hold, mean (mm) | 19.15 |  |  |  |
| Time to within 5 cm, median (s) | 0.85 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 2.28 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.277 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 26.13 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 75.97 |  |  |  |
| Variance: error sd within a hold (mm) | 5.46 |  |  |  |
| Variance: end error p90 across holds (mm) | 42.84 |  |  |  |
| Goals with a fall | 0 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.107 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.120 |  |  |  |

A goal with a fall counts as not reached in every reached share (shares of all goals) and is left out of the errors, times, vibration, wobble and variance.
Per wrist (left / right): end error 7.1 / 6.5 mm, vibration 0.2 / 0.2 mm, wobble 5.0 / 5.1 mm.

Run overrides: `(none)`
