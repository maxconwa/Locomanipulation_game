# Arms scorecard (mujoco): 2026-12-03_14-57-35_ik_upper @ 200016

125 envs x 8 arm goals of 4 s; hold = the last 2 s; zero arms actions (the base controller alone); 1 standing goals with a fall.
Legs: legs policy /home/correlllab/Locomanipulation_game/logs/evals/2026-12-03_14-57-35_ik_upper/mujoco/exports/export_200016.
Reference: none (no IK-only scorecard under these conditions yet).
Code c3011a2, conditions c72376586f.

### Standing goals, on the stance frame at goal level 10 (the legs policy balancing)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.001 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.952 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.578 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.013 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 4.76 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 1.28 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 1.44 |  | ≤ 5 | yes |
| Position error over the hold, mean (mm) | 5.50 |  |  |  |
| Time to within 5 cm, median (s) | 0.89 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 0.43 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.109 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 9.31 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 28.03 |  |  |  |
| Variance: error sd within a hold (mm) | 1.89 |  |  |  |
| Variance: end error p90 across holds (mm) | 7.95 |  |  |  |
| Goals with a fall | 1 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.033 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.040 |  |  |  |

### Goals while the legs walk (riding on the pelvis)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.000 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.922 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 10.88 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 7.84 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 2.60 |  | ≤ 5 | yes |
| Position error over the hold, mean (mm) | 11.17 |  |  |  |
| Time to within 5 cm, median (s) | 0.86 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 2.15 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.268 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 25.29 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 74.78 |  |  |  |
| Variance: error sd within a hold (mm) | 4.39 |  |  |  |
| Variance: end error p90 across holds (mm) | 17.53 |  |  |  |
| Goals with a fall | 0 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.142 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.143 |  |  |  |

A goal with a fall counts as not reached in every reached share (shares of all goals) and is left out of the errors, times, vibration, wobble and variance.
Per wrist (left / right): end error 4.6 / 4.9 mm, vibration 0.4 / 0.4 mm, wobble 9.1 / 9.5 mm.

Run overrides: `(none)`
