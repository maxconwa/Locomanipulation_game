# Arms scorecard (mujoco): 2026-12-03_14-57-35_ik_upper @ 200016

125 envs x 8 arm goals of 4 s; hold = the last 2 s; zero arms actions (the base controller alone); 0 standing goals with a fall.
Legs: legs policy /home/correlllab/Locomanipulation_game/logs/evals/2026-12-03_14-57-35_ik_upper/mujoco/exports/export_200016.
Reference: none (no IK-only scorecard under these conditions yet).
Code 53e06b0-dirty, conditions 869e078bef.

### Standing goals, on the stance frame at goal level 10 (the legs policy balancing)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.000 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.925 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.642 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.111 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 5.05 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 0.71 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 1.62 |  | ≤ 5 | yes |
| Position error over the hold, mean (mm) | 5.74 |  |  |  |
| Time to within 5 cm, median (s) | 0.90 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 0.26 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.069 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 5.45 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 17.41 |  |  |  |
| Variance: error sd within a hold (mm) | 1.57 |  |  |  |
| Variance: end error p90 across holds (mm) | 11.01 |  |  |  |
| Goals with a fall | 0 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.024 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.026 |  |  |  |

### Goals while the legs walk (riding on the pelvis)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.000 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.874 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 12.09 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 8.06 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 3.38 |  | ≤ 5 | yes |
| Position error over the hold, mean (mm) | 12.54 |  |  |  |
| Time to within 5 cm, median (s) | 0.85 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 2.17 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.260 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 25.18 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 73.91 |  |  |  |
| Variance: error sd within a hold (mm) | 4.47 |  |  |  |
| Variance: end error p90 across holds (mm) | 19.93 |  |  |  |
| Goals with a fall | 0 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.121 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.125 |  |  |  |

A goal with a fall counts as not reached in every reached share (shares of all goals) and is left out of the errors, times, vibration, wobble and variance.
Per wrist (left / right): end error 5.5 / 4.6 mm, vibration 0.3 / 0.3 mm, wobble 5.4 / 5.5 mm.

Run overrides: `(none)`
