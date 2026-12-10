# Arms scorecard (mujoco): 2026-12-04_01-30-28_wb_legdims @ 200016

125 envs x 8 arm goals of 4 s; hold = the last 2 s; zero arms actions (the base controller alone); 295 standing goals with a fall.
Legs: legs policy /home/correlllab/Locomanipulation_game/logs/evals/2026-12-04_01-30-28_wb_legdims/mujoco/exports/export_200016.
Reference: none (no IK-only scorecard under these conditions yet).
Code 9069b18, conditions bbeeb25fca.

### Standing goals, on the stance frame at goal level 10 (the legs policy balancing)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.295 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.523 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.029 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.001 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 21.48 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 12.27 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 4.50 |  | ≤ 5 | yes |
| Position error over the hold, mean (mm) | 20.44 |  |  |  |
| Time to within 5 cm, median (s) | 0.80 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 2.41 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.372 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 35.96 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 103.99 |  |  |  |
| Variance: error sd within a hold (mm) | 10.07 |  |  |  |
| Variance: end error p90 across holds (mm) | 51.70 |  |  |  |
| Goals with a fall | 295 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.124 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.102 |  |  |  |

### Goals while the legs walk (riding on the pelvis)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Fall rate: goals with a fall, share | 0.235 |  |  |  |
| Reached 5 cm / 20 deg held 1 s, share of all goals | 0.305 |  |  |  |
| Reached 5 mm / 5 deg held 1 s, share of all goals | 0.001 |  |  |  |
| Reached 1 mm / 5 deg held 1 s, share of all goals | 0.000 |  |  |  |
| Reached at the env's own tolerance (held 1 s), share of all goals | — |  |  |  |
| Position error at the goal's end, mean (mm) | 37.46 |  | ≤ 4 | **no** |
| Position error at the goal's end, median (mm) | 28.76 |  |  |  |
| Rotation error at the goal's end, mean (deg) | 6.61 |  | ≤ 5 | **no** |
| Position error over the hold, mean (mm) | 37.40 |  |  |  |
| Time to within 5 cm, median (s) | 0.82 |  |  |  |
| Vibration: wrist shake above ~10 Hz, RMS (mm) | 4.15 |  |  |  |
| Vibration: arm joint speed in the hold, RMS (rad/s) | 0.563 |  |  |  |
| Wobble: slow sway, drift removed, RMS (mm) | 49.11 |  |  |  |
| Wobble: largest peak-to-peak (mm) | 138.43 |  |  |  |
| Variance: error sd within a hold (mm) | 18.77 |  |  |  |
| Variance: end error p90 across holds (mm) | 72.20 |  |  |  |
| Goals with a fall | 235 |  |  |  |
| Legs: linear velocity error vs the command the policy sees, mean (m/s) | 0.348 |  |  |  |
| Legs: angular velocity error vs the command the policy sees, mean (rad/s) | 0.349 |  |  |  |

A goal with a fall counts as not reached in every reached share (shares of all goals) and is left out of the errors, times, vibration, wobble and variance.
Per wrist (left / right): end error 20.7 / 22.2 mm, vibration 2.4 / 2.4 mm, wobble 35.6 / 36.3 mm.

Run overrides: `(none)`
