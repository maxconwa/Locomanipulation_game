# Legs scorecard (mujoco): 2026-12-03_14-57-35_ik_upper @ 200016

125 envs, 7315 s of valid data, 5194 s stepping; policy 100 Hz, mean actions, stride window 0.70 s. Scored against the lag-allowed command (no creep correction). Commands: drawn from the training distribution (sampled_program), the run's ranges: full stick vx 0.5, vy 0.5, wz 1. Reference: sport mode (the H1-2 Sport Mode Walking Report).
Arms: held at 0 rad (no arms policy).
Falls: 0 of 125 envs (fall rate 0.000; by the segment they fell in: after_program 0, settle 0, step 0, flick 0, small 0, sampled 0).
Code 928c944, conditions 0953505996.

### Tracking: the lag-allowed command, while stepping

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Direction cos(commanded, actual) xy velocity, mean | 0.940 | 0.96 (creep removed; 0.65 raw) | ≥ 0.95 | **no** |
| Turn sense correct, commanded |wz| > 0.1 rad/s | 0.997 | 0.994 | ≥ 0.99 | yes |
| Linear velocity error, mean (m/s) | 0.105 | 0.147 | ≤ 0.15 | yes |
| Angular velocity error, mean (rad/s) | 0.097 | 0.050 | ≤ 0.05 | **no** |
| Linear speed achieved / commanded, median | 0.796 | 0.930 | ≥ 0.9 | **no** |
| Turn rate achieved / commanded, median | 0.756 | 0.910 | ≥ 0.9 | **no** |
| Linear velocity error, p95 (m/s) | 0.191 | 0.221 |  |  |
| Angular velocity error, p95 (rad/s) | 0.261 | 0.122 |  |  |

### The command the policy sees, the whole program: stride-mean velocity error; falls

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Linear velocity error vs the command the policy sees, mean (m/s) | 0.091 |  |  |  |
| Angular velocity error vs the command the policy sees, mean (rad/s) | 0.082 |  |  |  |
| Fall rate: envs that fell, share | 0.000 |  |  |  |
| Envs that fell | 0 |  |  |  |

### Response fit per axis

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| vx gain | 0.719 |  |  |  |
| vx delay (s) | 0.20 |  |  |  |
| vx tau (s) | 0.40 |  |  |  |
| vx bias | 0.048 |  |  |  |
| vy gain | 0.785 |  |  |  |
| vy delay (s) | 0.30 |  |  |  |
| vy tau (s) | 0.55 |  |  |  |
| vy bias | -0.046 |  |  |  |
| wz gain | 0.748 |  |  |  |
| wz delay (s) | 0.10 |  |  |  |
| wz tau (s) | 0.45 |  |  |  |
| wz bias | 0.046 |  |  |  |

### Gait and feet (while commanded and stepping)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Stride period, median (s) | 0.700 | 0.700 |  |  |
| Stride period, IQR (s) | 0.030 | 0.010 |  |  |
| Steps per second (knee peaks) | 2.86 | 2.78 |  |  |
| Swing clearance at the knee peak, median (cm) | 6.0 | 6.0 |  |  |
| Swing clearance at the knee peak, p10 (cm) | 5.4 | 5.3 |  |  |
| Ankle height difference per stride, median (cm) | 6.4 | 6.3 |  |  |
| Ankle height difference per stride, p90 (cm) | 6.8 | 6.8 |  |  |
| Knee swing per stride, median (rad) | 0.33 | 0.40 |  |  |
| Knee swing peak, median (rad) | 1.21 | 1.02 |  |  |
| Foot in the air, share of foot-time | 0.341 |  |  |  |
| Both feet down, share of time | 0.319 |  |  |  |
| Air phases per second | 3.10 |  |  |  |
| Air phase duration, median (s) | 0.240 |  |  |  |
| Peak lift per air phase, median (cm) | 5.9 |  |  |  |
| Peak lift per air phase, p90 (cm) | 6.6 |  |  |  |

### Posture and safety

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Torso roll sd while stepping (deg) | 1.34 | 0.83 |  |  |
| Torso pitch sd while stepping (deg) | 1.07 | 0.75 |  |  |
| Falls per env-minute | 0.000 |  |  |  |
| GOLEM e-stop trips, share of steps | 0.0000 |  |  |  |
| Commanded but not stepping, share | 0.000 |  |  |  |
| Small commands not stepped, share | 0.000 |  |  |  |

### By segment kind

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| sampled: cos v | 0.941 |  |  |  |
| sampled: turn sense | 0.997 |  |  |  |
| sampled: lin err | 0.106 |  |  |  |
| sampled: ang err | 0.099 |  |  |  |
| sampled: speed ratio | 0.796 |  |  |  |
| sampled: turn ratio | 0.756 |  |  |  |

Run overrides: `(none)`
