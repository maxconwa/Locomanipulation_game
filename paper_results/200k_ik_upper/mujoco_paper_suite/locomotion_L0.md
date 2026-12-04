# Legs scorecard (mujoco): 2026-12-03_14-57-35_ik_upper @ 200016

125 envs, 7315 s of valid data, 5117 s stepping; policy 100 Hz, mean actions, stride window 0.70 s. Scored against the lag-allowed command (no creep correction). Commands: drawn from the training distribution (sampled_program), the run's ranges: full stick vx 0.5, vy 0.5, wz 1. Reference: sport mode (the H1-2 Sport Mode Walking Report).
Arms: held at 0 rad (no arms policy).
Falls: 0 of 125 envs (fall rate 0.000; by the segment they fell in: after_program 0, settle 0, step 0, flick 0, small 0, sampled 0).
Code 928c944, conditions 52696738da.

### Tracking: the lag-allowed command, while stepping

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Direction cos(commanded, actual) xy velocity, mean | 0.959 | 0.96 (creep removed; 0.65 raw) | ≥ 0.95 | yes |
| Turn sense correct, commanded |wz| > 0.1 rad/s | 0.993 | 0.994 | ≥ 0.99 | yes |
| Linear velocity error, mean (m/s) | 0.090 | 0.147 | ≤ 0.15 | yes |
| Angular velocity error, mean (rad/s) | 0.100 | 0.050 | ≤ 0.05 | **no** |
| Linear speed achieved / commanded, median | 0.858 | 0.930 | ≥ 0.9 | **no** |
| Turn rate achieved / commanded, median | 0.763 | 0.910 | ≥ 0.9 | **no** |
| Linear velocity error, p95 (m/s) | 0.157 | 0.221 |  |  |
| Angular velocity error, p95 (rad/s) | 0.262 | 0.122 |  |  |

### The command the policy sees, the whole program: stride-mean velocity error; falls

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Linear velocity error vs the command the policy sees, mean (m/s) | 0.079 |  |  |  |
| Angular velocity error vs the command the policy sees, mean (rad/s) | 0.086 |  |  |  |
| Fall rate: envs that fell, share | 0.000 |  |  |  |
| Envs that fell | 0 |  |  |  |

### Response fit per axis

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| vx gain | 0.775 |  |  |  |
| vx delay (s) | 0.20 |  |  |  |
| vx tau (s) | 0.45 |  |  |  |
| vx bias | 0.045 |  |  |  |
| vy gain | 0.841 |  |  |  |
| vy delay (s) | 0.30 |  |  |  |
| vy tau (s) | 0.60 |  |  |  |
| vy bias | -0.038 |  |  |  |
| wz gain | 0.779 |  |  |  |
| wz delay (s) | 0.05 |  |  |  |
| wz tau (s) | 0.55 |  |  |  |
| wz bias | 0.074 |  |  |  |

### Gait and feet (while commanded and stepping)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Stride period, median (s) | 0.700 | 0.700 |  |  |
| Stride period, IQR (s) | 0.020 | 0.010 |  |  |
| Steps per second (knee peaks) | 2.86 | 2.78 |  |  |
| Swing clearance at the knee peak, median (cm) | 6.0 | 6.0 |  |  |
| Swing clearance at the knee peak, p10 (cm) | 5.4 | 5.3 |  |  |
| Ankle height difference per stride, median (cm) | 6.5 | 6.3 |  |  |
| Ankle height difference per stride, p90 (cm) | 6.8 | 6.8 |  |  |
| Knee swing per stride, median (rad) | 0.34 | 0.40 |  |  |
| Knee swing peak, median (rad) | 1.19 | 1.02 |  |  |
| Foot in the air, share of foot-time | 0.354 |  |  |  |
| Both feet down, share of time | 0.291 |  |  |  |
| Air phases per second | 2.99 |  |  |  |
| Air phase duration, median (s) | 0.240 |  |  |  |
| Peak lift per air phase, median (cm) | 5.9 |  |  |  |
| Peak lift per air phase, p90 (cm) | 6.7 |  |  |  |

### Posture and safety

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Torso roll sd while stepping (deg) | 1.58 | 0.83 |  |  |
| Torso pitch sd while stepping (deg) | 0.98 | 0.75 |  |  |
| Falls per env-minute | 0.000 |  |  |  |
| GOLEM e-stop trips, share of steps | 0.0000 |  |  |  |
| Commanded but not stepping, share | 0.000 |  |  |  |
| Small commands not stepped, share | 0.000 |  |  |  |

### By segment kind

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| sampled: cos v | 0.960 |  |  |  |
| sampled: turn sense | 0.993 |  |  |  |
| sampled: lin err | 0.090 |  |  |  |
| sampled: ang err | 0.102 |  |  |  |
| sampled: speed ratio | 0.858 |  |  |  |
| sampled: turn ratio | 0.762 |  |  |  |

Run overrides: `(none)`
