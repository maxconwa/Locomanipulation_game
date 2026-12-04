# Legs scorecard (mujoco): 2026-12-03_14-57-35_ik_upper @ 200016

125 envs, 7315 s of valid data, 5137 s stepping; policy 100 Hz, mean actions, stride window 0.70 s. Scored against the lag-allowed command (no creep correction). Commands: drawn from the training distribution (sampled_program), the run's ranges: full stick vx 0.5, vy 0.5, wz 1. Reference: sport mode (the H1-2 Sport Mode Walking Report).
Arms: held at 0 rad (no arms policy).
Falls: 0 of 125 envs (fall rate 0.000; by the segment they fell in: after_program 0, settle 0, step 0, flick 0, small 0, sampled 0).
Code 928c944, conditions e6cd8dbaa1.

### Tracking: the lag-allowed command, while stepping

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Direction cos(commanded, actual) xy velocity, mean | 0.885 | 0.96 (creep removed; 0.65 raw) | ≥ 0.95 | **no** |
| Turn sense correct, commanded |wz| > 0.1 rad/s | 0.989 | 0.994 | ≥ 0.99 | **no** |
| Linear velocity error, mean (m/s) | 0.129 | 0.147 | ≤ 0.15 | yes |
| Angular velocity error, mean (rad/s) | 0.123 | 0.050 | ≤ 0.05 | **no** |
| Linear speed achieved / commanded, median | 0.784 | 0.930 | ≥ 0.9 | **no** |
| Turn rate achieved / commanded, median | 0.654 | 0.910 | ≥ 0.9 | **no** |
| Linear velocity error, p95 (m/s) | 0.253 | 0.221 |  |  |
| Angular velocity error, p95 (rad/s) | 0.330 | 0.122 |  |  |

### The command the policy sees, the whole program: stride-mean velocity error; falls

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Linear velocity error vs the command the policy sees, mean (m/s) | 0.111 |  |  |  |
| Angular velocity error vs the command the policy sees, mean (rad/s) | 0.104 |  |  |  |
| Fall rate: envs that fell, share | 0.000 |  |  |  |
| Envs that fell | 0 |  |  |  |

### Response fit per axis

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| vx gain | 0.666 |  |  |  |
| vx delay (s) | 0.20 |  |  |  |
| vx tau (s) | 0.45 |  |  |  |
| vx bias | 0.052 |  |  |  |
| vy gain | 0.760 |  |  |  |
| vy delay (s) | 0.35 |  |  |  |
| vy tau (s) | 0.60 |  |  |  |
| vy bias | -0.069 |  |  |  |
| wz gain | 0.654 |  |  |  |
| wz delay (s) | 0.10 |  |  |  |
| wz tau (s) | 0.45 |  |  |  |
| wz bias | -0.021 |  |  |  |

### Gait and feet (while commanded and stepping)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Stride period, median (s) | 0.700 | 0.700 |  |  |
| Stride period, IQR (s) | 0.040 | 0.010 |  |  |
| Steps per second (knee peaks) | 2.86 | 2.78 |  |  |
| Swing clearance at the knee peak, median (cm) | 6.0 | 6.0 |  |  |
| Swing clearance at the knee peak, p10 (cm) | 5.2 | 5.3 |  |  |
| Ankle height difference per stride, median (cm) | 6.4 | 6.3 |  |  |
| Ankle height difference per stride, p90 (cm) | 7.0 | 6.8 |  |  |
| Knee swing per stride, median (rad) | 0.36 | 0.40 |  |  |
| Knee swing peak, median (rad) | 1.12 | 1.02 |  |  |
| Foot in the air, share of foot-time | 0.314 |  |  |  |
| Both feet down, share of time | 0.371 |  |  |  |
| Air phases per second | 3.25 |  |  |  |
| Air phase duration, median (s) | 0.210 |  |  |  |
| Peak lift per air phase, median (cm) | 5.8 |  |  |  |
| Peak lift per air phase, p90 (cm) | 6.7 |  |  |  |

### Posture and safety

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Torso roll sd while stepping (deg) | 1.32 | 0.83 |  |  |
| Torso pitch sd while stepping (deg) | 1.33 | 0.75 |  |  |
| Falls per env-minute | 0.000 |  |  |  |
| GOLEM e-stop trips, share of steps | 0.0000 |  |  |  |
| Commanded but not stepping, share | 0.000 |  |  |  |
| Small commands not stepped, share | 0.000 |  |  |  |

### By segment kind

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| sampled: cos v | 0.888 |  |  |  |
| sampled: turn sense | 0.990 |  |  |  |
| sampled: lin err | 0.130 |  |  |  |
| sampled: ang err | 0.126 |  |  |  |
| sampled: speed ratio | 0.783 |  |  |  |
| sampled: turn ratio | 0.654 |  |  |  |

Run overrides: `(none)`
