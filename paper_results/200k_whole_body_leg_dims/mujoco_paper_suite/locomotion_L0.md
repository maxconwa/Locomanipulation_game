# Legs scorecard (mujoco): 2026-12-04_01-30-28_wb_legdims @ 200016

125 envs, 5495 s of valid data, 5262 s stepping; policy 100 Hz, mean actions, stride window 0.70 s. Scored against the lag-allowed command (no creep correction). Commands: drawn from the training distribution (sampled_program), the run's ranges: full stick vx 0.5, vy 0.5, wz 1. Reference: sport mode (the H1-2 Sport Mode Walking Report).
Arms: held at 0 rad (no arms policy).
Falls: 61 of 125 envs (fall rate 0.488; by the segment they fell in: after_program 10, settle 0, step 0, flick 0, small 0, sampled 51).
Code 9069b18, conditions 52696738da.

### Tracking: the lag-allowed command, while stepping

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Direction cos(commanded, actual) xy velocity, mean | 0.414 | 0.96 (creep removed; 0.65 raw) | ≥ 0.95 | **no** |
| Turn sense correct, commanded |wz| > 0.1 rad/s | 0.739 | 0.994 | ≥ 0.99 | **no** |
| Linear velocity error, mean (m/s) | 0.220 | 0.147 | ≤ 0.15 | **no** |
| Angular velocity error, mean (rad/s) | 0.236 | 0.050 | ≤ 0.05 | **no** |
| Linear speed achieved / commanded, median | 0.519 | 0.930 | ≥ 0.9 | **no** |
| Turn rate achieved / commanded, median | 0.182 | 0.910 | ≥ 0.9 | **no** |
| Linear velocity error, p95 (m/s) | 0.532 | 0.221 |  |  |
| Angular velocity error, p95 (rad/s) | 0.743 | 0.122 |  |  |

### The command the policy sees, the whole program: stride-mean velocity error; falls

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Linear velocity error vs the command the policy sees, mean (m/s) | 0.236 |  |  |  |
| Angular velocity error vs the command the policy sees, mean (rad/s) | 0.252 |  |  |  |
| Fall rate: envs that fell, share | 0.488 |  |  |  |
| Envs that fell | 61 |  |  |  |

### Response fit per axis

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| vx gain | 0.202 |  |  |  |
| vx delay (s) | 0.35 |  |  |  |
| vx tau (s) | 1.05 |  |  |  |
| vx bias | -0.121 |  |  |  |
| vy gain | 0.314 |  |  |  |
| vy delay (s) | 0.25 |  |  |  |
| vy tau (s) | 0.35 |  |  |  |
| vy bias | -0.016 |  |  |  |
| wz gain | 0.179 |  |  |  |
| wz delay (s) | 0.00 |  |  |  |
| wz tau (s) | 0.40 |  |  |  |
| wz bias | 0.055 |  |  |  |

### Gait and feet (while commanded and stepping)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Stride period, median (s) | 0.700 | 0.700 |  |  |
| Stride period, IQR (s) | 0.070 | 0.010 |  |  |
| Steps per second (knee peaks) | 2.92 | 2.78 |  |  |
| Swing clearance at the knee peak, median (cm) | 6.5 | 6.0 |  |  |
| Swing clearance at the knee peak, p10 (cm) | 4.3 | 5.3 |  |  |
| Ankle height difference per stride, median (cm) | 8.3 | 6.3 |  |  |
| Ankle height difference per stride, p90 (cm) | 10.2 | 6.8 |  |  |
| Knee swing per stride, median (rad) | 0.42 | 0.40 |  |  |
| Knee swing peak, median (rad) | 1.56 | 1.02 |  |  |
| Foot in the air, share of foot-time | 0.197 |  |  |  |
| Both feet down, share of time | 0.608 |  |  |  |
| Air phases per second | 3.17 |  |  |  |
| Air phase duration, median (s) | 0.100 |  |  |  |
| Peak lift per air phase, median (cm) | 6.3 |  |  |  |
| Peak lift per air phase, p90 (cm) | 9.5 |  |  |  |

### Posture and safety

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Torso roll sd while stepping (deg) | 1.88 | 0.83 |  |  |
| Torso pitch sd while stepping (deg) | 2.23 | 0.75 |  |  |
| Falls per env-minute | 0.666 |  |  |  |
| GOLEM e-stop trips, share of steps | 0.0000 |  |  |  |
| Commanded but not stepping, share | 0.000 |  |  |  |
| Small commands not stepped, share | 0.000 |  |  |  |

### By segment kind

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| sampled: cos v | 0.418 |  |  |  |
| sampled: turn sense | 0.739 |  |  |  |
| sampled: lin err | 0.236 |  |  |  |
| sampled: ang err | 0.260 |  |  |  |
| sampled: speed ratio | 0.519 |  |  |  |
| sampled: turn ratio | 0.182 |  |  |  |

Run overrides: `(none)`
