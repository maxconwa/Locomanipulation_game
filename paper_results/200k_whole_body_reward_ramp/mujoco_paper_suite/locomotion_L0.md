# Legs scorecard (mujoco): 2026-12-03_23-23-47_wb_ramp @ 200016

125 envs, 5798 s of valid data, 4476 s stepping; policy 100 Hz, mean actions, stride window 0.70 s. Scored against the lag-allowed command (no creep correction). Commands: drawn from the training distribution (sampled_program), the run's ranges: full stick vx 0.5, vy 0.5, wz 1. Reference: sport mode (the H1-2 Sport Mode Walking Report).
Arms: held at 0 rad (no arms policy).
Falls: 48 of 125 envs (fall rate 0.384; by the segment they fell in: after_program 2, settle 0, step 0, flick 0, small 0, sampled 46).
Code 53e06b0, conditions 52696738da.

### Tracking: the lag-allowed command, while stepping

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Direction cos(commanded, actual) xy velocity, mean | 0.482 | 0.96 (creep removed; 0.65 raw) | ≥ 0.95 | **no** |
| Turn sense correct, commanded |wz| > 0.1 rad/s | 0.474 | 0.994 | ≥ 0.99 | **no** |
| Linear velocity error, mean (m/s) | 0.219 | 0.147 | ≤ 0.15 | **no** |
| Angular velocity error, mean (rad/s) | 0.294 | 0.050 | ≤ 0.05 | **no** |
| Linear speed achieved / commanded, median | 0.351 | 0.930 | ≥ 0.9 | **no** |
| Turn rate achieved / commanded, median | -0.025 | 0.910 | ≥ 0.9 | **no** |
| Linear velocity error, p95 (m/s) | 0.512 | 0.221 |  |  |
| Angular velocity error, p95 (rad/s) | 0.916 | 0.122 |  |  |

### The command the policy sees, the whole program: stride-mean velocity error; falls

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Linear velocity error vs the command the policy sees, mean (m/s) | 0.201 |  |  |  |
| Angular velocity error vs the command the policy sees, mean (rad/s) | 0.278 |  |  |  |
| Fall rate: envs that fell, share | 0.384 |  |  |  |
| Envs that fell | 48 |  |  |  |

### Response fit per axis

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| vx gain | 0.070 |  |  |  |
| vx delay (s) | 0.40 |  |  |  |
| vx tau (s) | 0.15 |  |  |  |
| vx bias | -0.064 |  |  |  |
| vy gain | 0.504 |  |  |  |
| vy delay (s) | 0.45 |  |  |  |
| vy tau (s) | 1.20 |  |  |  |
| vy bias | 0.019 |  |  |  |
| wz gain | -0.047 |  |  |  |
| wz delay (s) | 0.00 |  |  |  |
| wz tau (s) | 1.15 |  |  |  |
| wz bias | -0.069 |  |  |  |

### Gait and feet (while commanded and stepping)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Stride period, median (s) | 0.700 | 0.700 |  |  |
| Stride period, IQR (s) | 0.040 | 0.010 |  |  |
| Steps per second (knee peaks) | 2.89 | 2.78 |  |  |
| Swing clearance at the knee peak, median (cm) | 7.9 | 6.0 |  |  |
| Swing clearance at the knee peak, p10 (cm) | 6.5 | 5.3 |  |  |
| Ankle height difference per stride, median (cm) | 8.7 | 6.3 |  |  |
| Ankle height difference per stride, p90 (cm) | 10.8 | 6.8 |  |  |
| Knee swing per stride, median (rad) | 0.39 | 0.40 |  |  |
| Knee swing peak, median (rad) | 1.78 | 1.02 |  |  |
| Foot in the air, share of foot-time | 0.256 |  |  |  |
| Both feet down, share of time | 0.492 |  |  |  |
| Air phases per second | 3.09 |  |  |  |
| Air phase duration, median (s) | 0.160 |  |  |  |
| Peak lift per air phase, median (cm) | 7.4 |  |  |  |
| Peak lift per air phase, p90 (cm) | 10.1 |  |  |  |

### Posture and safety

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Torso roll sd while stepping (deg) | 2.81 | 0.83 |  |  |
| Torso pitch sd while stepping (deg) | 2.86 | 0.75 |  |  |
| Falls per env-minute | 0.497 |  |  |  |
| GOLEM e-stop trips, share of steps | 0.0000 |  |  |  |
| Commanded but not stepping, share | 0.000 |  |  |  |
| Small commands not stepped, share | 0.000 |  |  |  |

### By segment kind

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| sampled: cos v | 0.483 |  |  |  |
| sampled: turn sense | 0.472 |  |  |  |
| sampled: lin err | 0.231 |  |  |  |
| sampled: ang err | 0.313 |  |  |  |
| sampled: speed ratio | 0.350 |  |  |  |
| sampled: turn ratio | -0.026 |  |  |  |

Run overrides: `(none)`
