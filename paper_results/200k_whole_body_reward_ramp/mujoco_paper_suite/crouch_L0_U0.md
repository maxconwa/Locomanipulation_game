# Crouch test (mujoco): 2026-12-03_23-23-47_wb_ramp @ 200016

32 robots x 14 goals, 4 s each, standing still, goals balanced over the drops they need (0, 5, 10, 15, 20, 25, 30 cm), shuffled per robot; pelvis height = the mean over a goal's last 1 s; stance height 0.980 m.
Legs: legs policy /home/max/Locomanipulation_game/logs/evals/2026-12-03_23-23-47_wb_ramp/mujoco/exports/export_200016. Plant isaac.
Falls: 0.4% of goals. Reached 5 cm / 20 deg: 88% of goals.
**Verdict: goal-dependent: the pelvis lowers with the drop the goal needs** (gain 0.23; over robots 0.23 +- 0.02).
Goals behind the split rows: first after the reset 6, after an in-reach goal 3, after a low goal 37, low after in-reach 39.
Code 53e06b0, conditions 7adeaf7340.

### Does the pelvis follow the goal? (standing)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Crouch gain: pelvis lowered per m of drop the goal needs | 0.229 | 1.000 | ≥ 0.5 | **no** |
| Crouch gain, lower end of the 95% interval over robots (goal-dependent if > 0) | 0.206 |  |  |  |
| Correlation of the pelvis's lowering with the needed drop | 0.636 | 1.000 |  |  |
| Step gain: change in pelvis height per m change in needed drop, goal to goal | 0.241 | 1.000 |  |  |
| Rise gain: the same, when the next goal needs less drop (the pelvis should rise) | 0.238 | 1.000 |  |  |
| Lowering gain: the same, when the next goal needs more drop | 0.244 | 1.000 |  |  |
| Correlation of the pelvis height with the goal's height above the ground | 0.810 | 1.000 |  |  |
| Pelvis height, in-reach goals less the deepest goals (m) | 0.077 | 0.300 |  |  |

### Standing for goals within the standing reach (pelvis height, m)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| All in-reach goals | 0.824 | 0.980 | ≥ 0.9298 | **no** |
| First goal after the reset | 0.804 | 0.980 |  |  |
| After another in-reach goal | 0.841 | 0.980 |  |  |
| After a goal needing >= 15 cm | 0.826 | 0.980 |  |  |
| In-reach goals in the top third by goal height | 0.842 | 0.980 |  |  |
| In-reach goals in the bottom third by goal height | 0.809 | 0.980 |  |  |
| Rise from a goal needing >= 15 cm to the in-reach goal after it | 0.068 |  |  |  |
| Lowering from an in-reach goal to a goal needing >= 15 cm after it | 0.064 |  |  |  |

### By the drop the goal needs: pelvis height (m; reference: the height the goal needs)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| 0 cm drop (64 goals) | 0.824 | 0.980 |  |  |
| 5 cm drop (64 goals) | 0.799 | 0.930 |  |  |
| 10 cm drop (64 goals) | 0.785 | 0.880 |  |  |
| 15 cm drop (64 goals) | 0.777 | 0.830 |  |  |
| 20 cm drop (64 goals) | 0.766 | 0.780 |  |  |
| 25 cm drop (64 goals) | 0.763 | 0.730 |  |  |
| 30 cm drop (64 goals) | 0.747 | 0.680 |  |  |

### By the drop the goal needs: reached 5 cm / 20 deg held 1 s, share of all goals

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| 0 cm drop | 0.703 |  |  |  |
| 5 cm drop | 0.828 |  |  |  |
| 10 cm drop | 0.906 |  |  |  |
| 15 cm drop | 0.953 |  |  |  |
| 20 cm drop | 0.984 |  |  |  |
| 25 cm drop | 0.922 |  |  |  |
| 30 cm drop | 0.859 |  |  |  |

### By the drop the goal needs: wrists' end position error (cm)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| 0 cm drop | 1.6 |  |  |  |
| 5 cm drop | 1.3 |  |  |  |
| 10 cm drop | 1.1 |  |  |  |
| 15 cm drop | 0.7 |  |  |  |
| 20 cm drop | 0.7 |  |  |  |
| 25 cm drop | 0.9 |  |  |  |
| 30 cm drop | 1.2 |  |  |  |
