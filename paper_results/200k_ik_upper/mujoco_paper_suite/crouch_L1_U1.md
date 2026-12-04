# Crouch test (mujoco): 2026-12-03_14-57-35_ik_upper @ 200016

32 robots x 14 goals, 4 s each, standing still, goals balanced over the drops they need (0, 5, 10, 15, 20, 25, 30 cm), shuffled per robot; pelvis height = the mean over a goal's last 1 s; stance height 0.980 m.
Legs: legs policy /home/correlllab/Locomanipulation_game/logs/evals/2026-12-03_14-57-35_ik_upper/mujoco/exports/export_200016. Plant isaac.
Falls: 0.0% of goals. Reached 5 cm / 20 deg: 94% of goals.
**Verdict: goal-dependent: the pelvis lowers with the drop the goal needs** (gain 0.59; over robots 0.59 +- 0.05).
Goals behind the split rows: first after the reset 6, after an in-reach goal 3, after a low goal 37, low after in-reach 39.
Code bfd4017, conditions 3e99125338.

### Does the pelvis follow the goal? (standing)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Crouch gain: pelvis lowered per m of drop the goal needs | 0.585 | 1.000 | ≥ 0.5 | yes |
| Crouch gain, lower end of the 95% interval over robots (goal-dependent if > 0) | 0.532 |  |  |  |
| Correlation of the pelvis's lowering with the needed drop | 0.692 | 1.000 |  |  |
| Step gain: change in pelvis height per m change in needed drop, goal to goal | 0.554 | 1.000 |  |  |
| Rise gain: the same, when the next goal needs less drop (the pelvis should rise) | 0.541 | 1.000 |  |  |
| Lowering gain: the same, when the next goal needs more drop | 0.568 | 1.000 |  |  |
| Correlation of the pelvis height with the goal's height above the ground | 0.733 | 1.000 |  |  |
| Pelvis height, in-reach goals less the deepest goals (m) | 0.187 | 0.300 |  |  |

### Standing for goals within the standing reach (pelvis height, m)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| All in-reach goals | 0.935 | 0.980 | ≥ 0.9298 | yes |
| First goal after the reset | 0.960 | 0.980 |  |  |
| After another in-reach goal | 0.939 | 0.980 |  |  |
| After a goal needing >= 15 cm | 0.932 | 0.980 |  |  |
| In-reach goals in the top third by goal height | 0.974 | 0.980 |  |  |
| In-reach goals in the bottom third by goal height | 0.891 | 0.980 |  |  |
| Rise from a goal needing >= 15 cm to the in-reach goal after it | 0.171 |  |  |  |
| Lowering from an in-reach goal to a goal needing >= 15 cm after it | 0.153 |  |  |  |

### By the drop the goal needs: pelvis height (m; reference: the height the goal needs)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| 0 cm drop (64 goals) | 0.935 | 0.980 |  |  |
| 5 cm drop (64 goals) | 0.868 | 0.930 |  |  |
| 10 cm drop (64 goals) | 0.857 | 0.880 |  |  |
| 15 cm drop (64 goals) | 0.811 | 0.830 |  |  |
| 20 cm drop (64 goals) | 0.788 | 0.780 |  |  |
| 25 cm drop (64 goals) | 0.774 | 0.730 |  |  |
| 30 cm drop (64 goals) | 0.748 | 0.680 |  |  |

### By the drop the goal needs: reached 5 cm / 20 deg held 1 s, share of all goals

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| 0 cm drop | 0.953 |  |  |  |
| 5 cm drop | 0.969 |  |  |  |
| 10 cm drop | 0.922 |  |  |  |
| 15 cm drop | 0.984 |  |  |  |
| 20 cm drop | 0.953 |  |  |  |
| 25 cm drop | 0.938 |  |  |  |
| 30 cm drop | 0.859 |  |  |  |

### By the drop the goal needs: wrists' end position error (cm)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| 0 cm drop | 0.6 |  |  |  |
| 5 cm drop | 0.5 |  |  |  |
| 10 cm drop | 0.6 |  |  |  |
| 15 cm drop | 0.4 |  |  |  |
| 20 cm drop | 0.6 |  |  |  |
| 25 cm drop | 0.5 |  |  |  |
| 30 cm drop | 1.1 |  |  |  |
