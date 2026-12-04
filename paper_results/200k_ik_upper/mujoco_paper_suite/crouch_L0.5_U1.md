# Crouch test (mujoco): 2026-12-03_14-57-35_ik_upper @ 200016

32 robots x 14 goals, 4 s each, standing still, goals balanced over the drops they need (0, 5, 10, 15, 20, 25, 30 cm), shuffled per robot; pelvis height = the mean over a goal's last 1 s; stance height 0.980 m.
Legs: legs policy /home/correlllab/Locomanipulation_game/logs/evals/2026-12-03_14-57-35_ik_upper/mujoco/exports/export_200016. Plant isaac.
Falls: 0.0% of goals. Reached 5 cm / 20 deg: 93% of goals.
**Verdict: goal-dependent: the pelvis lowers with the drop the goal needs** (gain 0.45; over robots 0.45 +- 0.06).
Goals behind the split rows: first after the reset 6, after an in-reach goal 3, after a low goal 37, low after in-reach 39.
Code 928c944, conditions 4a68d47b4a.

### Does the pelvis follow the goal? (standing)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| Crouch gain: pelvis lowered per m of drop the goal needs | 0.452 | 1.000 | ≥ 0.5 | **no** |
| Crouch gain, lower end of the 95% interval over robots (goal-dependent if > 0) | 0.393 |  |  |  |
| Correlation of the pelvis's lowering with the needed drop | 0.653 | 1.000 |  |  |
| Step gain: change in pelvis height per m change in needed drop, goal to goal | 0.411 | 1.000 |  |  |
| Rise gain: the same, when the next goal needs less drop (the pelvis should rise) | 0.393 | 1.000 |  |  |
| Lowering gain: the same, when the next goal needs more drop | 0.430 | 1.000 |  |  |
| Correlation of the pelvis height with the goal's height above the ground | 0.682 | 1.000 |  |  |
| Pelvis height, in-reach goals less the deepest goals (m) | 0.149 | 0.300 |  |  |

### Standing for goals within the standing reach (pelvis height, m)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| All in-reach goals | 0.889 | 0.980 | ≥ 0.9298 | **no** |
| First goal after the reset | 0.952 | 0.980 |  |  |
| After another in-reach goal | 0.914 | 0.980 |  |  |
| After a goal needing >= 15 cm | 0.883 | 0.980 |  |  |
| In-reach goals in the top third by goal height | 0.924 | 0.980 |  |  |
| In-reach goals in the bottom third by goal height | 0.837 | 0.980 |  |  |
| Rise from a goal needing >= 15 cm to the in-reach goal after it | 0.134 |  |  |  |
| Lowering from an in-reach goal to a goal needing >= 15 cm after it | 0.120 |  |  |  |

### By the drop the goal needs: pelvis height (m; reference: the height the goal needs)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| 0 cm drop (64 goals) | 0.889 | 0.980 |  |  |
| 5 cm drop (64 goals) | 0.825 | 0.930 |  |  |
| 10 cm drop (64 goals) | 0.816 | 0.880 |  |  |
| 15 cm drop (64 goals) | 0.784 | 0.830 |  |  |
| 20 cm drop (64 goals) | 0.769 | 0.780 |  |  |
| 25 cm drop (64 goals) | 0.755 | 0.730 |  |  |
| 30 cm drop (64 goals) | 0.739 | 0.680 |  |  |

### By the drop the goal needs: reached 5 cm / 20 deg held 1 s, share of all goals

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| 0 cm drop | 0.953 |  |  |  |
| 5 cm drop | 0.922 |  |  |  |
| 10 cm drop | 0.922 |  |  |  |
| 15 cm drop | 0.984 |  |  |  |
| 20 cm drop | 0.953 |  |  |  |
| 25 cm drop | 0.922 |  |  |  |
| 30 cm drop | 0.875 |  |  |  |

### By the drop the goal needs: wrists' end position error (cm)

| Metric | Value | Reference | Target | Met |
| --- | --- | --- | --- | --- |
| 0 cm drop | 0.7 |  |  |  |
| 5 cm drop | 0.7 |  |  |  |
| 10 cm drop | 0.6 |  |  |  |
| 15 cm drop | 0.4 |  |  |  |
| 20 cm drop | 0.4 |  |  |  |
| 25 cm drop | 0.6 |  |  |  |
| 30 cm drop | 1.0 |  |  |  |
