# 200k, IK Upper: the paper recipe with the arms on the base controller alone

The training run `2026-12-03_14-57-35_ik_upper`, copied whole from `logs/skrl/locomanip_marl/`: the paper task trained
from scratch with the arms' learned residual at zero gain for the whole run, so the wrists are driven by the base
controller alone (the IK solve, the joint-space trajectory, the gravity offset and the pose-error integral). The
lower-body policy trains as in the paper recipe.

- Task `LocoManip-Marl-Paper-v0`, 4096 envs, seed 42, from scratch, 200,016 steps per env (4,167 updates of 48), a
  checkpoint every 9,600:
  `python scripts/skrl/train.py --headless --name ik_upper --seed 42 env.actions.arm_pos.residual_gain=0.0`
  (with `OMNI_KIT_ACCEPT_EULA=YES` in the environment, under nohup).
- Launch override (`params/hydra_overrides.txt`), the only one: `env.actions.arm_pos.residual_gain=0.0`.
- Code: commit `928c944`, nothing uncommitted in the tracked files (the working tree's one untracked folder, `paper/`,
  is not code the run uses). `train.py` at this commit writes no `base_commit.txt`; the commit was recorded by hand
  at the launch (`git rev-parse HEAD`).
- Started 2026-12-03 14:57, the last checkpoint saved 2026-12-04 00:23 (9 h 25 min of training, 33,898 s, on one
  RTX 5070 Ti, 16 GB; MuJoCo videos of the checkpoints at 28,800, 57,600, 96,000 and 144,000 steps rendered on the
  CPU alongside).
- `params/env.yaml` as run: `actions.arm_pos.residual_gain` 0.0, `command_filter_tau` 0.5, `warm_start_max_ang_err`
  0.2, `curriculum_reach_hold_s` 0.25, `reach_hold_s` 1.0, `curriculum_standing_only` false, `warm_start_goals` true,
  `warm_start_frozen_policies` [arms], `num_envs` 4096.
- The arms agent still runs and trains (its actor frozen through the warm start, "arms: actor frozen, its critic
  alone trains from the update at timestep 47", and released at the gate, "arms: actor released, it trains from the
  update at timestep 40511"); with a gain of 0 its outputs move nothing at any time. The MuJoCo exports of the
  checkpoints have `arm_residual_scales` all 0.
- The warm-start gate passed at step 40,500 on the recipe's thresholds (linear error 0.132 m/s, angular error 0.197
  rad/s, direction cosine 0.866, turn sense 0.922; speed ratio 0.807, turn ratio 0.692). The run had no
  `warm_start_gate.yaml` and no deadline. The last two-policy run passed its gate at step 55,300.

## The goal curriculum over training

Judged from the gate on. Level 1 until step 47,040; one level per window from there to level 8 at step 49,104
(levels 2 to 8 first logged at steps 47,088, 47,424, 47,760, 48,096, 48,432, 48,768 and 49,104); level 9 at step
58,800; level 10, the last, at step 69,840, held to the end.

| Step | `arm_goal_level` | `arm_reach_share` | `fell` | pelvis on stance goals (m) | pelvis on crouch goals (m) |
| --- | --- | --- | --- | --- | --- |
| 29,040 | 1 | 0.392 | 0.827 | 0.962 | (none logged) |
| 40,500 (the gate) | 1 | 0.573 | 0.518 | 0.965 | 0.934 |
| 57,840 | 8 | 0.794 | 0.320 | 0.965 | 0.957 |
| 70,000 | 10 | 0.801 | 0.331 | 0.949 | 0.934 |
| 96,336 | 10 | 0.882 | 0.278 | 0.927 | 0.853 |
| 144,192 | 10 | 0.949 | 0.207 | 0.888 | 0.810 |
| 200,016 | 10 | 0.939 | 0.178 | 0.926 | 0.830 |

Single logged points; the two pelvis heights move by a few cm from one logged point to the next.

## Final training metrics

As logged (TensorBoard), on training's own commands and goals: the last step, and the mean over the last 9,600 steps.

| Metric | At step 200,016 | Mean, last 9,600 steps |
| --- | --- | --- |
| `Curriculum/arm_goal_level` | 10 | 10 |
| `Curriculum/arm_reach_share` | 0.939 | 0.931 |
| `Metrics/sport/cos` | 0.881 | 0.879 |
| `Metrics/sport/turn_sense` | 0.949 | 0.952 |
| `Metrics/sport/lin_err` (m/s) | 0.132 | 0.133 |
| `Metrics/sport/ang_err` (rad/s) | 0.154 | 0.153 |
| `Metrics/sport/speed_ratio` | 0.755 | 0.764 |
| `Metrics/sport/turn_ratio` | 0.806 | 0.802 |
| `Episode_Termination/fell` | 0.178 | 0.187 |
| `Episode_Termination/golem_estop` | 0 | 0 |
| `Metrics/arm_targets/stance_goal_pelvis_height` (m) | 0.926 | 0.914 |
| `Metrics/arm_targets/crouch_goal_pelvis_height` (m) | 0.830 | 0.824 |
| `Metrics/arm_targets/crouch_goal_target_height` (m) | 0.820 | 0.812 |
| `Metrics/arm_targets/goal_position_error` (m) | 0.068 | 0.067 |
| `Metrics/arm_targets/goal_orientation_error` (rad) | 0.191 | 0.179 |

## MuJoCo, final checkpoint

`python -m evals.paper.run --checkpoint <run>/checkpoints/agent_200016.pt --only locomotion,ik,crouch`, on the CPU, 4
workers, code `928c944`; results in `logs/evals/2026-12-03_14-57-35_ik_upper/paper/200016/`. The evals read the run's
own residual gain, so its arms are the base controller in every scorecard; the workspace scorecards with an arms
policy would repeat the IK ones and were not run.

Locomotion (125 robots, 1000 commands drawn as training draws them, the arms held at 0 rad with no arms policy),
against the lag-allowed command while stepping:

| lambda_L | Robots that fell | Direction cosine | Turn sense | Linear error (m/s) | Angular error (rad/s) | Speed / commanded | Turn rate / commanded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 of 125 | 0.959 | 0.993 | 0.090 | 0.100 | 0.858 | 0.763 |
| 0.5 | 0 of 125 | 0.940 | 0.997 | 0.105 | 0.097 | 0.796 | 0.756 |
| 1 | 0 of 125 | 0.885 | 0.989 | 0.129 | 0.123 | 0.784 | 0.654 |

The crouch tests and the IK Upper scorecards (the arm goals standing and walking) were still being scored when this
was committed; their numbers are added here when they finish.

## Contents

`checkpoints/agent_<step>.pt` (every 9,600 steps and the last, 200,016; `best_agent.pt` is skrl's own),
`curriculum/state_<step>.pt` (the curriculum state each checkpoint goes with), `params/` (the env and agent
configuration as run, the task and the override), `arm_goal_pool.pt` (the arm goals' pool), the TensorBoard event
file, `train_log.txt` (the training process's output, the progress bar's lines taken out).

To evaluate a checkpoint from here: `python -m evals.mujoco.legs.get_scorecard --checkpoint
paper_results/200k_ik_upper/checkpoints/agent_200016.pt --training_commands` (results go to
`logs/evals/200k_ik_upper/`).
