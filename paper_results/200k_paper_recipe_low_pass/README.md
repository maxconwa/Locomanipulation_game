# 200k, paper recipe, with the command low-pass

The training run `2026-12-02_19-40-03_PaperLowPassWS_s42`, copied whole from `logs/skrl/locomanip_marl/`.

- Task `LocoManip-Marl-Paper-v0`, 4096 envs, seed 42, from scratch, 200,016 steps per env (4,167 updates). Started
  2026-12-02 19:40, finished 2026-12-03 04:08 (8 h 28 min on one RTX 4090, with MuJoCo videos of the checkpoints
  rendered alongside).
- Launch overrides (`params/hydra_overrides.txt`): `env.commands.base_velocity.command_filter_tau=0.5` (the low-pass)
  and `agent.agent.experiment.checkpoint_interval=10000`.
- Code: commit `58ca1fd` plus the change in `recipe_vs_58ca1fd.diff`, both recorded by the launch script at the
  launch (`git rev-parse HEAD` and `git diff HEAD`). The change: arm goals from the first step on the base controller
  alone through the warm start; the residual, the legs' share and the goal curriculum wait for the gate.
- Against `200k_paper_recipe_no_low_pass`: the two `params/env.yaml` files differ only in `command_filter_tau` (0.5
  here, 0.0 there) and `state_save_every` (10000 here, 9600 there, from the checkpoint interval). The other recipe
  settings are the same in both: `stop_after_walk_prob` 0.0, `world_frame_prob` 0.0, `warm_start_goals` true, the
  knee_standing weight 1.0, `curriculum_reach_pos_tol` 0.05 m and `curriculum_reach_rot_tol` 0.349 rad (20 deg). The
  two runs' code diffs on `58ca1fd` are separate implementations of the same change; their files differ in wording.
- The warm-start gate passed at step 55,300 on the original thresholds (linear error 0.113 m/s, angular error 0.146
  rad/s, direction cosine 0.909, turn sense 0.957). The run had no `warm_start_gate.yaml`.

Training metrics at the last step (200,016), as logged:

| Metric | Value |
| --- | --- |
| `Curriculum/arm_goal_level` | 7 |
| `Curriculum/arm_reach_share` | 0.677 |
| `Metrics/sport/cos` | 0.906 |
| `Metrics/sport/turn_sense` | 0.966 |
| `Metrics/sport/lin_err` (m/s) | 0.113 |
| `Metrics/sport/ang_err` (rad/s) | 0.135 |
| `Episode_Termination/fell` | 0.174 |
| `Metrics/arm_targets/stance_goal_pelvis_height` (m) | 0.942 |
| `Metrics/arm_targets/crouch_goal_pelvis_height` (m) | 0.902 (the goals needed 0.847) |

The goal curriculum (judged from the gate on) stayed at level 1 until step 142,560 and reached level 7 at step 146,928.

Contents: `checkpoints/agent_<step>.pt` (every 10,000 steps and the last, 200,016; `best_agent.pt` is skrl's own),
`curriculum/state_<step>.pt` (the curriculum state each checkpoint goes with), `params/` (the env and agent
configuration as run), `arm_goal_pool.pt` (the arm goals' pool), the TensorBoard event file,
`recipe_vs_58ca1fd.diff`.

MuJoCo, final checkpoint (scored on `58ca1fd` with the same uncommitted change). Walking on training's commands, with
the arms policy tracking goals: 0 of 125 robots fell, direction cosine 0.973, linear error 0.079 m/s, angular error
0.094 rad/s, 0.80 of the commanded speed, 0.78 of the commanded turn rate. Arm goals at level 10 reached at 5 cm / 20
deg: 0.855 standing, 0.732 walking; standing end error 12.9 mm mean, 5.9 mm median (the base controller alone: 7.8
mm, 1.1 mm); no goal ended in a fall. Crouch test (32 robots x 14 goals): 0 falls, crouch gain 0.38, pelvis 0.949 m
on goals within the standing reach and 0.829 m on goals needing a 30 cm drop (which need 0.68 m).

To evaluate a checkpoint from here: `python -m evals.mujoco.legs.get_scorecard --checkpoint
paper_results/200k_paper_recipe_low_pass/checkpoints/agent_200016.pt --training_commands` (results go to
`logs/evals/200k_paper_recipe_low_pass/`).
