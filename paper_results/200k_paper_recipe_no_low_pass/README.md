# 200k, paper recipe, no command low-pass

The training run `2026-12-02_19-40-55_Paper200kWarmGoals`, copied whole from `logs/skrl/locomanip_marl/`.

- Task `LocoManip-Marl-Paper-v0`, 4096 envs, seed 42, from scratch, 200,016 steps per env (4,167 updates), no launch
  overrides. Started 2026-12-02 19:41, finished 2026-12-03 05:47 (9 h 44 min on one RTX 5070 Ti, with MuJoCo scoring
  alongside).
- Code: commit `58ca1fd` plus the change in `recipe_vs_58ca1fd.diff` (arm goals from the first step on the base
  controller alone through the warm start; the residual, the legs' share and the goal curriculum wait for the gate).
- Recipe: every goal rides on the upright stance frame (no world-fixed goals), the velocity command is the five-way
  mix as drawn (no stop after a walk, no low-pass), the knee-standing term on.
- The warm-start gate passed at step 68,600 on the original thresholds (linear error 0.127 m/s, angular error 0.146
  rad/s, direction cosine 0.894, turn sense 0.964). `warm_start_gate.yaml` was written after that and had no effect.
- The goal curriculum stayed at level 1 for the whole run (it was judged on all goals, and their reach share stayed
  under 0.5), so this policy walks and reaches goals within the standing reach but does not crouch for low goals.

Contents: `checkpoints/agent_<step>.pt` (every 9,600 steps and the last, 200,016), `curriculum/state_<step>.pt` (the
curriculum state each checkpoint goes with), `params/` (the env and agent configuration as run), `arm_goal_pool.pt`
(the arm goals' pool), the TensorBoard event file.

MuJoCo, final checkpoint (`evals/`, 1000 commands / 1000 goals per phase): walking with the arms at rest: 0 of 125
robots fell, direction cosine 0.963, linear error 0.085 m/s, angular error 0.117 rad/s, 0.82 of the commanded speed.
Goals within the standing reach reached at 5 cm / 20 deg: 0.98 standing, 0.87 walking; no goal ended in a fall.
Crouch gain 0.01.

To evaluate a checkpoint from here: `python -m evals.mujoco.legs.get_scorecard --checkpoint
paper_results/200k_paper_recipe_no_low_pass/checkpoints/agent_200016.pt --training_commands` (results go to
`logs/evals/200k_paper_recipe_no_low_pass/`).
