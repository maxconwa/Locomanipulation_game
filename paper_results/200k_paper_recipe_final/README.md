# 200k, the final paper recipe

The training run `2026-12-03_14-48-15_Paper200kFinal`, copied whole from `logs/skrl/locomanip_marl/`: the two-policy
run on the recipe the paper describes.

- Task `LocoManip-Marl-Paper-v0`, 4096 envs, seed 42, from scratch, 200,016 steps per env (4,167 updates), no launch
  overrides: `python scripts/skrl/train.py --headless --name Paper200kFinal --seed 42`. Started 2026-12-03 14:48,
  finished 2026-12-04 00:13 (9 h 24 min of training on one RTX 5070 Ti, 16 GB, with a MuJoCo video of each checkpoint
  rendered on the CPU alongside).
- Code: commit `928c944` with a clean tree (`params/launch_commit.txt`: the commit and `git status --short` at the
  launch). No uncommitted change.
- Against `../200k_paper_recipe_low_pass/` (`params/env.yaml` of the two): the warm-start gate's angular threshold
  0.20 rad/s (0.15 there); the goal curriculum's test held 0.25 s (`curriculum_reach_hold_s`; 1 s there, shared with
  the bonus), judged on all goals in both; the arms' actor not updated through the warm start
  (`warm_start_frozen_policies: [arms]`; trained from step 0 there); no `action_accel_start_deadline_steps` (the
  legs' action_accel penalty ramps from the warm start's end only; there from the gate or step 60,000, whichever
  came first); `state_save_every` 9600 (10000 there, from its checkpoint interval). `command_filter_tau` is 0.5 in
  both (the cfg's value here, a launch override there). `agent_bodies` is new with the whole-body task and is one
  body per agent here. In code only: goals count toward the curriculum's 2000-goal window from the first step here
  (the level still moves only after the warm start); there only goals finished after the gate counted.

## What happened

- **Warm start.** The gate passed at step 46,500 (linear error 0.122 m/s, angular error 0.194 rad/s, direction cosine
  0.893, turn sense 0.918; speed ratio 0.842, turn ratio 0.683). The run had no `warm_start_gate.yaml`. The arms'
  actor was frozen from the first update and released at the update at timestep 46,511; the action_accel ramp started
  at step 46,500 (`train_console.txt`).
- **Goal level** (`Curriculum/arm_goal_level`, the step each level was first logged): 2 at 51,888, 3 at 52,224, 4 at
  52,560, 5 at 52,896, 6 at 53,232, 7 at 58,560, 8 at 73,968, 9 at 76,608, 10 at 86,928. It never went down.
- **Pelvis height by goal** (`Metrics/arm_targets/`, the velocity command still; the table's means): through step
  86,400 the pelvis on goals needing a crouch was within 1.3 cm of its height on goals within the standing reach.
  The difference then grew to 9.1 cm at the end (3.0 cm at 96,000, 5.5 at 105,600, 7.1 at 115,200, 8.6 at 153,600),
  and the pelvis's height above what the crouch goals need fell from 9.4 cm at 86,400 to 2.0 cm at the end.

## By checkpoint

Each metric's mean over the 9,600 steps before the checkpoint (200 logged values; the last row over the 8,016 steps
since 192,000), from TensorBoard; the level is the one at the checkpoint. Errors in m/s and rad/s on training's own
commands (`Metrics/sport/`); fell: the share of episode ends that are falls; reach: the
share of finished goals passing the curriculum's test (5 cm / 20 deg held 0.25 s), over all goals and over those
needing a crouch; pelvis heights in m: on goals needing a crouch, the height those goals need, and on goals within the
standing reach (the stance height is 0.98 m). Video falls: falls in the checkpoint's 94 s MuJoCo video
(`python -m evals.mujoco.get_video --legs <ckpt> --arms <ckpt>`, both policies, default lambdas).

| Step | Lin. err | Ang. err | Cos | Turn sense | Fell | Level | Reach, all | Reach, crouch | Pelvis, crouch goals | Needed | Pelvis, in-reach goals | Video falls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9,600 | 0.460 | 0.365 | 0.041 | 0.489 | 0.98 | 1 | 0.87 |  |  |  | 0.904 | 9 |
| 19,200 | 0.297 | 0.389 | 0.184 | 0.542 | 1.00 | 1 | 0.91 |  |  |  | 0.950 | 4 |
| 28,800 | 0.265 | 0.365 | 0.393 | 0.626 | 0.93 | 1 | 0.52 |  |  |  | 0.957 | 0 |
| 38,400 | 0.162 | 0.299 | 0.801 | 0.765 | 0.75 | 1 | 0.47 |  |  |  | 0.960 | 0 |
| 48,000 | 0.132 | 0.227 | 0.876 | 0.883 | 0.53 | 1 | 0.58 |  |  |  | 0.962 | 0 |
| 57,600 | 0.120 | 0.162 | 0.897 | 0.948 | 0.35 | 6 | 0.74 | 0.61 | 0.956 | 0.893 | 0.963 | 0 |
| 67,200 | 0.132 | 0.159 | 0.873 | 0.952 | 0.30 | 7 | 0.75 | 0.54 | 0.958 | 0.879 | 0.961 | 0 |
| 76,800 | 0.141 | 0.169 | 0.855 | 0.943 | 0.32 | 9 | 0.77 | 0.56 | 0.955 | 0.863 | 0.961 | 0 |
| 86,400 | 0.141 | 0.176 | 0.858 | 0.936 | 0.33 | 9 | 0.75 | 0.56 | 0.946 | 0.852 | 0.959 | 0 |
| 96,000 | 0.141 | 0.178 | 0.858 | 0.935 | 0.34 | 10 | 0.76 | 0.61 | 0.923 | 0.831 | 0.954 | 0 |
| 105,600 | 0.136 | 0.178 | 0.871 | 0.935 | 0.33 | 10 | 0.82 | 0.71 | 0.888 | 0.816 | 0.943 | 0 |
| 115,200 | 0.134 | 0.169 | 0.874 | 0.945 | 0.29 | 10 | 0.84 | 0.73 | 0.865 | 0.810 | 0.936 | 0 |
| 124,800 | 0.136 | 0.163 | 0.867 | 0.946 | 0.28 | 10 | 0.84 | 0.74 | 0.859 | 0.814 | 0.933 | 0 |
| 134,400 | 0.134 | 0.158 | 0.873 | 0.950 | 0.27 | 10 | 0.86 | 0.79 | 0.851 | 0.810 | 0.929 | 0 |
| 144,000 | 0.126 | 0.154 | 0.887 | 0.953 | 0.26 | 10 | 0.88 | 0.82 | 0.844 | 0.810 | 0.922 | 0 |
| 153,600 | 0.125 | 0.150 | 0.893 | 0.956 | 0.24 | 10 | 0.90 | 0.86 | 0.832 | 0.811 | 0.918 | 0 |
| 163,200 | 0.120 | 0.148 | 0.901 | 0.957 | 0.22 | 10 | 0.91 | 0.86 | 0.835 | 0.812 | 0.918 | 0 |
| 172,800 | 0.123 | 0.147 | 0.895 | 0.959 | 0.21 | 10 | 0.90 | 0.85 | 0.835 | 0.815 | 0.921 | 0 |
| 182,400 | 0.121 | 0.145 | 0.898 | 0.959 | 0.23 | 10 | 0.89 | 0.82 | 0.836 | 0.812 | 0.926 | 0 |
| 192,000 | 0.117 | 0.145 | 0.905 | 0.960 | 0.22 | 10 | 0.90 | 0.85 | 0.837 | 0.812 | 0.928 | 0 |
| 200,016 | 0.121 | 0.144 | 0.899 | 0.960 | 0.20 | 10 | 0.92 | 0.88 | 0.831 | 0.811 | 0.922 | 0 |

Through step 46,500 the arms are on their base controller alone and every goal is from level 1, so the reach column
there is the base controller's, and there are no goals needing a crouch.

## Final training metrics

At the last step (200,016), as logged (one logging interval; the table's last row has the means), beside
`../200k_paper_recipe_low_pass/README.md`'s:

| Metric | This run | Low-pass run |
|---|---|---|
| `Curriculum/arm_goal_level` | 10 | 7 |
| `Curriculum/arm_reach_share` (this run's test holds 0.25 s, that run's 1 s) | 0.919 | 0.677 |
| `Curriculum/arm_reach_share_needs_legs` | 0.893 | (not in its README) |
| `Metrics/sport/cos` | 0.897 | 0.906 |
| `Metrics/sport/turn_sense` | 0.957 | 0.966 |
| `Metrics/sport/lin_err` (m/s) | 0.124 | 0.113 |
| `Metrics/sport/ang_err` (rad/s) | 0.145 | 0.135 |
| `Episode_Termination/fell` | 0.187 | 0.174 |
| `Metrics/arm_targets/stance_goal_pelvis_height` (m) | 0.921 | 0.942 |
| `Metrics/arm_targets/crouch_goal_pelvis_height` (m) | 0.847 (the goals needed 0.781) | 0.902 (the goals needed 0.847) |

The two runs' goals differ at the end (level 10 here, level 7 there), so the reach shares and the pelvis heights are
not on the same goals.

## Not here

- The paper's MuJoCo suite (`python -m evals.paper.run --checkpoint <ckpt>`) had not been run on this run when this
  was written; the numbers above are training's own.
- The checkpoints' videos (133 MB each, 3 MB small) are not in the repo; they were written to
  `logs/evals/2026-12-03_14-48-15_Paper200kFinal/mujoco/legs/` on the training machine.

## Contents

`checkpoints/agent_<step>.pt` (every 9,600 steps and the last, 200,016; `best_agent.pt` is skrl's own),
`curriculum/state_<step>.pt` (the curriculum state each checkpoint goes with), `params/` (the env and agent
configuration as run, the task, the empty overrides file, the launch commit), `arm_goal_pool.pt` (the arm goals'
pool), the TensorBoard event file, `train_console.txt` (the run's console output without the progress bar's lines).

To evaluate a checkpoint from here: `python -m evals.mujoco.legs.get_scorecard --checkpoint
paper_results/200k_paper_recipe_final/checkpoints/agent_200016.pt --training_commands` (results go to
`logs/evals/200k_paper_recipe_final/`).
