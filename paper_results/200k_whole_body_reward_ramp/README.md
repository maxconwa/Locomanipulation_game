# 200k, whole-body baseline, the arms' reward ramped in after the gate

The training run `2026-12-03_23-23-47_wb_ramp`, copied whole from `logs/skrl/locomanip_marl/`: the monolithic baseline
pi_wb (one policy for all 26 joints), from scratch, with one change against `../200k_whole_body_final/`: through the
warm start the agent's reward is the legs' reward alone. `../200k_whole_body_no_low_pass/README.md` describes the
baseline (actions, observation, reward, critic).

- Task `LocoManip-WholeBody-v0`, 4096 envs, seed 42, from scratch, 200,016 steps per env (4,167 updates of 48), no
  launch overrides (`params/hydra_overrides.txt` is empty):
  `python scripts/skrl/train.py --headless --task LocoManip-WholeBody-v0 --name wb_ramp --seed 42`.
- Code: launched on commit `1a182cf` (`params/base_commit.txt`) with the uncommitted change in
  `params/code_vs_HEAD.patch`, committed afterwards unchanged as `7c0919c`. The later commit `c3011a2` (the policy
  updated on the 12 leg action dimensions alone through the warm start) is not in this run.
- Started 2026-12-03 23:23, finished 2026-12-04 07:24: 8 h 00 min of training (skrl: 28,753 s) on one RTX 4090
  (24 GB), an i9-14900KF, 62 GB of RAM. MuJoCo videos of twelve checkpoints were rendered alongside. The process
  exited with 0, was not restarted, and the log has no "fail to launch kernel" line.
- The one change against `../200k_whole_body_final/` (the two `params/env.yaml` files differ only in it, apart from
  paths and the run's name): `warm_start_ramp_bodies: [arms]`. Through the warm start the whole-body agent's reward is
  the legs' reward alone (its terms, one fall cost of -20, the legs' e-stop cost), as the two-agent legs'; the arms'
  reward (their terms, their fall and e-stop costs) is multiplied by the arm goals' ramp, 0 until the gate and 0 to 1
  over the 20,000 steps after it, with the arms' residual. In `../200k_whole_body_final/` the arms' reward was in the
  sum from the first step. Nothing else was changed: the arm outputs still train with no gain before the gate, and
  the learning settings are the same.
- `Reward / Instantaneous reward (min)` is about -20 before the gate and about -41 from step 124,800 on (-40 from the
  first step in `../200k_whole_body_final/`).
- The run has no `warm_start_gate.yaml`: no threshold or deadline was written while it trained.

## What happened

- **The warm-start gate passed, at step 104,500**, on its own thresholds (0.15 m/s, 0.20 rad/s, 0.8, 0.9). The log:
  "Warm start over at step 104500: tracking metrics lin_err 0.137, ang_err 0.198, cos 0.867, speed_ratio 0.816,
  turn_ratio 0.658, turn_sense 0.915". `../200k_whole_body_final/` never passed it in 200,016 steps; the two-policy
  run on the same recipe (`../200k_paper_recipe_final/`) passed at step 46,500.
- **From the gate to the end the velocity tracking fell.** In the first block after the gate (to 115,200) the
  angular error and the turn sense were still at their best (0.203 rad/s, 0.915); every block after it is worse
  than the one before on most of the metrics, apart from the block to 163,200 (linear error 0.251 to 0.248 m/s,
  direction cosine 0.451 to 0.472). From the block before the gate (96,000 to 104,500) to the last 9,600 steps: linear error 0.141 to 0.267 m/s, angular error 0.210 to 0.367 rad/s,
  direction cosine 0.860 to 0.308, turn sense 0.906 to 0.580, speed over commanded 0.80 to 0.37. The best single
  logged values are all within 5,000 steps of the gate: linear error 0.136 m/s (step 105,552), angular error
  0.192 rad/s (108,864), direction cosine 0.872 (103,680), turn sense 0.925 (109,152).
- **Goal level** (`Curriculum/arm_goal_level`, the step each level was first logged): 2 at 110,544, then a level
  every 288 to 384 steps to 9 at 112,896, and 10 at 134,592. It never went down.
- **The pelvis lowered on every goal after the gate.** On goals needing a crouch it went from 0.937 m (the goals
  needed 0.877 m) in the block to 115,200 to 0.810 m (needed 0.811 m) at the end; on goals within the standing reach
  from 0.955 m to 0.851 m (the stance height is 0.98 m; `../200k_paper_recipe_final/` ends at 0.832 m and 0.923 m).
- **The policy's std** (`checkpoints/agent_<step>.pt`): the 12 leg dimensions were under their 0.600 bound from
  19,200 to 115,200 (mean 0.562 to 0.596, the lowest dimension 0.384 at 105,600) and all at the bound from 124,800
  on; in `../200k_whole_body_final/` they were at the bound at every checkpoint. The 14 arm dimensions' mean rose
  from 0.093 at 9,600 to 0.125 at 96,000, the last checkpoint before the gate, and to 0.301 at the end.

## By checkpoint

Each metric's mean over the 9,600 steps before the checkpoint (200 logged values; the last row over the 8,016 steps
since 192,000), from TensorBoard; the level is the one at the checkpoint. Errors in m/s and rad/s on training's own
commands (`Metrics/sport/`); speed: speed over commanded; fell: the share of episode ends that are falls; reach: the
share of finished goals passing the curriculum's test (5 cm / 20 deg held 0.25 s), over all goals and over those
needing a crouch; pelvis heights in m: on goals needing a crouch, the height those goals need, and on goals within
the standing reach. Std: the mean over the legs' 12 and the arms' 14 action dimensions in the checkpoint. Video
falls: falls in the checkpoint's 94 s MuJoCo video (`python -m evals.mujoco.get_video --legs <ckpt> --arms <ckpt>`);
blank where no video was rendered. The gate passed at 104,500.

| Step | Lin. err | Ang. err | Cos | Turn sense | Speed | Fell | Level | Reach, all | Reach, crouch | Pelvis, crouch goals | Needed | Pelvis, in-reach goals | Legs std | Arms std | Video falls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9,600 | 0.522 | 0.353 | 0.025 | 0.502 | 1.40 | 0.98 | 1 |  |  |  |  | 0.891 | 0.600 | 0.093 |  |
| 19,200 | 0.420 | 0.366 | 0.031 | 0.531 | 0.72 | 1.00 | 1 | 0.87 |  |  |  | 0.906 | 0.596 | 0.090 | 7 |
| 28,800 | 0.326 | 0.376 | 0.084 | 0.544 | 0.52 | 1.00 | 1 | 0.83 |  |  |  | 0.947 | 0.580 | 0.093 | 0 |
| 38,400 | 0.360 | 0.371 | 0.086 | 0.590 | 0.77 | 0.95 | 1 | 0.56 |  |  |  | 0.953 | 0.577 | 0.097 | 1 |
| 48,000 | 0.307 | 0.319 | 0.198 | 0.725 | 0.64 | 0.87 | 1 | 0.56 |  |  |  | 0.952 | 0.573 | 0.101 |  |
| 57,600 | 0.238 | 0.295 | 0.498 | 0.784 | 0.54 | 0.79 | 1 | 0.56 |  |  |  | 0.951 | 0.569 | 0.106 | 0 |
| 67,200 | 0.189 | 0.267 | 0.721 | 0.831 | 0.65 | 0.71 | 1 | 0.56 |  |  |  | 0.952 | 0.568 | 0.111 | 0 |
| 76,800 | 0.170 | 0.242 | 0.788 | 0.864 | 0.71 | 0.63 | 1 | 0.61 |  |  |  | 0.952 | 0.566 | 0.115 | 0 |
| 86,400 | 0.159 | 0.230 | 0.819 | 0.881 | 0.75 | 0.57 | 1 | 0.61 |  |  |  | 0.951 | 0.563 | 0.120 |  |
| 96,000 | 0.146 | 0.223 | 0.847 | 0.890 | 0.79 | 0.54 | 1 | 0.62 |  |  |  | 0.951 | 0.567 | 0.125 | 0 |
| 105,600 | 0.140 | 0.208 | 0.861 | 0.907 | 0.81 | 0.53 | 1 | 0.63 |  |  |  | 0.953 | 0.562 | 0.128 |  |
| 115,200 | 0.153 | 0.203 | 0.828 | 0.915 | 0.75 | 0.53 | 9 | 0.74 | 0.69 | 0.937 | 0.877 | 0.955 | 0.582 | 0.135 | 0 |
| 124,800 | 0.182 | 0.248 | 0.751 | 0.862 | 0.67 | 0.58 | 9 | 0.73 | 0.59 | 0.944 | 0.838 | 0.952 | 0.600 | 0.153 | 0 |
| 134,400 | 0.213 | 0.284 | 0.645 | 0.803 | 0.57 | 0.62 | 9 | 0.76 | 0.67 | 0.930 | 0.836 | 0.944 | 0.600 | 0.169 |  |
| 144,000 | 0.231 | 0.316 | 0.564 | 0.729 | 0.51 | 0.67 | 10 | 0.78 | 0.73 | 0.896 | 0.823 | 0.929 | 0.600 | 0.187 | 0 |
| 153,600 | 0.251 | 0.327 | 0.451 | 0.693 | 0.49 | 0.67 | 10 | 0.77 | 0.73 | 0.869 | 0.815 | 0.913 | 0.600 | 0.203 |  |
| 163,200 | 0.248 | 0.336 | 0.472 | 0.675 | 0.42 | 0.63 | 10 | 0.77 | 0.75 | 0.850 | 0.813 | 0.893 | 0.600 | 0.223 |  |
| 172,800 | 0.252 | 0.345 | 0.439 | 0.651 | 0.43 | 0.64 | 10 | 0.77 | 0.75 | 0.848 | 0.814 | 0.885 | 0.600 | 0.239 | 0 |
| 182,400 | 0.261 | 0.350 | 0.361 | 0.637 | 0.39 | 0.61 | 10 | 0.75 | 0.78 | 0.831 | 0.813 | 0.868 | 0.600 | 0.258 |  |
| 192,000 | 0.264 | 0.359 | 0.345 | 0.601 | 0.37 | 0.58 | 10 | 0.78 | 0.81 | 0.818 | 0.813 | 0.857 | 0.600 | 0.282 |  |
| 200,016 | 0.268 | 0.367 | 0.302 | 0.581 | 0.38 | 0.55 | 10 | 0.79 | 0.81 | 0.810 | 0.811 | 0.851 | 0.600 | 0.301 | 0 |

Through step 104,500 the arms are on their base controller alone and every goal is from level 1, so the reach column
there is the base controller's, and there are no goals needing a crouch.

## Final training metrics

Mean over the last 9,600 steps (TensorBoard), training's own commands and goals, beside the whole-body run with the
arms' reward from the first step and the two-policy run on the same recipe (both read from their event files the
same way):

| Metric | This run | Whole body, arms' reward from step 0 (`../200k_whole_body_final/`) | Two policies (`../200k_paper_recipe_final/`) |
|---|---|---|---|
| direction cosine (`Metrics/sport/cos`) | 0.308 | 0.076 | 0.900 |
| turn sense (`Metrics/sport/turn_sense`) | 0.580 | 0.703 | 0.960 |
| linear error (`Metrics/sport/lin_err`, m/s) | 0.267 | 0.275 | 0.120 |
| angular error (`Metrics/sport/ang_err`, rad/s) | 0.367 | 0.313 | 0.144 |
| speed / commanded (`Metrics/sport/speed_ratio`) | 0.37 | 0.16 | 0.82 |
| episode ends that are falls (`Episode_Termination/fell`) | 0.56 | 0.44 | 0.20 |
| GOLEM e-stop ends | 0 | 0 | 0 |
| warm start over at step | 104,500, by the gate | never | 46,500, by the gate |
| goal level (`Curriculum/arm_goal_level`) | 10 | 1 | 10 |
| reach share, all goals / goals needing a crouch | 0.786 / 0.813 | 0.999 / none | 0.915 / 0.878 |
| goal position / orientation error (m / rad) | 0.089 / 0.310 | 0.080 / 0.169 | 0.072 / 0.210 |
| pelvis on goals needing a crouch / within the standing reach (m) | 0.811 / 0.851 | none / 0.947 | 0.832 / 0.923 |
| `Episode_Reward/legs/feet_swing_height_tracking` | 1.10 | 0.25 | 1.82 |

`../200k_whole_body_final/`'s reach share is on level-1 goals (the standing reach) with the base controller alone;
the other two are at level 10 with the residual. The bonus tolerance (2 mm / 5 deg held 1 s) was not reached:
`Episode_Reward/arms/goal_reached` is 0.

Measured in this run's logs, without a test of what caused the fall in tracking after the gate: it starts in the
20,000 steps after the gate (104,500 to 124,500), in which four things start together: the arms' reward and fall cost
come into the sum, the arms' residual gets its gain, the legs' action_accel penalty ramps in, and the goal curriculum
goes from level 1 to 9; it goes on after the ramp is at 1. None of the four was tested apart from the others. `Episode_Reward/tracking/legs` is 0.73 in the 9,600 steps before the gate and 0.74 at the
end (0.54 in the block to 134,400), `Episode_Reward/tracking/arms` 2.10 and 1.96; the mean knee angle while standing
(`Metrics/base_velocity/stand_knee`) goes from 0.80 rad before the gate to 1.39 rad at the end, while walking from
1.02 to 1.43 rad; `Policy / Standard deviation (whole)` goes from 0.33 to 0.44.

## MuJoCo, final checkpoint

`python -m evals.paper.run --checkpoint logs/skrl/locomanip_marl/2026-12-03_23-23-47_wb_ramp/checkpoints/agent_200016.pt
--lambdas 0` (lambda 0 only: the baseline has no lambdas), on commit `53e06b0` (the code of `7c0919c`), on the CPU,
4 workers, 2026-12-04 07:26 to 07:52. The suite's scorecards are in `mujoco_paper_suite/`. The other column is
`../200k_whole_body_final/README.md`'s, not rerun here.

| Evaluation | This run | Whole body, arms' reward from step 0 |
|---|---|---|
| Locomotion (arms held at 0 rad, no arms policy; 125 robots, 1000 of training's commands): robots that fell | 48 of 125 (0.38) | 113 of 125 (0.90) |
| direction cosine / linear error / angular error (vs the command the policy sees) / speed vs commanded | 0.48 / 0.201 m/s / 0.278 rad/s / 0.35 | -0.08 / 0.312 m/s / 0.264 rad/s / 0.29 |
| turn sense | 0.47 | 0.75 |
| Arms, standing (goal level 10, 125 x 8 goals): reached at 5 cm / 20 deg, goals with a fall | 0.77, 0.006 | 0.64, 0.02 |
| end position error mean / median, rotation error mean | 15.2 mm / 6.1 mm, 6.1 deg | 26.7 mm / 12.4 mm, 10.4 deg |
| Arms, goals while commanded to walk: reached, goals with a fall | 0.70, 0.001 | 0.64, 0.04 |
| legs' linear / angular error while commanded to walk | 0.256 m/s / 0.348 rad/s | 0.283 m/s / 0.351 rad/s |
| IK only (residual 0, the policy's legs), standing: reached, goals with a fall | 0.39, 0.19 | 0.35, 0.19 |
| IK only, goals while commanded to walk: reached, goals with a fall | 0.18, 0.16 | 0.42, 0.22 |
| Crouch gain (pelvis lowered per m of drop the goal needs) | 0.23 +- 0.02 (goal-dependent; 0.4% of goals with a fall) | 0.12 +- 0.01 (goal-dependent; 1.8% of goals with a fall) |

The paper table's pi_wb row (`mujoco_paper_suite/results.json`; `tables.tex` leaves that row blank), over 1000
commands or goals per evaluation, Lin. in m/s, Ang. in rad/s, Pos. in m, Ori. in rad, Fall as a share (of robots in
locomotion, of goals in the other two):

| | Locomotion Lin. / Ang. / Fall | Workspace Pos. / Ori. / Fall | Loco-manipulation Lin. / Ang. / Pos. / Ori. / Fall |
|---|---|---|---|
| pi_wb, this run | 0.201 / 0.278 / 0.384 | 0.0152 / 0.107 / 0.006 | 0.256 / 0.348 / 0.0234 / 0.159 / 0.001 |
| pi_wb, `../200k_whole_body_final/` | 0.312 / 0.264 / 0.904 | 0.0267 / 0.182 / 0.022 | 0.283 / 0.351 / 0.0238 / 0.174 / 0.036 |
| IK Upper (the base controller alone, this run's legs) | | 0.0354 / 0.120 / 0.185 | 0.302 / 0.355 / 0.0469 / 0.137 / 0.163 |

- Locomotion, per axis (`mujoco_paper_suite/locomotion_L0.md`): the response fit's gain is 0.07 on vx, 0.50 on vy and
  -0.05 on the turn rate; the median turn rate over commanded is -0.03; 46 of the 48 falls are in the sampled
  commands.
- Crouch test: the pelvis is at 0.824 m on goals within the standing reach (the stance height is 0.98 m) and 0.747 m
  on goals needing a 30 cm drop (which need 0.68 m); reached at 5 cm / 20 deg 0.70 at 0 cm of drop, 0.91 at 10 cm,
  0.98 at 20 cm, 0.86 at 30 cm.
- The MuJoCo video program (`evals.mujoco.get_video`, the checkpoint as `--legs` and `--arms`, 94 s) had 7 falls at
  checkpoint 19,200, 1 at 38,400 and none at the ten others it was run on (the table above).

## Contents

`checkpoints/agent_<step>.pt` (every 9,600 steps and the last, 200,016; one agent, `whole`; `best_agent.pt` is skrl's
own), `curriculum/state_<step>.pt` (the curriculum state each checkpoint goes with), `params/` (the env and agent
configuration as run, the task, the empty overrides, `base_commit.txt` and `code_vs_HEAD.patch`, written beside the
run at launch), `arm_goal_pool.pt` (the arm goals' pool), the TensorBoard event file, `mujoco_paper_suite/` (the
paper suite's scorecards, `results.json` and `tables.tex` for the final checkpoint).

To evaluate: `python scripts/skrl/export_marl.py --checkpoint <ckpt> --out <folder>` writes `whole.pt`;
`python -m evals.mujoco.get_video --legs <ckpt> --arms <ckpt>` (the same checkpoint for both) runs it in MuJoCo.
