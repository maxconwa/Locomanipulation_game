# 200k, whole-body baseline, the final recipe

The training run `2026-12-03_14-45-26_wb_final`, copied whole from `logs/skrl/locomanip_marl/`: the paper's monolithic
baseline pi_wb, one policy for all 26 joints, from scratch on the final recipe. The earlier whole-body run is
`../200k_whole_body_no_low_pass/`; its README describes the baseline (actions, observation, reward, critic) and its
design choices, and `params/agent.yaml` is the same in both runs apart from the log directory and the run's name.

- Task `LocoManip-WholeBody-v0`, 4096 envs, seed 42, from scratch, 200,016 steps per env (4,167 updates of 48), no
  launch overrides (`params/hydra_overrides.txt` is empty):
  `python scripts/skrl/train.py --headless --task LocoManip-WholeBody-v0 --name wb_final --seed 42`.
- Code: commit `928c944` (`params/base_commit.txt`), a clean working tree; no code or setting was changed.
- Started 2026-12-03 14:45, finished 2026-12-03 22:44: 7 h 58 min of training (skrl: 28,660 s) on one RTX 4090
  (24 GB), an i9-14900KF, 62 GB of RAM. MuJoCo videos of six checkpoints were rendered alongside. No
  "fail to launch kernel" line in the log; the process was not restarted.
- Recipe, as saved in `params/env.yaml`: `command_filter_tau` 0.5, `warm_start_max_ang_err` 0.2,
  `curriculum_reach_hold_s` 0.25, `reach_hold_s` 1.0, `curriculum_standing_only` false, `warm_start_goals` true,
  `num_envs` 4096, `agent_bodies` `whole: [legs, arms]`, `warm_start_deadline_steps` 0,
  `warm_start_frozen_policies` `[arms]` (the agent `whole` is not in it: no "actor frozen" line in the log, it trained
  from the first update).
- Against `../200k_whole_body_no_low_pass/params/env.yaml` (apart from paths and the run's name): `command_filter_tau`
  0.5 (0.0 there), `warm_start_max_ang_err` 0.2 (0.15), `curriculum_reach_hold_s` 0.25 and
  `curriculum_standing_only` false (not in that file), `warm_start_frozen_policies` (not in that file), and no
  `action_accel_start_deadline_steps` (60000 there).
- The run has no `warm_start_gate.yaml`: no threshold or deadline was written while it trained.

## What happened

- **The warm-start gate never passed.** The log has no "Warm start over" line; `Curriculum/sport_gate_streak` and
  `Curriculum/arm_goals_enabled` are 0 at every logged step. Under this code the arms' residual, the goal curriculum
  and the legs' action_accel penalty therefore never started: `Curriculum/action_accel_scale` is 0 and
  `Curriculum/arm_goal_level` is 1 throughout, and the policy's 14 arm outputs had no gain on the joint targets for
  the whole run (the arms followed their goals on the base controller alone).
- The tracking metrics by 9,600-step block (TensorBoard, training's own commands), against the gate's 0.15 m/s,
  0.20 rad/s, 0.8 and 0.9:

  | Steps | linear error (m/s) | angular error (rad/s) | direction cosine | turn sense | falls (share of episode ends) |
  |---|---|---|---|---|---|
  | 0-9.6k | 0.518 | 0.358 | 0.003 | 0.479 | 0.98 |
  | 19.2k-28.8k | 0.291 | 0.359 | 0.038 | 0.498 | 0.99 |
  | 48k-57.6k | 0.274 | 0.350 | 0.079 | 0.569 | 0.63 |
  | 86.4k-96k | 0.275 | 0.330 | 0.072 | 0.633 | 0.51 |
  | 124.8k-134.4k | 0.276 | 0.317 | 0.056 | 0.675 | 0.66 |
  | 163.2k-172.8k | 0.277 | 0.312 | 0.051 | 0.699 | 0.48 |

  The linear error is 0.273 to 0.278 m/s in every block from 28.8k on. The best single logged values: linear error
  0.267 m/s (step 81,552), angular error 0.301 rad/s (197,664), direction cosine 0.117 (86,448), turn sense 0.725
  (180,480).
- The two-policy run on the low-pass recipe (`../200k_paper_recipe_low_pass/`) passed its gate at step 55,300.

## Final training metrics

Mean over the last 9,600 steps (TensorBoard), training's own commands and goals, beside the earlier whole-body run
and the two-policy run with the low-pass (both read from their event files the same way):

| Metric | This run | Whole body, no low-pass | Two policies, low-pass |
|---|---|---|---|
| direction cosine (`Metrics/sport/cos`) | 0.076 | 0.002 | 0.907 |
| turn sense (`Metrics/sport/turn_sense`) | 0.703 | 0.529 | 0.965 |
| linear error (`Metrics/sport/lin_err`, m/s) | 0.275 | 0.296 | 0.115 |
| angular error (`Metrics/sport/ang_err`, rad/s) | 0.313 | 0.379 | 0.136 |
| speed / commanded (`Metrics/sport/speed_ratio`) | 0.16 | 0.19 | 0.85 |
| episode ends that are falls (`Episode_Termination/fell`) | 0.44 | 0.50 | 0.18 |
| GOLEM e-stop ends | 0 | 0 | 0 |
| warm start over at step | never | 71,600, by a deadline | 55,300, by the gate |
| goal level (`Curriculum/arm_goal_level`) | 1 | 10 | 7 |
| reach share (`Curriculum/arm_reach_share`) | 0.999 | 0.867 | 0.672 |
| goal position / orientation error (m / rad) | 0.080 / 0.169 | 0.081 / 0.251 | 0.070 / 0.216 |

The reach shares are not like for like: this run's is on level-1 goals (the standing reach) with the base controller
alone, at 5 cm / 20 deg held 0.25 s; the other two are at their own levels with the residual, held 1 s. The bonus
tolerance (2 mm / 5 deg held 1 s) was not reached: `Episode_Reward/arms/goal_reached` is 0.

Measured in this run's reward log, without a test of what caused the result: the agent's reward is the sum of the
legs' and the arms' rewards from the first step, and at the end `Episode_Reward/tracking/arms` is 3.68 against
`Episode_Reward/tracking/legs` 0.94; `Episode_Reward/arms/action_rate` went from -0.002 (20k-30k) to -0.40;
`Episode_Reward/legs/feet_swing_height_tracking` is 0.25 (1.84 in the two-policy low-pass run);
`Policy / Standard deviation (whole)` went from 0.33 to 0.66.

## MuJoCo, final checkpoint

`python -m evals.paper.run --checkpoint logs/skrl/locomanip_marl/2026-12-03_14-45-26_wb_final/checkpoints/agent_200016.pt
--lambdas 0` (lambda 0 only: the baseline has no lambdas), on commit `928c944`, on the CPU, 4 workers, 2026-12-03
22:46 to 23:10. Results in `logs/evals/2026-12-03_14-45-26_wb_final/paper/200016/`. The earlier whole-body run's
column is its README's, not rerun here.

| Evaluation | This run | Whole body, no low-pass |
|---|---|---|
| Locomotion (arms held at 0 rad, no arms policy; 125 robots, 1000 of training's commands): robots that fell | 113 of 125 (0.90) | 106 of 125 (0.85) |
| direction cosine / linear error / angular error (vs the command the policy sees) / speed vs commanded | -0.08 / 0.312 m/s / 0.264 rad/s / 0.29 | -0.21 / 0.257 m/s / 0.274 rad/s / 0.03 |
| turn sense | 0.75 | |
| Arms, standing (goal level 10, 125 x 8 goals): reached at 5 cm / 20 deg, goals with a fall | 0.64, 0.02 | 0.90, 0.02 |
| end position error mean / median, rotation error mean | 26.7 mm / 12.4 mm, 10.4 deg | |
| Arms, goals while commanded to walk: reached, goals with a fall | 0.64, 0.04 | 0.91, 0.02 |
| legs' linear / angular error while commanded to walk | 0.283 m/s / 0.351 rad/s | |
| IK only (residual 0, the policy's legs), standing: reached, goals with a fall | 0.35, 0.19 | 0.49, 0.32 |
| IK only, goals while commanded to walk: reached, goals with a fall | 0.42, 0.22 | |
| Crouch gain (pelvis lowered per m of drop the goal needs) | 0.12 +- 0.01 (goal-dependent; 1.8% of goals with a fall) | 0.47 (goal-dependent; 3% of goals with a fall) |

The paper table's pi_wb row (`results.json`; `tables.tex` leaves that row blank), over 1000 commands or goals per
evaluation, Lin. in m/s, Ang. in rad/s, Pos. in m, Ori. in rad, Fall as a share (of robots in locomotion, of goals in
the other two):

| | Locomotion Lin. / Ang. / Fall | Workspace Pos. / Ori. / Fall | Loco-manipulation Lin. / Ang. / Pos. / Ori. / Fall |
|---|---|---|---|
| pi_wb, this run | 0.312 / 0.264 / 0.904 | 0.0267 / 0.182 / 0.022 | 0.283 / 0.351 / 0.0238 / 0.174 / 0.036 |
| IK Upper (the base controller alone, this run's legs) | | 0.0365 / 0.155 / 0.194 | 0.304 / 0.331 / 0.0311 / 0.131 / 0.215 |

- The MuJoCo arms evaluations apply the policy's residual at its full scale (`evals/mujoco/sim.py` has no warm-start
  ramp) and draw goals at level 10; in training the residual had no gain (`residual_ramp` true, the ramp 0 until the
  gate) and the goals stayed at level 1.
- Crouch test: the pelvis is at 0.953 m on goals within the standing reach and 0.918 m on goals needing a 30 cm drop
  (which need 0.68 m); reached at 5 cm / 20 deg 0.98 at 0 cm of drop, 0.73 at 10 cm, 0.05 at 30 cm.
- The MuJoCo video program (`evals.mujoco.get_video`, the checkpoint as `--legs` and `--arms`, 94 s) had 26 falls at
  checkpoint 9,600, 2 at 28,800 and none at 57,600, 96,000, 134,400, 172,800 and 200,016.

## Contents

`checkpoints/agent_<step>.pt` (every 9,600 steps and the last, 200,016; one agent, `whole`; `best_agent.pt` is skrl's
own), `curriculum/state_<step>.pt` (the curriculum state each checkpoint goes with), `params/` (the env and agent
configuration as run, the task, the empty overrides and `base_commit.txt`, written beside the run at launch),
`arm_goal_pool.pt` (the arm goals' pool), the TensorBoard event file.

To evaluate: `python scripts/skrl/export_marl.py --checkpoint <ckpt> --out <folder>` writes `whole.pt`;
`python -m evals.mujoco.get_video --legs <ckpt> --arms <ckpt>` (the same checkpoint for both) runs it in MuJoCo.
