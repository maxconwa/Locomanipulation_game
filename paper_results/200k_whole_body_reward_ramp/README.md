# 200k, whole-body baseline, the arms' reward ramped in after the gate (partial: still training)

**A snapshot of a run in progress**, taken 2026-12-04 01:14 at step 43,248 of 200,016: the training run
`2026-12-03_23-23-47_wb_ramp`, copied from `logs/skrl/locomanip_marl/` while it trained on FatMan. The checkpoints here
are 9,600 to 38,400; the event file ends at the snapshot. The folder is to be replaced by the whole run when it ends.

- Task `LocoManip-WholeBody-v0`, 4096 envs, seed 42, from scratch, no launch overrides:
  `python scripts/skrl/train.py --headless --task LocoManip-WholeBody-v0 --name wb_ramp --seed 42`. Started 2026-12-03
  23:23 on one RTX 4090 (24 GB), an i9-14900KF, 62 GB of RAM; MuJoCo videos of the checkpoints rendered alongside.
- Code: launched on commit `1a182cf` (`params/base_commit.txt`) with the uncommitted change in
  `params/code_vs_HEAD.patch`, committed afterwards unchanged as `7c0919c`.
- The one change against `../200k_whole_body_final/` (the two `params/env.yaml` files differ only in it):
  `warm_start_ramp_bodies: [arms]`. Through the warm start the whole-body agent's reward is the legs' reward alone
  (its terms, one fall cost of -20, the legs' e-stop cost), as the two-agent legs'; the arms' reward (their terms,
  their fall and e-stop costs) is multiplied by the arm goals' ramp, 0 until the gate and 0 to 1 over the 20,000
  steps after it, with the arms' residual. In `../200k_whole_body_final/` the arms' reward was in the sum from the
  first step and the gate never passed. Nothing else was changed: the arm outputs still train with no gain before
  the gate, and the learning settings are the same.
- Checked after the launch: `Reward / Instantaneous reward (min)` is about -20.5 (-40.7 in
  `../200k_whole_body_final/`).

## So far

The warm-start gate has not passed by the snapshot (no "Warm start over" line; `Curriculum/sport_gate_streak` 0). Mean
over each 9,600-step block (TensorBoard, training's own commands), beside `../200k_whole_body_final/` and the
two-policy run on the same recipe, `../200k_paper_recipe_final/` (gate at step 46,500), read from their event files
the same way. The last block ends at the snapshot, 43,248.

| Steps | Run | linear error (m/s) | angular error (rad/s) | direction cosine | turn sense | speed / commanded | falls (share of episode ends) | `legs/feet_swing_height_tracking` | mean episode length (steps) |
|---|---|---|---|---|---|---|---|---|---|
| 9.6k-19.2k | this run | 0.420 | 0.366 | 0.031 | 0.531 | 0.72 | 1.00 | 0.014 | 582 |
| | whole body, arms' reward from step 0 | 0.378 | 0.373 | 0.012 | 0.479 | 0.54 | 1.00 | 0.013 | 666 |
| | two policies | 0.297 | 0.389 | 0.184 | 0.542 | 0.37 | 1.00 | 0.072 | 2,640 |
| 19.2k-28.8k | this run | 0.326 | 0.376 | 0.084 | 0.544 | 0.52 | 1.00 | 0.090 | 2,828 |
| | whole body, arms' reward from step 0 | 0.291 | 0.359 | 0.038 | 0.498 | 0.19 | 0.99 | 0.062 | 2,944 |
| | two policies | 0.265 | 0.365 | 0.393 | 0.626 | 0.51 | 0.93 | 0.330 | 5,739 |
| 28.8k-38.4k | this run | 0.360 | 0.371 | 0.086 | 0.590 | 0.77 | 0.95 | 0.285 | 4,487 |
| | whole body, arms' reward from step 0 | 0.278 | 0.362 | 0.061 | 0.523 | 0.18 | 0.88 | 0.158 | 7,874 |
| | two policies | 0.162 | 0.299 | 0.801 | 0.765 | 0.71 | 0.75 | 0.965 | 11,270 |
| 38.4k-43.2k | this run | 0.325 | 0.330 | 0.140 | 0.696 | 0.68 | 0.89 | 0.506 | 5,896 |
| | whole body, arms' reward from step 0 | 0.274 | 0.353 | 0.083 | 0.543 | 0.16 | 0.72 | 0.218 | 10,817 |
| | two policies | 0.132 | 0.227 | 0.876 | 0.883 | 0.82 | 0.53 | 1.431 | 14,561 |

(The comparison rows' last block is their full 38.4k-48k block.)

- The policy's log std at the checkpoints (`checkpoints/agent_<step>.pt`): the 12 leg dimensions' std 0.596 mean
  (0.569 to 0.600) at 19,200, 0.580 (0.479 to 0.600) at 28,800, 0.577 (0.458 to 0.600) at 38,400; the 14 arm
  dimensions' 0.090, 0.093, 0.097. In `../200k_whole_body_final/` all 12 leg dimensions were at the 0.600 bound at
  every checkpoint.
- The MuJoCo video program (`evals.mujoco.get_video`, the checkpoint as `--legs` and `--arms`, 94 s): 7 falls at
  checkpoint 19,200, none at 28,800, 1 at 38,400.

Not measured yet: whether the gate passes, anything after it, the MuJoCo paper suite.

## Contents

`checkpoints/agent_<step>.pt` (9,600 to 38,400; `best_agent.pt` is skrl's own), `curriculum/state_<step>.pt`,
`params/` (the env and agent configuration as run, the task, the empty overrides, `base_commit.txt` and
`code_vs_HEAD.patch`, written beside the run at launch), `arm_goal_pool.pt`, the TensorBoard event file up to the
snapshot.
