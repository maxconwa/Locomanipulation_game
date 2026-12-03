# 200k, whole-body baseline, no command low-pass

The training run `2026-12-02_19-41-55_wb_nolpf`, copied whole from `logs/skrl/locomanip_marl/`: the paper's monolithic
baseline pi_wb, one policy for all 26 joints, to set beside `../200k_paper_recipe_no_low_pass/`.

- Task `LocoManip-WholeBody-v0`, 4096 envs, seed 42, from scratch, 200,016 steps per env (4,167 updates of 48), no
  launch overrides: `python scripts/skrl/train.py --headless --task LocoManip-WholeBody-v0 --name wb_nolpf --seed 42`.
  Started 2026-12-02 19:41, finished 2026-12-03 05:03 (9 h 19 min of training on one RTX 5070 Ti, 16 GB; MuJoCo
  videos rendered on the CPU alongside).
- Code: the commit that adds the task (`Whole-body baseline: LocoManip-WholeBody-v0`) is the code the run launched
  with: `58ca1fd` (`params/base_commit.txt`) plus `params/wb_code.patch` and the two new files
  `whole_body_env_cfg.py` and `agents/skrl_mappo_wholebody_cfg.yaml`. Its warm start is
  `../200k_paper_recipe_no_low_pass/recipe_vs_58ca1fd.diff`'s (`warm_start_goals`).
- Recipe, as the two-policy run's (`params/env.yaml` matches it on `warm_start_goals: true`, `world_frame_prob: 0`,
  `command_filter_tau: 0`, `stop_after_walk_prob: 0`; the goal level judged on all goals): every goal rides on the
  upright stance frame, the velocity command as drawn, the knee-standing term on, arm goals from step 0 on the base
  controller through the warm start. Commands, goals, curricula, gate thresholds, ramps, randomization and episode
  lengths are the paper task's.

## What the baseline is

One agent, `whole`, on the paper task:

- **Actions (26):** the legs' 12 joint targets about the standing pose, then the arms' 14 residuals on the base
  controller, applied by the same two action terms as the two policies' outputs.
- **Observation (133):** the union of the two actors' observations, each term once: IMU gyro and gravity, the
  velocity command, both wrist goals, all 27 joint positions and velocities, the gait phase (sin, cos), the legs' and
  the arms' last actions, both wrists' poses and their errors to the goals. No reward-share lambdas.
- **Reward:** the sum of the legs' and the arms' rewards as the env computes them, with both lambdas pinned at 0
  (each body's own terms floored at 0, plus each body's fall and e-stop costs; `cfg.agent_bodies`).
- **Critic:** the env's privileged state (137) less the lambdas, one value head (no reward share to split).

## Design choices

Kept per output dimension (the legs' 12, the arms' 14), as in the two policies:

| Setting | Legs dims | Arms dims |
|---|---|---|
| std bounds | 0.05-0.6 | 0.03-1.0 |
| initial std | the legs' (1.0, so their upper bound 0.6) | 0.1 |
| output layer init scale | 1.0 | 0.01 (bias 0) |
| entropy bonus | 0.01 per dim | 0 (masked out of the entropy sum) |

One value forced by a single policy:

| Setting | Two policies | Whole body |
|---|---|---|
| network | two actors LSTM(64) + obs skip -> MLP 256/128/64, two critics MLP 256/128/64 | one actor, one critic, the same sizes (so about half the two policies' parameters) |
| KL-adaptive LR target | legs 0.01, arms 0.02 | 0.03 (KL sums over the action dims: the two together) |
| LR range | legs 1e-4..1e-3, arms 2e-4..1e-2 | 1e-4..1e-3 (the legs') |
| PPO KL early stop | legs 0.03, arms none | 0.09 (the legs' scaled as the LR target) |
| time-limit bootstrap | legs on, arms off | on |
| value preprocessor | none for either | none |
| optimizer, grad-norm clip 1.0 | per agent | over the one network |

Rollouts (48), epochs (5), mini-batches (4), discount (0.995), GAE lambda (0.975), clips and the observation and state
scalers are the two policies'.

## What happened

- **The warm-start gate never passed.** The legs stood within about 25k steps and their tracking stopped improving
  there (linear error 0.28-0.30 m/s, angular error 0.36-0.38 rad/s, direction cosine 0.0-0.07, turn sense 0.52-0.56
  against the gate's 0.15, 0.15, 0.8 and 0.9). Two changes were written to `warm_start_gate.yaml` while it trained:
  the angular threshold 0.15 -> 0.20 rad/s (read at step ~71,200), then a warm-start deadline of 60,000 steps, which
  was a misreading of a request (the 60k meant was the action_accel ramp's deadline, already the default) and which
  the run was past: **the warm start ended by that deadline at step 71,600**, with linear error 0.293 m/s, angular
  error 0.373 rad/s, cosine 0.045, turn sense 0.518. The arms' residual, the legs' share and the goal curriculum
  started there. The two-policy run passed the gate on its own at step 68,600.
- The action_accel ramp started at its default deadline, step 60,000 (as in the two-policy run, whose gate came
  later).
- **Goal level:** 10 of 10, reached by step 74,592 (one level per curriculum window from 71,600: the base controller
  had been reaching the level-1 goals throughout the warm start), held to the end. The two-policy run stayed at
  level 1.
- An earlier attempt (`2026-12-02 18:33`) on the code without `warm_start_goals` (arms at rest through the warm start)
  was stopped at about 24k steps, for the scaler fault that collapsed Paper200kScratch, and this run started from
  scratch on the fixed code.
- Observation scaler: no input's running spread is near zero at the first checkpoint (9,600) or later; the smallest
  is the torso joint angle's, 0.017 rad (0.015 at the end); the arms' last actions' 0.034 at 9,600, 0.32 at the end.

## Final training metrics

Mean over the last 9,600 steps (TensorBoard), training's own commands and goals, beside the two-policy run's:

| Metric | Whole body | Two policies |
|---|---|---|
| direction cosine (`Metrics/sport/cos`) | 0.002 | 0.897 |
| turn sense | 0.529 | 0.967 |
| linear error (m/s) | 0.296 | 0.125 |
| angular error (rad/s) | 0.379 | 0.141 |
| speed / commanded | 0.19 | 0.87 |
| episode ends that are falls (`Episode_Termination/fell`) | 0.50 | 0.19 |
| GOLEM e-stop ends | 0 | 0 |
| goal level | 10 | 1 |
| reach share, all goals (5 cm / 20 deg held 1 s) | 0.87 | 0.45 |
| reach share, goals needing a crouch | 0.85 | (none drawn at level 1) |
| goal position / orientation error (m / rad) | 0.081 / 0.25 | 0.070 / 0.25 |

**The whole-body policy does not walk to its command.** It stands, balances and moves its arms and legs to the wrist
goals (it crouches for the low ones), but its velocity tracking is no better than standing still: direction cosine
0.00, a fifth of the commanded speed, half its turns the wrong way, and half its episodes end in a fall. Its reach
shares are higher than the two-policy run's and on harder goals, but it reaches while barely moving, where the
two-policy run reaches while walking, and its curriculum started 71,600 steps in by the deadline above, not by the
gate; the two reach shares are not a like-for-like comparison.

## MuJoCo, final checkpoint

`python -m evals.paper.run --checkpoint paper_results/200k_whole_body_no_low_pass/checkpoints/agent_200016.pt
--lambdas 0` (lambda 0 only: the baseline has no lambdas), on the CPU, 4 workers; the one checkpoint drives each body
the evaluation gives a policy, a body without one as in the two-policy evaluations (`evals/mujoco/runner.make_sim`).
Results in `logs/evals/200k_whole_body_no_low_pass/paper/200016/`.

| Evaluation | Whole body | Two policies (`../200k_paper_recipe_no_low_pass/README.md`) |
|---|---|---|
| Locomotion (arms held at 0 rad, no arms policy; 125 robots, training's commands): robots that fell | 106 of 125 (0.85) | 0 of 125 |
| direction cosine / linear error / angular error / speed vs commanded | -0.21 / 0.257 m/s / 0.274 rad/s / 0.03 | 0.963 / 0.085 / 0.117 / 0.82 |
| Arms, standing (goal level 10, 125 x 8 goals): reached at 5 cm / 20 deg, goals with a fall | 0.90, 0.02 | 0.98 (in-reach goals) |
| Arms, goals while commanded to walk: reached, goals with a fall | 0.91, 0.02 | 0.87 (in-reach goals) |
| IK only (residual 0, the policy's legs), standing: reached, goals with a fall | 0.49, 0.32 | |
| Crouch gain (pelvis lowered per m of drop the goal needs) | 0.47 (goal-dependent; 3% of goals with a fall) | 0.01 |

The locomotion scorecard holds the arms at 0 rad with no arms policy, as for the two policies; the whole-body policy
falls under it in 85% of robots, and does not follow the command where it stands. Its arms' scores are at goal level
10 (the goals needing a crouch included), standing or commanded to walk, which it does not do: the walking row is
reaching while standing. The two-policy figures in the table are on its README's conditions, not rerun here.

## Differences from the two-policy run

- The warm start ended by a deadline written into the run, without the gate passing (above). The two-policy run's
  gate file also raised the angular threshold to 0.20, after its gate had passed; it had no effect there.
- One policy and one critic (design choices above); no lambdas in the observations or the critic, which has one head.
- Another machine (RTX 5070 Ti 16 GB, 32 GB RAM): 9 h 19 min against 9 h 44 min.

## Contents

`checkpoints/agent_<step>.pt` (every 9,600 steps and the last, 200,016; one agent, `whole`), `curriculum/state_<step>.pt`
(the curriculum state each checkpoint goes with), `params/` (the env and agent configuration as run, the task, the
base commit and the uncommitted change it ran with), `arm_goal_pool.pt` (the arm goals' pool), `warm_start_gate.yaml`
(the changes above), the TensorBoard event file.

To evaluate: `python scripts/skrl/export_marl.py --checkpoint <ckpt> --out <folder>` writes `whole.pt`;
`python -m evals.mujoco.get_video --legs <ckpt> --arms <ckpt>` (the same checkpoint for both) runs it in MuJoCo.
