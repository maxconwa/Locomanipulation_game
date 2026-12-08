# Locomanipulation game

Collaborative upper- and lower-body policies for the Unitree H1-2 with Magpie grippers: an Isaac Lab external project,
trained with MAPPO (skrl). Two agents share one robot. The lower-body policy drives the 12 leg joints to follow a
velocity command and keep the robot upright; the upper-body policy drives the 14 arm joints to track a wrist pose per
arm. Each agent gets a share of the other's task reward, with a weight (lambda) drawn per episode and observed, so the
level of collaboration can be commanded at deployment. Policies deploy to the real robot through GOLEM's `lmg_deploy`
package.

## The task

`LocoManip-Marl-Paper-v0` (`tasks/locomanip_marl/locomanip_marl_env_cfg.py`) is the paper's task and the default of
`train.py`:

- **Commands.** The velocity command (vx, vy, yaw rate) and the wrist goals run on their own timers, 4-8 s each. The
  velocity command stays inside 0.5 m/s, 0.5 m/s and 1.0 rad/s: 25% stand, 30% uniform
  over the box, 15% each a walk along x, along y and a turn in place. The policies and the tracking rewards see it
  through a first-order low-pass of 0.5 s.
- **Wrist goals.** Drawn by rejection sampling in a box in the stance frame, the gripper's approach axis
  within 45 deg of forward and the wrist's z axis within 45 deg of up, kept when damped least squares reaches them without self-collision with the pelvis
  lowered by 0 to 0.3 m (5 cm steps); 10% are the rest pose. Every goal rides on the stance frame: the pelvis's
  horizontal position at the stance height (0.98 m over the ground), upright, its x axis along the pelvis's heading.
  A goal so holds its height over the ground, and only the legs lowering the pelvis reach a low one. A curriculum
  of ten levels opens the box's lower bound by up to 0.3 m, to the goals only a crouch reaches, for every goal; the
  level moves on the share of all goals, standing or walking, that are reached at 5 cm / 20 deg (both wrists, held
  0.25 s), judged every 2000 goals: up one level at 0.8 or more, down one under 0.4.
- **Arms.** A base controller (the goal's joint solution re-solved every step, a synchronized joint-space trajectory
  to it, a gravity offset and an integral of the measured pose error) plus the policy's integrated residual.
- **Legs.** Joint targets about the standing pose. Their reward has no pelvis-height or gait-template (sport_gait)
  term and a light pelvis-tilt cost, and they see the wrist goals. Standing, a band pays for knees within 0.15 rad of
  the standing pose (`knee_standing`) while the goal is within the standing reach, and pays in full whatever the knee
  angle while the goal needs the pelvis lowered: the legs stand for the one and are free to crouch for the other.
- **Reward sharing.** `r_i = max(own terms, 0) + lambda_i max(the other's task terms, 0) + fall and e-stop costs`,
  lambda_i ~ U[0, 1] per episode, observed; a two-head critic per agent (`recurrent.py`). The arms' task terms are
  per-wrist position kernels (25, 10, 5, 2, 0.5 and 0.2 cm), two rotation kernels, a capped linear position term and
  the goal bonus (paid once per goal, at 2 mm / 5 deg held 1 s). The legs' share is 0 through the warm start and
  ramps in after it.
- **Warm start.** Training starts with the arms following their goals on the base controller alone (no residual,
  the goal curriculum at its first level) until the legs follow their commands (linear error <= 0.15
  m/s, angular error <= 0.20 rad/s, direction cosine >= 0.8, turn sense >= 0.9 on training's own commands); then the
  arms' residual, the legs' share of the arms' reward and the legs' action-acceleration penalty ramp in over 20k
  steps and the goal curriculum starts.
  The upper-body actor is not updated through the warm start (its residual has no gain yet; its critic is trained
  throughout) and trains from the gate on.
  The arms move from the first step so that the actors' observation scalers see the wrist goals and the arm
  joints move (`warm_start_goals`; with the arms held at rest the legs' scaler saturated when the goals started,
  and the runs collapsed).
  `<run>/warm_start_gate.yaml` changes the thresholds without a restart; TensorBoard shows the metrics under
  `Metrics/sport/`.
- **Simulation.** 4096 envs on flat ground, 500 Hz physics, 100 Hz policies, an explicit PD at the built-in
  controller's gains, 0-20 ms of action delay, episodes of 90-300 s. Randomized: friction, torso mass, motor gains and
  strength, encoder offsets, the IMU's bias, lag and noise; a third of the episodes start from the robot's pre-pose,
  standing or hung from a gantry. GOLEM's e-stops are checked and charged.

`LocoManip-LegsOnly-v0` and `LocoManip-ArmsOnly-v0` are the same task with one agent's side switched off: the legs
with the arms at rest and no reward share; the arms on a pinned pelvis with no curriculum (the standing reach only).

## The Tabletop task

`LocoManip-Marl-Tabletop-v0` (`tasks/locomanip_marl/tabletop_env_cfg.py`) is the paper task with the commands,
rewards and disturbances of pick and place at a table (stacking blocks: a top-down grasp, a hand held still in the
world while the pelvis sways, one arm holding while the other works, minutes of standing, small base moves that end
where they should). Its observations, actions, networks, lambdas, warm start, simulation and randomization are the
paper task's; every addition below is a field of the shared modules whose default is off.

- **Wrist goals.** The pool holds a second family of 100k rows per arm beside the paper's: top-down grasps at a virtual
  table. The pinch point (the URDF's `<arm>_grasp_frame`, 0.232 m along the wrist_yaw_link's x) uniform in x 0.25-0.60
  m and y -0.10 to 0.45 m of the stance frame (10 cm across the midline; the right arm mirrored), 2-30 cm over a table
  whose top is 0.70-1.00 m over the ground; the approach axis pitched 45-85 deg below horizontal and turned up to 45
  deg either way; the fingers' closing axis (the wrist's y) level within 10 deg (and the gripper turned over half the
  time). Its rows pass the paper's reach, joint-margin and self-collision checks at the pelvis drops; the curriculum
  opens a tabletop row at the level that allows its drop (the paper's z bound is the first family's only). Half the
  fresh goals are tabletop goals (both arms), the rest the paper's.
- **World-fixed goals.** 80% of the fresh goals are held fixed in the world while the velocity command is still.
- **Sequences and one-arm moves.** A goal that follows an arm goal is, half the time, a sequence step: each arm that
  moves goes to a pool row of its family 2-15 cm (pinch point) and within 20 deg of its last one (a neighbour table
  built with the pool), for 1-4 s, up to 8 steps in a row. Independently, half of them move one arm and the other
  keeps its goal (the pair checked for collision). A continuing goal keeps the last one's world flag and frame. The
  reach test, the bonus and the curriculum's test stay on both wrists.
- **Durations.** Goals 4-8 s as the paper's, sequence steps 1-4 s, and 20% of the other goals held 20-60 s.
- **Velocity commands.** Through the warm start the paper's mixture (the gate measures the same commands). After it:
  45% stands, 40% of them held 20-90 s; 15% pulses; the paper's walking modes scaled to the other 40% (16% uniform
  over the box, 8% each along x, along y and a turn). A pulse is a hidden displacement, one axis 70% of the time
  (else two or three), log-uniform 0.03-0.30 m or 0.09-0.45 rad, commanded as a constant 0.08-0.30 m/s (0.2-0.6
  rad/s) for the time that gives it, then zero for at least 2-4 s. Pulses are left out of the tracking metrics and the
  kernel curriculum.
- **Legs.** In stand and pulse commands a pose target: the pelvis's horizontal pose at the command's start, advanced by
  the low-passed command (what the policies see) integrated in the target's heading. A kernel of 4 cm and 5 deg
  (`pose_target`, weight 2) and a slope outside it capped at 30 cm and 0.5 rad (`pose_target_linear`, -2) pay the
  pelvis for staying on it: a stand after a walk allows the low-pass's stopping distance and charges walking on.
  Standing, each leg joint within 0.10 rad of GOLEM's position e-stop costs lightly (`golem_position_standing`, -1
  per rad). TensorBoard: `Metrics/base_velocity/pose_*` (a pulse's final error, a stand's drift, the travel of a stand
  after a walk) and `drawn_*` (the modes drawn).
- **Payload and contact.** Per env at startup, each gripper carries none (half the envs) or U(0, 1) kg at its pinch
  point; while an arm goal is held, 3 pushes a minute on one wrist, 1-3 s of 2-15 N, 80% within 30 deg of straight
  down. The arms' base controller's gravity offset knows the URDF's masses only: its integral and the residual carry
  the payload.

## The TabletopPose task

`LocoManip-Marl-TabletopPose-v0` (`tasks/locomanip_marl/tabletop_pose_env_cfg.py`) is the Tabletop task with the
legs' pose target made observable. Trained on Tabletop, the legs did not learn it (the pelvis drifted 10-15 cm and
7-12 deg from the target over a stand): nothing they observe locates it.

- **Observation.** The legs' last observation term (`pose_target`) is the target relative to the pelvis in its heading
  frame, dx, dy (m) and dyaw (rad), zero in the walking modes, as a lidar odometry would give it: read at 10 Hz,
  20-60 ms late, with an offset per command of 1 cm and 0.5 deg (std; the odometry's drift since the command began)
  and white noise of 3 mm and 0.2 deg. The critics' last state term is the true one. The legs' observation layout is
  the paper's plus these three values.
- **Tracking.** In stand and pulse commands the tracking rewards' reference is the low-passed command plus 1.5 /s
  times the pose error, bounded at 0.2 m/s and 0.4 rad/s: stepping back onto the target pays instead of costing. The
  policies, the gait clock and the warm-start gate's metrics keep the low-passed command.
- **From a Tabletop run.** `scripts/skrl/widen_checkpoint.py` widens a Tabletop checkpoint: zero weights for the new
  inputs (the legs' LSTM input and skip columns, both critics' first layer), the scalers extended with a prior spread,
  Adam's moments widened, the curriculum state copied. The widened policy acts exactly as the old one until training
  moves the new weights; the arms' actor is untouched.

```bash
python scripts/skrl/widen_checkpoint.py --checkpoint <tabletop run>/checkpoints/agent_<N>.pt --out <dir>
python scripts/skrl/train.py --headless --task LocoManip-Marl-TabletopPose-v0 --name <name> --seed 42 \
    --checkpoint <dir>/checkpoints/agent_<N>.pt --max_iterations <updates> \
    env.commands.arm_targets.pool_file=<tabletop run>/arm_goal_pool.pt
```

The deploy must build the new term: `evals/mujoco/sim.py` does (`start_pose_target` / `stop_pose_target` by the
caller, the target advanced by the low-passed command, white noise only); GOLEM's `lmg_deploy` does not yet.

`LocoManip-WholeBody-v0` (`whole_body_env_cfg.py`, `agents/skrl_mappo_wholebody_cfg.yaml`) is the paper's monolithic
baseline: one agent for all 26 joints on the same task, warm start included. It observes both agents' observations
combined (no lambdas), its 26 actions are interpreted as the legs' then the arms', and its reward is the sum of both
bodies' rewards with both lambdas at 0; through the warm start it is the legs' reward alone, and the arms' reward
(their terms, fall and e-stop costs) ramps in after the gate with the arms' residual, as the legs' share does for
the two policies. Through the warm start its policy is updated on its 12 leg action dimensions alone: the
log-probability (the rollout's, and the update's ratio, clipped surrogate and KL) is summed over them, and the 14 arm
dimensions, which have no gain until the gate, are sampled but get no gradient, as the two policies' arms actor is
frozen; from the first rollout after the gate it is updated on all 26 (`warm_start_policy_action_dims`). Its network
is each player's (an LSTM of 64, [256, 128, 64]); the legs' and
the arms' std bounds, initial std and entropy bonus carry over per action dimension.

## Layout

- `source/locomanipulation_game/locomanipulation_game/`
  - `assets/h1_2.py`: the robot: names, stance, PD actuators and their matched action scales.
  - `data/sport_gait_reference.npz`: the built-in controller's leg swing by gait phase and command (the legs'
    sport_gait term, off in the paper task).
  - `tasks/locomanip_marl/`: the six tasks, on one env.
    - `locomanip_marl_env_cfg.py`: the paper task, everything configurable; `legs_only_env_cfg.py`,
      `arms_only_env_cfg.py`: its two halves; `whole_body_env_cfg.py`: the whole-body baseline;
      `tabletop_env_cfg.py`, `tabletop_pose_env_cfg.py`: the Tabletop tasks; `scene_cfg.py`: the scene.
    - `locomanip_marl_env.py`: a DirectMARLEnv that runs Isaac Lab's managers, the reward share and the warm start.
    - `mdp/`: commands (velocity, wrist goals, reward-share weights), actions, observations, rewards, events,
      terminations; `mdp/arm_kinematics.py`: the arms' kinematics, goal sampling and self-collision;
      `mdp/payload.py`: the hands' payload and contact pushes (the Tabletop task).
    - `recurrent.py`: the LSTM actors and recurrent MAPPO with the two-head critics (and the warm start's frozen
      actor); `golem_safety.py`: GOLEM's e-stops; `lowstate_imu.py`, `joint_noise.py`, `imu_filter.py`: the sensor
      models and the policy's gyro low-pass; `terrain.py`: the ground's height under the robot; `run_files.py`: a
      run's saved state, task and overrides.
- `scripts/skrl/`: `train.py`, `play.py`, `export_marl.py`. `scripts/train_candidate.sh`: train, score, export and
  check seeds. `scripts/fit_sport_gait.py`: builds the gait reference from its source recordings.
  `scripts/list_envs.py`: the registered tasks.
- `evals/`: every evaluation (`evals/README.md`): Isaac and MuJoCo scorecards, plots and videos for the legs and the
  arms, the crouch test, the paper's suite with its tables and figures (`evals/paper/`), and the deploy gate.
- `paper_results/`: the training runs kept for the paper, each run's whole folder with a README (its `*.pt` files
  through git LFS).
- `logs/`: everything the code writes (untracked). Runs go to `logs/skrl/locomanip_marl/<time>_<name>/`.

## Setup

See `environment.yml`: the conda env, Isaac Lab from source with skrl, then

```bash
git submodule update --init --recursive   # third_party/CL_Assets: the robot's USD, URDF and MJCF
git lfs pull                              # the *.pt files (paper_results/'s checkpoints and goal pools)
conda activate env_isaaclab
pip install -e source/locomanipulation_game
python scripts/list_envs.py               # ours: the six ids that start with LocoManip-
```

The MuJoCo evaluations and the deploy gate's CPU checks run in a second python with mujoco, torch, numpy, scipy,
pyyaml, matplotlib and tensorboard. The gate's GOLEM run needs GOLEM (`~/GOLEM`) and its ros container (docker).

## Train, score, export

```bash
# one run from scratch: 200,016 policy steps per env (4167 updates of 48) and a checkpoint every 9,600, the defaults
python scripts/skrl/train.py --headless --name <name> --seed 42
# one agent's half: --task LocoManip-LegsOnly-v0 or --task LocoManip-ArmsOnly-v0; the whole-body baseline:
# --task LocoManip-WholeBody-v0 (the MuJoCo evals take its checkpoint as --legs and --arms; evals.paper.run with --lambdas 0)
# a fixed lambda: env.commands.reward_share.lambda_legs_range=[0.5,0.5] env.commands.reward_share.lambda_arms_range=[0.5,0.5]
# train, score, export and check each seed (its own default: 12,500 updates, 600k steps; ITERATIONS=4167 for 200k)
bash scripts/train_candidate.sh <name> 42 43

# scorecards, plots, videos (evals/README.md) -> logs/evals/<run>/
python -m evals.isaac.legs.get_scorecard --run <name>
python -m evals.isaac.arms.get_scorecard --run <name>
python -m evals.mujoco.get_video --legs <run>/checkpoints/agent_<N>.pt --arms <run>/checkpoints/agent_<N>.pt
# export for lmg_deploy: legs.pt, arms.pt, export.yaml (what the run trained with), the goal pool
python scripts/skrl/export_marl.py --checkpoint <run>/checkpoints/agent_<N>.pt --out <folder>
python -m evals.deploy.gate --checkpoint <run>/checkpoints/agent_<N>.pt
python scripts/skrl/play.py --checkpoint <run>/checkpoints/agent_<N>.pt
```

The Isaac evaluation and export scripts rebuild the env a run trained in from its task (`<run>/params/task.txt`), the
current defaults and its saved overrides (`<run>/params/hydra_overrides.txt`): a run trained before a default changed
is rebuilt with the new default (the task must also still be registered). The MuJoCo evaluations and the export's
`export.yaml` read what the run trained with from its `<run>/params/env.yaml`. `train.py` saves the configuration, not
the code: commit before a run that will be kept.

## Gotchas

- One Isaac process at a time on the GPU; a small job beside training is fine if memory allows. "fail to launch kernel"
  in a log means a GPU fault: rerun.
- Isaac ignores SIGTERM: `timeout -s KILL`, then check `nvidia-smi`.
- Fixed-seed rollouts are deterministic.
- A new task's id must keep `LocoManip-` in it: `scripts/list_envs.py` lists only those.
