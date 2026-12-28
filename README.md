# Locomanipulation game

Collaborative upper- and lower-body policies for the Unitree H1-2 with Magpie grippers: an Isaac Lab external project,
trained with MAPPO (skrl). Two agents share one robot. The lower-body policy drives the 12 leg joints to follow a
velocity command and keep the robot upright; the upper-body policy drives the 14 arm joints to track a wrist pose per
arm. Each agent gets a share of the other's task reward, with a weight (lambda) drawn per episode and observed, so the
level of collaboration can be commanded at deployment. Policies deploy to the real robot through GOLEM's `golem_control`
package.

## In MuJoCo Warp and JAX

`source/locomanipulation_mjx/` trains the same task without Isaac. It reads this task's configuration from a snapshot, so
after a change to the task's code or config its `tests/test_drift.py` fails until the port has been brought in step
(`source/locomanipulation_mjx/README.md`; what differs: `docs/isaac_jax_parity.md`).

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
  0.25 s), judged every 2000 goals: up one level at 0.8 or more, down one under 0.4. The goals' joint solutions stay
  0.03 rad inside the joint limits, with per-joint bounds that keep golem_upper_ik's prep and staging postures
  reachable (the box holds them and every goal GOLEM's skills sent in its sim; the pool's reach test tries the rest
  pose and 12 random starts); a goal's two pool rows have torso
  angles within 0.2 rad, and its solution is the best of three starts (its pool rows', the last solution, the default
  angles). At a resample from a drawn goal each arm independently, with probability 0.25, moves its goal by a short
  segment instead (pinch point up to 10 cm, wrist up to 0.35 rad; kept when reachable at the goal's own crouch,
  else a fresh draw) while the other arm keeps its goal, as GOLEM's skills move one arm at a time. The policies
  observe the goals in the pelvis frame only; the stance frame is the bookkeeping that keeps a goal on one point.
- **Arms.** A base controller (the goal's joint solution re-solved every step, a synchronized joint-space trajectory
  to it, a gravity offset and an integral of the measured pose error) plus the policy's integrated residual. Besides
  the tracking terms their reward pays settling inside GOLEM's goal tolerance (15 mm / 0.1 rad: a kernel, and a bonus
  decaying 1 s from the goal's change, so sooner pays more) and, within 3 cm / 0.3 rad of the goal, charges the
  wrists' speed, the residual's rate, the torso's speed and the residual itself (more the longer the goal is held,
  up to 4x).
- **Legs.** Joint targets about the standing pose. No gait-template (sport_gait) term, a light pelvis-tilt cost, and
  they see the wrist goals. Standing, a band pays for knees within 0.15 rad of the standing pose (`knee_standing`)
  while the goal is within the standing reach, and pays in full whatever the knee angle while the goal needs the
  pelvis lowered: the legs stand for the one and are free to crouch for the other. Standing for a goal within the
  standing reach, the pelvis is paid for the stance height (2 cm kernel) and level pitch (0.05 rad), and charged for
  roll and unmirrored legs; walking, the pelvis is paid for the same stance height (2.5 cm kernel, `walk_height`),
  so the gait doesn't crouch; the ankle rolls are charged from 0.20 rad inside their e-stop. Their smoothness terms (action rate,
  acceleration, ankle rate) are charged on the policy's mean action, not the sampled one. Their joint targets are not
  low-passed. Touchdowns faster than 0.2 m/s downward are charged (`feet_impact_vel`) and so are foot contact forces over
  900 N; on forward walks an airborne late-swing foot is paid for its toes up 15 deg (`feet_heel_toe`), and each
  landing for its sole's pitch on the last airborne step, toes up 8 deg (`feet_touchdown_pitch`); standing, the
  two legs' torques are charged for not mirroring each other (`standing_torque_symmetry`); and the legs' actor is
  trained toward left-right mirror equivariance (a symmetry loss, weight 0.25, `symmetry.py`).
  On walks of pure translation (|wz| commanded <= 0.05 rad/s) a kernel of 0.1 rad pays the heading held on the
  integral of the low-passed commanded yaw rate since the command's start (`heading_hold`), so straight walks don't
  drift in yaw.
- **Reward sharing.** `r_i = max(own terms, 0) + lambda_i max(the other's task terms, 0) + fall and e-stop costs`,
  lambda_i ~ U[0, 1] per episode, observed; a two-head critic per agent (`recurrent.py`). The arms' task terms are
  per-wrist position kernels (25, 10, 5, 2, 0.5 and 0.2 cm), two rotation kernels, a capped linear position term and
  the goal bonus (paid once per goal, at 2 mm / 5 deg held 1 s). The legs' share is 0 through the warm start and
  ramps in after it.
- **Warm start.** Training starts with the arms following their goals on the base controller alone (no residual,
  the goal curriculum at its first level) until the legs follow their commands (linear error <= 0.15
  m/s, angular error <= 0.20 rad/s, direction cosine >= 0.8, turn sense >= 0.9 on training's own commands); then the
  arms' residual, the legs' share of the arms' reward, the legs' action-acceleration penalty, the touchdown and
  heel-toe and walking-height terms, the contact-force cap (1400 N -> 900 N) and the action delay (0-4 ms -> 8-28 ms) ramp in over 20k
  steps, the swing-height reference morphs from sin to sin^2 of the swing's progress, and the goal curriculum starts. No deadline: the gate alone.
  The upper-body actor is not updated through the warm start (its residual has no gain yet; its critic is trained
  throughout) and trains from the gate on.
  The arms move from the first step so that the actors' observation scalers see the wrist goals and the arm
  joints move (`warm_start_goals`; with the arms held at rest the legs' scaler saturated when the goals started,
  and the runs collapsed).
  `<run>/warm_start_gate.yaml` changes the thresholds without a restart; TensorBoard shows the metrics under
  `Metrics/sport/`.
- **Simulation.** 4096 envs on flat ground, 100 Hz physics (`env.sim.dt=0.01 env.decimation=1`; another rate has to be
  asked for on the command line, or `train.py` refuses the run), 100 Hz policies, an explicit PD at the built-in
  controller's gains (the wrist rolls, too light for one at 10 ms, on PhysX's implicit drive with the same gains), 8-28 ms of action delay, episodes of 90-300 s. The hip rolls are series-elastic (GOLEM sim's
  drive: spring 1500-2600 N m/rad, damper 5-20 N m s/rad per env, 20% rigid). Randomized: friction, torso mass, the
  arm links' masses (x0.8-1.35), motor gains and strength, encoder offsets, the IMU's bias, lag and noise; a third of the episodes start from the robot's pre-pose,
  standing or hung from a gantry. GOLEM's e-stops are checked and charged.
- **Evaluation physics.** A policy is judged at 500 Hz, the rate of the robot's `/lowstate`: the MuJoCo scorecards and
  the deploy gate's stress and GOLEM-sim checks, whatever rate it trained at. The Isaac evals and the gate's parity
  check rebuild a run's own training env, at the rate it trained at (`<run>/params/env.yaml`).

`LocoManip-LegsOnly-v0` and `LocoManip-ArmsOnly-v0` are the same task with one agent's side switched off: the legs
with the arms at rest and no reward share; the arms on a pinned pelvis with no curriculum (the standing reach only).

## 15-DoF Upper Body, Expanded Workspace, Pose Targets, and Manipulation Disturbances

`LocoManip-Marl-Paper-v0` (`tasks/locomanip_marl/locomanip_marl_env_cfg.py`) unlocks `torso_joint` (15-DoF upper body
with torso-centered IK), uses the paper's modal velocity command distribution and stance-frame rejection-sampled arm
goal pool over the expanded pose and orientation workspace, and includes pose-target rewards and manipulation
disturbances:

- **Expanded arm workspace (stance frame, rejection-sampled pool).** Goals are drawn by the paper's multi-start 15-DoF
  DLS rejection-sampling pool (`arm_goal_pool.pt`) in the stance frame (4-8 s uniform duration, 10% rest) with pinch
  point (`<arm>_grasp_frame`, 0.232 m along `wrist_yaw_link` +x) in `x: [0.05, 0.65]`, `y: [-0.20, 0.65]` (20 cm across
  midline out to full reach, right arm mirrored), `z: [-0.28, 0.85]` (curriculum opens `0.30 m` lower), approach pitch
  `[-45, 89]` deg below horizontal, heading `[-90, 90]` deg, and full continuous roll `[-180, 180]` deg. Each pool row
  reaches its arm's goal with its own torso angle; a goal pairs a left and a right row whose torso angles are within
  `0.2 rad` (`pair_torso_tol`), so the shared torso can reach both.
- **Paper velocity commands.** 4-8 s uniform duration, 0.5 s low-pass: 25% stand, 30% uniform over
  `[-0.5, 0.5] x [-0.5, 0.5] m/s` and `[-1, 1] rad/s`, 15% each longitudinal (`|vx| in [0.1, 0.5]`), lateral
  (`|vy| in [0.1, 0.5]`), and turn-in-place (`|wz| in [0.2, 1.0]`).
- **Legs pose target & standing margin.** Stands carry an integrated horizontal pose target rewarded by `pose_target`
  (`weight = 2`, `4 cm` / `5 deg` kernel) and `pose_target_linear` (`weight = -2`, capped at `30 cm` / `0.5 rad`),
  plus `golem_position_standing` (`weight = -1`, `0.10 rad` margin while standing).
- **Payload and contact.** Per env at startup, each gripper carries none (half the envs) or `U(0, 1) kg` at its pinch
  point; while an arm goal is held, 3 pushes a minute on one wrist, `1-3 s` of `2-15 N`, 80% within `30 deg` of
  straight down.

`LocoManip-Marl-Skills-v0` (`skills_env_cfg.py`, `mdp/skill_goals.py`) is the paper task with the arm goals GOLEM's
grasp and pick_place skills send, for deployment rather than the paper: 40% of fresh arm goals the paper pool's, 15%
golem_upper_ik's named postures (`data/skill_postures.yaml`, with noise), 45% pick-and-place tasks (staging,
pre-grasp, grasp, lift, carry, pre-place, place, retreat at a 0.82-0.92 m table; one arm working while the other holds
prep; moves in segments of at most 10 cm / 0.35 rad; mostly world-fixed while the command is slow) and 40% stands,
on rigid hip rolls with the smoothness terms on the sampled action, without the paper task's segment moves, stance
pitch term and aged residual cost, and with settle_early at 4. `LocoManip-Marl-Skills2-v0` (`skills2_env_cfg.py`)
adds the series-elastic hip rolls, the stance pitch term, the aged residual cost, settle_early 8, a warm-start
deadline at 80k steps, lambda_legs in (0, 0.5) and the smoothness terms on the mean action.

`LocoManip-WholeBody-v0` (`whole_body_env_cfg.py`, `agents/skrl_mappo_wholebody_cfg.yaml`) is the paper's monolithic
baseline: one agent for all 27 joints on the same task, warm start included. It observes both agents' observations
combined (no lambdas), its 27 actions are interpreted as the legs' then the arms', and its reward is the sum of both
bodies' rewards with both lambdas at 0; through the warm start it is the legs' reward alone, and the arms' reward
(their terms, fall and e-stop costs) ramps in after the gate with the arms' residual, as the legs' share does for
the two policies. Through the warm start its policy is updated on its 12 leg action dimensions alone: the
log-probability (the rollout's, and the update's ratio, clipped surrogate and KL) is summed over them, and the 15 arm
dimensions, which have no gain until the gate, are sampled but get no gradient, as the two policies' arms actor is
frozen; from the first rollout after the gate it is updated on all 27 (`warm_start_policy_action_dims`). Its network
is each player's (an LSTM of 64, [256, 128, 64]); the legs' and
the arms' std bounds, initial std and entropy bonus carry over per action dimension.

## Layout

- `source/locomanipulation_game/locomanipulation_game/`
  - `assets/h1_2.py`: the robot: names, stance, PD actuators and their matched action scales.
  - `data/sport_gait_reference.npz`: the built-in controller's leg swing by gait phase and command (the legs'
    sport_gait term, off in the paper task).
  - `tasks/locomanip_marl/`: the four tasks, on one env.
    - `locomanip_marl_env_cfg.py`: the paper task, everything configurable; `legs_only_env_cfg.py`,
      `arms_only_env_cfg.py`: its two halves; `whole_body_env_cfg.py`: the whole-body baseline;
      `scene_cfg.py`: the scene.
    - `locomanip_marl_env.py`: a DirectMARLEnv that runs Isaac Lab's managers, the reward share and the warm start.
    - `mdp/`: commands (velocity, wrist goals, reward-share weights), actions, observations, rewards, events,
      terminations; `mdp/arm_kinematics.py`: the arms' kinematics, goal sampling and self-collision;
      `mdp/payload.py`: the hands' payload and contact pushes.
    - `recurrent.py`: the LSTM actors and recurrent MAPPO with the two-head critics (and the warm start's frozen
      actor); `golem_safety.py`: GOLEM's e-stops; `lowstate_imu.py`, `joint_noise.py`, `imu_filter.py`: the sensor
      models and the policy's gyro low-pass; `hip_roll_drive.py`: the hip rolls' series-elastic drive (GOLEM sim's
      model; on in the paper task, `env.hip_roll_drive.enabled=false` for rigid hip rolls); `terrain.py`: the ground's height under the robot;
      `run_files.py`: a run's saved state, task and overrides.
- `scripts/skrl/`: `train.py`, `play.py`, `export_marl.py`. `scripts/train_candidate.sh`: train, score, export and
  check seeds. `scripts/fit_sport_gait.py`: builds the gait reference from its source recordings.
  `scripts/list_envs.py`: the registered tasks.
- `evals/`: every evaluation (`evals/README.md`): Isaac and MuJoCo scorecards, plots and videos for the legs and the
  arms, the crouch test, the paper's suite with its tables and figures (`evals/paper/`), and the deploy gate.
- `paper_results/`: the training runs kept for the paper, each run's whole folder with a README (its `*.pt` files
  through git LFS).
- `logs/`: everything the code writes (untracked). Runs go to
  `logs/skrl/locomanip_marl/<FAMILY>-<YYYY-MM-DD>_<HHMM>_<name>/` (`train.py --family PPO|WM`, default PPO).

## Setup

See `environment.yml`: the conda env, Isaac Lab from source with skrl, then

```bash
git submodule update --init --recursive   # third_party/CL_Assets: the robot's USD, URDF and MJCF
git lfs pull                              # the *.pt files (paper_results/'s checkpoints and goal pools)
conda activate env_isaaclab
pip install -e source/locomanipulation_game
python scripts/list_envs.py               # ours: the six ids that start with LocoManip-
```

The MuJoCo evaluations and the deploy gate's CPU checks run in a second python with mujoco 3.17.0, torch, numpy, scipy,
pyyaml, matplotlib and tensorboard. The version is part of the tests (`evals/mujoco/version.py`: GOLEM's simulator's; any
other is refused). Where a python has the rest but another mujoco, a small environment over it does:

```bash
python -m venv --system-site-packages <folder> && <folder>/bin/pip install --no-deps mujoco==3.17.0
CPU_PY=<folder>/bin/python bash evals/policy_tests/run.sh ...      # and <folder>/bin/python -m evals....
<folder>/bin/python -m evals.deploy.gate --checkpoint <run>/checkpoints/agent_<N>.pt   # the gate too: another mujoco stops it
```
The gate's GOLEM run needs GOLEM (`~/GOLEM`) and its ros container (docker).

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
# export for golem_control: legs.pt, arms.pt, export.yaml (what the run trained with), the goal pool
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
