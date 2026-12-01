# Locomanipulation game

Cooperative upper- and lower-body policies for the Unitree H1-2 with Magpie grippers: an Isaac Lab external project,
trained with MAPPO (skrl). Two agents share one robot. The lower-body policy drives the 12 leg joints to follow a
velocity command and keep the robot upright; the upper-body policy drives the 14 arm joints to track a wrist pose per
arm. Each agent gets a share of the other's task reward, with a weight (lambda) drawn per episode and observed, so the
level of cooperation can be commanded at deployment. Policies deploy to the real robot through GOLEM's `lmg_deploy`
package.

## The task

`LocoManip-Marl-Paper-v0` (`tasks/locomanip_marl/locomanip_marl_env_cfg.py`) is the paper's task and the default of
`train.py`:

- **Commands.** The velocity command (vx, vy, yaw rate) and the wrist goals run on their own timers, 4-8 s each. The
  velocity command stays inside the navigation stack's limits (0.3 m/s, 0.2 m/s, 0.5 rad/s): 25% stand, 30% uniform
  over the box, 15% each a walk along x, along y and a turn in place; after a walk, a 5-10 s stop with probability
  0.3. It passes a 0.5 s low-pass before the policies and rewards see it.
- **Wrist goals.** Drawn by rejection sampling in a box in the pelvis frame, the gripper's approach axis within 45
  deg of forward, kept when damped least squares reaches them without self-collision; 10% are the rest pose. The
  others are fixed in the world while the robot stands and ride on the pelvis while it walks (neither policy is told
  which). A goal drawn in a stand is placed on the standing pelvis (the robot's place and heading, upright, 0.98 m
  above the ground), not on the pelvis as it is, and a curriculum of ten levels adds a height offset to it, out to
  [-0.35, +0.1] m: past the standing reach, only the legs lowering or raising the pelvis reach it, and the stand is
  held until such a goal ends. The level moves on the share of these goals reached (2 cm / 10 deg held 1 s).
- **Arms.** A base controller (the goal's joint solution re-solved every step, a synchronized joint-space trajectory
  to it, a gravity offset and an integral of the measured pose error) plus the policy's integrated residual. Their
  task reward is, per wrist, position kernels of 25, 10, 5, 2, 0.5 and 0.2 cm, a linear term inside 2 cm and two
  rotation kernels, and a bonus per goal reached: the 10 and 5 cm kernels are the slope the legs' share climbs when
  a crouch brings a wrist closer.
- **Legs.** Joint targets about the standing pose. Their reward has no pelvis-height term, its standing knee band is
  lifted while a goal carries a height offset, and they see the wrist goals: they are free to crouch or rise for a
  goal. The velocity-tracking kernels narrow with the tracking, 0.2 to 0.1 m/s and 0.4 to 0.2 rad/s.
- **Reward sharing.** `r_i = max(own terms, 0) + lambda_i max(the other's task terms, 0) + fall and e-stop costs`,
  lambda_i ~ U[0, 1] per episode; a two-head critic per agent (`recurrent.py`). The legs' share of the arms' task
  terms is 0 through the warm start and ramps in after it.
- **Warm start.** Training starts with the arms following their goals on the base controller alone (no residual,
  their actor not updated) until the legs follow their commands (linear error <= 0.15 m/s, angular error <= 0.15
  rad/s, direction cosine >= 0.8, turn sense >= 0.9 on training's own commands). Then the arms' residual, the legs'
  share and the legs' action-acceleration penalty ramp in over 20k steps, and the goal curriculum starts.
  `<run>/warm_start_gate.yaml` changes the thresholds without a restart; TensorBoard shows the metrics under
  `Metrics/sport/`.
- **Simulation.** 4096 envs on flat ground, 500 Hz physics, 100 Hz policies, an explicit PD at the built-in
  controller's gains, 0-20 ms of action delay, episodes of 90-300 s. Randomized: friction, torso mass, motor gains and
  strength, encoder offsets, the IMU's bias, lag and noise; a third of the episodes start from the robot's pre-pose,
  standing or hung from a gantry. GOLEM's e-stops are checked and charged.

`LocoManip-LegsOnly-v0` and `LocoManip-ArmsOnly-v0` are the same task with one agent's side switched off: the legs
with the arms at rest and no reward share; the arms on a pinned pelvis with no curriculum.

## Layout

- `source/locomanipulation_game/locomanipulation_game/`
  - `assets/h1_2.py`: the robot: names, stance, PD actuators and their matched action scales.
  - `data/sport_gait_reference.npz`: the built-in controller's leg swing by gait phase and command (the legs' gait
    reward).
  - `tasks/locomanip_marl/`: the three tasks, on one env.
    - `locomanip_marl_env_cfg.py`: the paper task, everything configurable; `legs_only_env_cfg.py`,
      `arms_only_env_cfg.py`: its two halves; `scene_cfg.py`: the scene.
    - `locomanip_marl_env.py`: a DirectMARLEnv that runs Isaac Lab's managers, the reward share and the warm start.
    - `mdp/`: commands (velocity, wrist goals, reward-share weights), actions, observations, rewards, events,
      terminations; `mdp/arm_kinematics.py`: the arms' kinematics, goal sampling and self-collision.
    - `recurrent.py`: the LSTM actors and recurrent MAPPO with the two-head critics; `golem_safety.py`: GOLEM's
      e-stops; `lowstate_imu.py`, `joint_noise.py`: the sensor models; `run_files.py`: a run's saved state, task and
      overrides.
- `scripts/skrl/`: `train.py`, `play.py`, `export_marl.py`. `scripts/train_candidate.sh`: train, score, export and
  check seeds. `scripts/fit_sport_gait.py`: builds the gait reference from its source recordings.
- `evals/`: every evaluation (`evals/README.md`): Isaac and MuJoCo scorecards, plots and videos for the legs and the
  arms, and the deploy gate.
- `logs/`: everything the code writes (untracked). Runs go to `logs/skrl/locomanip_marl/<time>_<name>/`.

## Setup

See `environment.yml`: the conda env, Isaac Lab from source with skrl, then

```bash
git submodule update --init --recursive   # third_party/CL_Assets: the robot's USD, URDF and MJCF
conda activate env_isaaclab
pip install -e source/locomanipulation_game
```

The MuJoCo evaluations and the deploy gate's CPU checks run in a second python with mujoco, torch, numpy, scipy,
pyyaml, matplotlib and tensorboard. The gate's GOLEM run needs GOLEM (`~/GOLEM`) and its ros container (docker).

## Train, score, export

```bash
# one run: 200k policy steps per env (4167 updates of 48), the default
python scripts/skrl/train.py --headless --name <name> --seed 42
# one agent's half: --task LocoManip-LegsOnly-v0 or --task LocoManip-ArmsOnly-v0
# a fixed lambda: env.commands.reward_share.lambda_legs_range=[0.5,0.5] env.commands.reward_share.lambda_arms_range=[0.5,0.5]
bash scripts/train_candidate.sh <name> 42 43        # train, score, export and check each seed

# scorecards, plots, videos (evals/README.md) -> logs/evals/<run>/
python -m evals.isaac.legs.get_scorecard --run <name>
python -m evals.isaac.arms.get_scorecard --run <name>
python -m evals.mujoco.get_video --legs <run>/checkpoints/agent_<N>.pt --arms <run>/checkpoints/agent_<N>.pt
# export for lmg_deploy: legs.pt, arms.pt, export.yaml (what the run trained with), the goal pool
python scripts/skrl/export_marl.py --checkpoint <run>/checkpoints/agent_<N>.pt --out <folder>
python -m evals.deploy.gate --checkpoint <run>/checkpoints/agent_<N>.pt
python scripts/skrl/play.py --checkpoint <run>/checkpoints/agent_<N>.pt
```

The evaluation and export scripts rebuild the env a run trained in: its task (`<run>/params/task.txt`), the current
defaults and its saved overrides (`<run>/params/hydra_overrides.txt`).

## Gotchas

- One Isaac process at a time on the GPU; a small job beside training is fine if memory allows. "fail to launch kernel"
  in a log means a GPU fault: rerun.
- Isaac ignores SIGTERM: `timeout -s KILL`, then check `nvidia-smi`.
- Fixed-seed rollouts are deterministic.
- A new task's id must keep `LocoManip-` in it: `scripts/list_envs.py` lists only those.
