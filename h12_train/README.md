# h12_train

SuperMimic training for the H1-2 (the plan: `../docs/supermimic/plan.md`). Provenance and
licences: `NOTICE`.

## Setup

From the repository root. CL_Assets stores its meshes in Git LFS and its submodule URL is
SSH (`git@github.com:correlllab/CL_Assets.git`: a GitHub SSH key with access is needed):

    git lfs install
    git submodule update --init --recursive third_party/supermimic third_party/mjlab_research \
      third_party/GMR third_party/CL_Assets
    cd h12_train && uv sync

`uv sync` installs Python 3.13 itself (`requires-python` in `pyproject.toml`) and both
upstreams (`third_party/supermimic`, `third_party/mjlab_research`) editable. Tests:
`uv run pytest` (`-rs` prints why a test skipped: no GPU, no `~/GOLEM` checkout for the
GOLEM cross-checks, no CL_Assets). Lint: `uvx ruff@0.14.10 check .` and `uvx
ruff@0.14.10 format --check .` (supermimic's settings).

## The robot model

`src/h12_train/robot/`: the H1-2 (27 actuated joints) with the Magpie grippers as rigid
masses on the wrists (`xmls/h1_2_magpie.xml`, derived from CL_Assets as
`xmls/README.md` describes; each wrist carries a jointless `<side>_gripper` body with the
composite inertia of CL_Assets `h1_2_magpie.xml`'s gripper subtree, 0.5056 kg, a cylinder
and a capsule as collision shapes, and the Magpie tool frame site `<side>_grasp_frame`).
Total mass 67.995 kg. Gains are GOLEM's: the legs' are `golem_lowerbody_rl`'s default leg
policy's (`almi.yaml`), the torso's and arms' `golem_upper_ik`'s (`safety_split.yaml`,
paired with `golem_safety`'s `relax_safety_split`); effort limits are `golem_safety`'s
joint table; every position target is clipped to that table's range shrunk by 1 mm (the
`relax_safety_split` clip), in the sim and in the world model alike. The actors observe
the torso IMU (site `imu_in_torso`, where the real `rt/lowstate` IMU is); the critics the
pelvis's.

Each joint's action scale is mjlab's rule `0.25 · effort / kp` rad per unit action, capped
at 0.25 (the loco-manipulation game's leg scale): the legs and torso keep 0.25, the arms
get 0.03-0.05, so a unit action asks for about a quarter of the joint's effort limit.

| joints | kp (N m/rad) | kd (N m s/rad) | effort (N m) | action scale (rad) | estop \|dq\| (rad/s) | estop \|tau\| (N m) |
|---|---|---|---|---|---|---|
| hip yaw, pitch, roll | 200 | 2.5 | 200 | 0.25 | 23 | 200 |
| knee | 300 | 4 | 300 | 0.25 | 14 | 300 |
| ankle pitch / roll | 40 | 2 | 60 / 40 | 0.25 | 27 | 95 / 40 |
| torso | 160 | 10 | 200 | 0.25 | 23 | 200 |
| shoulder pitch / roll | 240 / 200 | 12 | 40 | 0.0417 / 0.05 | 9 | 40 |
| shoulder yaw, elbow | 150 | 12 | 18 | 0.03 | 20 | 18 / 21.6 |
| wrist roll / pitch, yaw | 120 | 12 | 19 | 0.0396 | 31.4 | 19 / 38 |

The estop columns are `golem_safety`'s `relax_safety_split` estop limits
(`h12_constants.ESTOP_LIMITS`, checked against GOLEM's files by
`tests/test_robot_golem.py`): it latches on a measured `|dq|` or `|tau_est|` above them,
or a joint outside its range shrunk by 0.1 mm (the wrist pitch and yaw: widened 0.1 rad).
Both stages penalise each agent, on its own joints, for `|dq|` and for the PD torque
demand `|kp (target − q) − kd dq|` above 0.9 of these limits (`config.EstopPenaltyCfg`,
in `ImitationRewardCfg` and `CommandRewardCfg`); the sim logs how often each joint group
crosses 0.9 and 1.0 of them and how often an actuator saturates (`Safety/*` in
`progress.csv`).

**Runs made before the per-joint action scale (`data/runs/timing_s1`, `timing_s2`) no
longer load**: their world model and actors were trained on another action space, and
loading one is refused.

## Two agents on SuperMimic

Two policies trained together with SuperMimic's learner: a **legs** agent (12 leg joints)
and an **arms** agent (the torso and 14 arm joints, 15). One world model predicts the
whole body from the concatenated action `[legs, arms]` (the entity's joint order). Each
actor is SuperMimic's encoder -> tanh latent -> decoder (`MultiEncoderAE`) and is trained
by BPTT through the world model on its own reward plus the team reward; each agent has its
own critic (two critics: their returns differ) that bootstraps beyond the 32-step imagined
horizon. Each actor's gradient also flows through the other actor's future actions. Code:
`src/h12_train/marl/` (`config.py` the split and every weight, `representation.py` the
torso-IMU world model with the target clamp, `goals.py` the goals and the command law,
`rewards.py`, `actors.py`, `wm_env.py`, `learner.py`, `runner.py`, `runs.py` the run
directory, `env_cfgs.py`, `export.py`).

**Observations.** Both actors see the same proprio (torso-IMU projected gravity and
gyro, all 27 joint positions (with the encoder bias the sim randomises, ±0.01 rad) and
velocities, the whole 27-dim last action: 87, with SuperMimic's noise, `history_length`
frames) plus only their own goal. The world model synthesises the torso IMU and the
biased joint positions from its state and the sim context (`representation.py`). The
critics see the full world-model state, the goals and the sim context.

**Stage 1, imitation** (`train_imitation.py`). Goals, over SuperMimic's window (10
reference frames 5 steps apart): legs, the leg joints' targets and the reference pelvis
orientation relative to the robot's (300); arms, the torso's and arm joints' targets and
both tool frames' reference poses in the reference pelvis frame (480). Rewards
(`config.ImitationRewardCfg`, all `dt`-scaled Gaussian kernels on the world model's
prediction): legs, the pelvis (0.5/0.3 m, 0.5/0.4 rad) and the six leg bodies (1.0 each
at 0.3 m, 0.4 rad, 1 m/s, 3.14 rad/s); arms, the torso and arm bodies in the pelvis frame
(1.0 at 0.15 m, 1.0 at 0.4 rad) and the tool frames (1.0 at 0.1 m, 0.5 at 0.4 rad); both,
the estop penalties; team, SuperMimic's whole-body tracking reward (with its action-rate
and joint-limit penalties). Termination as the tracking task (pelvis height and tilt off
the reference). Episodes start at frames drawn by SuperMimic's return sampler (per 0.2 s
bin of the concatenated motion); `--runner.sampling-mode uniform` draws a frame uniformly
over all frames, as mjlab does, so with thousands of clips a clip is drawn in proportion
to its length, and `start` always starts at a clip's first frame.

**Stage 2, commands** (`train_commands.py --stage1 <run>`). The stage-1 actors are frozen
(decoders, encoders, normalisers). A new command encoder per agent maps the command into
the same latent: legs `[vx, vy, wz]` (pelvis frame), arms both tool frames' poses in the
pelvis frame (position + rot6d, 18). Rewards (`config.CommandRewardCfg`): legs
`exp(-|v_xy - cmd|^2/0.5^2) + exp(-(wz - cmd)^2/0.5^2)`, arms tool-frame position (0.1 m)
and orientation (0.4 rad) kernels, each with its own action-rate (-0.1), joint-limit
(-2.0) and estop penalties; no team term. The stage-2 sim computes no reward and logs no
clip-tracking metric, since no clip drives the robot.

The command law (`config.CommandSamplingCfg`, `goals.CommandProcess`) is one for the world
model and the sim, so the sim's data (and the command normaliser) see what the world
model trains on. An env's commands come in segments: one starts at an episode start (a
rollout start in the world model) and ends with probability `dt / 3 s` every step
(geometric, mean 3 s), when the next starts. A quarter of the segments are clip segments:
the commands are the clip's own at the env's current motion frame (the clip velocity, the
reference tool-frame poses), and the command latent is pulled toward the frozen stage-1
encoder's latent there (weight 0.1, as SuperMimic's latent BC; its goal is built as stage
1 sees it on the clip, relative to the reference root pose). The other segments hold one
sampled command: vx in [-0.5, 1.5], vy in [-0.5, 0.5] m/s, wz in [-1, 1] rad/s (zero with
probability 0.1), and the tool-frame poses of a random clip frame. Clip velocities are
clamped to the same ranges. The clip velocity at a frame is the mean of the reference
root's world velocities over 25 frames centred on it, the window clamped to the frame's
own clip (edge frames repeated), rotated into the reference pelvis frame. The tanh keeps
every latent in the decoder's range. Episodes start from clip states; they end when the
pelvis drops under 0.6 m or tilts past 1 rad (a soft sigmoid in the world model, hard in
the sim) or at a clip's end.

### Commands

From `h12_train/`, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; runs go to
`$H12_RUNS_DIR/<run name>` (default `data/runs` under the repository root):

    uv run python -m h12_train.scripts.clip_to_motion ../data/clips/selected ../data/motions/h12
    uv run python -m h12_train.scripts.train_imitation --motion-file '../data/motions/h12/*.npz' \
      --num-envs 6144 --runner.policy.batch-size 1024 --runner.run-name s1
    uv run python -m h12_train.scripts.train_commands --stage1 ../data/runs/s1 \
      --num-envs 6144 --runner.policy.batch-size 1024 --runner.run-name s2
    MUJOCO_GL=egl uv run python -m h12_train.scripts.eval_commands ../data/runs/s2
    uv run python -m h12_train.scripts.export ../data/runs/s2
    uv run python -m h12_train.scripts.deploy_reference ../data/runs/s2/export

`clip_to_motion` reads a directory tree (or a `**` glob) of clips and names each motion by
its path below the input (`KIT/3/walk.npz` -> `KIT__3__walk.npz`), at the env's 50 Hz
(mjlab plays one motion frame per env step and ignores the stored rate; the training
scripts refuse a motion at another rate); it warns about frames past joint limits, soles
below the floor and a pelvis that is not upright (a likely xyzw quaternion), or fails such
clips with `--checks error`.

A run name that exists is refused. `--resume <run dir>` continues a run (either stage)
from its `checkpoint.pt` with the settings recorded in its `run.json`;
`--runner.max-seconds` (the run's total wall time over every segment) and
`--runner.max-iterations` come from the resuming command line. The checkpoint holds the
world model and sim context, actors and critics with their normalisers, every optimiser's
state, stage 1's reset-sampler statistics, the iteration and the wall time; the replay
buffer is not saved, so a resumed run first collects `--runner.resume-warmup` (50)
iterations. A run directory holds `run.json` (every setting: runner, rewards, command law,
seed, motion files, the stage-1 run; paths inside the repository are stored relative to
it), `progress.csv` (per log interval: s per iteration, env steps per second, collection
/ world-model / policy time, peak GPU memory, losses, `Policy/return_<agent>` (the mean
bootstrapped imagined return of a rollout), tracking errors, terminations, estop
crossings, stage 2's command errors; its header widens when a column first appears), the
deploy-facing `world_model.pt`, `actors.pt`, `critics.pt`, the training state
`checkpoint.pt` (+ `checkpoint.json`), the last `--runner.keep-checkpoints` (3) periodic
ones in `checkpoints/` (every `--runner.save-interval` iterations and every
`--runner.checkpoint-interval-s`, 1800 s), and wandb's offline files. Every file is
written to a temporary name and renamed. `--runner.seed` (drawn and recorded when unset)
seeds torch, numpy, random and the sim; a resumed segment seeds with seed + its first
iteration. `eval_commands` and `export` rebuild the runner from `run.json`.

6144 envs with a policy batch of 2048 does not fit in 16 GB with two actors (each
actor's backward pass keeps the rollout graph); 1024 does.

### Timing on the RTX 5070 Ti (16 GB), SOMA walk clip, 6144 envs, policy batch 1024

| stage | s / iteration | env steps / s | per update (WM + policy) | updates / iteration | peak GPU (PyTorch) |
|---|---|---|---|---|---|
| 1 imitation | 0.353 | 17,400 | 0.28 + 0.26 s | 0.6 | 9.8 GB |
| 2 commands | 0.282 | 21,800 | 0.28 + 0.15 s | 0.6 | 6.6 GB |

An iteration is one sim step of every env; the world model and the policy update at
`replay_ratio` 16 (0.6 updates per iteration at these sizes). The first ~130 s of a run
are compilation and CUDA-graph capture (about 40 s on a resume, with the compile cache
warm). Runs: `data/runs/timing2_s1` (12 min: stopped at 3 min and resumed; body
position error 0.37 m at iteration 146, 0.037 m at 1669) and `data/runs/timing2_s2` (8
min from it). Start-up with 2,000 motion files (350k frames, 6144 envs): loading 0.6 s,
the env 5.5 s, the clip tables under 1 s, the same peak memory.

### Export

`export.py` writes, through a temporary directory that replaces the output only when every
parity check passes, `legs.pt` and `arms.pt` (TorchScript `forward(history, command) ->
action`, normalisers inside, CPU, no clamp), `deploy_parity.npz` (a recorded noise-free sim
rollout: torso IMU quaternion and gyro, encoders, commands, resets and the training-side
actions) and `export.yaml`, which states everything a robot-side controller needs: control
dt, joint order, default pose and start state, gains, efforts, the PD law (velocity target
0, no feed-forward), the per-joint action scales and the target rule, target limits,
golem_safety's estop limits, history length and layout (oldest first, the newest at index
H−1) with its start-up padding (H copies of the first frame, last action 0), the proprio
terms (projected gravity `R^T (0, 0, −1)` from the torso IMU quaternion, upright (0, 0,
−1)), the IMU frame (no mounting trim in training; GOLEM applies `imu_trim_deg` from
`golem_lowerbody_rl/config/h12/real.yaml`), each agent's joints, command layout, frame
and trained ranges, the arms' kinematic chain and tool offset, and the parity results.
`scripts/deploy_reference.py` is a controller built from that directory alone (numpy,
torch, and the MJCF for the tool frames' forward kinematics); export replays the recorded
rollout through it and requires its actions to match.
