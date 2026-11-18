# H1-2 motion-imitation training plan

Goal: two policies sharing the H1-2's body, trained with SuperMimic's algorithm
(a learned differentiable world model, policies trained by back-propagation through
imagined rollouts) on AMASS motion retargeted with GMR:

- a **legs** agent (12 leg joints) that ends up following body-frame `[vx, vy, wz]`;
- an **arms** agent (torso joint + 14 arm joints) that ends up following two
  end-effector pose goals. The arms always have a goal; there is no walk/arm mode.

## Decisions

- **SuperMimic's learner, two actors, one world model.** One world model predicts the
  whole body from the concatenated action of both agents. Each actor is trained by
  BPTT through it on its own reward plus a shared team reward; each agent's critic
  (two critics: the returns differ) bootstraps its return beyond the rollout horizon.
  No PPO.
- **Two stages.**
  1. *Imitation.* Each agent observes the robot's whole proprioception and its own
     half of the reference motion (legs: pelvis and leg targets; arms: torso and arm
     targets), and both track the clip together. Each actor is SuperMimic's
     encoder -> bounded latent -> decoder, so stage 1 leaves a latent skill space per agent.
  2. *Commands* (PULSE-style). The decoders are frozen. A new command encoder per
     agent maps its command (legs: `[vx, vy, wz]`; arms: left and right end-effector
     poses in the pelvis frame) to the latent, trained through the world model on the
     command error itself (velocity error; end-effector pose error), with a prior
     term that keeps the latent near the ones imitation uses. No reference clip
     drives the robot in stage 2: commands follow one law in the world model and the
     sim (sampled segments, and a quarter of segments that follow the clip, where the
     prior applies), episodes start from clip states.
- **Observations.** Both actors see all of the robot's proprioception (torso IMU
  gyro and projected gravity, every joint position and velocity, the whole last
  action) plus only their own goal. Each critic sees the full state and the goals.
- **Robot model.** The H1-2 with the Magpie grippers as rigid masses on the wrists
  (no gripper joints), GOLEM's gains (leg policies' for the legs, `golem_upper_ik`'s
  for torso and arms) and `golem_safety`'s `relax_safety_split` limits, the torso
  (`/lowstate`) IMU, sole capsules from the ankle mesh, per-joint action scales
  `min(0.25, 0.25 effort / kp)`, and soft penalties that keep each agent inside
  `golem_safety`'s estop velocity and torque limits. Models are copied from CL_Assets,
  which is never edited.
- **Out of scope:** `lmg_deploy` compatibility and a pass criterion.
- **Upstream stays pristine.** `supermimic` and `mjlab_research` are submodules in
  `third_party/`; all H1-2 code is in `h12_train/`.

## Layout

    Locomanipulation_game/
      third_party/supermimic/          submodule
      third_party/mjlab_research/      submodule (supermimic's sibling, as its pyproject expects)
      third_party/GMR/                 submodule; the AMASS retargeter, patched by patches/
      third_party/CL_Assets/           submodule; the H1-2 models (Git LFS)
      patches/                         gmr_h1_2_shoulder_roll_urdf_limit.patch (GOLEM's shoulder-roll limits)
      h12_train/                       uv project: package `h12_train` (its README and NOTICE)
        src/h12_train/robot/           H1-2 mjlab entity: MJCF, actuators, IMU, collisions, estop limits
        src/h12_train/tasks.py         registers the H1-2 tasks
        src/h12_train/marl/            the agent split and the two-actor SuperMimic runner (both stages)
        src/h12_train/clips.py         the kinematic clip format (below) and SOMA CSV reader
        src/h12_train/motion.py        clip -> mjlab motion, and the conversion checks
        src/h12_train/scripts/         clip_to_motion.py, train_imitation.py, train_commands.py,
                                       eval_commands.py, export.py, deploy_reference.py
        tests/                         procedurally generated clips; no motion data is shipped
      tools/amass/                     GMR pkl -> clip, filtering, clip selection, run_amass.sh
      data/                            gitignored: clips/, motions/h12/, runs/ (run.json paths are relative to the repo)

## The kinematic clip (contract between the data pipeline and training)

One `.npz` per clip:

| key | shape | meaning |
|---|---|---|
| `fps` | scalar | frames per second |
| `root_pos` | (T, 3) | pelvis position, m, world, z up |
| `root_quat` | (T, 4) | pelvis orientation, **wxyz**, world |
| `joint_names` | (N,) str | H1-2 joint names, as in `h1_2_handless.xml` |
| `joint_pos` | (T, N) | rad |

A clip's duration is `(T - 1) / fps`, from its first frame to its last.
`clip_to_motion.py` resamples a clip to the env's 50 Hz (mjlab plays one motion frame
per env step), maps its joints by name and writes mjlab's tracking `motion.npz`: root
pose and twist and joint positions and velocities; mjlab computes the tracked bodies by
forward kinematics when training starts, so no body poses are stored.

## What exists

1. **Workspace and robot.** The submodules and the `h12_train` uv project; the H1-2
   mjlab entity with GOLEM's gains, `golem_safety`'s target clip and estop limits, the
   torso IMU and sole capsules (`h12_train/src/h12_train/robot/`); the tracking and
   SuperMimic GenCoord tasks (`tasks.py`); the clip format, its SOMA CSV reader and the
   clip-to-motion conversion with its checks.
2. **AMASS pipeline** (`tools/amass/`): GMR pkl -> clip; a feasibility filter (root
   height and tilt, foot height, joint limits, duration: drops sitting, crawling,
   stairs, handstands); locomotion-first clip selection with a velocity-coverage report
   over `[vx, vy, wz]`; `run_amass.sh <AMASS dir>` runs retarget -> clips -> filter ->
   manifest.
3. **Two-agent SuperMimic** (`h12_train/src/h12_train/marl/`): the agent split
   (joints, observations, goals, rewards), the two-actor runner on SuperMimic's
   world-model and policy learners with resumable runs, stage 1 and stage 2 training
   scripts, evaluation, export with a deployment reference, and timings of both stages
   on the SOMA walk clip (`h12_train/README.md`).

## AMASS day

    tools/amass/run_amass.sh ~/Downloads/amass          # from the repository root: retarget, filter, select
    cd h12_train && uv run python -m h12_train.scripts.clip_to_motion ../data/clips/selected ../data/motions/h12
    uv run python -m h12_train.scripts.train_imitation --motion-file '../data/motions/h12/*.npz' --runner.run-name s1
    uv run python -m h12_train.scripts.train_commands --stage1 ../data/runs/s1 --runner.run-name s2
    uv run python -m h12_train.scripts.eval_commands ../data/runs/s2
    uv run python -m h12_train.scripts.export ../data/runs/s2

## Later (not in this plan)

- Running the policies on the robot stack and a RoboCasa closed-loop test.
- End-effector goals held in the world frame (through odometry) instead of the pelvis frame.
