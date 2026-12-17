# evals/

Every evaluation of the H1-2 loco-manipulation policies: the legs and the arms, alone and together, in Isaac Lab and
in MuJoCo, and the gate an export passes before it goes on the robot. Run everything from the repo root as
`python -m evals.<...>` (Isaac ones in `env_isaaclab`; MuJoCo, plots and the gate in a python with mujoco, torch,
numpy, scipy, pyyaml, matplotlib and tensorboard; the gate's GOLEM run needs docker).

```
evals/
  common/    no simulator: the metric code, the scorecard format, the command programs, run discovery, plots
  isaac/     get_video.py, reward_share_sweep.py, env.py; legs/ and arms/: get_scorecard.py, get_plot.py
             (arms/ also get_height_plot.py)
  mujoco/    get_video.py; legs/ and arms/: get_scorecard.py, get_plot.py; sim.py (the policy loop in MuJoCo)
  deploy/    gate.py + gate.yaml; golem/ (the run in GOLEM's sim); parity.py, stress_mujoco.py,
             test_sportmode_metrics.py
```

Results go to `logs/evals/<run folder>/<isaac|mujoco|deploy>/<legs|arms>/`.

## Tasks

Three tasks, one observation layout (`source/.../tasks/locomanip_marl/`): `LocoManip-Marl-Paper-v0` (both agents, the
pelvis free), `LocoManip-LegsOnly-v0` (no arm goals, the arms at rest) and `LocoManip-ArmsOnly-v0` (the pelvis
pinned, the legs held). An eval rebuilds the env its run trained in; whenever both bodies' policies run, the env is
`LocoManip-Marl-Paper-v0`, and an arms eval without a legs policy runs in `LocoManip-ArmsOnly-v0`.

## Scorecards

```bash
python -m evals.isaac.legs.get_scorecard --run <run>                           # every checkpoint not scored yet
python -m evals.isaac.legs.get_scorecard --checkpoint <run>/checkpoints/agent_<N>.pt [--training_commands]
                                                                    [--arms_checkpoint <ckpt>|same]
python -m evals.isaac.arms.get_scorecard --run <run> [--legs_checkpoint same]  # the IK-only reference first
python -m evals.isaac.arms.get_scorecard --checkpoint <ckpt> [--legs_checkpoint <ckpt>|same] [--ik_only] [--level 10]
python -m evals.mujoco.legs.get_scorecard --run <run> [--training_commands]    # exports each checkpoint once
python -m evals.mujoco.arms.get_scorecard --run <run> [--legs_checkpoint same]
```

Each writes `scorecard_<N>[<suffixes>].json` (the eval's results, its rows, the eval conditions and code commit) and
`.md` (one table per section: value, reference, target, met). With `--run` a scored checkpoint is cached: `--force`
scores it again.

- **Legs.** The commands are the scripted segments (`common/legs_scorecard.py` `program`: steps, stick flicks, small
  commands) or, with `--training_commands` (suffix `_traincmd`), commands drawn as training draws them
  (`sampled_program`: 25% stands; of the rest 20% each a walk along x, along y and a turn in place, else uniform over
  the ranges; held 4-8 s). `--training_commands` with the arms at rest is the paper's locomotion evaluation.
  Reported:
  - against sport mode, by the report's own code (`common/sportmode.py`, copied in;
    `deploy/test_sportmode_metrics.py` checks the copy on the bags): direction cos and turn sense first, the errors
    against the lag-allowed command while stepping, the response fit per axis. Reference: sport mode.
  - against the command the policy sees: the stride-mean pelvis velocity less the stride-mean command, its xy norm
    (linear, m/s) and yaw-rate magnitude (angular, rad/s), mean over the whole program after the settle, each env up
    to its fall; and the fall rate, the share of envs that fell (`fall_rate`, beside `falls`).
  - stride, foot clearance and lift, knee swing, steps/s, air time; torso sway, falls per minute, e-stops; the
    tracking numbers per segment kind.
- **Arms.** Goals from the run's pool (MuJoCo: only the rows training draws, the wrist's z within the run's
  up cone, 45 deg for a run from before it), 4 s each, `--goals` per env. Reported: fall rate; reached shares (5 cm /
  20 deg, 5 mm / 5 deg, 1 mm / 5 deg, the env's own tolerance, each held 1 s); end position and rotation error (mean
  and median), time to reach, vibration, wobble, variance. A goal during which the env reset (a fall) counts as not
  reached in every share (shares are of all goals) and is left out of the error statistics. The rows are in mm and
  deg; the json also has m and rad (`end_error_m`, `end_rot_error_rad`, `mean`). Targets: 4 mm, 5 deg.
  - Pinned (no `--legs_checkpoint`): the pelvis pinned, no goal curriculum, no world-fixed goals.
  - Coupled (`--legs_checkpoint`, `same` for the run's own): two phases, each from a reset. Standing, the paper's
    workspace evaluation: zero velocity command, every goal world-fixed, the goal curriculum pinned at `--level`
    (10: height offsets uniform in -0.5 to 0.1 m). Walking, the paper's loco-manipulation evaluation: a moving
    velocity command per goal, drawn as training draws them and held 1 s before the goal is drawn; the goals ride on
    the pelvis, no offset. Both phases also give the legs' linear and angular velocity errors over the goals (as the
    legs scorecard's errors against the command the policy sees).
  - Reference: the base controller alone (`--ik_only`, zero arms actions) under the same conditions: pinned,
    `scorecard_ik_only`; coupled, `scorecard_ik_only_with_<legs run>_<M>[_level<k>][_share<v>]`. A scorecard reads
    only the reference of its own conditions.
  - Every goal's record is kept (`per_goal`, and `walk.per_goal`): height, height offset, needs the legs,
    world-fixed, the reached flags, fell.
- **The other body's policy** is optional. Without it the legs eval holds every arm joint at 0 rad, the rest pose
  (`hold_zero`), and the arms eval pins the pelvis. With it the legs scorecard adds a "Coupled" section (the wrists'
  errors on the task's own goals during the program). The env is the main policy's run; the two runs must agree on
  the IMU model, rates, gait period and delay, and each agent on its observation terms, or the eval stops and says
  what differs (`isaac/env.py`, `mujoco/policy.py`).
- **The reward share.** `--reward_share v` pins both lambdas at v (`L/A`: the legs' and the arms' apart); the arms
  eval then runs the run's own legs on the free pelvis. It is stamped into the conditions and the file name
  (`_share<v>`). `python -m evals.isaac.reward_share_sweep --checkpoint <ckpt>` scores both bodies at 0, 0.5 and 1
  (the arms with their IK-only reference at each). `common/test_reward_share.py` checks the learner's split-critic
  targets (CPU).
- **Conditions** are pinned in `common/conditions.py` (the legs: 84 envs, 6 segments each, seed 7, nominal motors,
  mean actions; the arms: 64 envs, 8 goals, the run's motors) and stamped into every json; plots join only points
  taken under the same ones.
- **Isaac vs MuJoCo**: the same programs and metric code; MuJoCo runs the export with the deploy's settings
  (`--plant isaac` training's joint dynamics, `robocasa` GOLEM's sim's), with the same `--training_commands` and
  `--reward_share`, and the arms' standing phase on world-fixed goals at level 10. MuJoCo scores a run as its
  `params/env.yaml` records it trained: with the command's low-pass (`command_filter_tau`), the stops after a walk
  (`stop_after_walk_prob`) and the stance frame on the pelvis's own orientation (no `stance_frame`) for a run that
  had them. Isaac rebuilds every run in the current env, which has none of the three.

A new metric: compute it in `common/legs_metrics.py` / `arms_scorecard.py`, add its `Row` in the scorecard's
`rows()`, and its key to `PLOT_KEYS` to plot it. Older jsons without it show it as missing.

## Plots

```bash
python -m evals.isaac.legs.get_plot --run <run> [--prior 4] [--with <run>]
```

The run's plain scorecards (`scorecard_<N>.json`) against the newest prior runs of the same task, by env steps
(`plot_steps.png`) and wall-clock hours from TensorBoard (`plot_hours.png`), the reference dashed and the target
shaded; and the runs' training curves the same two ways (`plot_training_*.png`). Seeds of one run are one series
with their range as a band. Points scored under other conditions are hollow. Plots never score anything.

```bash
python -m evals.isaac.arms.get_height_plot --run <run> [--step N] [--bin 0.1] [--reach 5cm_20deg|5mm_5deg|1mm_5deg|env]
```

The arms' success rate by goal height (`plot_success_by_height_<N>.png`): one checkpoint's arms scorecards (one
series per set of conditions), the share of goals reached (a fall is a miss) in 10 cm bins of the goal's height above
the ground, its offset included, standing and walking, the IK-only references dashed and the goal heights before the
offset shaded. It reads the scorecards' per-goal records.

## Videos

```bash
python -m evals.mujoco.get_video --legs <ckpt> [--arms <ckpt>]      # or --arms <ckpt> alone: pinned
python -m evals.isaac.get_video --legs <ckpt> [--arms <ckpt>|same]
```

THE command program (`common/program.py`, also what the GOLEM run sends): legs active: hung on the hoist with the
feet off the ground, lowered onto its feet, released, then forward, backward, side step left and right, angled both
ways, turn in place both ways, walk and turn, each followed by a stop. Arms active: a goal every 5 s, drawn as a frame
at the goal and one at the wrist. Legs and arms (Isaac and MuJoCo): the program ends with a squat goal, a
world-fixed goal from the goal curriculum's last level that needs the pelvis lowered by at least `--squat_offset`
(-0.3 m), the legs' part. MuJoCo, legs and arms: right after the rope's release, standing still, four world-fixed goals
of 5 s, low (needing that drop), high (both wrists in the top third of the box's heights), low, high. MuJoCo: a third-person and a side view,
arrows and arcs for the commanded (green) and actual (orange) velocity, the rope. Writes `video_<N>.mp4` and
`video_<N>_small.mp4`.

## The deploy gate

```bash
python -m evals.deploy.gate --checkpoint <run>/checkpoints/agent_<N>.pt [--only ...] [--skip ...]
```

Four checks, judged against `deploy/gate.yaml`: `metric_code` (the scorecards' metric code reproduces the sport-mode
report); `parity` (lmg_deploy's controller against the training env, step by step, Isaac); `stress` (MuJoCo: the
hardware-perturbation grid, 180 s stands, a small command after 60 s, the pre-pose engage grid); `golem`
(`deploy/golem/run.sh`: the export under lmg_deploy in GOLEM's RoboCasa sim with the full bringup, THE program on
`/cmd_vel`, scored from the sim's own recording). It uses `~/GOLEM` as it is checked out (the report records the
commit). A check that cannot run is NOT RUN, which fails the gate. `scripts/train_candidate.sh` trains a candidate,
scores its legs and arms and runs the gate (`GOLEM_RUN=1` adds the GOLEM run).
