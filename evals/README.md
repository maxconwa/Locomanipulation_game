# evals/

Every evaluation of the H1-2 loco-manipulation policies: the legs and the arms, alone and together, in Isaac Lab and
in MuJoCo, and the gate an export passes before it goes on the robot. Run everything from the repo root as
`python -m evals.<...>` (Isaac ones in `env_isaaclab`; MuJoCo, plots and the gate in a python with mujoco, torch,
numpy, scipy, pyyaml, matplotlib and tensorboard; the gate's GOLEM run needs docker).

```
evals/
  common/    no simulator: the metric code, the scorecard format, the command programs, run discovery, plots
  isaac/     get_video.py, env.py, check_reset_state.py, check_engine.py (does the robot stand and slide the same in this engine?); legs/ and arms/: get_scorecard.py, get_plot.py
  mujoco/    get_video.py; legs/ and arms/: get_scorecard.py, get_plot.py (legs/ also get_steps.py, the short
             moves; arms/ also get_crouch.py, get_skill_replay.py, skills_acceptance.py); sim.py (the policy loop
             in MuJoCo), colliders.py, drive.py (the hip rolls' drive; its fits: drive_fit/); almi.py (the ALMI
             baseline's legs in the same scorecards)
  deploy/    gate.py + gate.yaml; golem/ (the run in GOLEM's sim); parity.py, stress_mujoco.py,
             test_sportmode_metrics.py
  policy_tests/  run.sh: the tests after every training, the same cases and marks in Isaac and MuJoCo
  paper/     run.py (the paper's MuJoCo evaluations over the reward-share grid), report.py (its tables and figures)
```

Results go to `logs/evals/<run folder>/<isaac|mujoco|deploy>/<legs|arms>/`.

## The tests after every training

```bash
bash evals/policy_tests/run.sh all <run>/checkpoints/agent_<N>.pt      # or one of: deploy mujoco isaac video score
```

For a policy trained in either simulator: the stress test, the deploy sequence and the controller match (the deploy
gate's `stress` and `parity`), then 400 shared cases in both simulators, one robot each: 100 velocity commands, 100 hand goals
standing, 100 hand goals while walking and 100 short moves that end in a stop. `policy_tests/cases.npz` holds the commands, the
goals and every robot's own variations (masses, payloads, friction, motors, delays, sensor errors, pushes), drawn once from the
training distribution (`cases.py`), so both simulators and every policy get the same. `score.py` is the only scorer and holds
the marks; a policy passes when both simulators meet all of them with the learned arm correction on (`result_on.md`; off is
shown beside it, `result_off.md`). A mark not set yet gives MARKS MISSING, never PASS. Falls and trips of GOLEM's safety layer are counted in
all 400. `cases_selection.npz` is a second draw (seed 3031, no goal or robot in common) for picking
a checkpoint (`CASES=... OUT=...`), never reported as a result. Not the same in both: MuJoCo has one friction coefficient (the static one) and runs its physics at 500 Hz (so it
looks at the safety limits more often), an IMU lag under half of Isaac's physics step is none there, the start heights and velocities
differ slightly, and the sensor noise of each step is drawn by each simulator. The video is one program in both, side by side: MuJoCo's goals, commands
and rope release replayed in Isaac (whose robot is one of training's draws, MuJoCo's the nominal one), refused when the two traces differ. Results: `logs/evals/<run>/policy_tests/<N>/`.
`policy_tests/pick.py` picks a run's checkpoint from its results on `cases_selection.npz` (the rules: `docs/isaac_jax_parity.md`), and
`policy_tests/compare.py` gives the differences between two policies on the same cases with their 95 % ranges.

## Walking to a target

`policy_tests/waypoints.py` holds the cases (`waypoints.npz`: 2,096 rows, a target of x, y and heading each: near, mid, far, turns, and
with the hands moving afterwards; its first lines say what the groups and sets are). Both simulators step the same law and simulated odometry; a
policy trained on velocity commands gets the law's speed as its command. `score_waypoints.py` scores both simulators' recordings:

```bash
python -m evals.policy_tests.waypoints_mujoco --export <dir> --out m.npz
python -m evals.policy_tests.waypoints_isaac --checkpoint <run>/checkpoints/agent_<N>.pt --out i.npz --headless
python -m evals.policy_tests.score_waypoints --out <base> BEST=best_m.npz,best_i.npz NEW=m.npz,i.npz
```

## Tasks

The paper's three two-agent tasks, one observation layout (`source/.../tasks/locomanip_marl/`): `LocoManip-Marl-Paper-v0` (both agents, the
pelvis free), `LocoManip-LegsOnly-v0` (no arm goals, the arms at rest) and `LocoManip-ArmsOnly-v0` (the pelvis
pinned, the legs held). `LocoManip-Marl-Skills-v0` and `LocoManip-Marl-Skills2-v0` are variants of the first. An eval
rebuilds the env its run trained in, also when both bodies' policies run (`LocoManip-Marl-Paper-v0` for a run that trained
one side only); an arms eval without a legs policy runs in `LocoManip-ArmsOnly-v0`.

`LocoManip-WholeBody-v0` is the monolithic baseline, one agent for all 27 joints: the MuJoCo evals take its checkpoint
as both the legs' and the arms' (`evals.paper.run` with `--lambdas 0`).

What "the env its run trained in" is: an Isaac eval builds the run's task (`<run>/params/task.txt`, which must still
be registered) from the current defaults and the run's saved overrides, plus the IMU model and the joint-velocity
low-pass read back from `<run>/params/env.yaml`; any other default changed since the run trained (the command
low-pass, for one) is the current one. A MuJoCo eval runs the export, whose `export.yaml` holds what the run trained
with, from its `env.yaml`.

**Isaac scores from before 2026-12-23's encoder-velocity change can't be compared with later ones.** The policy now reads
each joint's velocity as its movement over the physics step, as on the robot and in MuJoCo, and no longer PhysX's own
number (`env.joint_vel_from_motion`, on for training and for every eval, whatever the run trained with; the env prints
which at its start). `env.joint_vel_from_motion=false` gives the old scores. The effect: `docs/isaac_jax_parity.md`, D13.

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
  the ranges; held 4-8 s; a run trained with a stop after a walk gets those too). `--training_commands` with the
  arms at rest is the paper's locomotion evaluation. Reported:
  - against sport mode, by the report's own code (`common/sportmode.py`, copied in;
    `deploy/test_sportmode_metrics.py` checks the copy on the bags): direction cos and turn sense first, the errors
    against the lag-allowed command while stepping, the response fit per axis. Reference: sport mode.
  - against the command the policy sees: the stride-mean pelvis velocity less the stride-mean command (through the
    run's command low-pass, if it trained with one), its xy norm (linear, m/s) and yaw-rate magnitude (angular, rad/s), mean over the whole program after the
    settle, each env up to its fall; and the fall rate, the share of envs that fell (`fall_rate`, beside `falls`).
  - stride, foot clearance and lift, knee swing, steps/s, air time; torso sway, falls per minute, e-stops; the
    tracking numbers per segment kind.
- **Arms.** Goals from the run's pool (MuJoCo: only the rows training draws, the wrist's z within the run's
  up cone, 45 deg for a run from before it), 4 s each, `--goals` per env. Reported: fall rate; reached shares (5 cm /
  20 deg, 5 mm / 5 deg, 1 mm / 5 deg, the env's own tolerance, each held 1 s); end position and rotation error (mean
  and median), time to reach, vibration, wobble, variance. A goal during which the env reset (a fall) counts as not
  reached in every share (shares are of all goals) and is left out of the error statistics. The rows are in mm and
  deg; the json also has m and rad (`end_error_m`, `end_rot_error_rad`, `mean`). Targets: 4 mm, 5 deg.
  - Pinned (no `--legs_checkpoint`): the pelvis pinned, no goal curriculum.
  - Coupled (`--legs_checkpoint`, `same` for the run's own): two phases, each from a reset. Standing, the paper's
    workspace evaluation: zero velocity command, the goals riding on the stance frame, drawn at the goal curriculum's
    `--level` (10: the whole pool, the box opened 0.3 m down, so about half need the legs to lower the pelvis).
    Walking, the paper's loco-manipulation evaluation: a moving velocity command per goal, drawn as training draws
    them and held 1 s before the goal is drawn; the goals ride on the stance frame, at `--level` too. Both phases
    also give the legs' linear and angular velocity errors over the goals (as the legs scorecard's errors against the
    command the policy sees).
  - Reference: the base controller alone (`--ik_only`, zero arms actions) under the same conditions: pinned,
    `scorecard_ik_only`; coupled, `scorecard_ik_only_with_<legs run>_<M>[_level<k>][_share<v>]`. A scorecard reads
    only the reference of its own conditions.
  - Every goal's record is kept (`per_goal`, and `walk.per_goal`): height, height offset, needs the legs,
    the reached flags, fell.
- **The other body's policy** is optional. Without it the legs eval holds every arm joint at 0 rad, the rest pose
  (`hold_zero`), and the arms eval pins the pelvis. With it the legs scorecard adds a "Coupled" section (the wrists'
  errors on the task's own goals during the program). The env is the main policy's run; the two runs must agree on
  the IMU model, rates, gait period and delay, and each agent on its observation terms, or the eval stops and says
  what differs (`isaac/env.py`, `mujoco/policy.py`).
- **The reward share.** `--reward_share v` pins both lambdas at v (`L/A`: the legs' and the arms' apart); the arms
  eval then runs the run's own legs on the free pelvis. It is stamped into the conditions and the file name
  (`_share<v>`). `common/test_reward_share.py` checks the learner's split-critic
  targets (CPU).
- **Conditions** are pinned in `common/conditions.py` (Isaac: the legs 84 envs, 6 segments each, seed 7, nominal
  motors, mean actions; the arms 64 envs, 8 goals, the run's motors. MuJoCo, the paper's sizes: the legs 125 robots x
  8 commands = 1000 commands; the arms 125 robots x 8 goals = 1000 goals per phase) and stamped into every json; plots join only points
  taken under the same ones.
- **Isaac vs MuJoCo**: the same programs and metric code; MuJoCo runs the export with the deploy's settings
  (`--plant isaac`, the default: training's armatures, without the joint friction training has drawn since 2026-12-16;
  `robocasa`: GOLEM's sim's joint dynamics, the measured friction included), with the same `--training_commands` and
  `--reward_share`, and the arms' standing phase at level 10.

A new metric: compute it in `common/legs_metrics.py` / `arms_scorecard.py`, add its `Row` in the scorecard's
`rows()`, and its key to `PLOT_KEYS` to plot it. Older jsons without it show it as missing.

## The crouch test

```bash
python -m evals.mujoco.arms.get_crouch --checkpoint <ckpt> [--legs_checkpoint <ckpt>] [--repeats 2] [--goal_s 4]
python -m evals.mujoco.arms.get_crouch --run <run> [--steps all|last|N,M]
```

Does the pelvis follow the arm goal? MuJoCo, both policies, standing still: each robot (32) is reset once and gets
goals (on the stance frame, as training's) balanced over the pelvis drops the run's goals need (0 to 0.3 m in 5 cm steps, `--repeats` of each,
shuffled, 4 s each, no pause); a goal of a drop is drawn as training draws them at the last level, again until the
pair's drop is that one. Scored on the pelvis height over each goal's last second:

- **Crouch gain**: minus the slope of the pelvis height over the needed drop (1: the pelvis lowers by the whole drop;
  0: it does not move with the goal), with a 95% interval over the robots' own slopes; the crouch is goal-dependent
  when the interval is above 0. Target: at least 0.5. The step gain is the same between consecutive goals, and the
  rise and the lowering gains its two halves (the next goal needing less drop, or more); also the correlation of the
  pelvis height with the goal's height above the ground.
- **Standing**: the pelvis height for goals within the standing reach against the stance height (target: within
  5 cm), split by the goal before (the first after the reset, after another such goal, after a goal needing 15 cm or
  more) and by the goal's own height, and the rise and the lowering between a low goal and an in-reach one.
- Per drop: the pelvis height against the height the goal needs, the share reached (5 cm / 20 deg held 1 s) and the
  wrists' end error.

Writes `crouch_<N>.{json,md}` in `logs/evals/<run>/mujoco/arms/`, every goal's record in the json (`per_goal`).

## The skill replay

```bash
CL_ASSETS_DIR=... python -m evals.mujoco.arms.get_skill_replay --checkpoint <ckpt> [--goals synthetic|<skill_goals.npz>]
    [--mode pinned,free] [--residual on,0] [--episodes 8] [--plant robocasa|isaac] [--seed_solve pool|warm]
CL_ASSETS_DIR=... python -m evals.mujoco.arms.get_skill_replay --checkpoint <ckpt> --goals <skill_goals.npz>
    [--seq left_only] [--controller upper_ik] [--timing holds|reactive]   # the real skills' goals, one run each
```

A cheap acceptance test of a grasp/place policy without GOLEM's sim: a sequence of skill-like wrist goals held one
after another from one reset (GOLEM's prep, staging_right, staging_left and golem_skills' H12_LMG_PREP from
`arms/skill_postures.yaml`, then a left-arm pick and place at a 0.85 m table, 6-45 s each), pinned and free-standing,
with the arms policy and with its residual 0 (the base controller alone: the policy's error apart from the IK's).
Each goal's solve is seeded as lmg_deploy seeds it (the goal pool's nearest row). Per goal, on the grasp frames:
reached as lmg_deploy's GoalJudge judges it (15 mm / 0.1 rad held 0.5 s, within the 6 s skill timeout; and at the
skills' 30 mm / 0.15 rad) and the time to it, the 2 cm / 0.1 rad settle time, the final error, the hand jitter, the
solve's own error, the largest |torso_joint| and its swing, the smallest ankle-roll margin to GOLEM's e-stop range,
and falls. With `--goals <skill_goals.npz>` (GOLEM's extract_goals.py) it replays the real skills instead: per run
of `--seq` its reached goals in order (pelvis frame at the send, as lmg_deploy takes them), each held its recorded hold
or (`--timing reactive`) until reached or its timeout, scored per phase; v1 has no orientations, so they are assumed
(`--assumed_quat`), and a position-only 15 mm rate shows how much rides on that. Writes
`skill_replay_<N>[_<npz>_<seq>_<controller>_<timing>].{json,md}` in `logs/evals/<run>/mujoco/arms/`.

## The paper's evaluations

```bash
python -m evals.paper.run --checkpoint <ckpt> [--lambdas 0,0.5,1] [--workers 4] [--only ...] [--quick]
python -m evals.paper.report --checkpoint <ckpt> [--ours 0.5/0.5] [--efficiency <label>=<run> ...]
```

`run` scores one checkpoint in MuJoCo over the reward-share grid, into `logs/evals/<run>/paper/<N>/`: the locomotion
evaluation per lambda_L (1000 commands, the arms at rest with no upper-body policy); the workspace (standing) and
loco-manipulation (walking) evaluations at all nine (lambda_L, lambda_U) pairs (1000 goals per phase); the IK Upper
baseline (the base controller alone) per lambda_L; the crouch test at each pair. A scorecard that exists is not scored
again; `--quick` runs a few robots into `<N>_quick/` to check the pipeline. `report` (run at the end of `run`) writes
`results.json`, `tables.tex` (the paper's results table, Locomotion, Workspace and Loco-manipulation side by side:
our row at `--ours` lambda_L/lambda_U, IK Upper, and empty rows for the baselines this repo does not train; under it
the same columns for every pair of lambdas scored), the lambda figures
(`fig_lambda_{locomotion,workspace,locomanipulation}.pdf`) and, with `--efficiency`, `fig_sample_efficiency.pdf` from
each named run's training-time scorecards against environment steps.

## The ALMI baseline

```bash
python -m evals.mujoco.almi export --base <an export folder of ours> --policy <policy_lstm_12800.pt> --out <dir>
python -m evals.mujoco.almi legs --export <dir> --training_commands --reward_share 0 --out <base>
python -m evals.mujoco.almi arms --checkpoint <ckpt> --legs_checkpoint same --ik_only --reward_share 0 --out <base>
python -m evals.mujoco.almi check --export <dir>
```

ALMI's released lower-body policy (TeleHuman/ALMI-Open, `Data_Collection/mujoco/policy_lstm_12800.pt`; not in this
repo) on the legs of our MuJoCo robot, driven as ALMI's own MuJoCo script drives them, under the legs and arms
scorecards unchanged. ALMI released no upper-body policy: in the arms scorecard its arms are our base controller
alone. The module's docstring has the observation and action layout and what differs from ALMI's own robot model.

## Plots

```bash
python -m evals.isaac.legs.get_plot --run <run> [--prior 4] [--with <run>]
```

The run's plain scorecards (`scorecard_<N>.json`) against the newest prior runs of the same task, by env steps
(`plot_steps.png`) and wall-clock hours from TensorBoard (`plot_hours.png`), the reference dashed and the target
shaded; and the runs' training curves the same two ways (`plot_training_*.png`). Seeds of one run are one series
with their range as a band. Points scored under other conditions are hollow. Plots never score anything.

## Videos

```bash
python -m evals.mujoco.get_video --legs <ckpt> [--arms <ckpt>]      # or --arms <ckpt> alone: pinned
python -m evals.isaac.get_video --legs <ckpt> [--arms <ckpt>|same]
```

THE command program (`common/program.py`, also what the GOLEM run sends): legs active: hung on the hoist with the
feet off the ground, lowered onto its feet, released, then forward, backward, side step left and right, angled both
ways, turn in place both ways, walk and turn, each followed by a stop. Arms active: a goal every 5 s, drawn as a frame
at the goal and one at the wrist. Legs and arms (Isaac and MuJoCo): the program ends with a squat goal, a
goal from the goal curriculum's last level that needs the pelvis lowered by at least `--squat_offset`
(-0.3 m), the legs' part. MuJoCo, legs and arms: right after the rope's release, standing still, four goals
of 5 s, low (needing that drop), high (both wrists in the top third of the box's heights), low, high. MuJoCo: a third-person and a side view,
arrows and arcs for the commanded (green) and actual (orange) velocity, the rope. MuJoCo's arm goals are made natural
by default, in the video only (never trained, never in a scorecard): an upside-down goal gripper turned upright about
its approach axis (`--upright`), the elbows-out IK branch and an outward push in the wrists' null space
(`--elbows_out`, m), goals redrawn until reachable with both elbows `--min_elbow` out; `--upright 0 --elbows_out 0`
draws training's goals as they are. Writes `video_<N>[_natural].mp4` and `video_<N>[_natural]_small.mp4`.

## The robot's colliders (`--colliders`)

Every link collides in training and in the evals (`full`, since 2026-12-22). The shapes training adds to the USD's own and
the link pairs that never collide, each with its reason, are in `assets/h1_2_colliders.py`; `evals/mujoco/colliders.py` puts
the same on the MJCF, whose feet stay as they were. `full` no longer counts a contact of the torso and a shoulder roll: their
hulls overlap where the meshes do not (closest about 3 mm).

`old` is each simulator's own model from before. The Isaac evals rebuild a run with the colliders it trained with (a run
without the setting: `old`; `env.colliders=...` overrides it, and the scorecard's file is then `..._colliders_<value>`). The MuJoCo evals take `--colliders full` (default) or `old`;
`full` is in the conditions and the file name (`_full`), `old` adds nothing, so earlier results keep their hash and file.
The paper's evals (`evals/paper/run.py`) use `old`. Checks: `evals/common/test_colliders.py`.

## Feet, friction and joint speed (`env.feet`, `env.one_friction`, `env.one_joint_speed`)
Since 2026-12-28 training has a flat block under each foot instead of the USD's mesh, one friction per foot (static = dynamic) and one joint speed for the motors, the
rewards, the critic and the safety check (how far the joint moved). The Isaac evals rebuild a run with what it trained with; a run without these settings has the older ones. `env.feet=block`
and the like override it, and the scorecard's file is then `..._feet_block`. The conditions name only the newer values, so earlier results keep their hash and file.
`policy_tests/` puts every policy on the older robot, as its recordings were made; pass the three settings to change that. Checks: `evals/common/test_plant.py`.

## Seeds (`--seeding`)

In the MuJoCo scorecards and the crouch test no two seeds share commands, robots or goals (`independent`, since 2026-12-23;
in the conditions and the file name, `_ind`). Before, robot e was drawn from seed + e, so of 125 robots the seeds 7 and 8
shared 124: their agreement says little. `--seeding offset` reproduces those results; the paper's evals use it. An error bar
counts independent robots, not goals or seeds. `get_skill_replay` and `get_steps` still draw robot e from seed + e: take
seeds 1000 apart.
Code and checks: `evals/common/seeding.py`, `test_seeding.py`.

## The hip-roll drive model (`--drive on`)

GOLEM's RoboCasa sim models the robot's hip rolls as series-elastic drives by default (`golem_robocasa/h12_drive.py`);
the MuJoCo evals take the same model with `--drive on` (default `off`: rigid joints, as before). In
`mujoco/drive.py` (fit and parameters in `mujoco/drive20.json`): each hip roll a rotor (J 0.08) carrying the motor's
PD, a gear spring (k 2000) and damper (c 10; isaac plant 16) to the link, the encoder on the rotor (what the policy
and the PD read), 10 rotor substeps per physics step, the spring's torque unclamped (the clamp is on the rotor's PD);
and every joint target 4 ms late (GOLEM's sim has drawn 4 to 16 ms per reset since 2026-12-18, and 4 ms more for the arms). The real robot's hip roll follows its 20 Hz targets ~10x more than a rigid joint
(the ring Coop150k showed on the robot and never in the rigid sim). It matches 4090 LMG's reference subclass exactly
(the same episode step by step, and its Skills200k 105,600 coast numbers).

Taken by `mujoco/{legs,arms}/get_scorecard.py`, `mujoco/arms/get_skill_replay.py` and `skills_acceptance.py`
(`_drive` in the file names, `drive: on` in the conditions; a rigid result's are unchanged), `deploy/stress_mujoco.py`
(every condition; the targets keep the condition's own delay, 4 ms nominal) and the gate (`--drive on`, passed to
every stress job and recorded). The networks' rounding differs between torch versions (2.4 vs 2.7 moves an 11 s
rollout by ~2 cm), so compare numbers from the same python; `skills_acceptance` records its torch version.

Every stress job also records GOLEM's safety-layer e-stop (`golem_safety`, the config `gate.yaml`
`stress.safety_config` names: `relax_safety_split`, what `lmg_real` and `lmg_sim` launch): the angles the robot reports
1 deg inside each measured stop (the ankles 1 deg + 0.02 rad; `assets/h1_2_limits.py`), and the reported |dq| and the
motors' |tau| under the joint table's velocity and effort (`golem_safety/robots/h12.yaml`) times the config's
`limits.estop` ratios, every physics step until the end or the fall step included, counted from the first step a foot
is on the ground (the robot is engaged with its feet in contact; hang's legs flailing 8 cm up are recorded as
`estop_all`, not gated). The cells give the share of runs that tripped it (falls or not), the smallest position margins
and the largest |dq| and |tau| shares; with `gate.yaml` `stress.no_estop` (on) a trip in a gated cell fails the gate.
The pre-pose engage cells pass on no fall, no e-stop and the stance's balance (pelvis pitch within +-2 deg from 2 s
on); their target-jump, torque, knee and at-limit columns are reported only: what the safety layer would not stop
passes. The real engage is `hang_contact*`: on the gantry with the feet on the ground, the rope carrying 40 % of
the weight for 4 s, then released (`hang_contact_hw_drive`: with the hardware effects and always the hip-roll drive);
these are gated. `hang`/`hang_hw` (engaged 8 cm up in the air, which the robot never is) are run and reported only
(`gate.yaml` `report_only`).

## The deploy gate

```bash
python -m evals.deploy.gate --checkpoint <run>/checkpoints/agent_<N>.pt [--only ...] [--skip ...]
```

Five checks, judged against `deploy/gate.yaml`: `metric_code` (the scorecards' metric code reproduces the sport-mode
report); `parity` (GOLEM's whole-body controller against the training env, step by
step, then on its own from training's pre-pose resets, Isaac); `stress` (MuJoCo: the
hardware-perturbation grid, 180 s stands, a small command after 60 s, the pre-pose engage grid); `golem`
(`deploy/golem/run.sh`: the export under that controller in GOLEM's RoboCasa sim with the full bringup, THE program on
`/cmd_vel`, scored from the sim's own recording); `planned` (the same sim: arm moves golem_skills plans, measured
against the checked path; reported only for now, `planned.decides` in gate.yaml). It uses `~/GOLEM` as it is checked out (the report records the
commit). A check that cannot run is NOT RUN, which fails the gate: `metric_code` needs the sport-mode bags' analysis
folder on the machine (`$SPORTMODE_ANALYSIS_DIR`, default `~/Downloads/HumanoidBags_extracted/analysis`), `parity` a
controller in `~/GOLEM` that imports and accepts the export's format, `golem` and `planned` docker. `--controller
lmg_deploy` judges a GOLEM from before golem_control (46a8ce6d). `scripts/train_candidate.sh`
trains a candidate, scores its legs and arms and runs the gate (`GOLEM_RUN=1` adds the GOLEM run).
