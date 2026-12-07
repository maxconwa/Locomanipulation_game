# Working agreement

## Never edit this repo

Do not use Edit/Write/NotebookEdit on anything under `/home/max/ALMI-Open`.
No new files, no fixes in passing, no cleanups along the way.

# The codebase

`ALMI_RL/` is a legged_gym / rsl_rl fork for the Unitree H1-2 humanoid.

**Env lifecycle** — `legged_gym/envs/base/legged_robot.py` (840 lines) is the
spine: `step` → `post_physics_step` → `check_termination` / `compute_reward` /
`compute_observations`, with `reset_idx` for per-env resets. Per-env physics
properties are set once at creation in `_process_rigid_shape_props` /
`_process_dof_props` / `_process_rigid_body_props` (:249, :274, :307) — that's
why some randomization can't be resampled per episode.

**Rewards** — `_prepare_reward_function` (:568) looks up `_reward_<name>` for
every non-zero key in `cfg.rewards.scales`, and multiplies non-`termination`
scales by `dt` (:578). A new term is two things: the method and the cfg key.

**Config** — plain nested classes: `base_config.py` → `legged_robot_config.py`
→ per-robot `*_config.py`, flattened by `class_to_dict` in `_parse_cfg` (:734).

**Tasks** — `legged_gym/envs/__init__.py` maps `--task=` names through
`task_registry.register(name, EnvClass, Cfg, CfgPPO)`. Footgun: all three
`h1_2*` variants export identically-named `H1_2_WholeBody` / `H1_2_WholeBodyCfg`
and that file rebinds each name in turn. The class name never tells you which
variant you're looking at — check the module path.

**RL side** — `rsl_rl/rsl_rl/`: `runners/on_policy_runner*.py` (rollout loop),
`algorithms/ppo.py` (update), `storage/rollout_storage*.py`. The lower / upper /
whole-body triplicates mirror the curriculum stages in `ALMI_RL/README.md`.

# This repo (`Locomanipulation_game`)

An Isaac Lab external project (a DirectMARLEnv trained with skrl MAPPO) — separate
from `ALMI_RL`. The code of the paper "Collaborative Upper- and Lower-Body Policies for
Humanoids": keep the code and the paper's text in step (README.md states the recipe).

- **Activate the env first:** `conda activate env_isaaclab`
- **The tasks live in**
  `source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/`:
  `LocoManip-Marl-Paper-v0` (the paper's task and `train.py`'s default;
  `locomanip_marl_env_cfg.py`), and its two halves `LocoManip-LegsOnly-v0` and
  `LocoManip-ArmsOnly-v0` (`legs_only_env_cfg.py`, `arms_only_env_cfg.py`), which only
  switch one agent's side off: change the recipe in the paper task's cfg. A variant
  is a cfg subclass of the paper task's plus its line in that folder's `__init__.py`.
  `LocoManip-Marl-Tabletop-v0` (`tabletop_env_cfg.py`) is the paper task with the commands, rewards and disturbances
  of pick and place at a table (README.md's "The Tabletop task"); its additions are fields of the shared modules that
  default to off.
  `LocoManip-WholeBody-v0` (`whole_body_env_cfg.py`) is the monolithic baseline: one agent
  for all 26 joints; the env keeps a reward manager per body (`cfg.agent_bodies`).
- **Train:** `python scripts/skrl/train.py --headless --name <name> --seed 42
  [--task <id>]`: from scratch, 200,016 steps per env with a checkpoint every 9,600
  (the agent yaml's defaults); runs go to `logs/skrl/locomanip_marl/`. `train.py`
  saves the run's configuration (`<run>/params/`), not its code: commit before a run
  that will be kept. The whole pipeline (train, scorecards, export, checks):
  `scripts/train_candidate.sh`, whose own default is 600k steps for seeds 42 and 43
  (`ITERATIONS=4167` for 200k).
- **Evaluate:** everything is in `evals/` (`evals/README.md`), run as
  `python -m evals.<...>` from the repo root: `evals/isaac/{legs,arms}/` and
  `evals/mujoco/{legs,arms}/` (`get_scorecard`, `get_plot`), `get_video` in
  `evals/isaac` and `evals/mujoco`, and `evals/deploy/gate.py` (the metric code,
  parity with GOLEM's controller, MuJoCo stress tests, GOLEM's sim: PASS/FAIL). Isaac
  ones read the run's task from `<run>/params/task.txt`; the MuJoCo and deploy ones run
  in a separate python with mujoco. Results go to `logs/evals/<run>/`. The paper's
  numbers: `evals/paper/` (`run`: the MuJoCo suite over the lambda grid; `report`: its
  tables and figures). The runs kept for the paper are in `paper_results/` (git LFS).
- An Isaac eval rebuilds a run from its task, the current defaults and the run's saved
  overrides, so the task must still be registered and a default changed since the run
  trained is the new one; the MuJoCo evals read the run's own `params/env.yaml`.
- The MuJoCo sim (`evals/mujoco/sim.py`) and GOLEM's `lmg_deploy` mirror the arms'
  base controller and the observation layouts term by term: a change to
  `mdp/actions.py`, `mdp/commands.py` or the observation groups needs the same change
  there, and `evals/deploy/parity.py` checks it.
- When adding a new task name, keep `LocoManip-` in it: `scripts/list_envs.py`
  only lists ids containing that substring, so a task registered under a
  different name silently won't show up.
