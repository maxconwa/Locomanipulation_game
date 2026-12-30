# This repo (`Locomanipulation_game`)

An Isaac Lab external project (a DirectMARLEnv trained with skrl MAPPO) for collaborative
upper- and lower-body loco-manipulation on the Unitree H1-2 with Magpie grippers.
Workflow: **train in MJWarp** (Isaac Lab 3.x `--engine mjwarp`), **evaluate, measure, and
gate in PhysX** (`--engine physx`), and **deploy to GOLEM** (`golem_control`).

- **Activate the env first:** `conda activate env_isaaclab`
- **Tasks (`source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/`):**
  - `LocoManip-Marl-Paper-v0` (`locomanip_marl_env_cfg.py`) — the full two-agent task (`train.py` default).
  - `LocoManip-LegsOnly-v0` (`legs_only_env_cfg.py`) — lower body only (arms at rest, no reward share).
  - `LocoManip-ArmsOnly-v0` (`arms_only_env_cfg.py`) — upper body only (pinned pelvis, standing reach).
  - Keep `LocoManip-` in any new task id: `scripts/list_envs.py` filters on that substring.
- **Engine layer (`source/locomanipulation_game/locomanipulation_game/lab/`):**
  - `lab/engines.py` and `scripts/skrl/launch.py` select `--engine mjwarp` or `--engine physx` under Isaac Lab 3.x.
- **Train:** `python scripts/skrl/train.py --headless --engine mjwarp --name <name> --seed 42 [--task <id>]`:
  runs go to `logs/skrl/locomanip_marl/`. `train.py` saves `<run>/params/`, not code: commit before a kept run.
- **Export for GOLEM:** `python scripts/skrl/export_marl.py --checkpoint <run>/checkpoints/agent_<N>.pt --out <folder>`
  (writes `legs.pt`, `arms.pt`, `export.yaml`, and the goal pool; reads deploy settings via `evals/deploy/export_cfg.py`).
- **Evaluate & Gate:** `evals/isaac/` (PhysX evals), `evals/paper/` (paper suite), and `evals/deploy/` (GOLEM deploy
  gate, parity, and GOLEM sim runner). Reference baseline checkpoint (`BEST`): `paper_results/100hz_baseline_124800/`.
- **GOLEM parity:** GOLEM's `golem_control` (`controllers/whole_body.py`, `ik/arm_pipeline.py`) mirrors the arms'
  base controller and observation layouts; changes to `mdp/actions.py`, `mdp/commands.py`, or observation groups must
  stay in sync (`evals/deploy/parity.py` checks parity).
