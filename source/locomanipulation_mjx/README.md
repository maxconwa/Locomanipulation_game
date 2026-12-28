# locomanipulation_mjx

`LocoManip-Marl-Paper-v0` on MuJoCo Warp and JAX: an optional package. The Isaac Lab task is the
reference; this package reads its values and Isaac-free modules rather than copying them.

The known differences from Isaac: `DIFFERENCES.md`. The runs, their marks and results: `handover/PASS_MARKS.md`, `handover/TARGET_MARKS.md`.

## Setup
Without Isaac, from the repo root (Python 3.11, driver 580; the versions it was built with):
```bash
git lfs pull --include "paper_results/100hz_mjx_corrected/**,paper_results/100hz_baseline_124800/**" && git submodule update --init third_party/CL_Assets
uv venv --python 3.11 .venv && uv pip install -p .venv/bin/python "jax[cuda12]==0.10.2" mujoco==3.15.0 mujoco-mjx==3.15.0 warp-lang==1.17.0 numpy==2.4.6 scipy==1.17.1 pyyaml==6.0.5 \
  tensorboard==2.22.0 skrl==2.1.0 pytest==9.2.0 && uv pip install -p .venv/bin/python torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -p .venv/bin/python --no-deps -e source/locomanipulation_mjx
export XLA_PYTHON_CLIENT_PREALLOCATE=false CL_ASSETS_DIR=$PWD/third_party/CL_Assets LMG_GOAL_POOL=$PWD/paper_results/100hz_mjx_corrected/arm_goal_pool.pt
```
Tests, on the CPU, one process per file, four at a time (about 10 minutes, 14 GB of memory); `ISAACLAB_PATH` names an Isaac Lab 2.3 checkout:
```bash
ls source/locomanipulation_mjx/tests/test_*.py | JAX_PLATFORMS=cpu xargs -P4 -I{} .venv/bin/python -m pytest {} -q
```
On a new graphics card run `tests/gpu_solver.py` first: it catches the compiler fault below.

**Continue a stopped run:** the run's own command and options, plus `--resume <run>/checkpoints/agent_<N>.pt`. It needs the run's `optimizer/` and `curriculum/` beside
`checkpoints/`. `--until <local time>` or SIGTERM stops with a full checkpoint. The physics options are off by default, so name them all, as the runs since the evening of 22 December do:
`--envs 4096 --inner 4 --soles points --speed_cap --grippers isaac --friction stickslip`.

## What went wrong in the first port
For the next one; the full account is in Git's history, `handover/HANDOVER.md` at 5ed91f8.
- It was trained before single steps were compared, and never walked. First force the same steps (`scripts/record_steps.py`, `force_steps.py`), then run a known policy, then train.
- Several small faults at once: the hip rolls read a step late, soles on too few contact points, one contact solve per 10 ms, no joint speed limits, sliding feet held too hard, an
  armature on the free pelvis, grippers too heavy. Read limits, masses and shapes back from the running simulator.
- An XLA fusion pass put the wrists up to 0.6 m off, at some batch sizes only; GPU matrix products were too coarse for the arm solver. Compare the CPU with the GPU, small batches with large ones.
- A metric that still held the warm-up made the gap look larger than it was: one script on the recordings of both simulators.
- One seed proves little (Isaac's own runs differ by a factor of 1.9 in foot swing at 24,500 steps), and marks are written before a run.
- MuJoCo before 3.13 puts the mesh feet on fewer contact points, which alone made policies sway.

## What is where

- `model.py`: the robot's colliders, chosen by the task's `colliders` setting: `"full"`, main's default (the USD's shapes plus those main adds in
  `assets/h1_2_colliders.py`, on 32 links, less its excluded pairs), or main's `"old"` (`"isaac"` here: the USD's own 26 links). `"mjcf"`: the MJCF's own.
- `data/colliders_isaac.json`: the 26 links' colliders from CL_Assets' `h1_2_magpie.usd`, in each link's frame. The hulls
  are cut to 64 vertices, at most 4.3 mm inside the full ones (the torso). PhysX cooks its own 64, so the two differ by
  a few mm.
  SuperMimic (LMG 4090, mjlab) trains on this file too: tell them when it changes. They keep the MJCF's feet and wrist-yaw
  colliders and leave out pairs within two joints; here only parent and child are left out, as in PhysX.
- `ppo.py`, `scripts/train.py`: the learner, and training: `python source/locomanipulation_mjx/scripts/train.py --name <name>
  --pool <run>/arm_goal_pool.pt`. The run folder and checkpoints are in main's format, for the MuJoCo evals and the export.
- `target.py`, `waypoint.py`, `short_moves.py`: other training for the legs, each off without its option of `train.py`. `--target`: walk to
  targets (x, y, heading) from scratch. `--waypoint --start_from <run>/checkpoints/agent_<N>.pt`: the same, from a policy that already walks
  on velocity commands. `--short_moves 1|2|3`: short, accurate moves beside the velocity commands. `--target` and `--waypoint` drive the legs with
  main's `mdp/target_law.py`. Their first lines say what each changes; the test for them: "Walking to a target" in `evals/README.md`.
  For steps at a table and standing while the hands work, more options beside `--waypoint`: `--step_targets`, `--long_stands`, `--standing_costs`, `--tilt`,
  `--arms_off`. From a policy trained in Isaac: `--ramps_over --other_physics`; first a run with `--measure`, whose `params/new_inputs.json` goes into
  `--scalers`, and whose README says whether arriving still pays more than being late (`--late_cost`).
- `env.py`, `contacts.py`: the whole step, compiled over all envs; the contact forces. `bench/env_speed.py` times it.
  `tests/gpu_contacts.py` (run by hand, on the GPU) checks the forces against C MuJoCo's; the pelvis on the ground was
  checked once, with `handover/diagnostics/pelvis_on_floor.py` as of 966770c.
- `bodies.py`, `randomize.py`, `resets.py`: the links' poses and velocities in Isaac's conventions; the per-env masses,
  payloads and friction; the starts, the gantry and the hands' pushes.
- `observations.py`, `sensors.py`, `safety.py`: the observation groups, the IMU and encoder models, falls and e-stops.
- `kinematics.py`, `arm_action.py`, `arm_goals.py`: the arms' kinematics and solver; their base controller and residual; the wrist goals, drawn from main's pool file (the tests take
  `LMG_GOAL_POOL=<run>/arm_goal_pool.pt`, else a run's under `logs/` or `paper_results/`; with none they skip).
- `velocity.py`, `actuation.py`: the legs' velocity command with its curriculum; targets, delay, motors, hip-roll drive.
- `rewards.py`: the 84 reward terms (46 legs, 38 arms), with their parameters from the config snapshot.
- `tests/`: `python -m pytest source/locomanipulation_mjx/tests`, on the CPU, no simulator needed. `test_rewards.py` runs
  main's own reward functions beside the port's; it needs torch 2.7 (`test_ppo.py` also skrl 2.1) and an Isaac Lab checkout (`ISAACLAB_PATH`), else it skips.

To renew the colliders, with Isaac Sim's pxr but without starting it:

```bash
E=$CONDA_PREFIX  # env_isaaclab
L=$(find $E/lib/python3.11/site-packages -maxdepth 6 -type d -name 'omni.usd.libs*' | head -1)
PYTHONPATH=$L LD_LIBRARY_PATH=$L/bin:$E/lib python source/locomanipulation_mjx/scripts/extract_colliders.py
```
