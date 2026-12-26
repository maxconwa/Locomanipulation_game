# locomanipulation_mjx

`LocoManip-Marl-Paper-v0` on MuJoCo Warp and JAX: an optional package. The Isaac Lab task is the
reference; this package reads its values and Isaac-free modules rather than copying them.

**Start with `handover/HANDOVER.md`** (for Max: `handover/REPORT.md`): what works, what does not yet, and what to do next.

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
