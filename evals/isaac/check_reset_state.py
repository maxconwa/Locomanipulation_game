"""Isaac checks of the paper task's startup draws and resets (LocoManip-Marl-Paper-v0, a few envs): PASS/FAIL per check,
exit 1 on any FAIL.

    python -m evals.isaac.check_reset_state [--num_envs 4] [--device cuda:0] [--no_fabric]

1 payload: the arm links' mass scale (fixed here at x1.2) and then the hand payload: each wrist_yaw_link's mass as
  PhysX holds it is default x 1.2 + env.hand_payload, the drawn payload.
2 rotors: a reset (env._reset_idx, as DirectMARLEnv.step calls it after the physics substeps) leaves the reset env's
  hip-roll rotors where the series drive's place() put them, on the links, and every other env's rotors unchanged.
3 reset state: env 0 reset from two different histories with the same draws (the RNG seeded before each reset) hands
  its first step the same robot state: the PhysX jacobians (the arms' integral), the links' poses and velocities (the
  integral, the pre-pose rope), the rope's force, the joint state and the rotors. The arm and velocity commands are not
  compared: a goal drawn from the last one depends on the history by design.
"""

import argparse
import os

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--num_envs", type=int, default=4)
p.add_argument("--no_fabric", action="store_true", help="cfg.sim.use_fabric False")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

TASK = "LocoManip-Marl-Paper-v0"
SCALE = 1.2
TOL = 1e-4

torch.manual_seed(0)
cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
cfg.scene.num_envs = args.num_envs
cfg.events.arm_link_mass.params["mass_distribution_params"] = (SCALE, SCALE)
cfg.events.prepose.params["prob"] = 1.0  # every reset a pre-pose one: the rope carrying (hung, partial) or not
cfg.events.prepose.params["hung_prob"] = 1.0
cfg.sim.use_fabric = not args.no_fabric
cfg.log_dir = None
cfg.sync_derived()
env = gym.make(TASK, cfg=cfg).unwrapped
robot = env.scene["robot"]
data = robot.data
drive = env.hip_roll_drive
failed = []


def check(name: str, ok: bool, detail: str):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        failed.append(name)


# -- 1 payload
bodies = env.event_manager.get_term_cfg("hand_payload").params["asset_cfg"].body_ids
mass = env.physx_body_props()[0][:, bodies]
expected = SCALE * data.default_mass[:, bodies].cpu() + env.hand_payload.cpu()
err = float((mass - expected).abs().max())
drawn = int((env.hand_payload > 0).sum())
check("payload after the arm mass scale", err < TOL and drawn > 0,
      f"max |m - (default x {SCALE} + payload)| {err:.2e} kg, {drawn}/{env.hand_payload.numel()} payloads drawn")

# -- a run with random actions
actions = {a: torch.zeros(env.num_envs, env.action_spaces[a].shape[0], device=env.device) for a in env.possible_agents}


def steps(n: int):
    for _ in range(n):
        for a in actions:
            actions[a] = 0.3 * torch.randn_like(actions[a])
        env.step(actions)


env.reset()
steps(60)
env0 = torch.tensor([0], device=env.device)
others = torch.arange(1, env.num_envs, device=env.device)

# -- 2 rotors
if drive is None:
    check("rotors across a reset", False, "the task has no hip-roll series drive")
else:
    before = drive.rotor_pos.clone(), drive.rotor_vel.clone()
    env._reset_idx(env0)
    ids = drive.joint_indices
    q, dq = data.joint_pos[:, ids], data.joint_vel[:, ids]
    placed = max(float((drive.rotor_pos[0] - q[0]).abs().max()), float((drive.rotor_vel[0] - dq[0]).abs().max()))
    moved = max(float((drive.rotor_pos[others] - before[0][others]).abs().max()),
                float((drive.rotor_vel[others] - before[1][others]).abs().max()))
    check("reset env's rotors where place() put them", placed == 0.0, f"max |rotor - link| {placed:.2e}")
    check("other envs' rotors unchanged by the reset", moved == 0.0,
          f"max change {moved:.2e} ({int((~drive.rigid[others]).sum())} of {len(others)} not rigid)")


# -- 3 the same reset from two histories
def reset_from(n: int) -> dict:
    steps(n)
    torch.manual_seed(123)
    env._reset_idx(env0)
    out = {"jacobians": robot.root_physx_view.get_jacobians()[0].clone(),
           "link poses": data.body_link_pose_w[0].clone(), "link velocities": data.body_link_vel_w[0].clone(),
           "joint state": torch.cat([data.joint_pos[0], data.joint_vel[0]]).clone()}
    if drive is not None:
        out["rotors"] = torch.cat([drive.rotor_pos[0], drive.rotor_vel[0]]).clone()
    if env._prepose is not None:
        env._prepose.apply_support(env.episode_length_buf * env.step_dt)
        out["rope"] = torch.cat([env._prepose._forces[0, 0], env._prepose._torques[0, 0]]).clone()
    return out


a, b = reset_from(5), reset_from(40)
for key in a:
    diff = float((a[key] - b[key]).abs().max())
    # the link poses are world positions (env origins tens of m out): float32 resolution there
    tol = 1e-4 if key == "link poses" else TOL
    check(f"first step's {key} independent of the history", diff <= tol, f"max diff {diff:.2e}")

print(f"{'FAIL' if failed else 'PASS'}: {len(failed)} failed" + (f" ({', '.join(failed)})" if failed else ""),
      flush=True)
env.close()
os._exit(1 if failed else 0)  # app.close() may exit with its own code
