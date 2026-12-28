"""Does the robot meet the ground in this engine as it does in the others? No policy: the paper task's robots stand for 0.4 s under their
own motors (after a second they topple, in 2.3 too), then slide. Run it after any change to the robot's shapes, the engine's settings or the Isaac Lab version.

    python -m evals.isaac.check_engine [--engine physx|mjwarp|steel]      (2.3: without --engine)

Fails (exit 1) if the feet don't stand on their soles, carry too little, sink or float, if the robot leans or weighs
something else, if a shape of the USD is missing in Newton, or if a sliding foot doesn't have the friction it drew.

The limits are from 26 Dec 2026's feet (2.3's and PhysX's mesh, six points under it in MJWarp and Steel):
points of a sole 3.2 | 2.9 | 5.7 | 5.7; lowest point, mm -1.6 | -1.8 | -0.4 | 0.0;
friction at a drawn 0.5: 0.50 | 0.54 | 0.54 | 0.56. On the block feet of 27 Dec, PhysX | MJWarp | Steel: 5.7 in all three;
0.0 | -0.4 | -0.1; 0.50 | 0.51 | 0.58. Steel brakes a fast-sliding foot too hard on
a height field, not on a plane: a known fault (0.56 to 0.60), which isn't a pass and fails if it gets worse.
How the hands touch things isn't checked, only that no shape is missing."""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "skrl")]
import launch  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--task", default="LocoManip-Marl-Paper-v0")
sys.argv.append("--headless")
args, _, app = launch.start(parser)

import torch  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.assets.h1_2 import FOOT_LINK_NAMES  # noqa: E402
from locomanipulation_game.lab.math import quat_apply  # noqa: E402
from locomanipulation_game.lab.model import shape_friction  # noqa: E402
from locomanipulation_game.lab.robot import body_props  # noqa: E402
from locomanipulation_game.lab.usd import SOLE  # noqa: E402
from locomanipulation_game.lab.view import data  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.locomanip_marl_env_cfg import ARM_COMMAND  # noqa: E402

# faults we know and haven't solved: (engine, mark) -> the worst value seen; anything worse fails
SLIDING = "friction of the sliding feet, from the robot's momentum, median"
KNOWN = {("steel", SLIDING): 0.61}
STAND, SLIDE, FRICTION = 0.4, 3.0, 0.5  # s of standing; m/s the whole robot is given for the sliding; every shape's friction here


@launch.task_config(args.task, "skrl_mappo_cfg_entry_point", args)
def main(env_cfg, agent_cfg):
    import gymnasium as gym

    env_cfg.scene.num_envs, env_cfg.seed = args.num_envs, 7
    getattr(env_cfg.commands, ARM_COMMAND).pool_size = 64  # no goal is reached for here, and the full pool takes minutes
    env_cfg.events.physics_material.params.update(static_friction_range=(FRICTION, FRICTION), dynamic_friction_range=(FRICTION, FRICTION))
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    env.reset()
    robot, dev, n = env.scene["robot"], env.device, args.num_envs
    feet = robot.find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]
    sensor = env.scene["contact_forces"]
    at = sensor.find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]
    points = torch.tensor(SOLE, device=dev)
    ground = env.scene.env_origins[:, 2]

    def lowest():
        """(envs, feet, points): height of each point of the sole above the flat row's ground, m."""
        d = data(robot)
        q = d.body_link_quat_w[:, feet][:, :, None].expand(n, 2, len(SOLE), 4)
        p = points[None, None].expand(n, 2, len(SOLE), 3)
        return d.body_link_pos_w[:, feet, None, 2] + quat_apply(q.reshape(-1, 4), p.reshape(-1, 3)).view(n, 2, -1, 3)[..., 2] - ground[:, None, None]

    def tilt():
        q = data(robot).root_link_quat_w
        return torch.rad2deg(torch.acos((1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(-1, 1)))

    rows, still = [], {a: torch.zeros(n, env.action_space(a).shape[-1], device=dev) for a in env.possible_agents}

    def mark(name, value, low, high):
        known = KNOWN.get((getattr(args, "engine", "2.3"), name))
        rows.append((name, value, low, high, "PASS" if low <= value <= high else "KNOWN FAULT" if known and high < value <= known else "FAIL"))

    with torch.inference_mode():
        for _ in range(round(STAND / env.step_dt)):
            env.step(still)
        mass = body_props(robot)["mass"].sum(1).to(dev)
        z, load = lowest(), data(sensor).net_forces_w[:, at, 2]
        mark("sole points within 2 mm of the foot's lowest, of 6, mean", float((z - z.amin(-1, keepdim=True) < 0.002).sum(-1).float().mean()), 2.5, 6.0)
        mark("lowest sole point, mm, median", 1000 * float(z.amin(-1).median()), -3.0, 1.0)
        mark("load on both feet / weight, median", float((load.sum(1) / (9.81 * mass)).median()), 0.9, 1.1)
        mark("the less loaded foot's share, median", float((load.amin(1) / load.sum(1).clamp(min=1)).median()), 0.35, 0.5)
        mark("pelvis tilt, deg, median", float(tilt().median()), 0.0, 5.0)
        mark("weight, kg, mean", float(mass.mean()), 55.0, 85.0)
        drawn = shape_friction(robot)
        mark("friction the robot's shapes hold, mean", float(drawn.mean()), FRICTION - 0.001, FRICTION + 0.001)
        # friction from the momentum the ground takes: it needs no contact force's sideways part, which not every engine reports
        d, m = data(robot), body_props(robot)["mass"].to(dev)
        push = d.root_com_vel_w.clone()
        push[:, 0] += SLIDE
        if launch.is_3x():
            robot.write_root_com_velocity_to_sim_index(root_velocity=push)
        else:
            robot.write_root_com_velocity_to_sim(push)
        taken, pressed = 0.0, 0.0
        for k in range(6):
            before = (m[..., None] * data(robot).body_com_lin_vel_w).sum(1)
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(env.physics_dt)
            if k:  # the written speed itself is in the first reading in some engines only
                change = (m[..., None] * data(robot).body_com_lin_vel_w).sum(1) - before
                taken, pressed = taken - change[:, 0], pressed + change[:, 2] + 9.81 * mass * env.physics_dt
        mark(SLIDING, float((taken / pressed).median()), 0.9 * FRICTION, 1.1 * FRICTION)
    if launch.is_3x() and args.engine != "physx":
        from isaaclab.sim import SimulationContext
        from pxr import Usd, UsdGeom, UsdPhysics

        model = SimulationContext.instance().backend_manager.backend.model
        marked = sum(p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Gprim) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
                     for p in Usd.PrimRange(env.scene.stage.GetPrimAtPath("/World/envs/env_0/Robot"), Usd.TraverseInstanceProxies()))
        held = sum(int(b) >= 0 and int(f) & 2 != 0 for b, f in zip(model.shape_body.numpy(), model.shape_flags.numpy())) / n
        mark("collision shapes per robot in Newton's model, less the USD's", held - marked, 0, 0)
    for name, value, low, high, verdict in rows:
        print(f"[{verdict}] {name}: {value:.3f} ({low} to {high})")
    verdicts = {r[-1] for r in rows}
    print("CHECK", "FAIL" if "FAIL" in verdicts else "KNOWN FAULT" if "KNOWN FAULT" in verdicts else "PASS", getattr(args, "engine", "2.3"), flush=True)
    os._exit("FAIL" in verdicts)


main()
