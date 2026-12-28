"""The arms scorecard in Isaac: arm goals held in a row; position and rotation error, reach, vibration, wobble and
variance (evals/common/arms_scorecard.py), against the base controller alone under the same conditions.

    python -m evals.isaac.arms.get_scorecard --checkpoint <run>/checkpoints/agent_<N>.pt [--legs_checkpoint <ckpt>|same]
    python -m evals.isaac.arms.get_scorecard --run <run> [--steps all|last|<N>,...]   (one process each; the IK-only
                                                                                   reference first; cached skipped)
        [--num_envs 64] [--goals 8] [--level 10] [--stochastic] [--ik_only] [--reward_share <v>|<legs>/<arms>] [--force]

The run's own overrides are applied first (as the legs scorecard). Every goal is a goal from the run's pool (no rest
goals), held GOAL_S.

Pinned (no --legs_checkpoint): LocoManip-ArmsOnly-v0, the pelvis pinned and the legs at their default pose; no goal
curriculum.

Coupled (--legs_checkpoint, `same`: this checkpoint's own legs): the run's own task (params/task.txt, e.g.
LocoManip-Marl-Skills-v0; LocoManip-Marl-Paper-v0 for a run that trained one side only), the pelvis free and the legs
policy running. Two phases of --goals goals each, each from a reset:
  standing  the paper's workspace evaluation: zero velocity command, the goals riding on the stance frame, the goal
            curriculum pinned at --level (10: the whole pool, the box opened 0.3 m down, so about half need the legs
            to lower the pelvis);
  walking   the paper's loco-manipulation evaluation: per goal a new velocity command, a moving command drawn as
            training draws them (evals/common/legs_scorecard.py walking_commands), held WALK_LEAD_S before the goal is
            drawn and through it; the goals ride on the stance frame, drawn at --level too.
Both phases also report the legs' velocity errors over the goals (arms_scorecard.legs_tracking: stride-mean pelvis
velocity against the stride-mean low-passed command). evals/isaac/env.py checks that each agent fits the env.

--ik_only: zero arms actions (the base controller alone; the checkpoint only sets the run up): the reference the
policy's residual is judged against, under the same conditions as the scorecard it is the reference of (pinned or
coupled with the same legs, --level, --reward_share), which its file name carries; a scorecard takes its Reference
column from that file only, and only if its conditions match.

--reward_share v: both reward-share lambdas pinned at v (commands.reward_share's ranges (v, v)), or L/A: lambda_legs
L, lambda_arms A; stamped into the conditions and the file name. It implies --legs_checkpoint same unless one is
given.

Each scorecard's json also keeps every goal's record ("per_goal"; "walk"'s too), env-major: its height (m above the
ground, the offset included), its height offset and whether it needs the legs, its reached
flags (5 cm / 20 deg, 5 mm / 5 deg, 1 mm / 5 deg, the env's own; False with a fall) and whether its env reset during
it.

Writes logs/evals/<run>/isaac/arms/scorecard_<N>[_sampled]<conditions>.{json,md}, and the reference
scorecard_ik_only<conditions>.{json,md}; <conditions> is empty pinned, and coupled
_with_<legs run>_<M>[_level<k>][_share<v>|_share<L>-<A>] (_level only when not 10), then [_colliders_<v>] with
env.colliders=<v> on the command line.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root
sys.path.insert(0, os.path.join(sys.path[0], "scripts", "skrl"))
import launch  # noqa: E402  (scripts/skrl/launch.py: 2.3 or 3.x)
from evals.common import conditions as C  # noqa: E402
from evals.common import dispatch, outputs, runs  # noqa: E402

D = C.DEFAULTS[("isaac", "arms")]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--run", default=None)
parser.add_argument("--steps", default="all")
parser.add_argument("--legs_checkpoint", default=None, help="Run this legs policy meanwhile, the pelvis free (`same`).")
parser.add_argument("--num_envs", type=int, default=D["num_envs"])
parser.add_argument("--goals", type=int, default=D["goals"], help="Arm goals per env (and per phase).")
parser.add_argument("--seed", type=int, default=D["seed"])
parser.add_argument("--level", type=int, default=D["level"],
                    help="Coupled: the goal curriculum's level the goals (standing and walking) are drawn at.")
parser.add_argument("--stochastic", action="store_true")
parser.add_argument("--ik_only", action="store_true", help="Zero arms actions: the base controller alone (the reference).")
parser.add_argument("--force", action="store_true")
parser.add_argument("--out", default=None)
parser.add_argument("--reward_share", type=C.reward_share, default=None,
                    help="Pin the reward-share lambdas: `v` (both) or `legs/arms` (implies --legs_checkpoint same unless"
                         " given).")


def legs_of(a) -> str | None:
    """The legs checkpoint the eval runs: --legs_checkpoint, or the run's own (`same`) with --reward_share."""
    return a.legs_checkpoint or ("same" if a.reward_share is not None else None)


def conditions_suffix(checkpoint: str, a) -> str:
    """What the file name says of the conditions: nothing pinned; coupled, the legs, the level if not the default,
    the reward share."""
    legs = legs_of(a)
    if not legs:
        return ""
    other = runs.run_dir_of(checkpoint if legs == "same" else legs)
    suffix = f"_with_{runs.short(other)}_{runs.step_of(checkpoint if legs == 'same' else legs)}"
    if a.level != D["level"]:
        suffix += f"_level{a.level}"
    return suffix + C.reward_share_suffix(a.reward_share)


COLLIDERS_SUFFIX = C.colliders_override_suffix(sys.argv[1:]) + C.plant_override_suffix(sys.argv[1:])  # read here: replay_run rewrites sys.argv
ENGINE = launch.engine_of(sys.argv[1:])
ENGINE_SUFFIX = f"_lab3-{ENGINE}" if ENGINE else ""
ENGINE_CONDITION = {"engine": f"Isaac Lab 3.x {ENGINE}"} if ENGINE else {}


def out_base(checkpoint: str, a) -> str:
    name = runs.name(runs.run_dir_of(checkpoint))
    tail = conditions_suffix(checkpoint, a) + COLLIDERS_SUFFIX + ENGINE_SUFFIX
    if a.ik_only:
        return str(outputs.base(name, "isaac", "arms", "scorecard_ik_only" + tail, None))
    return str(outputs.base(name, "isaac", "arms", "scorecard", runs.step_of(checkpoint),
                            ("_sampled" if a.stochastic else "") + tail))


if __name__ == "__main__" and "--run" in sys.argv:
    a, _ = parser.parse_known_args()
    passthrough = dispatch.strip(sys.argv[1:], {"--run", "--steps"})
    code = 0
    if not a.ik_only:
        # the reference first, under the same conditions: one for the run pinned or with another run's legs, one per
        # step with the run's own legs (each step has its own)
        ref = argparse.Namespace(**{**vars(a), "ik_only": True, "stochastic": False})
        ref_args = dispatch.strip(passthrough, set(), {"--stochastic"}) + ["--ik_only"]
        code = dispatch.run_steps("evals.isaac.arms.get_scorecard", a.run, a.steps if legs_of(a) == "same" else "last",
                                  lambda c: out_base(c, ref), a.force, ref_args)
    code |= dispatch.run_steps("evals.isaac.arms.get_scorecard", a.run, a.steps, lambda c: out_base(c, a), a.force,
                               passthrough)
    sys.exit(code)

sys.argv.append("--headless")
args_cli, hydra_args, simulation_app = launch.start(parser)
if args_cli.checkpoint is None:
    parser.error("--checkpoint or --run is required")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner  # noqa: E402

from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.lab.motion import joint_vel  # noqa: E402
from locomanipulation_game.lab.view import data  # noqa: E402
from locomanipulation_game.assets.h1_2 import ARM_JOINT_NAMES  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.run_files import (  # noqa: E402
    evaluation_cfgs, replay_run, state_checkpoint_for)
from locomanipulation_game.tasks.locomanip_marl.terrain import ground_height  # noqa: E402

from evals.common import arms_scorecard as A  # noqa: E402
from evals.common import legs_scorecard as L  # noqa: E402
from evals.common import scorecard  # noqa: E402
from evals.isaac import env as E  # noqa: E402

OUT = args_cli.out or out_base(os.path.abspath(args_cli.checkpoint), args_cli)
args_cli.legs_checkpoint = legs_of(args_cli)
coupled = args_cli.legs_checkpoint is not None
legs_ckpt = None
if coupled:
    legs_ckpt = os.path.abspath(args_cli.checkpoint if args_cli.legs_checkpoint == "same" else args_cli.legs_checkpoint)
checkpoint, run_dir, task, replayed = replay_run(
    args_cli.checkpoint, E.coupled_task(args_cli.checkpoint) if coupled else E.PINNED_TASK, hydra_args)


def pick(outputs_, agent):
    return outputs_[0][agent] if args_cli.stochastic else outputs_[-1][agent].get("mean_actions", outputs_[0][agent])


def run_goals(base, runner, arm, robot, arm_joints, walk_cmds=None):
    """One phase from a reset: args_cli.goals goals for every env. walk_cmds (N, goals, 3): each goal's velocity
    command, written WALK_LEAD_S before the goal is drawn (the arm command reads the low-passed velocity command to
    tell a walk from a stand) and through it; None: the zero command the env's own velocity term holds. Returns the
    phase's result."""
    N, dt, G = base.num_envs, base.step_dt, args_cli.goals
    steps, lead = int(round(A.GOAL_S / dt)), int(round(A.WALK_LEAD_S / dt))
    ids = torch.arange(N, device=base.device)
    err, rot_t = (np.zeros((N, G, steps, 2), np.float32) for _ in range(2))
    pos = np.zeros((N, G, steps, 2, 3), np.float32)
    qd = np.zeros((N, G, steps, len(arm_joints)), np.float32)
    cmd, vel_rec = (np.zeros((N, G, steps, 3), np.float32) for _ in range(2))
    reached, fell, needs_legs = (np.zeros((N, G), bool) for _ in range(3))
    height, offset = (np.zeros((N, G), np.float32) for _ in range(2))
    vel = base.command_manager.get_term("base_velocity")
    obs, _ = base.reset()
    runner.agent.reset_rnn(torch.ones(N, dtype=torch.bool, device=base.device))
    states = base.state()

    def step(g):
        nonlocal obs, states
        if walk_cmds is not None:
            vel.vel_command_b[:] = torch.tensor(walk_cmds[:, g], dtype=torch.float, device=base.device)
            vel.time_left[:] = 1.0e6
            vel.is_standing_env[:] = False
        outputs_ = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
        actions = {a: pick(outputs_, a) for a in base.possible_agents}
        if args_cli.ik_only:
            actions["arms"] = torch.zeros_like(actions["arms"])
        obs, _, terminated, truncated, _ = base.step(actions)
        done = terminated["arms"] | truncated["arms"]
        runner.agent.reset_rnn(done)
        states = base.state()
        return done

    for g in range(G):
        if walk_cmds is not None:
            for _ in range(lead):
                step(g)
        arm._resample(ids)
        # the goal as drawn: both wrists' goal heights above the ground, averaged (the offset included)
        height[:, g] = (arm.targets_w()[..., 2].mean(dim=1) - ground_height(base)).cpu().numpy()
        needs_legs[:, g] = arm.needs_legs.cpu().numpy()
        offset[:, g] = arm.z_offset.cpu().numpy()
        for k in range(steps):
            fell[:, g] |= step(g).cpu().numpy()
            pe, re_ = arm.errors()
            err[:, g, k], rot_t[:, g, k] = pe.cpu().numpy(), re_.cpu().numpy()
            pos[:, g, k] = data(robot).body_pos_w[:, arm.body_ids].cpu().numpy()
            qd[:, g, k] = joint_vel(robot)[:, arm_joints].cpu().numpy()
            # the legs: the command the policy sees, and the pelvis velocity in the yaw frame with the yaw rate
            q = data(robot).root_quat_w
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            vw, c, s = data(robot).root_lin_vel_w, torch.cos(yaw), torch.sin(yaw)
            vel_rec[:, g, k] = torch.stack([c * vw[:, 0] + s * vw[:, 1], -s * vw[:, 0] + c * vw[:, 1],
                                            data(robot).root_ang_vel_w[:, 2]], 1).cpu().numpy()
            cmd[:, g, k] = vel.command[:, :3].cpu().numpy()
        reached[:, g] = arm.goal_reached.cpu().numpy()
        print(f"[INFO] goal {g + 1}/{G}{' (walking)' if walk_cmds is not None else ''}: reached"
              f" {(reached[:, g] & ~fell[:, g]).mean():.0%}, end error"
              f" {err[:, g, -int(round(A.END_S / dt)):].mean():.3f} m, {int(fell[:, g].sum())} envs reset", flush=True)
    res = A.compute(err, rot_t, pos, qd, fell, dt, reached)
    if coupled:
        res["legs_tracking"] = A.legs_tracking(cmd, vel_rec, fell, dt, base.cfg.gait_period)
    at = res.pop("per_goal_reached")
    res["per_goal"] = {"height_m": height.ravel().round(4).tolist(), "z_offset": offset.ravel().round(4).tolist(),
                       "needs_legs": needs_legs.ravel().tolist(),
                       "reached": at["5cm_20deg"], "reached_5mm_5deg": at["5mm_5deg"],
                       "reached_1mm_5deg": at["1mm_5deg"], "env_reached": (reached & ~fell).ravel().tolist(),
                       "fell": fell.ravel().tolist()}
    return res


def reference_for(res: dict, path: str) -> dict | None:
    """The IK-only scorecard at path, if it was taken under res's conditions (but for the actions) with the same
    legs; None, and why, otherwise."""
    if args_cli.ik_only or not os.path.isfile(path):
        return None
    ref = json.load(open(path))
    same = lambda d: {k: v for k, v in (d.get("conditions") or {}).items() if k != "actions"}  # noqa: E731
    if same(ref) != same(res) or ref.get("other_policy") != res.get("other_policy"):
        print(f"[INFO] {path} was taken under other conditions ({same(ref)}, {ref.get('other_policy')}): no reference")
        return None
    return ref


if coupled:
    E.check_runs_compatible(run_dir, runs.run_dir_of(legs_ckpt))


@launch.task_config(task, "skrl_mappo_cfg_entry_point", args_cli)
def main(env_cfg, agent_cfg: dict):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run_dir)
    E.pin_reward_share(env_cfg, args_cli.reward_share)
    if coupled:
        env_cfg.state_checkpoint_path = E.merged_state(
            env_cfg.state_checkpoint_path, state_checkpoint_for(legs_ckpt), "legs", os.path.dirname(OUT))
    env_cfg.events.prepose.params["prob"] = 0.0
    env_cfg.episode_length_s = 1.0e4
    env_cfg.episode_length_range_s = None
    arm_cfg, vel_cfg = env_cfg.commands.arm_targets, env_cfg.commands.base_velocity
    # every command a pool goal, held until the eval draws the next
    arm_cfg.arm_goal_prob, arm_cfg.rest_goal_prob = 1.0, 0.0
    arm_cfg.resampling_time_range = (1.0e6, 1.0e6)
    if coupled:  # the standing phase: the goals ride on the stance frame, drawn at the pinned level
        arm_cfg.curriculum_fixed_level = args_cli.level
    else:
        arm_cfg.curriculum, arm_cfg.curriculum_fixed_level = False, 0
    arm_cfg.debug_vis = vel_cfg.debug_vis = False
    trained_command = vel_cfg.to_dict()  # the distribution the walking phase's commands are drawn from
    # the velocity term holds a zero command; the walking phase writes its own every step
    vel_cfg.resampling_time_range, vel_cfg.rel_standing_envs = (1.0e6, 1.0e6), 1.0

    env = SkrlVecEnvWrapper(gym.make(task, cfg=env_cfg))
    base = env.unwrapped
    runner = MarlRunner(env, agent_cfg)
    E.check_agent_fits(base, "arms", run_dir, checkpoint)
    E.load_agent(runner, checkpoint, "arms")
    if coupled:
        E.check_agent_fits(base, "legs", runs.run_dir_of(legs_ckpt), legs_ckpt)
        E.load_agent(runner, legs_ckpt, "legs")
    runner.agent.enable_training_mode(False, apply_to_models=True)
    robot = base.scene["robot"]
    arm = base.command_manager.get_term("arm_targets")
    arm_joints = robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)[0]
    with torch.inference_mode():
        res = run_goals(base, runner, arm, robot, arm_joints)
        if coupled:
            rng = np.random.default_rng(args_cli.seed)
            walk = L.walking_commands(base.num_envs * args_cli.goals, rng, trained_command)
            res["walk"] = run_goals(base, runner, arm, robot, arm_joints, walk.reshape(base.num_envs, args_cli.goals, 3))
    log_std = runner.agent.policies["arms"].log_std_parameter.detach()
    res.update(
        backend="isaac", body="arms", run=runs.name(run_dir), step=runs.step_of(checkpoint), checkpoint=checkpoint,
        task=task, overrides=replayed + hydra_args, stochastic=args_cli.stochastic, ik_only=args_cli.ik_only,
        level=args_cli.level if coupled else None, other_policy=(f"legs policy {legs_ckpt}" if coupled else None),
        reach_tol=[float(arm.cfg.reach_pos_tol), float(arm.cfg.reach_rot_tol)],
        policy_std_mean=None if args_cli.ik_only else float(log_std.exp().mean()),
        policy_std=log_std.exp().cpu().tolist(),
        **C.stamp("isaac", "arms", num_envs=base.num_envs, goals=args_cli.goals, seed=args_cli.seed, motors="run",
                  actions="zero" if args_cli.ik_only else "sampled" if args_cli.stochastic else "mean",
                  legs="policy" if coupled else "pinned",
                  **({"level": args_cli.level, "walk": "training", "standing": "riding"} if coupled else {}),
                  extra_overrides=hydra_args, **ENGINE_CONDITION, **C.colliders_condition(env_cfg.colliders), **C.plant_condition(env_cfg), **E.reward_share_condition(args_cli.reward_share)))
    env.close()
    ref_path = out_base(checkpoint, argparse.Namespace(**{**vars(args_cli), "ik_only": True, "stochastic": False})) + ".json"
    ref = reference_for(res, ref_path)
    res["reference"] = ref_path if ref else None
    scorecard.write(OUT, res, A.rows(res, ref), A.header(res, res["reference"]), A.footer(res))
    print(open(OUT + ".md").read())
    print(f"[INFO] wrote {OUT}.json / .md")


if __name__ == "__main__":
    main()
    if simulation_app is not None:
        simulation_app.close()
