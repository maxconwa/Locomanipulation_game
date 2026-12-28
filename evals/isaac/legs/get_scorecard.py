"""The legs scorecard in Isaac: velocity tracking against Unitree's sport mode (the H1-2 Sport Mode Walking Report's
metric code) and against the command the policy sees, the fall rate, the gait and the feet, posture and safety; with
an arms policy, also how the arms do meanwhile.

    python -m evals.isaac.legs.get_scorecard --checkpoint <run>/checkpoints/agent_<N>.pt [--arms_checkpoint <ckpt>|same]
    python -m evals.isaac.legs.get_scorecard --run <run name or dir> [--steps all|last|<N>,<N>]   (one process each,
                                                                                            cached steps skipped)
        [--training_commands] [--num_envs 84] [--segments_per_env 6] [--seed 7] [--reward_share <v>|<legs>/<arms>]
        [--force] [--out <base>] [env.<field>=... overrides]

The run's own command-line overrides (<run>/params/hydra_overrides.txt) are applied first, so the env is the one it
trained in (those whose key the current cfg no longer has are dropped, and listed); overrides given here come after.

The commands: the scripted segments (evals/common/legs_scorecard.py program()), or with --training_commands
--segments_per_env commands per env drawn as training draws them (sampled_program() on the env's
commands.base_velocity: its share of stands, its walks along x, along y, turns in place and uniform draws, its
durations and its stops after a walk). The second, with the arms at rest, is the paper's locomotion evaluation: the
linear and angular velocity error against the command the policy sees, and the fall rate.

The arms: without --arms_checkpoint every arm joint is held at 0 rad, the rest pose (the arm action's hold_zero: no
base controller, no residual), and there are no arm goals. With one (`same`: this checkpoint's own arms), the env is
the run's own task (LocoManip-Marl-Paper-v0 for a run that trained one side only) and the arms policy runs the task's own goals on their own timer while the legs are scored;
the scorecard adds a "Coupled" section (the wrists' errors during the program). See evals/isaac/env.py for what must
match between the two runs.

Setup: no pushes, nominal starts (no pre-pose), the run's domain randomization with nominal motors
(conditions.NOMINAL_MOTORS; --run_motors keeps the run's), observation noise and action delay; mean actions
(--stochastic samples).

--reward_share v: both reward-share lambdas pinned at v (commands.reward_share's ranges (v, v)), or L/A: lambda_legs
L, lambda_arms A (file suffix _share<L>-<A>); stamped into the conditions and the file name.

Writes logs/evals/<run>/isaac/legs/scorecard_<N>[_traincmd][_sampled][_with_<arms run>_<M>][_share<v>]
[_colliders_<v>].{json,md} (or
--out).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root
sys.path.insert(0, os.path.join(sys.path[0], "scripts", "skrl"))
import launch  # noqa: E402  (scripts/skrl/launch.py: 2.3 or 3.x)
from evals.common import conditions as C  # noqa: E402
from evals.common import dispatch, outputs, runs  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--run", default=None, help="Score this run's checkpoints (--steps), one Isaac process each.")
parser.add_argument("--steps", default="all", help="With --run: all, last, or a comma list of env steps.")
parser.add_argument("--arms_checkpoint", default=None, help="Run this arms policy meanwhile (`same`: this checkpoint's).")
parser.add_argument("--task", default=None, help="Default: the run's task (with --arms_checkpoint, LocoManip-Marl-Paper-v0"
                    " for a run that trained one side only).")
parser.add_argument("--training_commands", action="store_true",
                    help="Commands drawn from the training distribution instead of the scripted segments.")
parser.add_argument("--num_envs", type=int, default=C.DEFAULTS[("isaac", "legs")]["num_envs"])
parser.add_argument("--segments_per_env", type=int, default=C.DEFAULTS[("isaac", "legs")]["segments_per_env"])
parser.add_argument("--seed", type=int, default=C.DEFAULTS[("isaac", "legs")]["seed"])
parser.add_argument("--run_motors", action="store_true", help="Keep the run's motor randomization (default: nominal).")
parser.add_argument("--stochastic", action="store_true", help="Sample the actions (default: the mean, as deployed).")
parser.add_argument("--force", action="store_true", help="Score again even if the json exists.")
parser.add_argument("--out", default=None, help="Output path without extension (default: logs/evals/...).")
parser.add_argument("--reward_share", type=C.reward_share, default=None,
                    help="Pin the reward-share lambdas: `v` (both) or `legs/arms`.")


COLLIDERS_SUFFIX = C.colliders_override_suffix(sys.argv[1:]) + C.plant_override_suffix(sys.argv[1:])  # read here: replay_run rewrites sys.argv
ENGINE = launch.engine_of(sys.argv[1:])
ENGINE_SUFFIX = f"_lab3-{ENGINE}" if ENGINE else ""
ENGINE_CONDITION = {"engine": f"Isaac Lab 3.x {ENGINE}"} if ENGINE else {}


def out_base(checkpoint: str, a) -> str:
    run_dir = runs.run_dir_of(checkpoint)
    suffix = ("_traincmd" if a.training_commands else "") + ("_sampled" if a.stochastic else "")
    if a.arms_checkpoint:
        other = run_dir if a.arms_checkpoint == "same" else runs.run_dir_of(a.arms_checkpoint)
        suffix += f"_with_{runs.short(other)}_{runs.step_of(checkpoint if a.arms_checkpoint == 'same' else a.arms_checkpoint)}"
    suffix += C.reward_share_suffix(a.reward_share) + COLLIDERS_SUFFIX + ENGINE_SUFFIX
    return str(outputs.base(runs.name(run_dir), "isaac", "legs", "scorecard", runs.step_of(checkpoint), suffix))


if __name__ == "__main__" and "--run" in sys.argv:
    a, _ = parser.parse_known_args()
    sys.exit(dispatch.run_steps("evals.isaac.legs.get_scorecard", a.run, a.steps, lambda c: out_base(c, a), a.force,
                                dispatch.strip(sys.argv[1:], {"--run", "--steps"})))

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
from locomanipulation_game.lab.math import euler_xyz_from_quat  # noqa: E402
from locomanipulation_game.lab.view import data  # noqa: E402
from locomanipulation_game.assets.h1_2 import FOOT_LINK_NAMES, LOWER_JOINT_NAMES, TORSO_LINK_NAME  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.run_files import (  # noqa: E402
    evaluation_cfgs, replay_run, state_checkpoint_for)

from evals.common import legs_scorecard as L  # noqa: E402
from evals.common import scorecard  # noqa: E402
from evals.isaac import env as E  # noqa: E402

coupled = args_cli.arms_checkpoint is not None
arms_ckpt = None
if coupled:
    arms_ckpt = os.path.abspath(args_cli.checkpoint if args_cli.arms_checkpoint == "same" else args_cli.arms_checkpoint)
extra = ([] if args_cli.run_motors else list(C.NOMINAL_MOTORS)) + hydra_args
checkpoint, run_dir, args_cli.task, replayed = replay_run(
    args_cli.checkpoint, args_cli.task or (E.coupled_task(args_cli.checkpoint) if coupled else None), extra)
OUT = args_cli.out or out_base(checkpoint, args_cli)


def pick(outputs_, agent: str) -> torch.Tensor:
    return outputs_[0][agent] if args_cli.stochastic else outputs_[-1][agent].get("mean_actions", outputs_[0][agent])


def act(runner, base, obs, states) -> dict:
    outputs_ = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
    actions = {a: pick(outputs_, a) for a in base.possible_agents}
    if not coupled and "arms" in actions:
        actions["arms"] = torch.zeros_like(actions["arms"])  # hold_zero ignores it; zero for the record
    return actions


def coupled_rows(pos_err: np.ndarray, rot_err: np.ndarray, arm_mode: np.ndarray, fell_at: np.ndarray) -> list[dict]:
    """The wrists while the legs ran the program: errors over the steps an arm goal was active, before a fall."""
    valid = np.arange(pos_err.shape[1])[None] < fell_at[:, None]
    m = arm_mode & valid
    p, r = pos_err[m].mean(-1) if m.any() else np.array([]), rot_err[m].mean(-1) if m.any() else np.array([])
    pct = (lambda x, q, s: float(np.percentile(x, q) * s) if len(x) else float("nan"))
    sec = "Coupled: the arms policy on the task's own goals while the legs run the program"
    return [dict(section=sec, key="coupled.goal_share", label="Steps with an arm goal active, share",
                 value=float(m.sum() / max(valid.sum(), 1))),
            dict(section=sec, key="coupled.pos_err_median_mm", label="Wrist position error, median (mm)",
                 value=pct(p, 50, 1000), digits=1),
            dict(section=sec, key="coupled.pos_err_p90_mm", label="Wrist position error, p90 (mm)",
                 value=pct(p, 90, 1000), digits=1),
            dict(section=sec, key="coupled.rot_err_median_deg", label="Wrist rotation error, median (deg)",
                 value=pct(r, 50, 180 / np.pi), digits=1)]


if coupled:
    E.check_runs_compatible(run_dir, runs.run_dir_of(arms_ckpt))


@launch.task_config(args_cli.task, "skrl_mappo_cfg_entry_point", args_cli)
def main(env_cfg, agent_cfg: dict):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run_dir)
    E.pin_reward_share(env_cfg, args_cli.reward_share)
    if coupled:
        env_cfg.state_checkpoint_path = E.merged_state(
            env_cfg.state_checkpoint_path, state_checkpoint_for(arms_ckpt), "arms", os.path.dirname(OUT))
    else:
        env_cfg.actions.arm_pos.hold_zero = True
    env_cfg.events.prepose.params["prob"] = 0.0  # nominal starts; the engage: evals/deploy
    env_cfg.episode_length_s = 1.0e4
    env_cfg.episode_length_range_s = None
    arm_cfg, vel_cfg = env_cfg.commands.arm_targets, env_cfg.commands.base_velocity
    if not coupled:  # no arm goals: the rest pose throughout
        arm_cfg.arm_goal_prob = 0.0
        arm_cfg.rest_time_range = (1.0e6, 1.0e6)
    arm_cfg.debug_vis = vel_cfg.debug_vis = False
    trained_command = vel_cfg.to_dict()  # the distribution --training_commands draws from
    # the program writes the command every step: the term's own draws never show
    vel_cfg.resampling_time_range, vel_cfg.rel_standing_envs = (1.0e6, 1.0e6), 0.0

    env = SkrlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
    base = env.unwrapped
    runner = MarlRunner(env, agent_cfg)
    E.check_agent_fits(base, "legs", run_dir, checkpoint)
    E.load_agent(runner, checkpoint, "legs")
    if coupled:
        E.check_agent_fits(base, "arms", runs.run_dir_of(arms_ckpt), arms_ckpt)
        E.load_agent(runner, arms_ckpt, "arms")
    runner.agent.enable_training_mode(False, apply_to_models=True)
    robot, vel = base.scene["robot"], base.command_manager.get_term("base_velocity")
    arm = base.command_manager.get_term("arm_targets")
    contacts = base.scene["contact_forces"]
    legs = robot.find_joints(LOWER_JOINT_NAMES, preserve_order=True)[0]
    feet = robot.find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]
    feet_c = contacts.find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]
    torso = robot.find_bodies(TORSO_LINK_NAME)[0][0]
    N, dt = base.num_envs, base.step_dt
    rng = np.random.default_rng(args_cli.seed)
    ranges = vel_cfg.ranges
    full = tuple(float(max(abs(r[0]), abs(r[1]))) for r in (ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z))
    if args_cli.training_commands:
        cmds, kinds = L.sampled_program(N, args_cli.segments_per_env, dt, rng, trained_command)
    else:
        cmds, kinds = L.program(N, args_cli.segments_per_env, dt, rng, full)
    T = cmds.shape[1]
    cmd_t = torch.tensor(cmds, dtype=torch.float, device=base.device)
    rec = {k: np.zeros((N, T) + s, np.float32) for k, s in
           (("vel", (3,)), ("q", (12,)), ("rp", (2,)), ("foot_z", (2,)))}
    rec["contact"] = np.zeros((N, T, 2), bool)
    arm_rec = {"pos": np.zeros((N, T, 2), np.float32), "rot": np.zeros((N, T, 2), np.float32),
               "mode": np.zeros((N, T), bool)} if coupled else None
    fell_at = np.full(N, T)
    estop = np.zeros((N, T), bool)
    print(f"[INFO] legs scorecard: {N} envs x {T} steps ({T * dt:.0f} s) at {1 / dt:.0f} Hz,"
          f" {'training-distribution' if args_cli.training_commands else 'scripted'} commands;"
          f" arms {'policy ' + arms_ckpt if coupled else 'held at 0 rad'}")
    with torch.inference_mode():
        obs, _ = base.reset()
        states = base.state()
        for k in range(T):
            vel.vel_command_b[:] = cmd_t[:, k]
            vel.time_left[:] = 1.0e6
            vel.is_standing_env[:] = False
            obs, _, terminated, truncated, _ = base.step(act(runner, base, obs, states))
            states = base.state()
            agent = base.possible_agents[0]
            runner.agent.reset_rnn(terminated[agent] | truncated[agent])
            done = terminated[agent].cpu().numpy()
            fell_at = np.where(done & (fell_at == T), k, fell_at)
            estop[:, k] = base.golem_tripped.cpu().numpy()
            q = data(robot).root_quat_w
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            vw = data(robot).root_lin_vel_w
            c, s = torch.cos(yaw), torch.sin(yaw)
            rec["vel"][:, k] = torch.stack([c * vw[:, 0] + s * vw[:, 1], -s * vw[:, 0] + c * vw[:, 1],
                                            data(robot).root_ang_vel_w[:, 2]], 1).cpu().numpy()
            rec["q"][:, k] = data(robot).joint_pos[:, legs].cpu().numpy()
            roll, pitch, _ = euler_xyz_from_quat(data(robot).body_quat_w[:, torso])
            rec["rp"][:, k] = torch.stack([roll, pitch], 1).cpu().numpy()
            rec["foot_z"][:, k] = data(robot).body_pos_w[:, feet, 2].cpu().numpy()
            rec["contact"][:, k] = (data(contacts).net_forces_w_history[:, :, feet_c, 2].max(dim=1).values > 5.0).cpu().numpy()
            if coupled:
                pe, re_ = arm.errors()
                arm_rec["pos"][:, k], arm_rec["rot"][:, k] = pe.cpu().numpy(), re_.cpu().numpy()
                arm_rec["mode"][:, k] = arm.arm_mode.cpu().numpy()
            if k % 500 == 0:
                print(f"[INFO] step {k}/{T}: {int((fell_at < T).sum())} fallen")

    res = L.compute(cmds, kinds, {k: rec[k] for k in ("vel", "q", "rp", "foot_z", "contact")}, fell_at, dt,
                    base.cfg.gait_period, estop, command_tau=vel_cfg.command_filter_tau)
    if coupled:
        res["coupled_rows"] = coupled_rows(arm_rec["pos"], arm_rec["rot"], arm_rec["mode"], fell_at)
    res.update(
        backend="isaac", body="legs", run=runs.name(run_dir), step=runs.step_of(checkpoint), checkpoint=checkpoint,
        task=args_cli.task, overrides=replayed + extra, stochastic=args_cli.stochastic, full=list(full),
        training_commands=args_cli.training_commands,
        other_policy=(f"arms policy {arms_ckpt}" if coupled else None),
        **C.stamp("isaac", "legs", num_envs=N, segments_per_env=args_cli.segments_per_env, seed=args_cli.seed,
                  motors="run" if args_cli.run_motors else "nominal",
                  actions="sampled" if args_cli.stochastic else "mean",
                  arms=("policy" if coupled else "zero"), extra_overrides=hydra_args,
                  **({"commands": "training"} if args_cli.training_commands else {}),
                  **ENGINE_CONDITION, **C.colliders_condition(env_cfg.colliders), **C.plant_condition(env_cfg), **E.reward_share_condition(args_cli.reward_share)))
    rows = L.rows(res)
    scorecard.write(OUT, res, rows, L.header(res), L.footer(res))
    print(open(OUT + ".md").read())
    print(f"[INFO] wrote {OUT}.json / .md")
    env.close()


if __name__ == "__main__":
    main()
    if simulation_app is not None:
        simulation_app.close()
