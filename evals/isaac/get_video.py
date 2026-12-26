"""A video of a policy in Isaac running THE command program (evals/common/program.py): one env, a third-person camera
following the robot.

    python -m evals.isaac.get_video --legs <run>/checkpoints/agent_<N>.pt [--arms <ckpt>|same]
    python -m evals.isaac.get_video --arms <ckpt>                                  (the pelvis pinned)
        [--every 2] [--squat_offset -0.3] [--out <mp4>] [env.<field>=... overrides]
    python -m evals.isaac.get_video --legs <ckpt> --arms same --program <mujoco video>.program.json --out <mp4>

--program: the program a MuJoCo video ran (evals.mujoco.get_video --save_program): its segments, its arm goals (the solve's
starts with them) and its reward share, the camera on the same side; no goal of this env's own. After a fall the robot
starts again on its feet, not on the hoist, as MuJoCo's does (there after 1 s on the ground, here at once). The robot is
one of training's draws (masses, payload, friction, delay, hip-roll drive, IMU), MuJoCo's the nominal one. Writes a trace of every step into <out>.trace.npz.

Legs active: the env's own hoist (the pre-pose reset event, mdp/prepose.py) on the program's fixed schedule: hung with
the feet HANG_LIFT off the ground, lowered onto its feet, the rope released; then the moves, each followed by a stop
(the velocity command's arrows: commanded and actual). Without --arms every arm joint is held at 0 rad, the rest pose.
Arms active: a goal every GOAL_EVERY_S, drawn as the task draws them (the arm command's frame markers: the goal, and
the wrist's current frame). Arms alone: LocoManip-ArmsOnly-v0, the pelvis pinned, goals only. Both:
the run's own two-agent task (evals/isaac/env.py checks the two runs fit), and the program ends with a squat goal: standing
still, a goal from the goal curriculum's last level that needs the pelvis lowered by at least
|--squat_offset| (m; past the standing arms' reach) held SQUAT_S. The screen says each goal's frame and when it needs the legs. The env is the main run's (the
legs' when given), its overrides replayed, nominal motors, mean actions.

Writes logs/evals/<run>/isaac/<legs|arms>/video_<N>[_with_<arms run>_<M>].mp4 and a _small.mp4 (960 px) if ffmpeg is
there. Needs --enable_cameras (set here).
"""

import argparse
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # the repo root
from evals.common import conditions as C  # noqa: E402
from evals.common import outputs, program, runs  # noqa: E402

SQUAT_S = 8.0  # s: the closing squat goal

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--legs")
parser.add_argument("--arms", help="An arms checkpoint, or `same` (the legs checkpoint's own arms).")
parser.add_argument("--every", type=int, default=2)
parser.add_argument("--out")
parser.add_argument("--squat_offset", type=float, default=-0.3,
                    help="Legs and arms: the pelvis drop (m, as a negative offset) the closing squat goal needs at"
                         " least; 0 = no squat goal.")
parser.add_argument("--program", help="A MuJoCo video's program (.program.json) to run exactly.")
import importlib.util
if importlib.util.find_spec("isaaclab_newton"):
    raise SystemExit("not ported to Isaac Lab 3.x yet: run it under 2.3 (env_isaaclab)")
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if not (args_cli.legs or args_cli.arms):
    parser.error("--legs and/or --arms")
if args_cli.program and not (args_cli.legs and args_cli.arms):
    parser.error("--program needs --legs and --arms")
args_cli.headless, args_cli.enable_cameras = True, True
simulation_app = AppLauncher(args_cli).app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner  # noqa: E402

from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.tasks.locomanip_marl.run_files import (  # noqa: E402
    evaluation_cfgs, replay_run, state_checkpoint_for)

from evals.isaac import env as E  # noqa: E402

LEGS = args_cli.legs is not None
ARMS = args_cli.arms is not None
legs_ckpt = os.path.abspath(args_cli.legs) if LEGS else None
arms_ckpt = (legs_ckpt if args_cli.arms == "same" else os.path.abspath(args_cli.arms)) if ARMS else None
main_ckpt = legs_ckpt or arms_ckpt
GIVEN = program.load(args_cli.program) if args_cli.program else None
task = E.coupled_task(main_ckpt) if (LEGS and ARMS) else (None if LEGS else E.PINNED_TASK)
extra = list(C.NOMINAL_MOTORS) + hydra_args
checkpoint, run_dir, task, replayed = replay_run(main_ckpt, task, extra)
if LEGS and ARMS:
    E.check_runs_compatible(run_dir, runs.run_dir_of(arms_ckpt))
if args_cli.out:
    OUT = args_cli.out
else:
    tag = f"video_{runs.step_of(main_ckpt)}"
    if LEGS and ARMS:
        tag += f"_with_{runs.short(runs.run_dir_of(arms_ckpt))}_{runs.step_of(arms_ckpt)}"
    OUT = str(outputs.eval_dir(runs.name(run_dir), "isaac", "legs" if LEGS else "arms") / f"{tag}.mp4")


def hoist_params(params: dict) -> dict:
    """The pre-pose event set to the program's hoist, every reset: hung, lowered, settled, released."""
    fixed = lambda v: (v, v)  # noqa: E731
    params = dict(params)
    params.update(prob=1.0, hung_prob=1.0, partial_prob=0.0, lift_range=fixed(program.HANG_LIFT),
                  release_now_prob=0.0, lower_prob=1.0, lower_start_range=fixed(program.HANG_S),
                  lower_duration_range=fixed(program.LOWER_S), lower_slack_range=fixed(program.HANG_SLACK),
                  settle_range=fixed(program.SETTLE_S), release_duration_range=fixed(program.RELEASE_S),
                  sag_prob=0.0, fast_vel_prob=0.0, pitch_range=(0.0, 0.0), roll_range=(0.0, 0.0),
                  joint_ranges={k: (0.0, 0.0) for k in params["joint_ranges"]})
    return params


@hydra_task_config(task, "skrl_mappo_cfg_entry_point")
def main(env_cfg, agent_cfg: dict):
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = 0
    evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run_dir)
    if LEGS and ARMS:
        env_cfg.state_checkpoint_path = E.merged_state(env_cfg.state_checkpoint_path, state_checkpoint_for(arms_ckpt),
                                                       "arms", os.path.dirname(OUT))
    if LEGS and not ARMS:
        env_cfg.actions.arm_pos.hold_zero = True
    prepose = env_cfg.events.prepose
    if LEGS:
        prepose.params = hoist_params(prepose.params)
    else:
        prepose.params["prob"] = 0.0
    env_cfg.episode_length_s = 1.0e4
    env_cfg.episode_length_range_s = None
    arm_cfg, vel_cfg = env_cfg.commands.arm_targets, env_cfg.commands.base_velocity
    # the program draws the goals: every command an arm goal (none without --arms), held until the next
    arm_cfg.arm_goal_prob, arm_cfg.rest_goal_prob = (1.0 if ARMS else 0.0), 0.0
    arm_cfg.resampling_time_range, arm_cfg.rest_time_range = (1.0e6, 1.0e6), (1.0e6, 1.0e6)
    arm_cfg.debug_vis, vel_cfg.debug_vis = ARMS, LEGS
    vel_cfg.resampling_time_range, vel_cfg.rel_standing_envs = (1.0e6, 1.0e6), 0.0
    env_cfg.viewer.origin_type, env_cfg.viewer.asset_name, env_cfg.viewer.env_index = "asset_root", "robot", 0
    # the robot starts facing +x (no drawn yaw), the camera front-left of it at hip height, the whole body in view
    reset_base = env_cfg.events.reset_base
    reset_base.params["pose_range"] = {**reset_base.params["pose_range"], "yaw": (0.0, 0.0)}
    env_cfg.viewer.eye, env_cfg.viewer.lookat = (2.2, 2.6, 0.5), (0.0, 0.0, -0.2)
    env_cfg.viewer.resolution = (1280, 720)
    if GIVEN:  # mujoco/get_video.py's first camera: 3.2 m off, azimuth 135, 15 deg down
        env_cfg.viewer.eye, env_cfg.viewer.lookat = (2.19, -2.19, 0.83), (0.0, 0.0, 0.0)
        arm_cfg.arm_goal_prob = arm_cfg.segment_prob = 0.0
        E.pin_reward_share(env_cfg, GIVEN["share"])
        env_cfg.events.wrist_contact.params["rate_per_min"] = 0.0   # MuJoCo's video has no pushes

    env = SkrlVecEnvWrapper(gym.make(task, cfg=env_cfg, render_mode="rgb_array"))
    base = env.unwrapped
    runner = MarlRunner(env, agent_cfg)
    if LEGS:
        E.check_agent_fits(base, "legs", run_dir, legs_ckpt)
        E.load_agent(runner, legs_ckpt, "legs")
    if ARMS:
        E.check_agent_fits(base, "arms", runs.run_dir_of(arms_ckpt), arms_ckpt)
        E.load_agent(runner, arms_ckpt, "arms")
    runner.agent.enable_training_mode(False, apply_to_models=True)
    robot, vel = base.scene["robot"], base.command_manager.get_term("base_velocity")
    arm = base.command_manager.get_term("arm_targets")
    r = vel_cfg.ranges
    full = tuple(float(max(abs(x[0]), abs(x[1]))) for x in (r.lin_vel_x, r.lin_vel_y, r.ang_vel_z))
    segs = program.segments(LEGS, full)
    dt = base.step_dt
    goal_at = set(int(round(t / dt)) for t in program.goal_times(segs, LEGS)) if ARMS else set()
    given = {}
    if GIVEN:
        if abs(GIVEN["dt"] - dt) > 1e-9:
            raise SystemExit(f"the program is for a policy step of {GIVEN['dt']} s, this run's is {dt}")
        segs, goal_at, given = GIVEN["segments"], set(), {g["step"]: g for g in GIVEN["goals"]}
        pose, start_q = (torch.zeros(1, *shape, device=base.device) for shape in ((2, 7), (len(GIVEN["goals"][0]["start_q"]),)))
        drop = torch.zeros(1, device=base.device)
        E.give_goals(arm, pose, start_q, drop)
    trace = {key: [] for key in ("t", "cmd", "share", "pelvis", "wrist_mm", "falls")}
    squat_at = None  # the closing squat goal: lowered past the standing reach
    if LEGS and ARMS and args_cli.squat_offset != 0 and not GIVEN:
        start = program.duration(segs)
        segs.append(program.Segment(f"squat goal: {args_cli.squat_offset:+.2f} m, standing still", "squat", start,
                                    SQUAT_S))
        squat_at = int(round(start / dt))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    writer = imageio.get_writer(OUT, fps=round(1.0 / (dt * args_cli.every)), codec="libx264", quality=8,
                                macro_block_size=1)
    mode = ("legs " + ("+ arms policies" if ARMS else "policy, arms held at 0 rad") if LEGS
            else "arms policy, pelvis pinned")
    falls, goal_n = 0, 0
    ids = torch.zeros(1, dtype=torch.long, device=base.device)
    with torch.inference_mode():
        obs, _ = base.reset()
        if GIVEN:   # a start after a fall is on its feet
            base.event_manager.get_term_cfg("prepose").params["prob"] = 0.0
        states = base.state()
        for _ in range(20):
            base.sim.render()
        for k in range(int(round(program.duration(segs) / dt))):
            t = k * dt
            seg = program.at(segs, t)
            vel.vel_command_b[:] = torch.tensor([seg.cmd], dtype=torch.float, device=base.device)
            vel.time_left[:] = 1.0e6
            vel.is_standing_env[:] = False
            if k in goal_at:
                arm._resample(ids)
                goal_n += 1
            if k in given:
                g = given[k]
                pose[0], start_q[0], drop[0] = torch.tensor(g["poses"]), torch.tensor(g["start_q"]), g["drop"]
                obs, goal_n = E.new_goals(base, arm, ids), goal_n + 1
                states = base.state()
            if k == squat_at:
                # a goal drawn while the command is still (the program's last stop) at the goal
                # curriculum's last level, drawn again until it needs a pelvis drop of at least |squat_offset| (at
                # most curriculum_drop; 100 tries): the command places it on the stance frame and solves it
                c = arm.cfg
                saved = (c.rest_goal_prob, arm.level)
                c.rest_goal_prob, arm.level = 0.0, c.curriculum_levels
                need = min(abs(args_cli.squat_offset), c.curriculum_drop) - 1e-6
                for _ in range(100):
                    arm._resample(ids)
                    if -float(arm.z_offset[0]) >= need:
                        break
                c.rest_goal_prob, arm.level = saved
                print(f"[evals] squat goal: stance frame, height offset"
                      f" {float(arm.z_offset[0]):+.2f} m, goal height {float(arm.targets_w()[0, :, 2].mean()):.2f} m")
                goal_n += 1
            share_now = float(base.support_share()[0]) if LEGS else 0.0
            outputs_ = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
            actions = {a: outputs_[-1][a].get("mean_actions", outputs_[0][a]) for a in base.possible_agents}
            if LEGS and not ARMS:
                actions["arms"] = torch.zeros_like(actions["arms"])
            obs, _, terminated, truncated, _ = base.step(actions)
            states = base.state()
            agent = base.possible_agents[0]
            runner.agent.reset_rnn(terminated[agent] | truncated[agent])
            falls += int(bool(terminated[agent][0]))
            wrist = arm.errors()[0][0].cpu().numpy() * 1000 if ARMS and bool(arm.arm_mode[0]) else np.full(2, np.nan)
            at = (robot.data.root_pos_w - base.scene.env_origins)[0]
            for key, v in (("t", t), ("cmd", seg.cmd), ("share", share_now), ("wrist_mm", wrist), ("falls", falls),
                           ("pelvis", torch.cat([at, robot.data.root_quat_w[0]]).cpu().numpy())):
                trace[key].append(v)
            if k % args_cli.every:
                continue
            frame = base.render()
            if frame is None or frame.size == 0:
                continue
            frame = np.ascontiguousarray(frame[..., :3])
            q = robot.data.root_quat_w[0]
            yaw = torch.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            vw = robot.data.root_lin_vel_w[0]
            c, s = torch.cos(yaw), torch.sin(yaw)
            meas = (float(c * vw[0] + s * vw[1]), float(-s * vw[0] + c * vw[1]), float(robot.data.root_ang_vel_w[0, 2]))
            lines = [f"Isaac Lab ({task}), {mode}   t = {t:5.1f} s   {seg.name}"]
            if LEGS:
                lines += [f"cmd  vx {seg.cmd[0]:+.2f}  vy {seg.cmd[1]:+.2f}  wz {seg.cmd[2]:+.2f}",
                          f"meas vx {meas[0]:+.2f}  vy {meas[1]:+.2f}  wz {meas[2]:+.2f}   falls {falls}"]
                share = float(base.support_share()[0])
                if share > 0:
                    lines.append(f"hoist carries {share:.0%} of the weight")
            if ARMS and bool(arm.arm_mode[0]):
                pe, re_ = arm.errors()
                lines.append(f"arm goal {goal_n}: wrist error L {1000 * float(pe[0, 0]):5.1f} mm"
                             f" {np.degrees(float(re_[0, 0])):4.1f} deg,  R {1000 * float(pe[0, 1]):5.1f} mm"
                             f" {np.degrees(float(re_[0, 1])):4.1f} deg")
                frame_of = "stance-frame goal: rides on the stance frame"
                legs_help = (f"   NEEDS THE LEGS (height offset {float(arm.z_offset[0]):+.2f} m)"
                             if bool(arm.needs_legs[0]) else "")
                z = arm.targets_w()[0, :, 2]
                height = f"   goal height L {float(z[0]):.2f} m  R {float(z[1]):.2f} m"
                lines.append(frame_of + legs_help + height)
            legend = (["arrows: commanded and actual velocity (Isaac's command markers)"] if LEGS else []) + \
                     (["frames: the arm goal (large) and the wrist (its current pose)"] if ARMS else [])
            h = frame.shape[0]
            for i, line in enumerate(lines):
                y = 28 + 26 * i
                cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            for i, line in enumerate(legend):
                y = h - 16 - 26 * (len(legend) - 1 - i)
                cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
            writer.append_data(frame)
    writer.close()
    np.savez(OUT[:-4] + ".trace.npz", **{key: np.array(v) for key, v in trace.items()})
    print(f"[evals] wrote {OUT}: {program.duration(segs):.0f} s, falls {falls}")
    env.close()
    if shutil.which("ffmpeg"):
        small = OUT[:-4] + "_small.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", OUT, "-vf", "scale=960:-2", "-crf", "28", small],
                       check=False)
        print(f"[evals] wrote {small}")


if __name__ == "__main__":
    main()
    simulation_app.close()
