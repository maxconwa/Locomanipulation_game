"""PhysX evaluation video runner (Isaac Lab 3.1+, always PhysX).

Runs a deterministic 4-phase showcase on one robot with a third-person following camera:
  1. Gantry lowers onto feet, settles, and releases (arms at rest)
  2. Walking in 8 directions (forward, back, left, right, forward-left, forward-right, back-left, back-right),
     turn left, turn right, and randomly sampled velocity commands (arms at rest)
  3. Standing still while arms move to random goals from the training distribution
  4. Exact replay of the phase 2 walking sequence while arms move to random training-distribution goals

Usage:
    python -m evals.isaac.get_video --checkpoint <run>/checkpoints/agent_<N>.pt
    python -m evals.isaac.get_video --legs <legs_ckpt> [--arms <arms_ckpt>|same]
    python -m evals.isaac.get_video --arms <arms_only_ckpt>      # pelvis pinned, phase 3 only
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "skrl")]
import launch  # noqa: E402
from evals.isaac import video_program as VP  # noqa: E402


def _parse_reward_share(text: str | None) -> dict[str, float] | None:
    if text is None:
        return None
    parts = [float(p) for p in text.split("/")]
    if len(parts) == 1:
        return {"legs": parts[0], "arms": parts[0]}
    if len(parts) == 2:
        return {"legs": parts[0], "arms": parts[1]}
    raise argparse.ArgumentTypeError(f"--reward_share expects 'v' or 'legs/arms', got {text!r}")


def _run_dir_of(ckpt: str) -> Path:
    p = Path(ckpt).resolve()
    return p.parents[1] if p.parent.name == "checkpoints" else p.parent


def _step_of(ckpt: str) -> str:
    m = re.search(r"agent_(\d+)\.pt$", os.path.basename(ckpt))
    return m.group(1) if m else Path(ckpt).stem


def _recorded_task(ckpt: str) -> str | None:
    f = _run_dir_of(ckpt) / "params" / "task.txt"
    return f.read_text().strip() if f.is_file() else None


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", help="Shorthand for a run checkpoint (auto-detects coupled / LegsOnly / ArmsOnly).")
parser.add_argument("--legs", help="Lower-body checkpoint.")
parser.add_argument("--arms", help="Upper-body checkpoint, or 'same' to reuse --legs.")
parser.add_argument("--reward_share", type=_parse_reward_share, default=None, help="Pin lambdas: 'v' or 'legs/arms'.")
parser.add_argument("--randomized_motors", action="store_true", help="Keep motor DR (default: nominal motors).")
parser.add_argument("--speed_scale", type=float, default=0.8, help="Fraction of command box limits for 8-way & turns.")
parser.add_argument("--move_s", type=float, default=3.0, help="Duration (s) of each walking/turning command.")
parser.add_argument("--stop_s", type=float, default=1.5, help="Stop pause (s) between walking commands.")
parser.add_argument("--random_cmds", type=int, default=4, help="Number of randomly sampled velocity commands.")
parser.add_argument("--still_arm_goals", type=int, default=5, help="Random arm goals while standing still (phase 3).")
parser.add_argument("--arm_goal_s", type=float, default=4.0, help="Duration (s) per arm goal in phases 3 and 4.")
parser.add_argument("--seed", type=int, default=42, help="RNG seed for random commands and env draws.")
parser.add_argument("--every", type=int, default=2, help="Capture every Nth policy step (2 -> 50 fps at 100 Hz).")
parser.add_argument("--out", help="Output mp4 path (default: logs/evals/<run>/physx/video_<step>.mp4).")

# PhysX only for evaluation
args_cli, hydra_args = launch.start(parser, default_engine="physx")
if args_cli.engine != "physx":
    raise SystemExit(f"PhysX evaluation requires --engine physx, got {args_cli.engine!r}")
args_cli.headless = True

if args_cli.checkpoint:
    if args_cli.legs or args_cli.arms:
        parser.error("use either --checkpoint or --legs/--arms, not both")
    rec_task = _recorded_task(args_cli.checkpoint)
    if rec_task == "LocoManip-LegsOnly-v0":
        args_cli.legs = args_cli.checkpoint
    elif rec_task == "LocoManip-ArmsOnly-v0":
        args_cli.arms = args_cli.checkpoint
    else:
        args_cli.legs, args_cli.arms = args_cli.checkpoint, "same"

if not (args_cli.legs or args_cli.arms):
    parser.error("provide --checkpoint, or --legs and/or --arms")

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402
from locomanipulation_game.lab.view import data as lab_data  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.run_files import (  # noqa: E402
    evaluation_cfgs,
    replay_run,
    state_checkpoint_for,
)

from evals.isaac import env as E  # noqa: E402
from evals.isaac.orders import orders_for  # noqa: E402

LEGS = args_cli.legs is not None
ARMS = args_cli.arms is not None
legs_ckpt = os.path.abspath(args_cli.legs) if LEGS else None
arms_ckpt = (legs_ckpt if args_cli.arms == "same" else os.path.abspath(args_cli.arms)) if ARMS else None
main_ckpt = legs_ckpt or arms_ckpt

task = E.coupled_task(main_ckpt) if (LEGS and ARMS) else (None if LEGS else E.PINNED_TASK)
nominal_override = [] if args_cli.randomized_motors else ["env.events.actuator_scales=null"]
checkpoint, run_dir, task, _ = replay_run(main_ckpt, task, nominal_override + hydra_args)
if LEGS and ARMS:
    E.check_runs_compatible(run_dir, _run_dir_of(arms_ckpt))

if args_cli.out:
    OUT = os.path.abspath(args_cli.out)
else:
    tag = f"video_{_step_of(main_ckpt)}"
    if LEGS and ARMS and arms_ckpt != legs_ckpt:
        tag += f"_with_{_run_dir_of(arms_ckpt).name}_{_step_of(arms_ckpt)}"
    OUT = str(Path(ROOT) / "logs" / "evals" / Path(run_dir).name / "physx" / f"{tag}.mp4")


@launch.task_config(task, "skrl_mappo_cfg_entry_point", args_cli)
def main(env_cfg, agent_cfg: dict):
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run_dir)
    E.configure_eval_env(env_cfg, golem_margin=0.95, with_dr=args_cli.randomized_motors, pool_size=(4096 if ARMS else 64))
    E.pin_reward_share(env_cfg, args_cli.reward_share)

    if LEGS and ARMS:
        env_cfg.state_checkpoint_path = E.merged_state(
            env_cfg.state_checkpoint_path, state_checkpoint_for(arms_ckpt), "arms", os.path.dirname(OUT)
        )
    if LEGS and not ARMS:
        env_cfg.actions.arm_pos.hold_zero = True

    # Phase 1 gantry setup: deterministic lower & release on initial reset
    prepose = env_cfg.events.prepose
    if LEGS:
        prepose.params = VP.hoist_params(prepose.params)
    else:
        prepose.params["prob"] = 0.0

    env_cfg.episode_length_s = 1.0e4
    env_cfg.episode_length_range_s = None

    # Schedule drives both velocity commands and arm goal resamples explicitly
    arm_cfg, vel_cfg = env_cfg.commands.arm_targets, env_cfg.commands.base_velocity
    arm_cfg.wait_for_release = False
    arm_cfg.arm_goal_prob = 0.0  # kept at rest through phases 1 & 2, enabled for phases 3 & 4
    arm_cfg.resampling_time_range, arm_cfg.rest_time_range = (1.0e6, 1.0e6), (1.0e6, 1.0e6)
    arm_cfg.debug_vis, vel_cfg.debug_vis = ARMS, LEGS
    vel_cfg.resampling_time_range, vel_cfg.rel_standing_envs = (1.0e6, 1.0e6), 0.0

    # Deterministic facing +x start and third-person camera tracking the robot
    reset_base = env_cfg.events.reset_base
    reset_base.params["pose_range"] = {**reset_base.params["pose_range"], "yaw": (0.0, 0.0)}
    env_cfg.viewer.origin_type, env_cfg.viewer.asset_name, env_cfg.viewer.env_index = "asset_root", "robot", 0
    env_cfg.viewer.eye, env_cfg.viewer.lookat = (2.2, 2.6, 0.5), (0.0, 0.0, -0.2)
    env_cfg.viewer.resolution = (1280, 720)

    env = SkrlVecEnvWrapper(gym.make(task, cfg=env_cfg, render_mode="rgb_array"))
    base = env.unwrapped
    runner = MarlRunner(env, agent_cfg)
    if LEGS:
        E.check_agent_fits(base, "legs", run_dir, legs_ckpt)
        E.load_agent(runner, legs_ckpt, "legs")
    if ARMS:
        E.check_agent_fits(base, "arms", _run_dir_of(arms_ckpt), arms_ckpt)
        E.load_agent(runner, arms_ckpt, "arms")
    runner.agent.enable_training_mode(False, apply_to_models=True)

    robot = base.scene["robot"]
    vel = base.command_manager.get_term("base_velocity")
    orders = orders_for(vel)
    arm = base.command_manager.get_term("arm_targets")

    r = vel_cfg.ranges
    limits = tuple(float(max(abs(x[0]), abs(x[1]))) for x in (r.lin_vel_x, r.lin_vel_y, r.ang_vel_z))
    segs = VP.build_program(
        legs=LEGS,
        arms=ARMS,
        limits=limits,
        speed_scale=args_cli.speed_scale,
        move_s=args_cli.move_s,
        stop_s=args_cli.stop_s,
        random_cmds=args_cli.random_cmds,
        still_arm_goals=args_cli.still_arm_goals,
        arm_goal_s=args_cli.arm_goal_s,
        seed=args_cli.seed,
    )
    dt = float(base.step_dt)
    total_s = VP.duration(segs)
    total_steps = int(round(total_s / dt))
    goal_steps = VP.arm_goal_steps(segs, dt, args_cli.arm_goal_s) if ARMS else set()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fps = max(1, round(1.0 / (dt * args_cli.every)))
    writer = imageio.get_writer(OUT, fps=fps, codec="libx264", quality=8, macro_block_size=1)

    mode = (
        "legs + arms" if (LEGS and ARMS)
        else "legs only (arms at rest)" if LEGS
        else "arms only (pelvis pinned)"
    )
    trace = {k: [] for k in ("t", "phase", "cmd", "meas_vel", "support_share", "pelvis", "wrist_pos_mm", "wrist_rot_deg", "falls")}
    falls, goal_n = 0, 0
    ids = torch.zeros(1, dtype=torch.long, device=base.device)

    with torch.inference_mode():
        obs, _ = base.reset()
        # Any recovery after an accidental mid-eval fall restarts on feet rather than re-hanging on the gantry
        base.event_manager.get_term_cfg("prepose").params["prob"] = 0.0
        states = base.state()
        for _ in range(10):
            base.sim.render()

        for k in range(total_steps):
            t = k * dt
            seg = VP.segment_at(segs, t)

            # Order the schedule's velocity; on the hoist, to stand
            if LEGS and orders.places and seg.phase == "gantry":
                orders.stand_on_hoist(base.support_share() > 0.0)
            else:
                orders.velocity(torch.tensor([seg.cmd], dtype=torch.float, device=base.device))
            vel.time_left[:] = 1.0e6

            # Keep arms at rest in phases 1 & 2; resample random training-distribution goals in phases 3 & 4
            arm.time_left[:] = 1.0e6
            if ARMS and seg.arms_active and k in goal_steps:
                arm.cfg.arm_goal_prob = 1.0
                E.resample_arm_goals_collision_free(base, ids)
                arm.time_left[:] = 1.0e6
                obs, states = E.refresh_obs(base)
                goal_n += 1
            elif not seg.arms_active and bool(arm.arm_mode[0]):
                arm.cfg.arm_goal_prob = 0.0
                arm._resample(ids)
                arm.time_left[:] = 1.0e6
                obs, states = E.refresh_obs(base)

            share_now = float(base.support_share()[0]) if LEGS else 0.0
            outputs_ = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
            actions = {a: outputs_[-1][a].get("mean_actions", outputs_[0][a]) for a in base.possible_agents}
            if LEGS and not ARMS:
                actions["arms"] = torch.zeros_like(actions["arms"])
            if ARMS and not LEGS:
                actions["legs"] = torch.zeros_like(actions["legs"])

            obs, _, terminated, truncated, _ = base.step(actions)
            states = base.state()
            agent0 = base.possible_agents[0]
            runner.agent.reset_rnn(terminated[agent0] | truncated[agent0])
            falls += int(bool(terminated[agent0][0]))

            d = lab_data(robot)
            q = d.root_quat_w[0]
            yaw = torch.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))
            vw = d.root_lin_vel_w[0]
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            meas = (float(cy * vw[0] + sy * vw[1]), float(-sy * vw[0] + cy * vw[1]), float(d.root_ang_vel_w[0, 2]))

            if ARMS and bool(arm.arm_mode[0]):
                pe, re_ = arm.errors()
                wrist_mm = (pe[0].cpu().numpy() * 1000.0)
                wrist_deg = np.degrees(re_[0].cpu().numpy())
            else:
                wrist_mm = np.full(2, np.nan)
                wrist_deg = np.full(2, np.nan)

            pos_rel = (d.root_pos_w - base.scene.env_origins)[0]
            pelvis = torch.cat([pos_rel, q]).cpu().numpy()
            trace["t"].append(t)
            trace["phase"].append(seg.phase)
            trace["cmd"].append(seg.cmd)
            trace["meas_vel"].append(meas)
            trace["support_share"].append(share_now)
            trace["pelvis"].append(pelvis)
            trace["wrist_pos_mm"].append(wrist_mm)
            trace["wrist_rot_deg"].append(wrist_deg)
            trace["falls"].append(falls)

            if k % args_cli.every != 0:
                continue
            frame = base.render()
            if frame is None or frame.size == 0:
                continue
            frame = np.ascontiguousarray(frame[..., :3])

            lines = [f"PhysX Eval ({task}) | {mode} | t = {t:5.1f} / {total_s:.0f} s | {seg.name}"]
            if LEGS:
                lines += [
                    f"cmd  vx {seg.cmd[0]:+.2f}  vy {seg.cmd[1]:+.2f}  wz {seg.cmd[2]:+.2f}",
                    f"meas vx {meas[0]:+.2f}  vy {meas[1]:+.2f}  wz {meas[2]:+.2f}   falls {falls}",
                ]
                if share_now > 0.0:
                    lines.append(f"gantry load share: {share_now:.0%}")
            if ARMS and seg.arms_active and bool(arm.arm_mode[0]):
                lines.append(
                    f"arm goal #{goal_n}: L {wrist_mm[0]:5.1f} mm / {wrist_deg[0]:4.1f} deg   "
                    f"R {wrist_mm[1]:5.1f} mm / {wrist_deg[1]:4.1f} deg"
                )
                if bool(arm.needs_legs[0]):
                    lines.append(f"crouch goal (height offset {float(arm.z_offset[0]):+.2f} m)")
            elif ARMS and not seg.arms_active:
                lines.append("arms: rest pose")

            for i, line in enumerate(lines):
                y = 28 + 26 * i
                cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            writer.append_data(frame)

    writer.close()
    trace_path = OUT[:-4] + ".trace.npz"
    np.savez(trace_path, **{k: np.array(v) for k, v in trace.items()})
    print(f"[evals] wrote {OUT} ({total_s:.1f} s, falls={falls}) and {trace_path}")
    env.close()

    if shutil.which("ffmpeg"):
        small = OUT[:-4] + "_small.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", OUT, "-vf", "scale=960:-2", "-crf", "28", small],
            check=False,
        )
        print(f"[evals] wrote {small}")


if __name__ == "__main__":
    main()
