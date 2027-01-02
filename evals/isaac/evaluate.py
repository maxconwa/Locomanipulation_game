"""Unified PhysX evaluation suite (Isaac Lab 3.1+, always PhysX).

Runs any combination of:
  - video         : 4-phase evaluation video (gantry, 8-way+turns+random, arms still, walk+arms replay)
  - gantry        : 5-scenario gantry release stress test (falls, GOLEM e-stops, post-release balance)
  - legs_home     : lower-body velocity command-following error with arms held at home
  - arms_still    : upper-body EE error with legs standing still (or pinned for ArmsOnly)
  - walk_and_arms : simultaneously measures arm EE error with legs walking AND lower-body error with arms moving
  - push          : escalating random-direction push test (10 N steps, 4098 envs, finds max force >= 95% survival)

Usage:
    python -m evals.isaac.evaluate --checkpoint <run>/checkpoints/agent_<N>.pt [--video]
    python -m evals.isaac.evaluate --legs <legs_ckpt> --arms <arms_ckpt> [--only gantry,legs_home,arms_still,walk_and_arms]
    python -m evals.isaac.evaluate --checkpoint <arms_only_ckpt>   # runs arms_still (pinned)
    python -m evals.isaac.evaluate --checkpoint <legs_only_ckpt>   # runs gantry + legs_home
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "skrl")]
import launch  # noqa: E402
from evals.isaac import gantry_stress as GS  # noqa: E402
from evals.isaac import metrics as M  # noqa: E402
from evals.isaac.orders import orders_for  # noqa: E402

ALL_SUITES = ("gantry", "legs_home", "arms_still", "walk_and_arms", "push")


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


def _body_vel(d) -> np.ndarray:
    """Measured body-frame (vx, vy, wz) from lab.view.data(robot), shape (N, 3)."""
    q = d.root_quat_w
    yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    vw = d.root_lin_vel_w
    vx = cy * vw[:, 0] + sy * vw[:, 1]
    vy = -sy * vw[:, 0] + cy * vw[:, 1]
    wz = d.root_ang_vel_w[:, 2]
    return torch.stack([vx, vy, wz], dim=1).cpu().numpy()


def _run_legs_arms_home(base, runner, *, num_segments: int, segment_s: float, seed: int, hold_zero: bool = True) -> dict:
    """Measure lower-body command-following error with arms held at home/rest: by plain zero targets, or (hold_zero False) by the arms'
    own controller without the learned correction, as GOLEM holds them."""
    from locomanipulation_game.lab.view import data as lab_data

    torch.manual_seed(seed)
    robot = base.scene["robot"]
    vel = base.command_manager.get_term("base_velocity")
    orders = orders_for(vel)
    arm = base.command_manager.get_term("arm_targets")
    arm_action = base.action_manager.get_term("arm_pos")
    prepose_cfg = base.event_manager.get_term_cfg("prepose")

    orig_prepose_prob = prepose_cfg.params["prob"]
    orig_arm_prob = arm.cfg.arm_goal_prob
    orig_hold_zero = arm_action.cfg.hold_zero

    prepose_cfg.params["prob"] = 0.0
    arm.cfg.arm_goal_prob = 0.0
    arm_action.cfg.hold_zero = hold_zero

    dt = float(base.step_dt)
    seg_steps = int(round(segment_s / dt))
    tracker = M.LowerBodyTracker(num_envs=base.num_envs, dt=dt, stride_s=float(base.cfg.gait_period))
    ids = torch.arange(base.num_envs, dtype=torch.long, device=base.device)
    agent0 = base.possible_agents[0]

    try:
        from evals.isaac import env as E

        with torch.inference_mode():
            obs, _ = base.reset()
            states = base.state()
            runner.agent.reset_rnn(torch.ones(base.num_envs, dtype=torch.bool, device=base.device))
            for _ in range(num_segments):
                orders.draw(ids)
                vel.time_left[:] = 1.0e6
                tracker.new_segment()
                obs, states = E.refresh_obs(base)
                for _ in range(seg_steps):
                    orders.keep()
                    arm.time_left[:] = 1.0e6
                    cmd = vel.command[:, :3].cpu().numpy()
                    outputs_ = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
                    actions = {a: outputs_[-1][a].get("mean_actions", outputs_[0][a]) for a in base.possible_agents}
                    actions["arms"] = torch.zeros_like(actions["arms"])

                    obs, _, terminated, truncated, _ = base.step(actions)
                    states = base.state()
                    done = terminated[agent0] | truncated[agent0]
                    runner.agent.reset_rnn(done)

                    tracker.step(
                        cmd_b=cmd,
                        meas_vel_b=_body_vel(lab_data(robot)),
                        fell=terminated[agent0].cpu().numpy(),
                        estop=base.golem_tripped.cpu().numpy(),
                        estop_legs=base.golem_tripped_by["legs"].cpu().numpy(),
                        estop_arms=base.golem_tripped_by["arms"].cpu().numpy(),
                        reset_mask=done.cpu().numpy(),
                    )
    finally:
        prepose_cfg.params["prob"] = orig_prepose_prob
        arm.cfg.arm_goal_prob = orig_arm_prob
        arm_action.cfg.hold_zero = orig_hold_zero

    return tracker.summary()


def _run_arms_phase(
    base,
    runner,
    *,
    walking: bool,
    has_legs: bool,
    num_goals: int,
    goal_s: float,
    level: int | None,
    seed: int,
) -> dict:
    """Measure arm EE errors with legs either still (`walking=False`) or walking (`walking=True`).

    When `walking=True`, also tracks lower-body command-following error simultaneously and returns
    {"arms": ..., "legs": ...}. When `walking=False`, returns the arms summary dict directly.
    """
    from locomanipulation_game.assets.h1_2 import STANCE_PELVIS_HEIGHT
    from locomanipulation_game.lab.view import data as lab_data
    from locomanipulation_game.tasks.locomanip_marl.terrain import ground_height
    from evals.isaac import env as E

    torch.manual_seed(seed)
    robot = base.scene["robot"]
    vel = base.command_manager.get_term("base_velocity")
    orders = orders_for(vel)
    arm = base.command_manager.get_term("arm_targets")
    arm_action = base.action_manager.get_term("arm_pos")
    prepose_cfg = base.event_manager.get_term_cfg("prepose")

    orig_prepose_prob = prepose_cfg.params["prob"]
    orig_arm_prob = arm.cfg.arm_goal_prob
    orig_rest_prob = arm.cfg.rest_goal_prob
    orig_level = arm.level
    orig_hold_zero = arm_action.cfg.hold_zero
    orig_rel_stand = vel.cfg.rel_standing_envs
    orig_stop_prob = vel.cfg.stop_after_walk_prob

    prepose_cfg.params["prob"] = 0.0
    arm.cfg.arm_goal_prob = 1.0
    arm.cfg.rest_goal_prob = 0.0
    if not has_legs:
        arm.level = 1
    elif level is not None:
        arm.level = min(max(int(level), 1), arm.cfg.curriculum_levels)
    arm_action.cfg.hold_zero = False
    if walking:
        vel.cfg.rel_standing_envs = 0.0  # ensure every goal occurs while actively walking/turning
        vel.cfg.stop_after_walk_prob = 0.0

    dt = float(base.step_dt)
    goal_steps = int(round(goal_s / dt))
    pre_walk_steps = int(round(1.0 / dt)) if walking else 0
    arm_tracker = M.ArmGoalTracker(num_envs=base.num_envs, dt=dt, stance_height=STANCE_PELVIS_HEIGHT)
    # pre_walk_steps already settles the 0.5 s command low-pass before goal_steps starts; settle_s=0 fills the clean stride window
    legs_tracker = (
        M.LowerBodyTracker(num_envs=base.num_envs, dt=dt, stride_s=float(base.cfg.gait_period), settle_s=0.0)
        if walking
        else None
    )
    ids = torch.arange(base.num_envs, dtype=torch.long, device=base.device)
    agent0 = base.possible_agents[0]
    early = {"pre_walk_falls": 0, "pre_walk_estops": 0}  # in the second of walking before a goal, which the trackers don't see

    try:
        with torch.inference_mode():
            obs, _ = base.reset()
            states = base.state()
            runner.agent.reset_rnn(torch.ones(base.num_envs, dtype=torch.bool, device=base.device))

            for _ in range(num_goals):
                fell_early, tripped_early = (torch.zeros(base.num_envs, dtype=torch.bool, device=base.device) for _ in range(2))
                if walking:
                    orders.draw(ids)
                    vel.time_left[:] = 1.0e6
                    vel.is_standing_env[:] = False
                    obs, states = E.refresh_obs(base)
                    # Let walking command ramp through the 0.5 s low-pass before sampling the arm goal
                    for _ in range(pre_walk_steps):
                        orders.keep()
                        arm.time_left[:] = 1.0e6
                        outputs_ = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
                        actions = {a: outputs_[-1][a].get("mean_actions", outputs_[0][a]) for a in base.possible_agents}
                        obs, _, terminated, truncated, _ = base.step(actions)
                        states = base.state()
                        fell_early |= terminated[agent0]
                        tripped_early |= base.golem_tripped
                        runner.agent.reset_rnn(terminated[agent0] | truncated[agent0])
                    early["pre_walk_falls"] += int(fell_early.sum())
                    early["pre_walk_estops"] += int(tripped_early.sum())
                else:
                    orders.stand(ids)
                    vel.time_left[:] = 1.0e6

                E.resample_arm_goals_collision_free(base, ids)
                arm.time_left[:] = 1.0e6
                obs, states = E.refresh_obs(base)
                if legs_tracker is not None:
                    legs_tracker.new_segment()
                arm_tracker.start_goals(
                    active=(arm.arm_mode & ~arm.rest_goal).cpu().numpy(),
                    needs_legs=arm.needs_legs.cpu().numpy(),
                    z_offset_m=arm.z_offset.cpu().numpy(),
                )

                for _ in range(goal_steps):
                    vel.time_left[:] = 1.0e6
                    if walking:
                        orders.keep()
                    else:
                        orders.stand(ids)
                    arm.time_left[:] = 1.0e6

                    cmd = vel.command[:, :3].cpu().numpy()
                    outputs_ = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
                    actions = {a: outputs_[-1][a].get("mean_actions", outputs_[0][a]) for a in base.possible_agents}
                    if not has_legs:
                        actions["legs"] = torch.zeros_like(actions["legs"])

                    obs, _, terminated, truncated, _ = base.step(actions)
                    states = base.state()
                    done = terminated[agent0] | truncated[agent0]
                    runner.agent.reset_rnn(done)

                    d = lab_data(robot)
                    pe, re_ = arm.errors()
                    pz = (d.root_pos_w[:, 2] - ground_height(base)).cpu().numpy()
                    fell_np = terminated[agent0].cpu().numpy()
                    estop_np = base.golem_tripped.cpu().numpy()

                    arm_tracker.step(
                        pos_err_m=pe.cpu().numpy(),
                        rot_err_rad=re_.cpu().numpy(),
                        pelvis_z_m=pz,
                        fell=fell_np,
                        estop=estop_np,
                        estop_arms=base.golem_tripped_by["arms"].cpu().numpy(),
                        estop_legs=base.golem_tripped_by["legs"].cpu().numpy(),
                    )
                    if legs_tracker is not None:
                        legs_tracker.step(
                            cmd_b=cmd,
                            meas_vel_b=_body_vel(d),
                            fell=fell_np,
                            estop=estop_np,
                            estop_legs=base.golem_tripped_by["legs"].cpu().numpy(),
                            estop_arms=base.golem_tripped_by["arms"].cpu().numpy(),
                            reset_mask=done.cpu().numpy(),
                        )
                arm_tracker.finish_goals()
    finally:
        prepose_cfg.params["prob"] = orig_prepose_prob
        arm.cfg.arm_goal_prob = orig_arm_prob
        arm.cfg.rest_goal_prob = orig_rest_prob
        arm.level = orig_level
        arm_action.cfg.hold_zero = orig_hold_zero
        vel.cfg.rel_standing_envs = orig_rel_stand
        vel.cfg.stop_after_walk_prob = orig_stop_prob

    if walking:
        return {"arms": {**arm_tracker.summary(), **early}, "legs": legs_tracker.summary()}
    return arm_tracker.summary()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="Run checkpoint (auto-detects coupled / LegsOnly / ArmsOnly).")
    parser.add_argument("--legs", help="Lower-body checkpoint.")
    parser.add_argument("--arms", help="Upper-body checkpoint, or 'same' to reuse --legs.")
    parser.add_argument("--only", default=",".join(ALL_SUITES), help=f"Comma list from: {', '.join(ALL_SUITES)}.")
    parser.add_argument("--video", action="store_true", help="Run the 4-phase PhysX video first into <out>/video.mp4.")
    parser.add_argument("--reward_share", type=_parse_reward_share, default=None, help="Pin lambdas: 'v' or 'legs/arms'.")
    parser.add_argument("--num_envs", type=int, default=64, help="Parallel PhysX envs per tracking/gantry suite.")
    parser.add_argument("--push_envs", type=int, default=4098, help="Parallel PhysX envs for the push sweep.")
    parser.add_argument("--push_step_n", type=float, default=10.0, help="Force jump per level (N) in the push sweep.")
    parser.add_argument("--push_survival", type=float, default=0.95, help="Survival threshold for max push force.")
    parser.add_argument("--push_mode", choices=("standing", "walking"), default="standing")
    parser.add_argument("--segments", type=int, default=6, help="Velocity segments per env for legs_home.")
    parser.add_argument("--segment_s", type=float, default=5.0, help="Duration (s) per velocity segment in legs_home.")
    parser.add_argument("--goals", type=int, default=8, help="Arm goals per env for arms_still and walk_and_arms.")
    parser.add_argument("--goal_s", type=float, default=4.0, help="Duration (s) per arm goal.")
    parser.add_argument("--level", type=int, default=None, help="Arm goal curriculum level (1..10; default: checkpoint's trained level).")
    parser.add_argument("--golem_margin", type=float, default=0.95, help="Fraction of GOLEM vel/torque e-stop (default: 0.95).")
    parser.add_argument("--with_dr", action="store_true", help="Keep training payload/wrist-push/mass/gain DR (default: nominal hardware).")
    parser.add_argument("--pool_size", type=int, default=10000, help="Arm goal pool size when arm suites run (64 when unused).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None, help="Output folder (default: logs/evals/<run>/physx/eval_<step>).")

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

    wanted = [s.strip() for s in args_cli.only.split(",") if s.strip()]
    unknown = [s for s in wanted if s not in ALL_SUITES]
    if unknown:
        parser.error(f"unknown suites in --only: {unknown} (valid: {ALL_SUITES})")

    LEGS = args_cli.legs is not None
    ARMS = args_cli.arms is not None
    legs_ckpt = os.path.abspath(args_cli.legs) if LEGS else None
    arms_ckpt = (legs_ckpt if args_cli.arms == "same" else os.path.abspath(args_cli.arms)) if ARMS else None
    main_ckpt = legs_ckpt or arms_ckpt

    # Restrict requested suites to what the provided agents support
    applicable = []
    for s in wanted:
        if s in ("gantry", "legs_home", "push") and not LEGS:
            continue
        if s == "arms_still" and not ARMS:
            continue
        if s == "walk_and_arms" and not (LEGS and ARMS):
            continue
        applicable.append(s)

    run_dir_path = _run_dir_of(main_ckpt)
    out_dir = Path(args_cli.out) if args_cli.out else (
        Path(ROOT) / "logs" / "evals" / run_dir_path.name / "physx" / f"eval_{_step_of(main_ckpt)}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    t_total_start = time.perf_counter()
    timings_s: dict[str, float] = {}

    # 0. Optional video first (runs as a clean subprocess so rendering & 1-env viewer stay isolated)
    if args_cli.video:
        t0 = time.perf_counter()
        cmd = [sys.executable, "-m", "evals.isaac.get_video", "--engine", "physx", "--seed", str(args_cli.seed),
               "--out", str(out_dir / "video.mp4")]
        if LEGS:
            cmd += ["--legs", legs_ckpt]
        if ARMS:
            cmd += ["--arms", "same" if arms_ckpt == legs_ckpt else arms_ckpt]
        if args_cli.reward_share is not None:
            rs = args_cli.reward_share
            cmd += ["--reward_share", f"{rs['legs']:g}/{rs['arms']:g}"]
        print(f"[eval] running video first: {' '.join(cmd)}", flush=True)
        rc = subprocess.call(cmd, cwd=ROOT)
        if rc != 0:
            raise SystemExit(f"[eval] video generation failed with exit code {rc}")
        timings_s["video"] = round(time.perf_counter() - t0, 2)

    # Separate push sweep (runs in its own 4098-env PhysX process so tracking suites stay fast at --num_envs)
    run_push = "push" in applicable
    in_proc = [s for s in applicable if s != "push"]
    push_result: dict | None = None
    if run_push:
        t0 = time.perf_counter()
        push_dir = out_dir / "push"
        cmd = [
            sys.executable, "-m", "evals.isaac.push_test", "--engine", "physx",
            "--checkpoint", legs_ckpt,
            "--num_envs", str(args_cli.push_envs),
            "--force_step", str(args_cli.push_step_n),
            "--min_survival", str(args_cli.push_survival),
            "--mode", args_cli.push_mode,
            "--golem_margin", str(args_cli.golem_margin),
            "--seed", str(args_cli.seed),
            "--out", str(push_dir),
        ]
        if args_cli.with_dr:
            cmd += ["--with_dr"]
        if ARMS:
            cmd += ["--arms", "same" if arms_ckpt == legs_ckpt else arms_ckpt]
        print(f"\n=== Push Recovery Sweep ({args_cli.push_envs} envs, +{args_cli.push_step_n:g} N) ===", flush=True)
        rc = subprocess.call(cmd, cwd=ROOT)
        if rc != 0:
            raise SystemExit(f"[eval] push test failed with exit code {rc}")
        push_report = json.loads((push_dir / "push_test.json").read_text())
        push_result = push_report.get("push_test")
        timings_s["push"] = round(time.perf_counter() - t0, 2)

    if not in_proc:
        if push_result is not None:
            from evals.isaac import env as E

            timings_s["total"] = round(time.perf_counter() - t_total_start, 2)
            report = {
                "meta": {
                    "task": E.coupled_task(main_ckpt) if (LEGS and ARMS) else (_recorded_task(main_ckpt) or "?"),
                    "engine": args_cli.engine,
                    "arms_start_radps2": push_report["meta"]["arms_start_radps2"],
                    "seed": args_cli.seed,
                    "legs_checkpoint": legs_ckpt,
                    "arms_checkpoint": arms_ckpt,
                    "suites": applicable,
                    "wall_clock_s": timings_s,
                },
                "push_test": push_result,
            }
            (out_dir / "report.json").write_text(json.dumps(report, indent=2))
            (out_dir / "report.md").write_text(M.format_markdown(report))
        else:
            print("[eval] no quantitative suites applicable for the selected checkpoint/flags.")
        return

    import gymnasium as gym
    import locomanipulation_game.tasks  # noqa: F401
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner
    from locomanipulation_game.tasks.locomanip_marl.run_files import (
        evaluation_cfgs,
        replay_run,
        state_checkpoint_for,
    )
    from evals.isaac import env as E

    task = E.coupled_task(main_ckpt) if (LEGS and ARMS) else (None if LEGS else E.PINNED_TASK)
    checkpoint, run_dir, task, _ = replay_run(main_ckpt, task, hydra_args)
    if LEGS and ARMS:
        E.check_runs_compatible(run_dir, _run_dir_of(arms_ckpt))

    @launch.task_config(task, "skrl_mappo_cfg_entry_point", args_cli)
    def _run(env_cfg, agent_cfg: dict):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.sim.device = args_cli.device
        env_cfg.seed = args_cli.seed
        evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run_dir)
        needs_arm_pool = ("arms_still" in in_proc) or ("walk_and_arms" in in_proc)
        E.configure_eval_env(
            env_cfg,
            golem_margin=args_cli.golem_margin,
            with_dr=args_cli.with_dr,
            pool_size=(args_cli.pool_size if needs_arm_pool else 64),
        )
        E.pin_reward_share(env_cfg, args_cli.reward_share)
        if LEGS and ARMS:
            env_cfg.state_checkpoint_path = E.merged_state(
                env_cfg.state_checkpoint_path, state_checkpoint_for(arms_ckpt), "arms", str(out_dir)
            )
        if LEGS and not ARMS:
            env_cfg.actions.arm_pos.hold_zero = True
        env_cfg.episode_length_s = 120.0
        env_cfg.episode_length_range_s = None

        env = SkrlVecEnvWrapper(gym.make(task, cfg=env_cfg))
        base = env.unwrapped
        runner = MarlRunner(env, agent_cfg)
        if LEGS:
            E.check_agent_fits(base, "legs", run_dir, legs_ckpt)
            E.load_agent(runner, legs_ckpt, "legs")
        if ARMS:
            E.check_agent_fits(base, "arms", _run_dir_of(arms_ckpt), arms_ckpt)
            E.load_agent(runner, arms_ckpt, "arms")
        runner.agent.enable_training_mode(False, apply_to_models=True)

        arm_term = base.command_manager.get_term("arm_targets")
        eff_level = (
            1
            if not LEGS
            else (min(max(int(args_cli.level), 1), arm_term.cfg.curriculum_levels) if args_cli.level is not None else int(arm_term.level))
        )
        report: dict = {
            "meta": {
                "task": task,
                "engine": args_cli.engine,
                "arms_start_radps2": E.arms_start(base),
                "seed": args_cli.seed,
                "num_envs": args_cli.num_envs,
                "golem_margin": args_cli.golem_margin,
                "with_dr": args_cli.with_dr,
                "arm_eval_level": eff_level if ARMS else None,
                "legs_checkpoint": legs_ckpt,
                "arms_checkpoint": arms_ckpt,
                "reward_share": args_cli.reward_share,
                "suites": applicable,
                **E.settings_asked(base, hydra_args),
            }
        }
        orders = orders_for(base.command_manager.get_term("base_velocity"))
        if orders.places:
            report["meta"]["orders"] = orders.note

        if "gantry" in in_proc:
            print("\n=== [1/4] Gantry Release Stress Test ===", flush=True)
            t0 = time.perf_counter()
            report["gantry_stress"] = GS.run_gantry_stress(base, runner, has_arms=ARMS, seed=args_cli.seed)
            timings_s["gantry"] = round(time.perf_counter() - t0, 2)

        if "legs_home" in in_proc:
            print("\n=== [2/4] Lower-Body Command Following (Arms at Home) ===", flush=True)
            t0 = time.perf_counter()
            report["legs_arms_home"] = _run_legs_arms_home(
                base, runner, num_segments=args_cli.segments, segment_s=args_cli.segment_s, seed=args_cli.seed + 1000
            )
            timings_s["legs_home"] = round(time.perf_counter() - t0, 2)

        if "arms_still" in in_proc:
            print("\n=== [3/4] Arm Tracking (Legs Still) ===", flush=True)
            t0 = time.perf_counter()
            report["arms_legs_still"] = _run_arms_phase(
                base,
                runner,
                walking=False,
                has_legs=LEGS,
                num_goals=args_cli.goals,
                goal_s=args_cli.goal_s,
                level=args_cli.level,
                seed=args_cli.seed + 2000,
            )
            timings_s["arms_still"] = round(time.perf_counter() - t0, 2)

        if "walk_and_arms" in in_proc:
            print("\n=== [4/4] Coupled Walking + Arms Moving ===", flush=True)
            t0 = time.perf_counter()
            report["walk_and_arms"] = _run_arms_phase(
                base,
                runner,
                walking=True,
                has_legs=True,
                num_goals=args_cli.goals,
                goal_s=args_cli.goal_s,
                level=args_cli.level,
                seed=args_cli.seed + 3000,
            )
            timings_s["walk_and_arms"] = round(time.perf_counter() - t0, 2)

        if push_result is not None:
            report["push_test"] = push_result

        timings_s["total"] = round(time.perf_counter() - t_total_start, 2)
        report["meta"]["wall_clock_s"] = timings_s
        (out_dir / "report.json").write_text(json.dumps(report, indent=2))
        md = M.format_markdown(report)
        (out_dir / "report.md").write_text(md)
        print("\n" + md)
        print(f"[eval] total wall-clock time: {timings_s['total']:.1f} s | saved {out_dir / 'report.json'} and {out_dir / 'report.md'}")
        env.close()

    _run()


if __name__ == "__main__":
    main()
