"""PhysX escalating random-direction push recovery test (Isaac Lab 3.1+, always PhysX).

Starts at a low push force (default 10 N) and increments in jumps of 10 N across `num_envs = 4098` parallel robots,
each pushed in an independent uniformly random horizontal direction, until survival drops below 95%.
Reports the maximum push force the robot survives with >= 95% survival rate (plus per-direction breakdown).

Usage:
    python -m evals.isaac.push_test --checkpoint <run>/checkpoints/agent_<N>.pt
    python -m evals.isaac.push_test --checkpoint <run>/checkpoints/agent_<N>.pt --num_envs 4098 --force_step 10 --min_survival 0.95
    python -m evals.isaac.push_test --checkpoint <run>/checkpoints/agent_<N>.pt --mode walking
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SKRL_DIR = os.path.join(ROOT, "scripts", "skrl")
if SKRL_DIR not in sys.path:
    sys.path.insert(0, SKRL_DIR)

from evals.isaac import metrics as M  # noqa: E402
from evals.isaac.orders import orders_for  # noqa: E402


def run_push_sweep(
    base,
    runner,
    *,
    has_arms: bool,
    start_force_n: float = 10.0,
    force_step_n: float = 10.0,
    max_force_n: float = 1000.0,
    min_survival: float = 0.95,
    push_s: float = 0.25,
    settle_s: float = 1.5,
    recover_s: float = 3.0,
    body_name: str = "pelvis",
    mode: str = "standing",
    seed: int = 42,
    stand: str = "zero",
) -> dict:
    """Ramp horizontal push force in `force_step_n` jumps until survival falls below `min_survival`. stand: what a waypoint
    policy sees when ordered to stand (orders.WaypointOrders.standing)."""
    from locomanipulation_game.assets.h1_2 import FOOT_LINK_NAMES
    from evals.isaac.agent_feedback import LIFTED_N, LIFTED_STEPS
    from locomanipulation_game.lab.math import euler_xyz_from_quat
    from locomanipulation_game.lab.robot import set_wrench
    from locomanipulation_game.lab.view import data as lab_data
    from evals.isaac import env as E

    robot = base.scene["robot"]
    vel = base.command_manager.get_term("base_velocity")
    orders = orders_for(vel)
    if orders.places:
        orders.standing = stand
    contacts = base.scene["contact_forces"]
    feet = contacts.find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]
    arm = base.command_manager.get_term("arm_targets")
    arm_action = base.action_manager.get_term("arm_pos")
    prepose_cfg = base.event_manager.get_term_cfg("prepose")
    wrist_cfg = getattr(base.cfg.events, "wrist_contact", None)
    body_ids = robot.find_bodies([body_name], preserve_order=True)[0]

    orig_prepose_prob = prepose_cfg.params["prob"]
    orig_arm_prob = arm.cfg.arm_goal_prob
    orig_hold_zero = arm_action.cfg.hold_zero
    orig_rel_stand = vel.cfg.rel_standing_envs
    orig_wrist_rate = wrist_cfg.params["rate_per_min"] if wrist_cfg is not None else None

    prepose_cfg.params["prob"] = 0.0
    arm.cfg.arm_goal_prob = 0.0
    arm_action.cfg.hold_zero = not has_arms
    if wrist_cfg is not None:
        wrist_cfg.params["rate_per_min"] = 0.0
    if mode == "walking":
        vel.cfg.rel_standing_envs = 0.0

    dt = float(base.step_dt)
    settle_steps = int(round(settle_s / dt))
    push_steps = max(1, int(round(push_s / dt)))
    recover_steps = int(round(recover_s / dt))
    ids = torch.arange(base.num_envs, dtype=torch.long, device=base.device)
    agent0 = base.possible_agents[0]
    zero_f = torch.zeros((base.num_envs, 1, 3), dtype=torch.float32, device=base.device)
    zero_t = torch.zeros((base.num_envs, 1, 3), dtype=torch.float32, device=base.device)

    levels: list[dict] = []
    force_n = float(start_force_n)
    level_idx = 0

    try:
        while force_n <= max_force_n + 1e-6:
            torch.manual_seed(seed + level_idx)
            rng = torch.Generator(device=base.device).manual_seed(seed + 10000 + level_idx)
            angles_w = torch.empty(base.num_envs, device=base.device).uniform_(-math.pi, math.pi, generator=rng)
            push_f = torch.zeros((base.num_envs, 1, 3), dtype=torch.float32, device=base.device)
            push_f[:, 0, 0] = force_n * torch.cos(angles_w)
            push_f[:, 0, 1] = force_n * torch.sin(angles_w)

            with torch.inference_mode():
                set_wrench(robot, zero_f, zero_t, body_ids, is_global=True)
                obs, _ = base.reset()
                states = base.state()
                runner.agent.reset_rnn(torch.ones(base.num_envs, dtype=torch.bool, device=base.device))

                if mode == "walking":
                    orders.draw(ids)
                    vel.is_standing_env[:] = False
                else:
                    orders.stand(ids)
                vel.time_left[:] = 1.0e6
                arm.time_left[:] = 1.0e6
                obs, states = E.refresh_obs(base)

                # 1. Settle before push (exclude envs that fall/auto-reset during settle so push tests settled robots)
                pre_fell = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
                for _ in range(settle_steps):
                    if mode == "standing":
                        orders.stand(ids)
                    else:
                        orders.keep()
                    vel.time_left[:] = 1.0e6
                    arm.time_left[:] = 1.0e6
                    outputs_ = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
                    actions = {a: outputs_[-1][a].get("mean_actions", outputs_[0][a]) for a in base.possible_agents}
                    if not has_arms:
                        actions["arms"] = torch.zeros_like(actions["arms"])
                    obs, _, terminated, truncated, _ = base.step(actions)
                    states = base.state()
                    done = terminated[agent0] | truncated[agent0]
                    pre_fell |= done
                    runner.agent.reset_rnn(done)
                    if mode == "standing" and done.any():
                        orders.stand(done.nonzero(as_tuple=True)[0])

                # Record pose & heading right at push onset
                d0 = lab_data(robot)
                _, _, yaw0 = euler_xyz_from_quat(d0.root_quat_w)
                rel_angles = (angles_w - yaw0).cpu().numpy()
                start_xy = (d0.root_pos_w - base.scene.env_origins)[:, :2].cpu().numpy()
                tracker = M.PushLevelTracker(
                    num_envs=base.num_envs,
                    force_n=force_n,
                    rel_angles_rad=rel_angles,
                    start_xy=start_xy,
                    valid_mask=(~pre_fell).cpu().numpy(),
                )

                off, stepped = torch.zeros(base.num_envs, 2, device=base.device), torch.zeros_like(pre_fell)
                fell = torch.zeros_like(pre_fell)

                # 2. Apply push for push_steps, then release and monitor for recover_steps
                for k in range(push_steps + recover_steps):
                    if k == 0:
                        set_wrench(robot, push_f, zero_t, body_ids, is_global=True)
                    elif k == push_steps:
                        set_wrench(robot, zero_f, zero_t, body_ids, is_global=True)

                    if mode == "standing":
                        orders.stand(ids)
                    else:
                        orders.keep()
                    vel.time_left[:] = 1.0e6
                    arm.time_left[:] = 1.0e6

                    outputs_ = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
                    actions = {a: outputs_[-1][a].get("mean_actions", outputs_[0][a]) for a in base.possible_agents}
                    if not has_arms:
                        actions["arms"] = torch.zeros_like(actions["arms"])
                    obs, _, terminated, truncated, _ = base.step(actions)
                    states = base.state()
                    runner.agent.reset_rnn(terminated[agent0] | truncated[agent0])

                    d = lab_data(robot)
                    roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
                    xy = (d.root_pos_w - base.scene.env_origins)[:, :2].cpu().numpy()
                    lifted = lab_data(contacts).net_forces_w_history[:, 0, feet, 2].abs() < LIFTED_N
                    off = torch.where(lifted, off + 1, torch.zeros_like(off))
                    fell |= terminated[agent0]
                    stepped |= (off >= LIFTED_STEPS).any(dim=1) & ~fell
                    tracker.step(
                        pelvis_xy=xy,
                        roll_rad=roll.cpu().numpy(),
                        pitch_rad=pitch.cpu().numpy(),
                        fell=terminated[agent0].cpu().numpy(),
                        estop=base.golem_tripped.cpu().numpy(),
                    )

                set_wrench(robot, zero_f, zero_t, body_ids, is_global=True)

            summary = tracker.summary(min_survival=min_survival)
            up = (~pre_fell & ~fell).cpu().numpy()
            away = 100.0 * np.hypot(*(xy - start_xy)[up].T)
            summary["survivors"] = {  # at the end of the recovery
                "stepped_rate": float(stepped.cpu().numpy()[up].mean()) if up.any() else None,
                "end_away_cm": [round(float(np.quantile(away, q)), 1) for q in (0.5, 0.95)] if up.any() else None}
            levels.append(summary)
            ds = summary["dir_survival"]
            pre_s = f" (pre-fall {summary['pre_push_falls']})" if summary["pre_push_falls"] else ""
            print(
                f"[push] {force_n:6.0f} N -> {'PASS' if summary['passed'] else 'FAIL'} | "
                f"survival {100*summary['survival_rate']:6.2f}% ({summary['falls']}/{summary['num_envs']} falls{pre_s}) | "
                f"estop {100*summary['estop_rate']:5.2f}% | "
                f"F/B/L/R {100*ds['forward']:.0f}/{100*ds['back']:.0f}/{100*ds['left']:.0f}/{100*ds['right']:.0f}%",
                flush=True,
            )
            if not summary["passed"]:
                break
            force_n += force_step_n
            level_idx += 1
    finally:
        set_wrench(robot, zero_f, zero_t, body_ids, is_global=True)
        prepose_cfg.params["prob"] = orig_prepose_prob
        arm.cfg.arm_goal_prob = orig_arm_prob
        arm_action.cfg.hold_zero = orig_hold_zero
        vel.cfg.rel_standing_envs = orig_rel_stand
        if wrist_cfg is not None:
            wrist_cfg.params["rate_per_min"] = orig_wrist_rate

    return M.summarize_push_sweep(
        levels,
        min_survival=min_survival,
        force_step_n=force_step_n,
        push_s=push_s,
        mode=mode,
    )


def _run_dir_of(ckpt: str) -> Path:
    p = Path(ckpt).resolve()
    return p.parents[1] if p.parent.name == "checkpoints" else p.parent


def _step_of(ckpt: str) -> str:
    m = re.search(r"agent_(\d+)\.pt$", os.path.basename(ckpt))
    return m.group(1) if m else Path(ckpt).stem


def main() -> None:
    import launch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint to push-test.")
    parser.add_argument("--arms", default=None, help="Optional separate arms checkpoint ('same' by default for coupled).")
    parser.add_argument("--num_envs", type=int, default=4098, help="Parallel PhysX envs pushed in random directions.")
    parser.add_argument("--start_force", type=float, default=10.0, help="Starting push force (N).")
    parser.add_argument("--force_step", type=float, default=10.0, help="Force increment per level (N).")
    parser.add_argument("--max_force", type=float, default=1000.0, help="Upper force cap (N).")
    parser.add_argument("--min_survival", type=float, default=0.95, help="Survival threshold (0.95 = 95%%).")
    parser.add_argument("--push_s", type=float, default=0.25, help="Duration of each push pulse (s).")
    parser.add_argument("--settle_s", type=float, default=1.5, help="Settle time before applying push (s).")
    parser.add_argument("--recover_s", type=float, default=3.0, help="Recovery observation window after push (s).")
    parser.add_argument("--body", default="pelvis", help="Link to push (default: pelvis).")
    parser.add_argument("--mode", choices=("standing", "walking"), default="standing")
    parser.add_argument("--stand", choices=("zero", "held", "leash", "noise"), default="zero",
                        help="What a waypoint policy sees when ordered to stand (orders.WaypointOrders.standing).")
    parser.add_argument("--golem_margin", type=float, default=0.95, help="Fraction of GOLEM vel/torque e-stop (default: 0.95).")
    parser.add_argument("--with_dr", action="store_true", help="Keep training payload/mass/gain DR during push test.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None, help="Output directory (default: logs/evals/<run>/physx/push_<step>).")

    args_cli, hydra_args = launch.start(parser, default_engine="physx")
    if args_cli.engine != "physx":
        raise SystemExit(f"PhysX evaluation requires --engine physx, got {args_cli.engine!r}")
    args_cli.headless = True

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

    legs_ckpt = os.path.abspath(args_cli.checkpoint)
    task_file = _run_dir_of(legs_ckpt) / "params" / "task.txt"
    rec_task = task_file.read_text().strip() if task_file.is_file() else None
    has_arms = args_cli.arms is not None or rec_task != "LocoManip-LegsOnly-v0"
    arms_ckpt = (legs_ckpt if args_cli.arms in (None, "same") else os.path.abspath(args_cli.arms)) if has_arms else None
    task = E.coupled_task(legs_ckpt) if has_arms else None

    checkpoint, run_dir, task, _ = replay_run(legs_ckpt, task, hydra_args)
    if has_arms:
        E.check_runs_compatible(run_dir, _run_dir_of(arms_ckpt))

    out_dir = Path(args_cli.out) if args_cli.out else (
        Path(ROOT) / "logs" / "evals" / Path(run_dir).name / "physx" / f"push_{_step_of(legs_ckpt)}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    @launch.task_config(task, "skrl_mappo_cfg_entry_point", args_cli)
    def _run(env_cfg, agent_cfg: dict):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.sim.device = args_cli.device
        env_cfg.seed = args_cli.seed
        evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run_dir)
        E.configure_eval_env(env_cfg, golem_margin=args_cli.golem_margin, with_dr=args_cli.with_dr, pool_size=64)
        if has_arms:
            env_cfg.state_checkpoint_path = E.merged_state(
                env_cfg.state_checkpoint_path, state_checkpoint_for(arms_ckpt), "arms", str(out_dir)
            )
        else:
            env_cfg.actions.arm_pos.hold_zero = True
        env_cfg.episode_length_s = 60.0
        env_cfg.episode_length_range_s = None

        env = SkrlVecEnvWrapper(gym.make(task, cfg=env_cfg))
        base = env.unwrapped
        runner = MarlRunner(env, agent_cfg)
        E.check_agent_fits(base, "legs", run_dir, legs_ckpt)
        E.load_agent(runner, legs_ckpt, "legs")
        if has_arms:
            E.check_agent_fits(base, "arms", _run_dir_of(arms_ckpt), arms_ckpt)
            E.load_agent(runner, arms_ckpt, "arms")
        runner.agent.enable_training_mode(False, apply_to_models=True)

        push_res = run_push_sweep(
            base,
            runner,
            has_arms=has_arms,
            start_force_n=args_cli.start_force,
            force_step_n=args_cli.force_step,
            max_force_n=args_cli.max_force,
            min_survival=args_cli.min_survival,
            push_s=args_cli.push_s,
            settle_s=args_cli.settle_s,
            recover_s=args_cli.recover_s,
            body_name=args_cli.body,
            mode=args_cli.mode,
            seed=args_cli.seed,
            stand=args_cli.stand,
        )
        report = {
            "meta": {
                "task": task,
                "engine": args_cli.engine,
                "arms_start_radps2": E.arms_start(base),
                "seed": args_cli.seed,
                "num_envs": args_cli.num_envs,
                "golem_margin": args_cli.golem_margin,
                "with_dr": args_cli.with_dr,
                "legs_checkpoint": legs_ckpt,
                "arms_checkpoint": arms_ckpt,
                **E.settings_asked(base, hydra_args),
            },
            "push_test": push_res,
        }
        orders = orders_for(base.command_manager.get_term("base_velocity"))
        if orders.places:
            report["meta"]["orders"] = f"{orders.note}; ordered to stand: {args_cli.stand}"
        (out_dir / "push_test.json").write_text(json.dumps(report, indent=2))
        md = M.format_markdown(report)
        (out_dir / "push_test.md").write_text(md)
        print("\n" + md)
        print(f"[push] max survivable force (>= {100*args_cli.min_survival:.0f}%): {push_res['max_survivable_force_n']:.0f} N")
        env.close()

    _run()


if __name__ == "__main__":
    main()
