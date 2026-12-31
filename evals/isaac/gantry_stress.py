"""PhysX gantry release stress test (Isaac Lab 3.1+, always PhysX).

Stress-tests the gantry lower-and-release / pre-pose engage sequence across 5 scenarios in parallel:
  1. nominal_lower_release   — hung 8 cm, lowered onto feet, settled, released (clean upright start)
  2. perturbed_lower_release — hung 0-8 cm, lowered & released with full pre-pose joint error/tilt/sway + DR
  3. partial_engage          — feet loaded on ground with hoist carrying 20-90% weight + sag/tilt + DR, then released
  4. immediate_release       — sudden release (0-0.5 s) from sagged/tilted pre-pose under full DR
  5. post_release_stand      — 30 s sustained stand after partial engage + full DR (catches delayed sway/ringing)

Usage:
    python -m evals.isaac.gantry_stress --checkpoint <run>/checkpoints/agent_<N>.pt [--num_envs 32]
"""

from __future__ import annotations

import argparse
import json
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


def scenario_specs(base_prepose_params: dict) -> list[tuple[str, float, dict]]:
    """Return list of (scenario_name, duration_s, prepose_params_override)."""
    zero_joints = {k: (0.0, 0.0) for k in base_prepose_params["joint_ranges"]}
    clean = dict(
        base_prepose_params,
        prob=1.0,
        hung_prob=1.0,
        partial_prob=0.0,
        lift_range=(0.08, 0.08),
        release_now_prob=0.0,
        lower_prob=1.0,
        lower_start_range=(0.5, 0.5),
        lower_duration_range=(2.0, 2.0),
        lower_slack_range=(0.12, 0.12),
        settle_range=(1.0, 1.0),
        release_duration_range=(1.0, 1.0),
        sag_prob=0.0,
        fast_vel_prob=0.0,
        pitch_range=(0.0, 0.0),
        roll_range=(0.0, 0.0),
        joint_ranges=zero_joints,
    )
    perturbed_lower = dict(
        base_prepose_params,
        prob=1.0,
        hung_prob=1.0,
        partial_prob=0.0,
        lower_prob=1.0,
        release_now_prob=0.0,
    )
    partial_engage = dict(
        base_prepose_params,
        prob=1.0,
        hung_prob=0.0,
        partial_prob=1.0,
        release_now_prob=0.0,
        keep_range=(1.0, 3.0),
        release_duration_range=(0.5, 1.5),
    )
    immediate_release = dict(
        base_prepose_params,
        prob=1.0,
        hung_prob=0.5,
        partial_prob=0.5,
        lift_range=(0.0, 0.04),
        lower_prob=0.0,
        release_now_prob=1.0,
        release_duration_range=(0.0, 0.5),
    )
    post_release_stand = dict(
        base_prepose_params,
        prob=1.0,
        hung_prob=0.0,
        partial_prob=1.0,
        release_now_prob=0.0,
        keep_range=(1.0, 2.0),
        release_duration_range=(0.5, 1.0),
    )
    return [
        ("nominal_lower_release", 12.0, clean),
        ("perturbed_lower_release", 14.0, perturbed_lower),
        ("partial_engage", 12.0, partial_engage),
        ("immediate_release", 10.0, immediate_release),
        ("post_release_stand", 30.0, post_release_stand),
    ]


def run_gantry_stress(
    base,
    runner,
    *,
    has_arms: bool,
    seed: int = 42,
    scenarios: list[str] | None = None,
) -> dict:
    """Run all gantry release stress scenarios on an already-built PhysX env and return summary dict."""
    from locomanipulation_game.assets.h1_2 import FOOT_LINK_NAMES, STANCE_PELVIS_HEIGHT
    from locomanipulation_game.lab.math import euler_xyz_from_quat
    from locomanipulation_game.lab.view import data as lab_data
    from locomanipulation_game.tasks.locomanip_marl.terrain import ground_height

    robot = base.scene["robot"]
    vel = base.command_manager.get_term("base_velocity")
    arm = base.command_manager.get_term("arm_targets")
    sensor = base.scene["contact_forces"]
    foot_ids = sensor.find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]

    prepose_cfg = base.event_manager.get_term_cfg("prepose")
    orig_prepose = dict(prepose_cfg.params)
    orig_arm_prob = arm.cfg.arm_goal_prob
    orig_wait = arm.cfg.wait_for_release

    specs = scenario_specs(orig_prepose)
    if scenarios is not None:
        wanted = set(scenarios)
        specs = [s for s in specs if s[0] in wanted]

    dt = float(base.step_dt)
    results: dict[str, dict] = {}
    agent0 = base.possible_agents[0]

    try:
        for idx, (name, dur_s, prepose_params) in enumerate(specs):
            torch.manual_seed(seed + 100 * idx)
            prepose_cfg.params = prepose_params
            arm.cfg.arm_goal_prob = 0.0
            arm.cfg.wait_for_release = False

            tracker = M.GantryStressTracker(
                num_envs=base.num_envs,
                dt=dt,
                stance_height=STANCE_PELVIS_HEIGHT,
            )
            steps = int(round(dur_s / dt))
            with torch.inference_mode():
                obs, _ = base.reset()
                states = base.state()
                runner.agent.reset_rnn(torch.ones(base.num_envs, dtype=torch.bool, device=base.device))
                for _ in range(steps):
                    vel.vel_command_b[:] = 0.0
                    vel.time_left[:] = 1.0e6
                    vel.is_standing_env[:] = True
                    arm.time_left[:] = 1.0e6

                    share = base.support_share().cpu().numpy()
                    outputs_ = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
                    actions = {a: outputs_[-1][a].get("mean_actions", outputs_[0][a]) for a in base.possible_agents}
                    if not has_arms:
                        actions["arms"] = torch.zeros_like(actions["arms"])

                    obs, _, terminated, truncated, _ = base.step(actions)
                    states = base.state()
                    done = terminated[agent0] | truncated[agent0]
                    runner.agent.reset_rnn(done)

                    d = lab_data(robot)
                    roll, pitch, _ = euler_xyz_from_quat(d.root_quat_w)
                    pos_rel = d.root_pos_w - base.scene.env_origins
                    pos_rel = pos_rel.clone()
                    pos_rel[:, 2] = d.root_pos_w[:, 2] - ground_height(base)
                    foot_fz = lab_data(sensor).net_forces_w[:, foot_ids, 2].cpu().numpy()

                    tracker.step(
                        support_share=share,
                        pelvis_pos_rel=pos_rel.cpu().numpy(),
                        roll_rad=roll.cpu().numpy(),
                        pitch_rad=pitch.cpu().numpy(),
                        foot_force_z_n=foot_fz,
                        fell=terminated[agent0].cpu().numpy(),
                        estop=base.golem_tripped.cpu().numpy(),
                        estop_legs=base.golem_tripped_by["legs"].cpu().numpy(),
                        estop_arms=base.golem_tripped_by["arms"].cpu().numpy(),
                    )
            results[name] = tracker.summary()
            verdict = "PASS" if results[name]["passed"] else "FAIL"
            print(
                f"[gantry] {name:24s} -> {verdict} | falls {results[name]['falls']}/{base.num_envs} | "
                f"estop {100*results[name]['estop_rate']:.1f}% | pitch p95 {results[name]['pitch_p95_deg']:.2f} deg | "
                f"roll p95 {results[name]['roll_p95_deg']:.2f} deg",
                flush=True,
            )
    finally:
        prepose_cfg.params = orig_prepose
        arm.cfg.arm_goal_prob = orig_arm_prob
        arm.cfg.wait_for_release = orig_wait

    return {
        "passed": all(s["passed"] for s in results.values()) if results else False,
        "scenarios": results,
    }


def _run_dir_of(ckpt: str) -> Path:
    p = Path(ckpt).resolve()
    return p.parents[1] if p.parent.name == "checkpoints" else p.parent


def _step_of(ckpt: str) -> str:
    m = re.search(r"agent_(\d+)\.pt$", os.path.basename(ckpt))
    return m.group(1) if m else Path(ckpt).stem


def main() -> None:
    import launch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint to stress-test.")
    parser.add_argument("--arms", default=None, help="Optional separate arms checkpoint ('same' by default for coupled).")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenarios", default=None, help="Comma-separated subset of scenario names.")
    parser.add_argument("--out", default=None, help="Output directory (default: logs/evals/<run>/physx/gantry_<step>).")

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
        Path(ROOT) / "logs" / "evals" / Path(run_dir).name / "physx" / f"gantry_{_step_of(legs_ckpt)}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    @launch.task_config(task, "skrl_mappo_cfg_entry_point", args_cli)
    def _run(env_cfg, agent_cfg: dict):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.sim.device = args_cli.device
        env_cfg.seed = args_cli.seed
        evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run_dir)
        if has_arms:
            env_cfg.state_checkpoint_path = E.merged_state(
                env_cfg.state_checkpoint_path, state_checkpoint_for(arms_ckpt), "arms", str(out_dir)
            )
        else:
            env_cfg.actions.arm_pos.hold_zero = True
        env_cfg.episode_length_s = 120.0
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

        selected = args_cli.scenarios.split(",") if args_cli.scenarios else None
        gantry_res = run_gantry_stress(base, runner, has_arms=has_arms, seed=args_cli.seed, scenarios=selected)
        report = {
            "meta": {
                "task": task,
                "engine": args_cli.engine,
                "seed": args_cli.seed,
                "legs_checkpoint": legs_ckpt,
                "arms_checkpoint": arms_ckpt,
            },
            "gantry_stress": gantry_res,
        }
        (out_dir / "gantry_stress.json").write_text(json.dumps(report, indent=2))
        md = M.format_markdown(report)
        (out_dir / "gantry_stress.md").write_text(md)
        print("\n" + md)
        env.close()
        if not gantry_res["passed"]:
            sys.exit(1)

    _run()


if __name__ == "__main__":
    main()
