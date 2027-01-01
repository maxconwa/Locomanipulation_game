"""The deploy gate's stress part, in PhysX: one policy on a harder robot than it will meet, and how often it falls.

    python -m evals.deploy.stress_physx --checkpoint <run>/checkpoints/agent_<N>.pt --condition hw --out <dir> [env.…=… overrides]

One condition per call (the env is built for it), every part of it on --num_envs robots at once:
  nominal    the robot as modelled: no payload, wrist pushes, mass or gain errors
  hw         the hardware's errors together: the motors at 0.85 of their strength (the wrist rolls, which the simulator drives itself, at
             full), the joint targets 20 ms late, payloads, wrist pushes, and mass and gain errors as in training
  late_imu   nominal, with the torso's orientation read 24-33 ms late, as in the real robot's recordings
Always the same simulated robot, whatever the run trained on: everything in ROBOT_FIELDS is the code's own default, not the run's; no stalls
of the controller's computer; one action delay per robot and episode. What the built env really has is written as "robot" (gate.py compares
it with gate.yaml). Friction, hip-roll drive, encoder offsets, IMU errors, orders and hand goals are drawn from the same distributions with
the same seed, but not the same draws for every policy: a fall, or another task, moves on the random numbers.

Parts:
  engage     evals.isaac.gantry_stress: partial_engage is how the robot is engaged, its feet on the ground and the gantry carrying a part of
             its weight; perturbed_lower_release hangs up to 8 cm in the air, is lowered and let go
  stand      engaged as in partial_engage, then 180 s with the order to stand: falls, e-stops, lean, sway and how far it went
  small60    engaged the same way, 60 s of standing, then a very small walking order that grows (0.04 to 0.3 m/s ahead), 20 s
  moves      drawn walking orders, the arms held at rest by their controller. A pose policy's orders end at its task's 0.5 m/s and 0.8 rad/s,
             so about a fifth of its walks are slower than a velocity policy's
  hands_standing, hands_walking   hand goals reachable while standing upright (level 1), 4 s each: the error at the goal's end
  short_moves  orders of 0.1 to 0.5 m or 0.2 to 0.7 rad, then a stand; a pose policy gets them as places in the world
  pushes     (only if asked for) a push of 0.25 s at the pelvis of a standing robot, from any side, by the force
A pose policy gets velocities as GOLEM gives them (evals/isaac/orders.py): a constant way left, zero to stand, no place held.
An e-stop is one of GOLEM's safety layer at its own limits of speed and torque and 1 deg inside the joints' stops, looked at every physics step
(10 ms). GOLEM itself lets the wrists' angles further, so a wrist counted here may not stop the real robot. Writes <out>/stress.json; the
marks are gate.yaml's.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "skrl")]

CONDITIONS = ("nominal", "hw", "late_imu")
PARTS = ("engage", "stand", "small60", "moves", "hands_standing", "hands_walking", "short_moves")
ROBOT_FIELDS = ("decimation", "colliders", "feet", "one_friction", "one_joint_speed", "joint_vel_from_motion", "measured_joint_limits",
                "lowstate_imu", "gyro_lowpass_hz", "joint_vel_lowpass_hz", "joint_vel_lowpass_joints", "encoder_offset_rad", "hip_roll_drive",
                "joint_coulomb_nm", "joint_viscous_nms", "joint_friction_scale_range", "action_delay_range", "events", "golem_estop")
LATE_IMU_S = (0.024, 0.033)
WEAK, LATE_TARGETS_S = 0.85, 0.02
STAND_S, SMALL_AFTER_S, SMALL_S = 180.0, 60.0, 20.0
ENGAGED_S = 8.0  # the gantry has let go and the robot has settled: partial_engage keeps it 1-3 s and lets go in 0.5-1.5 s
GOAL_POOL = 10000  # goals drawn with one seed by the env's own settings: the same for every policy


def small_order(t: float) -> tuple[float, float, float]:
    """(vx, vy, yaw rate) t s after the long stand."""
    return (0.04 if t < 2.0 else 0.04 + 0.26 * min((t - 2.0) / 2.0, 1.0), 0.01, 0.04)


def set_condition(env_cfg, condition: str) -> None:
    """env_cfg for one condition; call after evaluation_cfgs, which puts back what the run trained on. The action delay is set_delay's."""
    from evals.isaac import env as E

    if env_cfg.lowstate_imu.orientation != type(env_cfg)().lowstate_imu.orientation:
        raise SystemExit(f"the run reads the torso's orientation {env_cfg.lowstate_imu.orientation!r}: GOLEM no longer runs such a policy")
    own = type(env_cfg)()
    for name in ROBOT_FIELDS:
        setattr(env_cfg, name, getattr(own, name))
    env_cfg.sim.dt = own.sim.dt
    E.configure_eval_env(env_cfg, golem_margin=1.0, with_dr=condition == "hw", pool_size=GOAL_POOL)
    env_cfg.action_delay_redraw_s = None
    if condition == "hw":
        env_cfg.events.actuator_scales.params["strength_range"] = (WEAK, WEAK)
    if condition == "late_imu":
        env_cfg.lowstate_imu.quat_lag_s = LATE_IMU_S
    env_cfg.sync_derived()


def set_delay(base, condition: str) -> None:
    """hw's late joint targets, in the built env: its constructor writes training's range over the cfg's. Drawn at the next reset."""
    if condition == "hw":
        late = round(LATE_TARGETS_S / base.physics_dt)
        base.cfg.action_delay_range = (late, late)


def robot_of(base) -> dict:
    """What the built env simulates, for gate.yaml's stress.robot."""
    cfg, imu = base.cfg, base.lowstate_imu
    scales = cfg.events.actuator_scales
    return {"physics_dt": float(base.physics_dt), "decimation": int(cfg.decimation), "colliders": cfg.colliders, "feet": cfg.feet,
            "one_friction": bool(cfg.one_friction), "one_joint_speed": bool(cfg.one_joint_speed),
            "target_delay_steps": [int(base._delay_steps.min()), int(base._delay_steps.max())],
            "imu_lag_steps": [int(imu.lag.min()), int(imu.lag.max())],
            "strength": list(scales.params["strength_range"]) if scales is not None else [1.0, 1.0],
            "estop_margins": [float(cfg.golem_estop.velocity_margin), float(cfg.golem_estop.torque_margin)]}


def standing(r, seconds: float, seed: int, then: float = 0.0) -> dict:
    """Engage on the ground (gantry_stress's partial_engage), stand by order for seconds, then walk by small_order for `then` s. Lean and sway: over the last 30 s of the stand, robots that fell
    left out; lean_deg is the larger of the mean pitch's and the mean roll's size over all robots, so sensor errors drawn either way
    cancel and a policy that leans does not; the lean is a robot's mean pitch and roll, the sway the largest minus the smallest pitch in each 5 s."""
    from evals.isaac import gantry_stress as GS
    from locomanipulation_game.lab.math import euler_xyz_from_quat
    from locomanipulation_game.lab.view import data as lab_data

    dt, n, device = float(r.base.step_dt), r.base.num_envs, r.base.device
    r.arm.cfg.arm_goal_prob = 0.0
    prepose = r.base.event_manager.get_term_cfg("prepose")
    usual = prepose.params
    prepose.params = next(params for name, _, params in GS.scenario_specs(usual) if name == "partial_engage")
    r.reset(seed)
    prepose.params = usual  # a robot that fell is counted, and starts again like any other
    carried = r.base.support_share()
    for _ in range(round(ENGAGED_S / dt)):
        r.orders.stand_on_hoist(r.base.support_share() > 0.0)
        r.step()
    if not (carried > 0.0).all() or (r.base.support_share() > 0.0).any():
        raise RuntimeError("the gantry did not carry every robot at the start, or has not let go of every one by the stand")
    start, tilts = None, []
    steps = round(seconds / dt)
    for k in range(steps):
        r.orders.stand(r.ids)
        r.step()
        if k == round(2.0 / dt):
            start = r.pose()
        if k >= steps - round(30.0 / dt):
            roll, pitch, _ = euler_xyz_from_quat(lab_data(r.robot).root_quat_w)
            tilts.append(torch.rad2deg(torch.atan2(torch.sin(torch.stack([pitch, roll])), torch.cos(torch.stack([pitch, roll])))))
    end = r.pose()
    out = {"robots": n, "fell_standing": int(r.fell.sum())}
    for k in range(round(then / dt)):
        r.order(torch.tensor(small_order(k * dt), device=device).expand(n, 3).clone())
        r.step()
    out.update(fell=int(r.fell.sum()), estop=int(r.estop.sum()), past_limits=r.limits())
    ok = ~r.fell
    if ok.any():
        tilt = torch.stack(tilts)[:, :, ok]  # (steps, pitch and roll, robots)
        lean = tilt.mean(dim=0)
        cut = tilt[:tilt.shape[0] // round(5.0 / dt) * round(5.0 / dt), 0].reshape(-1, round(5.0 / dt), int(ok.sum()))
        sway = (cut.amax(dim=1) - cut.amin(dim=1)).amax(dim=0)
        out.update(lean_deg=lean.mean(dim=1).abs().max().item(), pitch_mean_deg=lean[0].mean().item(), roll_mean_deg=lean[1].mean().item(),
                   sway_median_deg=sway.median().item(), sway_p95_deg=torch.quantile(sway, 0.95).item(),
                   sway_over_1deg=int((sway > 1.0).sum()),
                   went_p95_cm=100.0 * torch.quantile((end[ok, :2] - start[ok, :2]).norm(dim=1), 0.95).item())
    return out


def counted(summary: dict, robots: int) -> dict:
    """A tracker's summary with its falls and e-stops as counts of robots or goals."""
    of = summary.get("goals", robots)
    return {**summary, "of": of, "fell": summary["falls"] + summary.get("pre_walk_falls", 0),
            "estop": round(summary["estop_rate"] * of) + summary.get("pre_walk_estops", 0)}


def main() -> None:
    import launch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--parts", default=",".join(PARTS))
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--goals", type=int, default=8, help="Hand goals per robot, standing and walking.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max_push_n", type=float, default=50.0, help="The pushes part: 10 N, 20 N, ... up to this.")
    args, hydra_args = launch.start(parser, default_engine="physx")
    if args.engine != "physx":
        raise SystemExit(f"the gate's stress part runs in PhysX, not {args.engine!r}")
    parts = args.parts.split(",")
    if unknown := set(parts) - {*PARTS, "pushes"}:
        parser.error(f"--parts: no {sorted(unknown)}")
    args.headless = True

    import gymnasium as gym
    import locomanipulation_game.tasks  # noqa: F401
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner
    from locomanipulation_game.tasks.locomanip_marl.run_files import evaluation_cfgs, replay_run
    from evals.isaac import env as E
    from evals.isaac import evaluate as EV
    from evals.isaac import gantry_stress as GS
    from evals.isaac import push_test as PT
    from evals.isaac.agent_feedback import Rollout, short_moves

    ckpt = os.path.abspath(args.checkpoint)
    checkpoint, run_dir, task, _ = replay_run(ckpt, E.coupled_task(ckpt), hydra_args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    @launch.task_config(task, "skrl_mappo_cfg_entry_point", args)
    def _run(env_cfg, agent_cfg: dict):
        env_cfg.scene.num_envs, env_cfg.sim.device, env_cfg.seed = args.num_envs, args.device, args.seed
        evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run_dir)
        set_condition(env_cfg, args.condition)
        env_cfg.episode_length_s, env_cfg.episode_length_range_s = 2.0 * STAND_S, None
        base_env = SkrlVecEnvWrapper(gym.make(task, cfg=env_cfg))
        base = base_env.unwrapped
        runner = MarlRunner(base_env, agent_cfg)
        for agent in ("legs", "arms"):
            E.check_agent_fits(base, agent, run_dir, ckpt)
            E.load_agent(runner, ckpt, agent)
        runner.agent.enable_training_mode(False, apply_to_models=True)
        arm = base.command_manager.get_term("arm_targets")
        set_delay(base, args.condition)
        rollout = Rollout(base, runner)
        rollout.reset(args.seed)
        report = {"checkpoint": ckpt, "task": task, "condition": args.condition, "num_envs": args.num_envs, "seed": args.seed,
                  "robot": robot_of(base), "orders": rollout.orders.note, "residual_gain": float(env_cfg.actions.arm_pos.residual_gain),
                  "goal_pool_sum": round(sum(float(p.double().sum()) for p in arm._pool_poses), 3), "parts": {}}
        for part in parts:
            print(f"[stress] {args.condition}: {part}", flush=True)
            if part == "engage":
                found = GS.run_gantry_stress(base, runner, has_arms=True, seed=args.seed)["scenarios"]
                found = {k: counted(v, args.num_envs) for k, v in found.items()}
            else:
                base.event_manager.get_term_cfg("prepose").params["prob"] = 0.0
                with torch.inference_mode():
                    if part == "stand":
                        found = standing(rollout, STAND_S, args.seed + 10)
                    elif part == "small60":
                        found = standing(rollout, SMALL_AFTER_S, args.seed + 20, then=SMALL_S)
                    elif part == "moves":
                        found = counted(EV._run_legs_arms_home(base, runner, num_segments=6, segment_s=5.0, seed=args.seed + 30,
                                                                       hold_zero=False), args.num_envs)
                    elif part == "short_moves":
                        found = short_moves(rollout, argparse.Namespace(rounds=4, rest_s=4.0), args.seed + 60)
                        found.update(fell=int(rollout.fell.sum()), estop=int(rollout.estop.sum()))
                    elif part == "pushes":
                        levels = PT.run_push_sweep(base, runner, has_arms=True, max_force_n=args.max_push_n, min_survival=0.0, seed=args.seed)["levels"]
                        found = {int(v["force_n"]): {"falls": v["falls"] + v["pre_push_falls"], "of": v["total_envs"], "estop_rate": v["estop_rate"],
                                                     "directions": v["dir_survival"]} for v in levels}
                    else:
                        walks = part == "hands_walking"
                        found = EV._run_arms_phase(base, runner, walking=walks, has_legs=True, num_goals=args.goals, goal_s=4.0, level=1,
                                                   seed=args.seed + (50 if walks else 40))
                        legs = found.get("legs") if walks else None
                        arms = found["arms"] if walks else found
                        found = {**counted(arms, args.num_envs), **({"legs": legs} if walks else {})}
            report["parts"][part] = found
            print(json.dumps({part: found}), flush=True)
        (out / "stress.json").write_text(json.dumps(report, indent=1))
        base_env.close()

    _run()


if __name__ == "__main__":
    main()
