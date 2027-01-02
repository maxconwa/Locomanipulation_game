"""PhysX test of what the GOLEM agent reported from the robot: the base moving during arm work without an order, and
short moves that end elsewhere (Isaac Lab 3.1+, always PhysX).

The torso's orientation is read as late as on the robot (--imu_lag_ms, 24 to 33 ms in its recordings), the same for
every policy whatever it was trained with; the motor targets are late as in training, one delay per robot.

Parts:
- arm_work: a zero velocity order, a new pair of hand goals every --goal_s;
- arm_work_stalls: the same with a stall before the middle of every goal: for --stall_s the policy runs only every
  --stall_gap_ms and the motors hold their last targets in between;
- short_moves: an order of 0.1 to 0.5 m ahead, back, left or right, or of 0.2 to 0.7 rad of turn, then zero; where the
  robot stands --rest_s later, against the order.

A policy that is given places (LocoManip-Marl-Waypoint-v0) gets a way left of zero for the arm work (orders.py), and each
short move as the place it leads to, with as much time for it as the velocity order takes.

Usage:
    python -m evals.isaac.agent_feedback --checkpoint <run>/checkpoints/agent_<N>.pt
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
for folder in (ROOT, os.path.join(ROOT, "scripts", "skrl")):
    if folder not in sys.path:
        sys.path.insert(0, folder)

MOVES = ("ahead", "back", "left", "right", "turn left", "turn right")
LINEAR_SPEED, TURN_SPEED = 0.3, 0.4  # m/s, rad/s of the short moves' orders
PARTS = ("arm_work", "arm_work_stalls", "short_moves")
LIFTED_N = 5.0  # a foot that carries less than this is off the ground ...
LIFTED_STEPS = 5  # ... and has taken a step once it was so for this many policy steps (50 ms)


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def _share(mask: torch.Tensor) -> float:
    return round(100.0 * mask.float().mean().item(), 1)


def _quantiles(x: torch.Tensor, scale: float = 1.0) -> dict[str, float]:
    return {name: round(scale * torch.quantile(x, q).item(), 2) for name, q in (("median", 0.5), ("p95", 0.95))}


class Rollout:
    """Steps the env with the policies' mean actions and keeps who fell."""

    def __init__(self, base, runner):
        self.base, self.runner = base, runner
        self.robot = base.scene["robot"]
        self.vel = base.command_manager.get_term("base_velocity")
        self.arm = base.command_manager.get_term("arm_targets")
        self.ids = torch.arange(base.num_envs, device=base.device)
        from evals.isaac.orders import orders_for
        from locomanipulation_game.assets.h1_2 import FOOT_LINK_NAMES
        self.orders = orders_for(self.vel)
        self.contacts = base.scene["contact_forces"]
        self.feet = self.contacts.find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]
        self.actions = None
        self._watch_limits()

    def _watch_limits(self):
        """Keep which robot went past which of GOLEM's limits at which joint (self.past_limits: cause -> (n, joints) bool,
        since the last reset). The monitor clears its own flags every step, after its log."""
        from locomanipulation_game.lab.view import data as lab_data
        from locomanipulation_game.tasks.locomanip_marl.golem_safety import CAUSES, GOLEM_JOINT_NAMES, joint_speed
        monitor, log = self.base.golem_monitor, self.base.golem_monitor.log
        self.joint_names = GOLEM_JOINT_NAMES
        self.past_limits = {c: torch.zeros(len(self.ids), len(GOLEM_JOINT_NAMES), dtype=torch.bool, device=self.ids.device)
                            for c in CAUSES}

        def kept():
            q = lab_data(self.robot).joint_pos[:, monitor.joint_ids]
            bad = {"position": (q < monitor.q_low) | (q > monitor.q_high),
                   "velocity": joint_speed(self.robot)[:, monitor.joint_ids].abs() > monitor.dq_max,
                   "torque": monitor._motor_torque().abs() > monitor.tau_max}
            for c, past in self.past_limits.items():
                past |= bad[c] & monitor.flags[c].unsqueeze(1)
            return log()
        monitor.log = kept

    def limits(self) -> dict:
        """Per cause the share of robots past a limit, and the joints, by how many robots; the share past any limit by a leg
        joint, and by another (the arms and the torso)."""
        from locomanipulation_game.tasks.locomanip_marl.golem_safety import LEG_JOINT_PREFIXES
        legs = torch.tensor([name.startswith(LEG_JOINT_PREFIXES) for name in self.joint_names], device=self.ids.device)
        past = torch.stack(list(self.past_limits.values())).any(dim=0)
        out = {"legs_pct": _share(past[:, legs].any(dim=1)), "arms_pct": _share(past[:, ~legs].any(dim=1))}
        for c, past in self.past_limits.items():
            robots = past.sum(dim=0).tolist()
            out[c] = {"robots_pct": _share(past.any(dim=1)),
                      "joints": {self.joint_names[i]: k for i, k in sorted(enumerate(robots), key=lambda x: -x[1])[:6] if k}}
        return out

    def reset(self, seed: int):
        torch.manual_seed(seed)
        self.obs, _ = self.base.reset()
        self.states = self.base.state()
        self.runner.agent.reset_rnn(torch.ones_like(self.ids, dtype=torch.bool))
        self.fell = torch.zeros_like(self.ids, dtype=torch.bool)
        self.estop = torch.zeros_like(self.fell)
        for past in self.past_limits.values():
            past[:] = False

    def refresh(self):
        from evals.isaac import env as E
        self.obs, self.states = E.refresh_obs(self.base)

    def step(self, hold: bool = False):
        """One control step; hold: the policies do not run, their last actions stand (a stalled controller)."""
        self.vel.time_left[:] = 1.0e6
        self.arm.time_left[:] = 1.0e6
        if not hold or self.actions is None:
            out = self.runner.agent.act(self.obs, {a: self.states for a in self.base.possible_agents}, timestep=0, timesteps=0)
            self.actions = {a: out[-1][a].get("mean_actions", out[0][a]) for a in self.base.possible_agents}
        self.obs, _, terminated, truncated, _ = self.base.step(self.actions)
        self.states = self.base.state()
        agent = self.base.possible_agents[0]
        self.fell |= terminated[agent]
        self.estop |= self.base.golem_tripped
        self.runner.agent.reset_rnn(terminated[agent] | truncated[agent])

    def order(self, command: torch.Tensor):
        """(n, 3): the velocity order (vx, vy, wz) before the command's low-pass, as GOLEM sends it."""
        self.orders.velocity(command)
        if not self.orders.places:
            self.vel.mode[:] = 0

    def pose(self) -> torch.Tensor:
        return self.vel.pelvis_pose().clone()

    def roll_pitch(self) -> torch.Tensor:
        """(n, 2), rad."""
        from locomanipulation_game.lab.math import euler_xyz_from_quat
        from locomanipulation_game.lab.view import data as lab_data
        return _wrap(torch.stack(euler_xyz_from_quat(lab_data(self.robot).root_quat_w)[:2], dim=1))

    def pitch(self) -> torch.Tensor:
        return self.roll_pitch()[:, 1]

    def lifted(self) -> torch.Tensor:
        """(n, 2): the feet off the ground."""
        from locomanipulation_game.lab.view import data as lab_data
        return lab_data(self.contacts).net_forces_w_history[:, 0, self.feet, 2].abs() < LIFTED_N


def standing_error(hand: torch.Tensor, stood: torch.Tensor) -> dict | None:
    """The hands' error at the goals' ends (goals, robots; m) where no foot left the ground in the 2 s before, in mm; the
    median's standard error by resampling the robots, whose goals are not independent."""
    x = torch.where(stood, 1000.0 * hand, float("nan")).cpu()
    if not stood.any():
        return None
    draws = torch.randint(0, x.shape[1], (400, x.shape[1]), generator=torch.Generator().manual_seed(0))
    medians = torch.stack([x[:, d].nanmedian() for d in draws])
    return {"median": round(float(x.nanmedian()), 2), "p95": round(float(x.nanquantile(0.95)), 2),
            "median_se": round(float(medians[medians.isfinite()].std()), 3), "goals_pct": _share(stood)}


def arm_work(r: Rollout, args, seed: int, stalls: bool) -> dict:
    """Standing by order, new hand goals: how far the base goes, steps nobody ordered, rocking."""
    from evals.isaac import env as E

    dt, arm = float(r.base.step_dt), r.arm
    arm.cfg.arm_goal_prob, arm.cfg.rest_goal_prob, arm.level = 1.0, 0.0, 1
    r.reset(seed)
    r.orders.stand(r.ids)
    for _ in range(round(2.0 / dt)):
        r.orders.stand(r.ids)
        r.step()
    steps, gap = round(args.goal_s / dt), max(round(1e-3 * args.stall_gap_ms / dt), 1)
    stall = range(round(0.4 * steps), round(0.4 * steps) + round(args.stall_s / dt)) if stalls else range(0)
    start = r.pose()
    off = torch.zeros(r.base.num_envs, 2, device=r.base.device)
    stepped, moved, rocking, hand, stood = [], [], [], [], []
    for _ in range(args.goals):
        E.resample_arm_goals_collision_free(r.base, r.ids)
        r.refresh()
        here, took, late, pitch = r.pose(), torch.zeros_like(r.fell), torch.zeros_like(r.fell), []
        for k in range(steps):
            r.orders.stand(r.ids)
            r.step(hold=k in stall and (k - stall.start) % gap != 0)
            off = torch.where(r.lifted(), off + 1, torch.zeros_like(off))
            took |= (off >= LIFTED_STEPS).any(dim=1)
            if k >= steps - round(2.0 / dt):
                pitch.append(r.pitch())
                late |= (off >= LIFTED_STEPS).any(dim=1)
        pitch = torch.stack(pitch)
        stepped.append(took)
        moved.append((r.pose()[:, :2] - here[:, :2]).norm(dim=1))
        rocking.append(pitch.amax(dim=0) - pitch.amin(dim=0))
        hand.append(arm.errors()[0].mean(dim=1))
        stood.append(~late)
    ok = ~r.fell
    end = r.pose()
    drift, turned = (end[:, :2] - start[:, :2]).norm(dim=1)[ok], _wrap(end[:, 2] - start[:, 2]).abs()[ok]
    moved, rocking = torch.stack(moved)[:, ok].flatten(), torch.stack(rocking)[:, ok].flatten()
    return {
        "robots": r.base.num_envs, "goals_each": args.goals, "fell_pct": _share(r.fell), "estop_pct": _share(r.estop),
        "past_limits": r.limits(),
        "base_moved_per_goal_cm": _quantiles(moved, 100.0),
        "goals_with_base_over_3cm_pct": _share(moved > 0.03), "goals_with_base_over_10cm_pct": _share(moved > 0.10),
        "drift_over_all_goals_cm": _quantiles(drift, 100.0), "turned_over_all_goals_deg": _quantiles(turned, 57.2958),
        "goals_with_unordered_step_pct": _share(torch.stack(stepped)[:, ok]),
        "rocking_deg": _quantiles(rocking, 57.2958), "rocking_over_1deg_pct": _share(rocking > math.radians(1.0)),
        "hand_error_mm": _quantiles(torch.stack(hand)[:, ok].flatten(), 1000.0),
        "hand_error_standing": standing_error(torch.stack(hand)[:, ok], torch.stack(stood)[:, ok]),
    }


def short_moves(r: Rollout, args, seed: int) -> dict:
    """Short orders from a stand, arms at rest: where the robot stands afterwards, against the order."""
    dt, n, device = float(r.base.step_dt), r.base.num_envs, r.base.device
    r.arm.cfg.arm_goal_prob = 0.0
    rows = []
    r.reset(seed)
    r.orders.stand(r.ids)
    for _ in range(round(2.0 / dt)):
        r.orders.stand(r.ids)
        r.step()
    for _ in range(args.rounds):
        kind = torch.randint(0, len(MOVES), (n,), device=device)
        turn = kind >= 4
        size = torch.where(turn, 0.2 + 0.5 * torch.rand(n, device=device), 0.1 + 0.4 * torch.rand(n, device=device))
        sign = torch.where((kind == 1) | (kind == 3) | (kind == 5), -1.0, 1.0)
        axis = torch.where(turn, 2, torch.where(kind >= 2, 1, 0))
        speed = torch.where(turn, TURN_SPEED, LINEAR_SPEED)
        left = torch.round(size / speed / dt)
        size = left * dt * speed  # the order in whole steps
        here = r.pose()
        if r.orders.places:
            place = torch.zeros(n, 3, device=device)
            place[r.ids, axis] = sign * size
            r.vel.go_to(r.ids, place)
        while True:
            go = left > 0
            command = torch.zeros(n, 3, device=device)
            command[r.ids, axis] = sign * speed * go
            if not r.orders.places:
                r.order(command)
            r.step()
            left -= 1
            if not (left > 0).any():
                break
        for _ in range(round(args.rest_s / dt)):
            if not r.orders.places:
                r.order(torch.zeros(n, 3, device=device))
            r.step()
        there = r.pose()
        d, c, s = there[:, :2] - here[:, :2], torch.cos(here[:, 2]), torch.sin(here[:, 2])
        body = torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], _wrap(there[:, 2] - here[:, 2])], dim=1)
        want = torch.zeros_like(body)
        want[r.ids, axis] = sign * size
        rows.append((kind, size, sign * body[r.ids, axis], (body - want)[:, :2].norm(dim=1), (body - want)[:, 2].abs()))
    kind, size, along, off, yaw = (torch.cat(c) for c in zip(*rows))
    ok = (~r.fell).repeat(args.rounds)
    out = {"robots": n, "rounds": args.rounds, "fell_pct": _share(r.fell), "estop_pct": _share(r.estop), "moves": {}}
    for i, name in enumerate(MOVES):
        k = ok & (kind == i)
        out["moves"][name] = {
            "done_of_order_pct": round(100.0 * torch.median(along[k] / size[k]).item(), 1),
            "end_off_by_cm": _quantiles(off[k], 100.0), "heading_off_by_deg": _quantiles(yaw[k], 57.2958)}
    for name, k in (("straight", ok & (kind < 4)), ("turns", ok & (kind >= 4))):
        out[name] = {"end_off_by_cm": _quantiles(off[k], 100.0), "heading_off_by_deg": _quantiles(yaw[k], 57.2958)}
    return out


def run(args, hydra_args, body) -> None:
    """Build the env and the policies of args.checkpoint and call body(rollout, report, out): the torso's orientation late,
    nothing else disturbed, no hoist."""
    import launch

    if args.engine != "physx":
        raise SystemExit(f"this test is run in PhysX, not {args.engine!r}")
    args.headless = True

    import gymnasium as gym
    import locomanipulation_game.tasks  # noqa: F401
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner
    from locomanipulation_game.tasks.locomanip_marl.run_files import evaluation_cfgs, replay_run
    from evals.isaac import env as E

    ckpt = os.path.abspath(args.checkpoint)
    checkpoint, run_dir, task, _ = replay_run(ckpt, E.coupled_task(ckpt), hydra_args)
    out = Path(args.out) if args.out else (
        Path(ROOT) / "logs" / "evals" / Path(run_dir).name / "physx" / f"agent_{Path(ckpt).stem.split('_')[-1]}")
    out.mkdir(parents=True, exist_ok=True)

    @launch.task_config(task, "skrl_mappo_cfg_entry_point", args)
    def _run(env_cfg, agent_cfg: dict):
        env_cfg.scene.num_envs, env_cfg.sim.device, env_cfg.seed = args.num_envs, args.device, args.seed
        evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run_dir)
        E.configure_eval_env(env_cfg, pool_size=10000)
        env_cfg.episode_length_s, env_cfg.episode_length_range_s = 300.0, None
        env_cfg.lowstate_imu.quat_lag_s = tuple(1e-3 * v for v in args.imu_lag_ms)
        env_cfg.action_delay_redraw_s = None
        env = SkrlVecEnvWrapper(gym.make(task, cfg=env_cfg))
        base = env.unwrapped
        runner = MarlRunner(env, agent_cfg)
        for agent in ("legs", "arms"):
            E.check_agent_fits(base, agent, run_dir, ckpt)
            E.load_agent(runner, ckpt, agent)
        runner.agent.enable_training_mode(False, apply_to_models=True)
        base.event_manager.get_term_cfg("prepose").params["prob"] = 0.0
        report = {"checkpoint": ckpt, "task": task, "imu_lag_ms": list(args.imu_lag_ms), "seed": args.seed, "arms_start_radps2": E.arms_start(base),
                  **E.settings_asked(base, hydra_args)}
        with torch.inference_mode():
            body(Rollout(base, runner), report, out)
        env.close()

    _run()


def main() -> None:
    import launch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint of a run that trained legs and arms.")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--stand", choices=("zero", "held", "leash", "noise"), default="zero",
                        help="What a waypoint policy sees when ordered to stand (orders.WaypointOrders.standing).")
    parser.add_argument("--goals", type=int, default=8, help="Hand goals per robot and part.")
    parser.add_argument("--goal_s", type=float, default=5.0)
    parser.add_argument("--rounds", type=int, default=4, help="Short moves per robot.")
    parser.add_argument("--rest_s", type=float, default=4.0, help="Rest after a short move before its end is read.")
    parser.add_argument("--stall_s", type=float, default=0.5)
    parser.add_argument("--stall_gap_ms", type=float, default=50.0)
    parser.add_argument("--imu_lag_ms", type=float, nargs=2, default=(24.0, 33.0))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None, help="Output folder (default: logs/evals/<run>/physx/agent_<step>).")
    args, hydra_args = launch.start(parser, default_engine="physx")

    def body(r: Rollout, report: dict, out: Path):
        report["stall"] = {"s": args.stall_s, "gap_ms": args.stall_gap_ms}
        if r.orders.places:
            r.orders.standing = report["standing"] = args.stand
        for part in args.parts:
            report[part] = (short_moves(r, args, args.seed + 2) if part == "short_moves" else
                            arm_work(r, args, args.seed + 1, stalls=part == "arm_work_stalls"))
        (out / "agent_feedback.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=1), flush=True)
        print(f"[agent_feedback] saved {out / 'agent_feedback.json'}", flush=True)

    run(args, hydra_args, body)


if __name__ == "__main__":
    main()
