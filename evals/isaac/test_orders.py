"""orders.py and small_steps.py with the real waypoint command and a robot that moves exactly as commanded: no simulator, no
graphics card, but Isaac Lab's Python. python -m evals.isaac.test_orders (or pytest)."""

import math
from types import SimpleNamespace

import numpy as np
import torch

from evals.isaac import follow_path as FP
from evals.isaac import small_steps as SS
from evals.isaac import steady_walks as SW
from evals.isaac.orders import WaypointOrders, orders_for
from locomanipulation_game.tasks.locomanip_marl.locomanip_marl_env_cfg import MarlCommandsCfg
from locomanipulation_game.tasks.locomanip_marl.mdp.commands import ModalVelocityCommand
from locomanipulation_game.tasks.locomanip_marl.mdp.waypoint import WaypointCommand
from locomanipulation_game.tasks.locomanip_marl.waypoint_env_cfg import WaypointCommandsCfg

DT = 0.01


class Base:
    """The parts of the env a velocity command reads, and robots on a plane."""

    def __init__(self, places: bool, n: int):
        self.num_envs, self.device, self.step_dt, self.common_step_counter = n, "cpu", DT, 0
        self.cfg = SimpleNamespace(gait_period=0.7, zero_cmd_eps=0.03)
        self.scene = {"robot": SimpleNamespace(find_joints=lambda *_: ([0], ["knee"]))}
        self.xyyaw = torch.stack([torch.rand(n), torch.rand(n), 6.0 * torch.rand(n) - 3.0], dim=1)
        kind, cfg = (WaypointCommand, WaypointCommandsCfg().base_velocity) if places else (
            ModalVelocityCommand, MarlCommandsCfg().base_velocity)
        cfg.debug_vis = False
        made = type("OnAPlane", (kind,), {"pelvis_pose": lambda term: self.xyyaw.clone(), "_update_metrics": lambda term: None,
                              "set_debug_vis": lambda term, on: False})
        self.vel = made(cfg, self)
        self.vel._resample(torch.arange(n))

    def move(self):
        self.vel.compute(DT)
        v, yaw = self.vel.command, self.xyyaw[:, 2]
        c, s = torch.cos(yaw), torch.sin(yaw)
        self.xyyaw = self.xyyaw + DT * torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], dim=1)
        self.xyyaw[:, 2] = torch.atan2(torch.sin(self.xyyaw[:, 2]), torch.cos(self.xyyaw[:, 2]))


class Rollout:
    """agent_feedback.Rollout without policies."""

    def __init__(self, base):
        self.base, self.vel, self.ids = base, base.vel, torch.arange(base.num_envs)
        self.orders = orders_for(base.vel)
        self.arm = SimpleNamespace(cfg=SimpleNamespace())
        self.fell = self.estop = None

    def reset(self, seed):
        self.fell, self.estop = (torch.zeros(self.base.num_envs, dtype=torch.bool) for _ in range(2))

    def step(self):
        self.vel.time_left[:] = 1.0e6
        self.base.move()

    def order(self, command):
        self.orders.velocity(command)
        self.vel.mode[:] = 0

    def lifted(self):
        return (self.vel.command.norm(dim=1) > 0.03).unsqueeze(1).expand(-1, 2)

    def pose(self):
        return self.base.xyyaw.clone()

    def roll_pitch(self):
        return torch.zeros(self.base.num_envs, 2)


def test_the_task_decides():
    assert isinstance(orders_for(Base(True, 2).vel), WaypointOrders)
    assert not orders_for(Base(False, 2).vel).places


def test_a_velocity_order_is_that_velocity():
    torch.manual_seed(0)
    base = Base(True, 5)
    orders = orders_for(base.vel)
    want = torch.tensor([[0.4, 0.0, 0.0], [0.0, -0.3, 0.0], [0.0, 0.0, 0.6], [0.2, 0.1, -0.4], [0.5, 0.5, 1.0]])
    for _ in range(300):
        orders.velocity(want)
        base.move()
    held = want.clone()
    held[4] = torch.tensor([0.5 / math.sqrt(2), 0.5 / math.sqrt(2), 0.8])  # the task's own limits
    assert torch.allclose(base.vel.command, held, atol=2e-3)
    assert torch.allclose(base.vel.true_left, held / 2.0, atol=2e-3)


def test_ordered_to_stand_nothing_pulls_it_back():
    base = Base(True, 3)
    orders, ids = orders_for(base.vel), torch.arange(3)
    for _ in range(20):
        orders.stand(ids)
        base.move()
        base.xyyaw[1, 0] += 0.02  # pushed
        orders.stand(ids)
        base.vel.compute(DT)
        for seen in (base.vel.observed, base.vel.vel_command_b, base.vel.command, base.vel.measured_velocity()):
            assert (seen == 0.0).all()
    place = base.xyyaw + torch.tensor([0.3, 0.0, 0.0])
    base.vel.go_to(ids, torch.tensor([[0.3, 0.0, 0.0]]).repeat(3, 1))  # a real goal still has the task's lag, noise, arrival
    for _ in range(600):
        base.move()
    c, s = torch.cos(place[:, 2]), torch.sin(place[:, 2])
    place[:, :2] += torch.stack([0.3 * c - 0.3, 0.3 * s], dim=1)
    left = (base.xyyaw - place)[:, :2].norm(dim=1)
    assert (left < 0.03).all() and base.vel.arrived.all() and (base.vel.observed != 0.0).any()


def test_a_held_place_stays_and_a_leashed_one_comes_along():
    for way in ("held", "leash"):
        base = Base(True, 3)
        orders, ids = orders_for(base.vel), torch.arange(3)
        orders.standing = way
        for k in range(200):
            orders.stand(ids)
            base.vel.time_left[:] = 1.0e6
            base.vel.compute(DT)
            if k == 20:
                place = base.vel.goal.clone()
                base.xyyaw[1, 0] += 0.2  # pushed
                base.xyyaw[2, 2] += 0.5
            if way == "leash":
                assert (base.vel.command == 0.0).all() and (base.vel.measured_velocity() == 0.0).all()
                assert base.vel.observed[:, :2].norm(dim=1).max() < 0.05 and base.vel.observed[:, 2].abs().max() < 0.12
        assert (base.vel.observed != 0.0).all()
        if way == "held":
            assert torch.allclose(base.vel.goal, place) and base.vel.vel_command_b[1:].norm(dim=1).min() > 0.1
        else:
            assert 0.12 < (base.vel.goal - place)[1, 0] < 0.2 and 0.3 < (base.vel.goal - place)[2, 2] < 0.5


def test_standing_with_noise_only():
    base = Base(True, 50)
    orders, ids = orders_for(base.vel), torch.arange(50)
    orders.standing = "noise"
    for _ in range(50):
        orders.stand(ids)
        base.vel.time_left[:] = 1.0e6
        base.xyyaw[:, 0] += 0.01  # no place is held
        base.vel.compute(DT)
        seen = base.vel.observed.abs()
        assert 0.0 < seen[:, :2].max() < 0.0072 and 0.0 < seen[:, 2].max() <= 0.0101
        assert (base.vel.command == 0.0).all() and (base.vel.measured_velocity() == 0.0).all()


def test_the_way_left_is_constant_also_when_slow():
    base = Base(True, 3)
    orders = orders_for(base.vel)
    want = torch.tensor([[0.05, 0.0, 0.0], [0.0, 0.0, 0.1], [0.3, 0.0, 0.0]])
    for _ in range(200):
        orders.velocity(want)
        base.move()
        assert torch.allclose(base.vel.observed, want / 2.0, atol=1e-5) and torch.allclose(base.vel.vel_command_b, want, atol=1e-5)
        assert torch.allclose(base.vel.measured_velocity(), want, atol=1e-5)


def test_draws_are_the_velocity_tasks():
    torch.manual_seed(1)
    n = 20000
    places, velocities = Base(True, n), Base(False, n)
    a, b = orders_for(places.vel), orders_for(velocities.vel)
    a.draw(torch.arange(n))
    b.draw(torch.arange(n))
    drawn = velocities.vel.vel_command_b * (~velocities.vel.is_standing_env).unsqueeze(1)
    for axis in range(3):
        assert abs((a.walk[:, axis].abs() > 0).float().mean() - (drawn[:, axis].abs() > 0).float().mean()) < 0.02
    stands = (a.walk.norm(dim=1) == 0).float().mean()
    assert abs(stands - 0.25) < 0.02


def _goals(places: bool, **kwargs):
    torch.manual_seed(2)
    goals = SS.goal_list()
    args = SimpleNamespace(**{**dict(repeats=2, limit_s=60.0, rest_s=5.0, tol=(0.03, 5.0), skill_tol=SS.SKILL_TOL, coasts="golem", seed=0), **kwargs})
    r = Rollout(Base(places, 2 * len(goals)))
    mover = (SS.Places if places else SS.Skill)(r, args)
    rows, how = SS.single_goals(r, mover, args, 0, "rest")
    return rows, how, SS.tables(rows, rows["goal"], args.tol[1])


def test_places_are_reached():
    rows, how, tables = _goals(True)
    assert set(how) == {"arrived by its own measure"}, how
    for name, t in tables["goals"].items():
        # with 2 cm to go the noise of its measured pose soon reads as arrived (1.5 cm), and it stays so up to 5 cm
        assert t["arrives_pct"] == 100.0 or name.startswith("tiny step"), (name, t)
    assert max(rows["away"][[g[0] == "turn" for g in SS.goal_list()] * 2]) < 0.02
    assert 2.0 < tables["sizes"]["walk 1 m"]["done_after_s"][0] < 6.0
    assert SS.markdown({"policy": "p", "checkpoint": "c", "task": "t", "seed": 0, "ordered_as": "places", "tol": (0.03, 5.0),
                        "hands": {"rest": {"ended": {}, "fell_before": 0, **tables}}}).count("\n| ") == 16


def test_skill_walks_and_leaves_small_goals():
    rows, how, tables = _goals(False)
    for size in ("tiny step 2 cm", "step 5 cm"):
        t = tables["sizes"][size]
        assert t["no_step_pct"] == 100.0 and t["arrives_pct"] == 0.0 and t["left_outside_1.5_cm_pct"] == 100.0
        assert t["done_after_s"] == [0.0, 0.0]
    assert tables["sizes"]["turn 90 deg"]["no_step_pct"] == 0.0
    assert tables["sizes"]["walk 1 m"]["no_step_pct"] == 0.0
    # with its own coasts the skill ends where it means to
    rows, how, tables = _goals(False, coasts="here")
    assert tables["kinds"]["walk"]["arrives_golem_tol_pct"] > 90.0 and tables["kinds"]["turn"]["arrives_golem_tol_pct"] > 90.0
    assert set(how) <= {"nothing to move", "reached", "overshot", "stalled", "refused"}, how


def test_measured_coasts_of_a_robot_with_a_slow_command():
    torch.manual_seed(3)
    coasts = SS.measured_coasts(Rollout(Base(False, 600)), 0)
    # the velocity task's low-pass (0.5 s) lets go of 0.22 m/s over 0.11 m, of 0.3 rad/s over 0.15 rad, less after short orders
    assert 0.08 < coasts["lmg_coast_forward"][0] < 0.11 and 0.08 < coasts["lmg_coast_left"][1] < 0.11
    assert -0.15 < coasts["lmg_coast_turn_right"][2] < -0.1 and abs(coasts["lmg_coast_back"][1]) < 1e-3


def test_ordered_velocities_are_held():
    for places in (True, False):
        for slow in (False, True):
            r = Rollout(Base(places, 2 * len(SW.order_list(slow))))
            rows = SW.steady_walks(r, SimpleNamespace(walk_s=8.0, over_s=5.0, slow=slow, grid=False), 0, "rest")
            table = SW.table(rows, slow)
            for name, t in table.items():
                assert abs(t["speed"] - float(name.split()[1])) < 2e-3 and t["across_mps"] < 2e-3, (places, name, t)
                assert t["steps_pct"] == 100.0
            text = SW.markdown({"policy": "p", "task": "t", "seed": 0, "orders": "", "hands": {"rest": table}})
            assert text.count("\n| ") == 1 + len(table)


def test_the_grid_of_speeds():
    for places in (True, False):
        r = Rollout(Base(places, 2 * len(SW.order_list(grid=True))))
        rows = SW.grid_table(SW.steady_walks(r, SimpleNamespace(walk_s=8.0, over_s=5.0, slow=False, grid=True), 0, "rest"))
        assert len(rows) == 42
        for name, t in rows.items():
            assert t["of_order_pct"] == 100 and max(abs(t[k] or 0.0) for k in ("forward", "left", "turn")) < 2e-3, (places, name, t)
        text = SW.grid_markdown({"policy": "p", "task": "t", "seed": 0, "orders": "", "walk_s": 8.0, "over_s": 5.0, "hands": {"rest": rows}})
        assert text.count("\n| ") == 43


def test_the_path():
    for mirrored in (False, True):
        p = FP.path_points(mirrored)
        assert abs(FP.LENGTH - 5.0) < 0.01 and abs(np.hypot(*np.diff(p[:, :2], axis=0).T).sum() - FP.LENGTH) < 0.01
        # a half circle of 0.7 m radius and one back: 2.8 m to the side, looking forward again
        assert np.allclose(p[-1, :3], (0.6, -2.8 if mirrored else 2.8, 0.0), atol=0.01) and np.hypot(p[:, 0], p[:, 1]).max() < 3.0


def _walk_the_path(places: bool, by: str, slow: float = 1.0):
    torch.manual_seed(4)
    base = Base(places, 40)
    if slow != 1.0:  # a robot that does less than it is ordered
        kind = type(base.vel)
        base.vel.__class__ = type("Slow", (kind,), {"command": property(lambda term: slow * kind.command.fget(term))})
    return FP.follow_path(Rollout(base), SimpleNamespace(speeds=[0.2, 0.3], by=by, ahead=None, rest_s=5.0, limit=2.5), 0, "rest")


def test_a_robot_that_moves_as_ordered_keeps_to_the_path():
    for places, by in ((True, "places"), (True, "velocities"), (False, "places")):
        rows = _walk_the_path(places, by)
        assert rows["reached"].all() and not rows["fell"].any()
        assert rows["off"].max() < 0.05 and rows["off_max"].max() < 0.08, (places, by, rows["off"].max(), rows["off_max"].max())
        assert rows["heading"].max() < 8.0, (places, by, rows["heading"].max())
        ratio = rows["pace"] / rows["speed"]  # this robot goes by the true way left, which is shorter than the late one the policies see
        assert ratio.max() < 1.05 and ratio.min() > (0.7 if by == "places" and places else 0.9), (places, by, ratio)
        t = FP.table(rows)
        assert set(t) == {"0.2 m/s", "0.3 m/s"} and t["0.2 m/s"]["hand_stand"] is None and not rows["step_rest"].any()
        assert FP.markdown({"policy": "p", "task": "t", "seed": 0, "orders": "", "hands": {"rest": t}}).count("\n| ") == 12


def test_a_slow_robot_still_keeps_to_the_path():
    rows = _walk_the_path(False, "velocities", slow=0.75)
    assert rows["reached"].all() and rows["off"].max() < 0.08
    assert (np.abs(rows["pace"] / rows["speed"] - 0.75) < 0.08).all()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
