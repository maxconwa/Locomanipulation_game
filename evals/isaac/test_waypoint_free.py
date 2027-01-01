"""The waypoint command's holds without a place and drives, and the training's pushes, without a simulator, but with Isaac
Lab's Python. python -m evals.isaac.test_waypoint_free (or pytest)."""

from types import SimpleNamespace

import torch

from evals.isaac.test_orders import DT, Base
from locomanipulation_game.tasks.locomanip_marl.locomanip_marl_env_cfg import PELVIS_PUSHES
from locomanipulation_game.tasks.locomanip_marl.mdp import pushes


def _base(n: int, **settings) -> Base:
    torch.manual_seed(1)
    base = Base(True, n)
    for name, value in settings.items():
        setattr(base.vel.cfg, name, value)
    base.vel._resample(torch.arange(n))
    return base


def test_a_free_hold_never_pulls():
    base = _base(4000, hold_prob=1.0, free_hold_share=0.5, long_hold_share=1 / 3)
    vel, free = base.vel, base.vel.free
    assert abs(free.float().mean() - 0.5) < 0.03 and abs((vel.time_left >= 20.0).float().mean() - 1 / 3) < 0.03
    for k in range(50):
        base.xyyaw[:, 0] += 0.005  # drifting
        vel.time_left[:] = 99.0
        vel.compute(DT)
        assert (vel.observed[free] == 0.0).all() and (vel.command[free] == 0.0).all() and vel.arrived[free].all()
        off, _, pays = vel.pose_target_error()
        assert off[free].max() < 1e-6 and pays[free].all() and (k == 0 or off[~free].min() > 0.004 * k)


def test_a_drive_keeps_its_way_left_and_ends_in_a_free_hold():
    base = _base(2000, hold_prob=0.0, small_prob=0.0, drive_share=1.0)
    vel, way, lasts = base.vel, base.vel.drive.clone(), base.vel.time_left.clone()
    for k in range(round(4.4 / DT)):  # the first new command comes after 2 + 2.5 s
        base.move()
        on = (vel.drive != 0.0).any(dim=1)
        assert torch.allclose(vel.observed[on], way[on], atol=2e-5) and torch.allclose(vel.vel_command_b[on], 2.0 * way[on], atol=5e-5)
        over = lasts < (k - 1) * DT
        assert not on[over].any() and vel.free[over].all() and (vel.observed[over] == 0.0).all() and (vel.mode[over] == 1).all()


def test_pushes_grow_while_survived_and_spare_the_hoist():
    n, forces = 3000, []
    pushes.set_wrench = lambda asset, force, torque, ids, is_global: forces.append(force[:, 0].norm(dim=1))
    hung = torch.zeros(n)
    hung[:100] = 0.5
    env = SimpleNamespace(num_envs=n, device="cpu", step_dt=DT, support_share=lambda: hung,
                          scene={"robot": SimpleNamespace(find_bodies=lambda names: ([0], names))},
                          _arm_command=SimpleNamespace(goals_enabled=True),
                          termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)))
    settings = {**PELVIS_PUSHES, "window": 300}
    push = pushes.pelvis_pushes(SimpleNamespace(params=settings, func=None), env)
    for _ in range(3000):
        push(env, None, **settings)
    grown = push.largest
    assert grown > 50.0
    for k in range(3000):  # from now on every robot pushed hard falls
        fell = push.pending & push.hard & (push.time_left < -1.0)
        env.termination_manager.terminated = fell
        if fell.any():
            push.reset(fell.nonzero(as_tuple=True)[0])
        push(env, None, **settings)
    assert push.largest <= grown + 10.0 and push.share < 0.1
    force = torch.stack(forces)
    assert not (force[:, :100] > 0.0).any() and force.max() <= push.largest and 0.2 < (force > 0.0).sum() * DT / push.started < 0.3


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
