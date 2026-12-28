"""CPU checks of evals/deploy/stress_ticks.py: with no overrun a tick is MarlMujoco.step; an overrun holds the last command.

    python evals/common/test_stress_ticks.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evals.deploy import stress_mujoco as M  # noqa: E402
from evals.deploy import stress_ticks as T  # noqa: E402


def _sim():
    found = sorted((Path(__file__).resolve().parents[2] / "logs/evals").glob("PPO-*/mujoco/exports/export_*/export.yaml"))
    if not found:
        raise unittest.SkipTest("no export of a policy under logs/evals")
    e = str(found[0].parent)
    actors = {a: M.Recurrent(M.torch.jit.load(f"{e}/{a}.pt", map_location="cpu").eval()) for a in ("legs", "arms")}
    sim = T.TickSim(actors, dict(M.NOMINAL, drive=True), M.load_deploy_cfg(e), "robocasa", np.random.default_rng(0))
    sim.reset(np.random.default_rng(0))
    sim.vel_cmd = np.array([0.22, 0, 0])
    return sim


def test_no_overrun_is_the_plain_step():
    a, b = _sim(), _sim()
    x, y = a.observations(), b.observations()
    with M.torch.no_grad():
        for _ in range(60):
            x, y = a.step(x), b.tick(y, 0, 0.0)
    assert np.array_equal(a.d.qpos, b.d.qpos) and all(np.array_equal(x[k], y[k]) for k in x) and a.steps == b.steps


def test_overrun_holds_the_command_and_the_clock():
    s = _sim()
    seen, step = [], s.physics_step
    s.physics_step = lambda: (seen.append(s.applied.copy()), step())
    with M.torch.no_grad():
        o = s.tick(s.observations(), 0, 0.0)
        old, t, k = s.applied.copy(), s.d.time, s.steps
        seen.clear()
        s.tick(o, 2, 0.002)
    held = [np.array_equal(x, old) for x in seen]
    assert len(seen) == 15 and held == [True] * 11 + [False] * 4  # 20 ms + 2 ms of 2 ms steps, then the late command
    assert abs(s.d.time - t - 0.03) < 1e-9 and s.steps == k + 1


def test_every_tick_late_halves_the_policy_clock():
    s = _sim()
    with M.torch.no_grad():
        o = s.observations()
        for _ in range(50):
            o = s.tick(o, 1, 0.001)
    assert s.steps == 50 and abs(s.d.time - 1.0) < 1e-6


def test_overruns_and_program():
    o = T.overruns(np.random.default_rng(0), 200_000, 0.01, 5.0, False)
    assert abs(o.sum() / 2000 - 5.0) < 0.3 and set(np.unique(o)) == {0, 1}
    assert set(np.unique(T.overruns(np.random.default_rng(0), 200_000, 0.01, 5.0, True))) == {0, 2, 3}
    assert (T.overruns(np.random.default_rng(0), 100, 0.01, "every", False) == 1).all()
    assert (T.overruns(np.random.default_rng(0), 100, 0.01, "every", True) == 2).all()
    sp = T.overruns(np.random.default_rng(0), 200_000, 0.01, "spells", False)
    assert 0.3 < sp.mean() < 0.45  # 1 - exp(-0.5): spells may overlap
    cmd, name = T.program(np.random.default_rng(0), 0.01)
    assert len(cmd) == len(name) and {n for n in name if not n.startswith("st")} == set(T.MOVES)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print(f"[PASS] {name}")
            except unittest.SkipTest as why:
                print(f"[SKIP] {name}: {why}")
