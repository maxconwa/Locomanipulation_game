"""The tests' odometry against the JAX port's: what a policy was trained to read is what it is tested with. The comparison with the
port needs its package on the path (LMG_MJX=<checkout>/source/locomanipulation_mjx) and jax."""
import os
import sys

import numpy as np
import pytest

from evals.common import target_odometry as T

CFG = {"odometry": dict(every=10, delay_steps=(5, 15), noise=(0.005,) * 3, offset=(0.01,) * 3, offset_s=5.0, blind=0.2),
       "distance": dict(pos_cap=0.6, yaw_cap=1.0)}
EXACT = {**CFG, "odometry": {**CFG["odometry"], "every": 1, "delay_steps": (0, 0), "noise": (0.0,) * 3, "offset": (0.0,) * 3}}


def walk(cfg, tracked, share=0.5, raw=(0.2, 0.0, 0.0), hold=100, steps=500, n=2, seed=3):
    """Stand 1 s, move `hold` steps covering `share` of the way, stand. -> per step the pose and the reading."""
    o, pose, command, out = T.TargetOdometry(cfg, range(n), 0.01, seed, tracked), np.tile([1.0, -2.0, 0.7], (n, 1)), np.zeros((n, 3)), []
    for k in range(steps):
        asked = np.tile(raw, (n, 1)) if 100 <= k < 100 + hold else np.zeros((n, 3))
        pose = T.ahead(pose, 0.01 * share * command)
        command = command + (1 - np.exp(-0.01 / 0.5)) * (asked - command)
        out.append((pose, o.step(pose, command, asked).copy()))
    return out


def test_a_tracked_move_that_falls_short_reads_the_rest_through_the_stop():
    assert np.allclose(walk(EXACT, True)[-1][1], [0.1, 0, 0], atol=3e-3)


def test_an_untracked_move_reads_nothing_while_it_walks_and_starts_anew_at_the_stop():
    out = walk(EXACT, False)
    assert all(np.all(x == 0) for _, x in out[100:200]) and np.abs(out[-1][1]).max() < 0.055


def test_the_errors_have_their_size():
    out = walk(CFG, True, share=1.0, n=4000, steps=800)
    # both ends' errors; 7 s after the start the slow one still remembers exp(-7 / 5) of itself
    size = np.sqrt(2 * 0.005**2 + 2 * 0.01**2 * (1 - np.exp(-7 / 5)))
    assert np.allclose(out[-1][1].std(0), size, rtol=0.05) and np.abs(out[-1][1].mean(0)).max() < 0.002


def test_a_case_has_the_same_errors_in_both_simulators():
    """Isaac has one model for the 400 robots, MuJoCo one for each case."""
    n, rng = 400, np.random.default_rng(0)
    tracked = np.arange(n) >= 300
    every, each = T.TargetOdometry(CFG, range(n), 0.01, 5, tracked), [T.TargetOdometry(CFG, [i], 0.01, 5, tracked[i]) for i in range(n)]
    pose, asked = np.zeros((n, 3)), rng.uniform(-0.3, 0.3, (n, 3))
    for k in range(60):
        pose, now = pose + rng.normal(size=(n, 3)) * 0.005, asked * (10 <= k < 40)
        one = np.concatenate([m.step(pose[i:i + 1], now[i:i + 1], now[i:i + 1]) for i, m in enumerate(each)])
        assert np.array_equal(every.step(pose, now, now), one), k
    assert np.abs(one[300:]).max() > 0.02 and len(np.unique(every.delay)) == 11


@pytest.mark.skipif("LMG_MJX" not in os.environ, reason="needs LMG_MJX and jax")
def test_without_random_errors_it_is_the_ports():
    sys.path.insert(0, os.environ["LMG_MJX"])
    import jax.numpy as jp
    from locomanipulation_mjx import config, short_moves, velocity
    cfg = short_moves.apply(config.load(100), 3)
    late = {**CFG["odometry"], "delay_steps": (7, 7), "noise": (0.0,) * 3, "offset": (0.0,) * 3, "blind": 0.0}
    assert set(late) == set(cfg["short_moves"]["odometry"]) and cfg["short_moves"]["distance"] == CFG["distance"]
    assert {k: list(np.ravel(v)) for k, v in CFG["odometry"].items()} == {k: list(np.ravel(v)) for k, v in cfg["short_moves"]["odometry"].items()}
    cfg["short_moves"]["odometry"] = late
    port, n = velocity.VelocityCommand(cfg, 0.01), 3
    ordinary = lambda left, stand: {"left": jp.full(n, left), "raw": jp.zeros((n, 3)), "stand": jp.full(n, stand)}  # noqa: E731
    raw, z = np.array([0.15, -0.2, 0.25]), jp.zeros((n, 3))
    extra = {"take": jp.ones(n, bool), "raw": jp.tile(jp.asarray(raw), (n, 1)), "left": jp.full(n, 1.5), "stop": jp.full(n, 9.0),
             "odom": {"noise": z, "offset": z, "blind": jp.zeros(n, bool), "delay": jp.full(n, 7)}}
    s = port.reset(port.init(n), jp.ones(n, bool), jp.zeros(n, bool), ordinary(0.505, True))
    mine, pose = T.TargetOdometry({"odometry": late, "distance": CFG["distance"]}, range(n), 0.01, 0, True), np.tile([0.3, 0.1, -0.4], (n, 1))
    for k in range(500):
        q = np.stack([np.cos(pose[:, 2] / 2), 0 * pose[:, 2], 0 * pose[:, 2], np.sin(pose[:, 2] / 2)], 1)
        s = port.step(s, jp.asarray(np.c_[pose[:, :2], np.ones(n)]), jp.asarray(q), z, k, {**ordinary(9.0, False), "short": extra}, True)
        got = mine.step(pose, np.asarray(s["env"]["command"]), np.asarray(s["env"]["raw"]))
        assert np.allclose(got, port.odometry(s), atol=2e-5), k
        pose = T.ahead(pose, 0.01 * np.array([0.6, 0.7, 0.8]) * np.asarray(s["env"]["command"]))
    assert np.abs(got).max() > 0.03
