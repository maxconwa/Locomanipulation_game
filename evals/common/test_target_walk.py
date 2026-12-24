"""TargetWalk: a point gets there, the target stays on the floor, one object for N robots gives what N objects give, and the
odometry's errors are as big as training's."""
import numpy as np

from evals.common import target_cases as T
from evals.common.target_walk import ODOMETRY, L, TargetWalk

DT = 0.01


def follow(cases, start, rel, steps, limits=(0.5, 1.0)):
    n = len(cases)
    w, pose, v = TargetWalk(ODOMETRY, DT, cases, 3), np.array(start, float), np.zeros((n, 3))
    w.give(pose, np.array(rel, float)[:, None, :2], np.array(rel, float)[:, 2], np.ones(n, int), np.tile(limits, (n, 1)))
    seen, floor = [], []
    for _ in range(steps):
        w.step(pose)
        seen.append(np.c_[w.seen(), w.command])
        floor.append(w.target)
        v += DT / 0.3 * (w.command - v)
        pose = L.place(pose, DT * v)
    return w, pose, np.array(seen), np.array(floor)


def test_a_point_gets_there_and_the_target_does_not_move():
    r = np.random.default_rng(0)
    n = 40
    w, pose, _, floor = follow(np.arange(n), r.uniform(-3, 3, (n, 3)), r.uniform(-2, 2, (n, 3)), 2200)
    assert np.ptp(floor, axis=0).max() < 1e-9 and w.arrived.mean() > 0.9
    miss = np.linalg.norm(pose[:, :2] - w.asked[:, :2], axis=1)
    assert np.median(miss) < 0.04 and np.percentile(miss, 95) < 0.09


def test_one_for_all_is_all_for_one():
    start, rel = np.random.default_rng(1).uniform(-1, 1, (2, 6, 3))
    together = follow(np.arange(6), start, rel, 400)[2]
    for i in (0, 3, 5):
        np.testing.assert_array_equal(together[:, i], follow([i], start[i:i + 1], rel[i:i + 1], 400)[2][:, 0])


def test_before_the_first_target_it_stands():
    w = TargetWalk(ODOMETRY, DT, [0], 0)
    np.testing.assert_allclose(w.seen(), [[0, 0, 0, 0, 0, 1, 0.5, 1.0]])
    assert not w.walking.any()


def test_the_errors_are_trainings():
    n = 300
    w, reads = TargetWalk(ODOMETRY, DT, np.arange(n), 1), []
    for _ in range(300):
        w.step(np.zeros((n, 3)))
        reads.append(w.read)
    np.testing.assert_allclose(np.std(reads, axis=(0, 1)), np.hypot(0.01, 0.005), rtol=0.1)


def test_the_cases_are_the_committed_ones():
    from pathlib import Path
    with np.load(Path(T.__file__).with_name("target_cases.npz")) as f:
        for k, v in T.make().items():
            np.testing.assert_array_equal(f[k], v)
