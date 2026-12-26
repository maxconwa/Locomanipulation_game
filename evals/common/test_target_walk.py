"""TargetWalk: a point gets there, the target stays on the floor, one object for N robots gives what N objects give, and the
odometry's errors are as big as training's."""
import numpy as np

from evals.common import target_cases as T
from evals.common.target_walk import GUARD, ODOMETRY, L, TargetWalk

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


def test_it_corrects_no_more_often_than_asked():
    n = 40
    w = TargetWalk(ODOMETRY, DT, np.arange(n), 3, near=(0.04, 0.08, 0.05, 0.12), tries=2)
    pose, r = np.zeros((n, 3)), np.random.default_rng(0)
    w.give(pose, r.uniform(-0.3, 0.3, (n, 1, 2)), np.zeros(n), np.ones(n, int), np.tile([0.5, 1.0], (n, 1)))
    for k in range(3000):
        w.step(pose)
        pose = L.place(pose, DT * w.command) + (k % 400 == 399) * np.array([0.12, 0.0, 0.0])  # pushed away again and again
    assert w.restarts.max() == 2 and w.arrived.all() and not w.command.any()


def test_a_bad_reading_is_noticed():
    n, still = 30, np.zeros((30, 3))
    for kind, push in ((0, 0.0), (1, 0.0), (2, 0.5), (3, 2.0)):
        w = TargetWalk(ODOMETRY, DT, np.arange(n), 3, guard={**GUARD, "apart_m": 9.0, "way_m": 9.0, "time_s": 99.0})
        w.give(still, np.zeros((n, 1, 2)), np.zeros(n), np.ones(n, int), np.tile([0.5, 1.0], (n, 1)))
        w.bad_reading(np.full(n, kind), np.full(n, 1.0), np.tile([push, 0.0], (n, 1)))
        for _ in range(300):
            w.step(still)
        assert w.stopped.all() if kind else not w.stopped.any()


def test_it_aims_beside_the_target_in_the_targets_frame():
    quiet = {**ODOMETRY, "noise": (0.0,) * 3, "offset": (0.0,) * 3}
    w, pose = TargetWalk(quiet, DT, [0], 0, aim=(-0.10, 0.20)), np.zeros((1, 3))
    w.give(pose, [[[0.5, 0.0]]], np.pi / 2, [1], [[0.5, 1.0]])
    for _ in range(1500):
        w.step(pose)
        pose = L.place(pose, DT * w.command)
    np.testing.assert_allclose(pose[0, :2], [0.5 - 0.20, -0.10], atol=0.045)  # it faces left: forward is +y, left is -x
    np.testing.assert_allclose(w.target[0], [0.5, 0.0, np.pi / 2], atol=1e-9)


def test_the_heading_has_a_budget_of_its_own():
    quiet = {**ODOMETRY, "noise": (0.0,) * 3, "offset": (0.0,) * 3}
    ends = {}
    for turns in (None, 1):
        w, pose = TargetWalk(quiet, DT, [0], 0, tries=0, turns=turns), np.zeros((1, 3))
        w.give(pose, [[[0.5, 0.0]]], 0.0, [1], [[0.5, 1.0]])
        for k in range(2000):
            if k in (900, 1400):
                pose[0, 2] += 0.3  # pushed round, twice
            w.step(pose)
            pose = L.place(pose, DT * w.command)
        ends[turns] = pose[0, 2], int(w.restarts[0]), int(w.turn_restarts[0])
    w.give(pose, [[[0.5, 0.0]]], 0.0, [1], [[0.5, 1.0]])
    assert w.turn_restarts[0] == 0  # a new target starts with a full budget
    assert ends[None][0] > 0.5 and ends[None][1:] == (0, 0)      # no corrections at all: both pushes stay
    assert 0.2 < ends[1][0] < 0.4 and ends[1][1:] == (0, 1)      # the first is corrected, the second stays


def test_it_learns_a_carry_from_its_first_stop():
    quiet = {**ODOMETRY, "noise": (0.0,) * 3, "offset": (0.0,) * 3}
    ends = {}
    for learn in (0.0, 0.2):
        w, pose, was = TargetWalk(quiet, DT, [0], 0, near=(0.04, 0.08, 0.05, 0.12), settle_s=1.5, tries=2, learn=learn), np.zeros((1, 3)), False
        w.give(pose, [[[0.5, 0.0]]], np.pi / 2, [1], [[0.5, 1.0]])
        slide = 0.0
        for _ in range(3000):
            w.step(pose)
            on = np.linalg.norm(w.command[0]) > 1e-6
            slide = 0.0 if on else 0.15 if was else slide
            step, was = min(slide, 0.3 * DT), on  # .15 m forward after every stop, at .3 m/s
            slide -= step
            pose = L.place(pose, DT * w.command + [[step, 0.0, 0.0]])
        ends[learn] = np.linalg.norm(pose[0, :2] - [0.5, 0.0]), int(w.restarts[0])
    assert ends[0.0][0] > 0.10 and ends[0.0][1] == 2    # each correction ends with the same carry
    assert ends[0.2][0] < 0.05 and ends[0.2][1] == 1    # one is enough, and it stays although it aimed .15 m beside
    w.give(pose, [[[0.5, 0.0]]], 0.0, [1], [[0.5, 1.0]])
    assert (w.beside == 0).all()                        # the next target starts from the setting


def test_a_limit_the_law_would_not_keep_is_refused():
    import pytest
    w = TargetWalk(ODOMETRY, DT, [0], 0, slowest=L.PICKED["slowest"])
    for bad in ([0.15, 1.0], [0.5, 0.2]):
        with pytest.raises(ValueError, match="slowest"):
            w.give(np.zeros((1, 3)), [[[0.5, 0.0]]], 0.0, [1], [bad])
    w.give(np.zeros((1, 3)), [[[0.5, 0.0]]], 0.0, [1], [[0.2, 0.3]])
    TargetWalk(ODOMETRY, DT, [0], 0).give(np.zeros((1, 3)), [[[0.5, 0.0]]], 0.0, [1], [[0.12, 0.2]])  # the law's own settings


def test_after_two_seconds_the_move_is_over_unless_it_is_pushed_far():
    quiet, n = {**ODOMETRY, "noise": (0.0,) * 3, "offset": (0.0,) * 3}, 20
    for shove, back in ((0.15, False), (0.30, True)):
        w, pose = TargetWalk(quiet, DT, np.arange(n), 0, **L.PICKED), np.zeros((n, 3))
        w.give(pose, np.tile([[[0.5, 0.0]]], (n, 1, 1)), 0.0, np.ones(n, int), np.tile([0.5, 1.0], (n, 1)))
        for k in range(3000):
            pose[:, 0] += shove * (k == 1200)  # arrived long ago
            w.step(pose)
            pose = L.place(pose, DT * w.command)
        off = np.linalg.norm(pose[:, :2] - [0.5, 0.0], axis=1)
        assert w.arrived.all() and ((off < 0.08).all() and (w.restarts == 1).all() if back else (off > 0.10).all() and not w.restarts.any())
        assert np.allclose(np.linalg.norm(w.way[:, :2], axis=1), off, atol=0.01)  # it goes on seeing the true way


def test_the_hidden_force_follows_the_stops_and_the_case():
    from evals.common.target_walk import C
    n = 60
    w, pose, sizes = TargetWalk(ODOMETRY, DT, np.arange(n), 3, carry=C.CARRY, **L.PICKED), np.zeros((n, 3)), []
    other = TargetWalk(ODOMETRY, DT, np.arange(n), 3, **L.PICKED)
    for x in (w, other):
        x.give(pose, np.tile([[[0.5, 0.0]]], (n, 1, 1)), 0.0, np.ones(n, int), np.tile([0.5, 1.0], (n, 1)))
    for _ in range(600):
        w.step(pose)
        other.step(pose)
        np.testing.assert_array_equal(w.command, other.command)  # the law doesn't know of it, the other draws are the same
        sizes.append(np.linalg.norm(w.force, axis=1))
        pose = L.place(pose, DT * w.command)
    assert 0.4 < (np.max(sizes, 0) > 0).mean() < 0.8 and np.max(sizes) <= C.largest(C.CARRY)


def test_without_a_target_it_sees_none_and_stops_until_the_next():
    n = 6
    w = TargetWalk(ODOMETRY, 0.01, range(n), 5, **L.PICKED)
    pose, far = np.zeros((n, 3)), np.tile([[[3.0, 0.0]]], (n, 1, 1))
    limits = np.tile([0.5, 1.0], (n, 1))
    w.give(pose, far, 0.0, [1] * n, limits)

    def go(steps):
        seen = []
        for _ in range(steps):
            w.step(pose)
            pose[:, 0] += 0.01 * w.command[:, 0]
            seen.append((w.seen().copy(), w.command.copy()))
        return [np.stack(x) for x in zip(*seen)]
    go(300)
    assert (w.command[:, 0] > 0.3).all()
    who = np.arange(n) < 3
    w.lose(who)
    seen, command = go(300)
    np.testing.assert_array_equal(seen[:, who], np.broadcast_to(np.r_[0, 0, 0, 0, 0, 1, 0.5, 1.0], seen[:, who].shape))
    speed = np.linalg.norm(command[:, who], axis=2)
    assert (np.diff(speed, axis=0) <= 1e-12).all() and (speed[80:] == 0).all() and speed[0].min() > 0.3 and (command[-1, ~who, 0] > 0.1).all()
    w.give(pose, far, 0.0, [1] * n, limits)
    go(300)
    assert (w.command[:, 0] > 0.3).all()


def test_a_policy_with_plain_speeds_sees_zeros_without_a_target():
    w = TargetWalk(ODOMETRY, 0.01, range(2), 5, **L.PICKED)
    w.give(np.zeros((2, 3)), np.array([[[2.0, 0.0]]] * 2), 0.0, [1, 1], [[0.4, 1.0]] * 2)
    w.step(np.zeros((2, 3)))
    w.zeros = True
    assert (w.seen()[:, 6:] == [0.4, 1.0]).all()  # with one: as ever
    w.lose(np.array([True, False]))
    w.step(np.zeros((2, 3)))
    assert (w.seen()[0] == 0).all() and w.seen()[1, 5] != 0
