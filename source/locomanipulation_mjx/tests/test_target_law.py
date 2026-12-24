"""The target's law (mdp/target_law.py): the stance frame, the speeds, and the same numbers from numpy and JAX."""
import jax.numpy as jp
import numpy as np
import pytest

from locomanipulation_mjx.shared import task

L = task("mdp/target_law")
A = lambda *x: np.array([x], float)  # noqa: E731
LIMITS = A(0.5, 1.0)


def test_the_target_stays_on_the_floor_and_the_way_follows_the_robot():
    start = A(3.0, -2.0, 0.7)
    target = L.place(start, A(1.0, 0.0, 0.0))
    now = L.place(start, A(0.4, 0.0, np.pi / 2))  # 0.4 m ahead, turned 90 degrees to the left
    np.testing.assert_allclose(L.way(now, target), A(0.0, -0.6, -np.pi / 2), atol=1e-12)
    np.testing.assert_allclose(L.place(now, L.way(now, target)), target, atol=1e-12)


def test_between_two_readings_the_heading_follows_the_imu():
    read, target = A(1.0, 1.0, 0.2), A(2.0, 1.5, 0.9)
    np.testing.assert_allclose(L.way(read, target, np.array([0.3])), L.way(A(1.0, 1.0, 0.5), target), atol=1e-12)


def test_the_heading_is_the_hand_goals():
    from locomanipulation_mjx.maths import yaw_quat
    from locomanipulation_mjx.velocity import yaw_of
    q = np.random.default_rng(0).normal(size=(200, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    half = np.asarray(yaw_quat(jp.asarray(q)))
    np.testing.assert_allclose(L.wrap(2 * np.arctan2(half[:, 3], half[:, 0]) - np.asarray(yaw_of(jp.asarray(q)))), 0.0, atol=2e-5)


def test_arrived_means_no_command_and_each_axis_stops_by_itself():
    on = np.ones((1, 2), bool)
    w, new = L.wanted(A(0.02, 0.01, 0.02), np.zeros(1), on, LIMITS)
    assert not w.any() and not new.any()
    w, new = L.wanted(A(0.05, 0.0, 0.05), np.zeros(1), ~on, LIMITS)  # inside the outer band: it stays put
    assert not w.any() and not new.any()
    w, new = L.wanted(A(0.02, 0.0, 0.5), np.zeros(1), on, LIMITS)  # only the turn is left
    assert not w[0, :2].any() and w[0, 2] > 0 and new.tolist() == [[False, True]]


def test_speeds_near_far_and_on_a_route():
    on, zero = np.ones((1, 2), bool), np.zeros(1)
    np.testing.assert_allclose(L.wanted(A(0.0, 0.3, 0.0), zero, on, LIMITS)[0], A(0.0, 0.3, 0.0), atol=1e-9)
    np.testing.assert_allclose(L.wanted(A(3.0, 0.0, 1.0), zero, on, LIMITS)[0], A(0.5, 0.0, 0.0), atol=1e-9)  # faces the way
    behind = L.wanted(A(-3.0, 0.1, 0.0), zero, on, LIMITS)[0]
    assert np.abs(behind[0, :2]).max() < 1e-9 and behind[0, 2] == 1.0  # turns first
    assert L.wanted(A(0.2, 0.0, 0.0), np.array([3.0]), on, LIMITS)[0][0, 0] == pytest.approx(0.5)  # no slowing at a point on the way


def test_mirrored_robots_get_mirrored_commands_and_inputs():
    r = np.random.default_rng(1)
    way, left, on = r.uniform(-2, 2, (500, 3)), r.uniform(0, 1, 500) * (r.random(500) < 0.3), r.random((500, 2)) < 0.5
    lim = r.uniform(0.1, 1.0, (500, 2))
    m = np.array([1.0, -1.0, -1.0])
    np.testing.assert_allclose(L.wanted(way * m, left, on, lim)[0], L.wanted(way, left, on, lim)[0] * m, atol=1e-9)
    np.testing.assert_allclose(L.inputs(way * m, lim), L.inputs(way, lim) * [1, -1, 1, -1, -1, 1, 1, 1], atol=1e-12)


def test_numpy_and_jax_agree():
    r = np.random.default_rng(2)
    way, left, on, lim, cmd = r.uniform(-2, 2, (300, 3)), r.uniform(0, 1, 300), r.random((300, 2)) < 0.5, r.uniform(0.1, 1.0, (300, 2)), r.uniform(-0.5, 0.5, (300, 3))
    for xs in ((way, left, on, lim),):
        for a, b in zip(L.wanted(*xs), L.wanted(*map(jp.asarray, xs), xp=jp)):
            np.testing.assert_allclose(a, b, atol=2e-5)
    np.testing.assert_allclose(L.follow(cmd, way, 0.01), L.follow(jp.asarray(cmd), jp.asarray(way), 0.01, jp), atol=1e-5)
    for f, xs in ((L.inputs, (way, lim)), (L.stay, (cmd,)), (L.nominal, (way, lim, left))):
        np.testing.assert_allclose(f(*xs), f(*map(jp.asarray, xs), xp=jp), atol=2e-5)
