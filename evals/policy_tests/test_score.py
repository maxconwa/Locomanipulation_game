"""The scorer on made-up recordings whose scores are known: python -m pytest evals/policy_tests/test_score.py"""

import numpy as np
import pytest

from evals.policy_tests import cases as K
from evals.policy_tests import score as S


def made_up():
    """Eight cases, two per test, and a perfect recording of them."""
    n, end = 8, 700
    c = {"test": np.repeat(np.arange(4), 2), "command": np.zeros((n, 3)), "on": np.full(n, 200), "off": np.full(n, 400),
         "end": np.full(n, end), "goal_at": np.array([-1, -1, 200, 200, 300, 300, 0, 0]), "goal_drop": np.zeros(n),
         "direction": np.array([-1] * 6 + [0, 2]), "joints": np.array([f"j{i}" for i in range(27)])}
    c["command"][[0, 1, 4, 5, 6]] = (0.3, 0, 0)
    c["command"][7] = (0, 0.3, 0)
    c["off"][:6] = end
    walking = (np.arange(end)[None] >= c["on"][:, None]) & (np.arange(end)[None] < c["off"][:, None])
    vel = c["command"][:, None] * walking[..., None]
    pelvis = np.zeros((n, end, 7))
    pelvis[..., 2:4] = (0.98, 1.0)
    pelvis[..., :2] = np.cumsum(vel[..., :2], axis=1) * K.DT
    pose = np.zeros((n, end, 2, 7))
    pose[..., 3] = 1.0
    trip = np.tile([-0.1, 0.5, 0.5], (n, end, 1))
    return c, {"pelvis": pelvis, "vel": vel, "seen": vel.copy(), "wrist": pose, "target": pose.copy(), "trip": trip,
               "trip_joint": np.zeros((n, end, 3)), "fell": np.full(n, -1), "case": np.arange(n), "cases": K.digest(c),
               "simulator": "x", "policy": "p", "correction": "on", "commit": "c", "colliders": "full", "shapes": "1: a"}


def test_a_perfect_recording_scores_perfectly():
    c, r = made_up()
    out = S.score(r, c)
    assert out["falls"] == out["trips"] == 0
    assert out["walk"]["speed_error"] < 1e-9 and out["walk"]["direction"] > 0.999
    assert out["reach"]["reached"] == 1.0 and out["reach_walk"]["error_mm"] == 0.0
    assert out["moves"]["miss_cm"] < 1e-6 and out["moves"]["travelled_over_asked"]["left"] == pytest.approx(1.0)
    assert out["verdict"] == "MARKS MISSING"   # as long as Max has not set every mark


def test_a_fall_is_a_fall_whoever_saw_it():
    """A lean only the shared rule sees, and an end only Isaac's own rule sees, both count; nothing after them does."""
    c, r = made_up()
    r["pelvis"][2, 500:, 3:5] = np.cos(0.45), np.sin(0.45)   # leaning 0.9 rad
    r["fell"][6] = 300
    for k in ("trip", "wrist", "pelvis"):
        r[k][6, 300:] = np.nan
    out = S.score(r, c)
    assert out["falls"] == 2 and out["falls_only_by_isaacs_rule"] == 1 and out["reach"]["reached"] == 0.5
    assert out["moves"]["miss_p95_cm"] == np.inf


@pytest.mark.parametrize("k, value, cause", [(0, 0.01, "angle j3"), (1, 1.01, "speed j3"), (2, 1.01, "torque j3")])
def test_one_physics_step_past_a_limit_is_a_trip(k, value, cause):
    c, r = made_up()
    r["trip"][1, 333, k], r["trip_joint"][1, 333, k] = value, 3
    out = S.score(r, c)
    assert out["trips"] == 1 and out["trips_by"] == {cause: 1} and out["trips_per_test"]["walk"] == 1


def test_missing_data_is_refused_not_zero():
    c, r = made_up()
    r["trip"][3, 100] = np.nan
    with pytest.raises(SystemExit, match="case 3"):
        S.score(r, c)
    c, r = made_up()
    r["case"] = r["case"][:4]
    with pytest.raises(SystemExit, match="trial"):
        S.score(r, c)
    c, r = made_up()
    c["command"][0, 0] = 0.31
    with pytest.raises(SystemExit, match="other cases"):
        S.score(r, c)


def test_hand_errors_and_the_hold():
    """45 mm off is reached (5 cm), 55 mm is not; 0.9 s inside is not a hold of 1 s."""
    c, r = made_up()
    r["wrist"][2, 200:, 0, 0] = 0.045
    r["wrist"][3, 200:, :, 0] = 0.055
    r["wrist"][3, 400:490, :, 0] = 0.0
    out = S.score(r, c)
    assert out["reach"]["reached"] == 0.5 and out["reach"]["end_error_mm"] == pytest.approx(50.0)


def test_direction_and_miss_follow_the_heading():
    """A robot walking left when asked forward: direction 0; a move 10 cm short misses by 10 cm."""
    c, r = made_up()
    for i in (0, 1):
        r["vel"][i] = r["vel"][i][:, [1, 0, 2]]
    r["pelvis"][6, 200:, 0] -= 0.1
    r["pelvis"][7, 200:, 0] -= 0.1
    out = S.score(r, c)
    assert abs(out["walk"]["direction"]) < 1e-6 and out["moves"]["miss_cm"] == pytest.approx(10.0)
    assert not out["judged"]["walk.direction"]["pass"]
