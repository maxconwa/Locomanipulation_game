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


def test_the_report_says_when_a_policy_sees_its_distance():
    c, r = made_up()
    assert "told how far" not in S.markdown([S.score(r, c)])   # an older recording has no such key
    assert "told how far" in S.markdown([S.score({**r, "sees_distance": np.array(True)}, c)])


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


def test_a_fall_never_improves_a_hand_error():
    """The worst of two robots falls: the medians must not drop to the other's."""
    c, r = made_up()
    r["wrist"][3, 200:, :, 0] = r["wrist"][5, 300:, :, 0] = 0.2
    before = S.score(r, c)
    for i in (3, 5):
        r["fell"][i] = 600
    after = S.score(r, c)
    assert before["reach"]["end_error_mm"] == pytest.approx(100.0) and before["reach_walk"]["error_mm"] == pytest.approx(100.0)
    assert after["reach"]["end_error_mm"] == after["reach_walk"]["error_mm"] == np.inf
    assert not after["judged"]["reach_walk.error_mm"]["pass"]


def test_a_turn_not_made_shows():
    """Asked to turn 1 rad, the robot stands still: 0 cm but 57 degrees off."""
    c, r = made_up()
    c["command"][7], c["direction"][7] = (0, 0, 0.5), 6
    r["pelvis"][7, :, :2], r["cases"] = 0.0, K.digest(c)
    m = S.score(r, c)["moves"]
    assert m["turns"] == 1 and m["turns_miss_cm"] < 1e-6 and m["turns_miss_deg"] == pytest.approx(57.3, abs=0.1)


def test_two_policies_are_not_put_in_one_table(tmp_path, monkeypatch):
    c, r = made_up()
    np.savez(tmp_path / "c.npz", **c)
    r["cases"] = K.digest(K.load(tmp_path / "c.npz"))
    for name, policy in (("a", "x/export_100"), ("b", "y/agent_200.pt")):
        np.savez(tmp_path / f"{name}.npz", **{**r, "policy": policy})
    monkeypatch.setattr("sys.argv", ["score", "--cases", str(tmp_path / "c.npz"), "--out", str(tmp_path / "o"),
                                     str(tmp_path / "a.npz"), str(tmp_path / "b.npz")])
    with pytest.raises(SystemExit, match="same checkpoint"):
        S.main()
