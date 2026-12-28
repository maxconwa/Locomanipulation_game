"""The rows of close arm goals (evals/deploy/golem/rows.py) and what fails in them (rows_score.py). python -m evals.deploy.test_goal_rows"""
import numpy as np

from evals.deploy.golem import rows as R
from evals.deploy.golem import rows_score as S

HZ = 25.0


def made(canceled=False, seconds=12.0, follow=lambda t, x: x, **last):
    """A row and the hands of a robot whose right hand is where follow says, given the time and where the row's goals are."""
    n = int(seconds / R.PERIOD_S)
    goals = [{"k": k, "x": 0.25 + R.ahead(k + 1), "sent": 10.0 + k * R.PERIOD_S, "answered": 10.0 + (k + 1) * R.PERIOD_S + 0.01, "accepted": True, "outcome": 2,
              "message": "replaced by a newer goal"} for k in range(n)]
    goals[-1] |= {"outcome": 1, "message": "reached", "answered": goals[-1]["sent"] + 1.0} | last
    row = {"name": "r", "arms": ["right"], "canceled": canceled, "goals": goals, "t0": 10.0, "t1": 10.0 + seconds, "t2": 10.0 + seconds + 3.0,
           "usage": [[s, 30, 500.0] for s in range(int(seconds))]}
    if canceled:
        row["cancel_sent"] = row["t1"]
    t = np.arange(8.0, row["t2"], 1 / HZ)   # at rest for 2 s first
    sent = np.array([g["sent"] for g in goals])
    x = np.interp(t, sent, [g["x"] for g in goals])
    hands = np.zeros((len(t), 7))
    hands[:, 0], hands[:, 4] = t, [follow(a - 10.0, b) for a, b in zip(t, x)]
    return row, hands


def failed(row, hands):
    return [what for what, ok, _ in S.judge(row, hands, R.REACH_M)[0] if not ok]


def test_a_row_goes_out_and_back():
    x = [R.ahead(k) for k in range(60)]
    assert x[0] == 0.0 and abs(max(x) - R.REACH_M) < 1e-9 and abs(x[14] - R.REACH_M) < 1e-9 and abs(x[28]) < 1e-9 and np.allclose(np.abs(np.diff(x)), R.STEP_M)


def test_a_hand_that_follows_passes():
    row, hands = made()
    assert failed(row, hands) == []
    told = S.judge(row, hands, R.REACH_M)[1]
    assert abs(told["right_travel_m"] - R.REACH_M) < 0.02 and told["right_speed_median"] > 0.25 and told["behind_m"] < 0.03


def test_a_hand_that_runs_behind_its_goals_passes():
    """0.3 s behind, as golem_control's: it turns round where the goals are 0.09 m past their end, and is slow there."""
    row, hands = made()
    late = hands.copy()
    late[:, 4] = np.interp(hands[:, 0] - 0.3, hands[:, 0], hands[:, 4])
    assert failed(row, late) == [] and S.judge(row, late, R.REACH_M)[1]["behind_m"] > 0.07


def test_each_fault_fails_its_own_check():
    row, hands = made()
    row["goals"][5]["accepted"] = False
    assert failed(row, hands) == ["every goal accepted"]
    row, hands = made()
    row["goals"][5]["message"] = "timed out"
    assert failed(row, hands) == ["every goal but the last replaced"]
    assert failed(*made(outcome=2, message="timed out after 5.0 s")) == ["the last goal reached"]
    row, hands = made()
    row["usage"] = [[s, 30 + s, 500.0] for s in range(12)]
    assert failed(row, hands) == ["threads and memory do not grow"]
    # stands for 0.4 s in the middle of the way out, then is there again
    assert failed(*made(follow=lambda t, x: 0.35 if 2.3 < t < 2.7 else x)) == ["the hand does not stop between goals"]


def test_after_a_cancel_the_arms_stop():
    assert failed(*made(canceled=True, outcome=3, message="canceled")) == []
    assert failed(*made(canceled=True, outcome=3, message="canceled", follow=lambda t, x: 0.3 + 0.05 * max(0.0, t - 12.0))) == ["the arms stop after the cancel"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"[PASS] {name}")
