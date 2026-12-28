"""score_steps.py on made-up robots: python -m pytest evals/policy_tests/test_score_steps.py"""

import json
import math

import numpy as np
import pytest

from evals.policy_tests import score_steps as T
from evals.policy_tests import waypoints as WP

C = WP.load()
VARIED = np.flatnonzero(C["set"] == WP.SETS.index("varied"))
NEAR, HANDS = (VARIED[C["group"][VARIED] == WP.GROUPS.index(g)] for g in ("near", "hands"))
LABEL = [m[0] for m in T.MARKS]


def robots(**change):
    """A good policy's rows, as they come back from the json. change: {row: {key: value}}."""
    rows = {str(i): {"miss": 2.0, "yaw": 0.05, "fell": 0.0, "place": 1.0, "step": 0.0, "turned": 0.02} for i in VARIED}
    for i, x in change.get("rows", {}).items():
        rows[str(i)] |= x
    return json.loads(json.dumps(rows))


def test_a_good_policy_holds_every_mark_only_with_both_simulators():
    best = robots(rows={i: {"step": 100.0, "turned": 0.2} for i in HANDS})
    both = {"NEW|mujoco": robots(), "NEW|isaac": robots(), "BEST|mujoco": best, "BEST|isaac": best}
    words, held = T.report(C, both, "NEW", "BEST")
    assert held and "All of these marks hold" in words and "NO" not in words
    words, held = T.report(C, {k: v for k, v in both.items() if k != "NEW|isaac"}, "NEW", "BEST")
    assert not held and "isaac: not recorded" in words
    words, held = T.report(C, {k: v for k, v in both.items() if k.startswith("NEW")}, "NEW", "BEST")
    assert not held and "nothing to compare with" in words


def test_each_number_counts_its_own_rows():
    size = np.hypot(*C["rel"][NEAR, :2].T)
    short, longer = NEAR[size <= 0.10], NEAR[size > 0.10]
    assert len(NEAR) == 240 and len(HANDS) == 200 and 30 < len(short) < 60
    n = T.numbers(C, robots(rows={int(short[0]): {"miss": 5.1}, int(longer[0]): {"yaw": 0.21}, int(longer[1]): {"miss": math.inf, "yaw": math.inf, "fell": 100.0}}))
    assert n[LABEL[0]] == pytest.approx(100 * 237 / 240) and n[LABEL[2]] == pytest.approx(100 * (len(short) - 1) / len(short)) and n[LABEL[1]] == 2.0
    assert n[LABEL[6]] == pytest.approx(100 / len(VARIED))
    n = T.numbers(C, robots(rows={int(i): {"place": 10.1} for i in HANDS[:7]} | {int(HANDS[9]): {"place": math.nan}, int(HANDS[10]): {"step": 100.0}}))
    assert n["arms"] == 199 and n[LABEL[3]] == pytest.approx(100 * 7 / 199) and n[LABEL[4]] == pytest.approx(100 / 199)
    n = T.numbers(C, robots(rows={int(i): {"place": math.inf, "turned": math.inf} for i in HANDS[:12]}))  # falls while the arms move
    assert math.isinf(n[LABEL[5]]) and n[LABEL[3]] == 6.0


def test_the_limits_are_the_plans():
    old = T.numbers(C, robots(rows={int(i): {"step": 100.0} for i in HANDS[:100]}))
    held = lambda **k: {label: ok for label, *_, ok in T.judge({**T.numbers(C, robots()), **k}, old)}  # noqa: E731
    for label, good, bad in ((LABEL[0], 80.0, 79.9), (LABEL[1], 8.0, 8.1), (LABEL[2], 75.0, 74.9), (LABEL[3], 3.3, 3.4), (LABEL[4], 25.0, 25.1), (LABEL[5], 0.01, 0.011), (LABEL[6], 1.0, 1.1)):
        assert held(**{label: good})[label] is True and held(**{label: bad})[label] is False


def test_a_recording_with_rows_missing_is_refused():
    rows = robots()
    del rows[str(NEAR[3])]
    with pytest.raises(SystemExit):
        T.numbers(C, rows)
