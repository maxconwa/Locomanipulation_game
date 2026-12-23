"""The evals' random streams (evals/common/seeding.py): no two seeds share any, and "offset" is the earlier scheme."""

import numpy as np
import pytest

from evals.common import seeding as S

N = 125  # the scorecards' robots


def draws(seed):
    """What a scorecard draws from: its commands', its robots' and their goals' first numbers."""
    return {("commands", 0): tuple(S.rng(seed, "commands").random(4)),
            **{(k, e): tuple(S.rng(seed, k, e).random(4)) for k in ("robot", "goals") for e in range(N)}}


def test_no_two_seeds_share_a_stream(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    assert S.selected() == "independent" and S.condition() == {"seeding": "independent"} and S.suffix() == "_ind"
    seen = [x for seed in (*range(7, 13), 1000, 10_007) for x in draws(seed).values()]
    assert len(set(seen)) == len(seen) == 8 * (1 + 2 * N)
    assert draws(7) == draws(7)


def test_offset_is_the_earlier_scheme(monkeypatch):
    monkeypatch.setenv(S.ENV, "offset")
    assert S.condition() == {} and S.suffix() == ""
    for e in (0, 1, N - 1):
        np.testing.assert_array_equal(S.rng(7, "robot", e).random(5), np.random.default_rng(7 + e).random(5))
        np.testing.assert_array_equal(S.rng(7, "goals", e).random(5), np.random.default_rng(10_007 + e).random(5))
    np.testing.assert_array_equal(S.rng(7, "commands").random(5), np.random.default_rng(7).random(5))
    a, b = draws(7), draws(8)
    for k in ("robot", "goals"):
        assert len({v for (s, _), v in a.items() if s == k} & {v for (s, _), v in b.items() if s == k}) == N - 1


def test_the_flag_reaches_the_workers(monkeypatch):
    import argparse
    monkeypatch.setenv(S.ENV, "independent")
    p = argparse.ArgumentParser()
    S.add_argument(p)
    assert p.parse_args(["--seeding", "offset"]).seeding == S.selected() == "offset"
    monkeypatch.setenv(S.ENV, "neither")
    with pytest.raises(ValueError):
        S.selected()
