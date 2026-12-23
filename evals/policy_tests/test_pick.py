"""The pick's rules, the comparison's numbers and the run's own goal pool: python -m pytest evals/policy_tests/test_pick.py"""

import importlib.util

import numpy as np
import pytest

from evals.common import conditions as C
from evals.policy_tests import compare
from evals.policy_tests import pick as P


def row(step, falls=(0, 0), trips=(0, 0), marks=10, error=0.5):
    return {"step": step, "cases": "x", "falls": dict(zip(("mujoco", "isaac"), falls)),
            "trips": dict(zip(("mujoco", "isaac"), trips)), "marks": marks, "error": error}


@pytest.mark.parametrize("rows, picked", [
    ([row(1, falls=(12, 0), marks=12), row(2)], 2),                    # 3 points more falls in one simulator: out
    ([row(1, falls=(11, 0), marks=12), row(2)], 1),                    # just under it: the marks decide
    ([row(1, falls=(2, 0)), row(2, falls=(0, 1), trips=(9, 9))], 2),   # falls before trips
    ([row(1, trips=(3, 3)), row(2, trips=(5, 0), error=0.9)], 2),      # trips, over both, before the errors
    ([row(1, error=0.4), row(2, error=0.3)], 2),
])
def test_the_rules_in_their_order(rows, picked):
    assert P.pick(rows)["step"] == picked


def test_no_pick_when_every_candidate_is_out():
    with pytest.raises(SystemExit):
        P.pick([row(1, falls=(20, 0)), row(2, falls=(0, 20))])


def test_no_pick_with_a_candidate_missing_or_on_the_final_cases():
    rows = [dict(row(s), cases=P.SELECTION) for s in P.STEPS]
    P.check_complete(rows, P.STEPS)
    for bad in (rows[1:], rows[1:] + [row(P.STEPS[0])]):
        with pytest.raises(SystemExit):
            P.check_complete(bad, P.STEPS)


def made_up(shift=0.0, falls=0):
    rng = np.random.default_rng(1)
    walk = [{"lin_err_mean": 0.1 + shift, "ang_err_mean": 0.1, "cos_mean": 0.9, "seconds": 5.0, "cos_seconds": 5.0}] * 100
    hand = {"reached": [True] * 100, "end": rng.uniform(10, 20, (100, 2)).tolist(), "during": rng.uniform(30, 50, (100, 2)).tolist()}
    return {"fell": [True] * falls + [False] * (400 - falls), "tripped": [False] * 400, "walk": walk, "reach": hand,
            "reach_walk": hand, "moves": rng.uniform(10, 30, 100).tolist()}


def test_a_difference_is_told_from_none():
    got = compare.differences(made_up(shift=0.05, falls=30), made_up(), draws=200)
    assert got["walk.speed_error"][2] == pytest.approx(0.05) and got["falls"][2] > 0
    assert got["moves.miss_cm"][2:] == (0.0, 0.0)


def test_the_runs_own_pool_before_a_path_of_another_computer(tmp_path):
    f = C.REPO / "source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/run_files.py"
    spec = importlib.util.spec_from_file_location("run_files", f)
    files = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(files)
    assert files.goal_pool_path(str(tmp_path), "/elsewhere/pool.pt") == "/elsewhere/pool.pt"
    (tmp_path / "pool.pt").touch()
    assert files.goal_pool_path(str(tmp_path), "/elsewhere/pool.pt") == str(tmp_path / "pool.pt")
