"""Two videos are joined only when they ran the same program: python -m pytest evals/policy_tests/test_side_by_side.py"""

import numpy as np
import pytest

from evals.common import program
from evals.policy_tests.side_by_side import check


def trace(n=2000):
    segs, t = program.segments(True, (1.0, 0.5, 1.0)), np.arange(n) * 0.01
    return {"t": t, "cmd": np.array([program.at(segs, x).cmd for x in t]), "share": np.array([program.rope_share(x) for x in t]),
            "wrist_mm": np.where(t[:, None] < 8.5, np.nan, 20.0) * np.ones(2), "falls": np.zeros(n, int)}


def test_the_same_program_passes():
    assert "median hand error 20 mm" in check(trace(), trace())


@pytest.mark.parametrize("key, message", [("cmd", "cmd differs"), ("share", "share differs"), ("wrist_mm", "different times")])
def test_a_shift_of_a_tenth_of_a_second_is_refused(key, message):
    b = trace()
    b[key] = np.roll(b[key], 10, axis=0)
    with pytest.raises(SystemExit, match=message):
        check(trace(), b)


def test_a_missing_share_is_refused():
    b = trace()
    b["share"][5] = np.nan
    with pytest.raises(SystemExit, match="share differs"):
        check(trace(), b)


def test_a_saved_program_reads_back(tmp_path):
    segs = program.segments(True, (1.0, 0.5, 1.0))
    goal = {"step": 850, "poses": [[0.0] * 7] * 2, "start_q": [0.0] * 15, "drop": 0.3}
    program.save(tmp_path / "p.json", segs, [goal], 0.01, {"legs": 0.5, "arms": 0.5})
    back = program.load(tmp_path / "p.json")
    assert back["segments"] == segs and back["goals"] == [goal] and back["share"]["legs"] == 0.5
