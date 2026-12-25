"""What wasn't measured or found says so: the MuJoCo legs scorecard's e-stops, and --run without a checkpoint."""
from __future__ import annotations

import math

from evals.common import dispatch, legs_scorecard, runs, scorecard


def _estops(res: dict):
    return next(r for r in legs_scorecard.rows(res) if r.key == "estop_share")


def test_mujoco_estops_are_not_measured_even_in_old_results():
    row = _estops({"backend": "mujoco", "estop_share": 0.0})
    assert math.isnan(row.value) and "not measured" in row.label
    assert "| — |" in scorecard.rows_table([row])


def test_isaac_estops_stay():
    row = _estops({"backend": "isaac", "estop_share": 0.0012})
    assert row.value == 0.0012 and "not measured" not in row.label


def test_run_without_a_checkpoint_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(runs, "resolve", lambda run: tmp_path)
    monkeypatch.setattr(runs, "checkpoints", lambda run_dir: [(100, tmp_path / "agent_100.pt"), (200, tmp_path / "agent_200.pt")])
    seen = []
    assert dispatch.score_all("r", "999", seen.append) == 1 and not seen

    def score(path):
        seen.append(path)
        if path.endswith("_100.pt"):
            raise SystemExit("every env fell")
        return 0
    assert dispatch.score_all("r", "all", score) == 1 and len(seen) == 2
    assert dispatch.score_all("r", "last", score) == 0
