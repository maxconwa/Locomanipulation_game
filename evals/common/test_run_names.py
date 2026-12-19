"""CPU tests for the run folder names (evals/common/runs.py): the 2026-12-19 <FAMILY>-<YYYY-MM-DD>_<HHMM>_<name> stamp
beside the older <YYYY-MM-DD_HH-MM-SS>_<name>: short names, seed groups, start times, and "the newest" by start time.

    python -m evals.common.test_run_names
"""

from __future__ import annotations

import pathlib
import tempfile

from evals.common import runs

NAMES = ["2026-12-18_21-23-00_Foo_s42", "PPO-2026-12-18_2124_Foo_s42", "WM-2026-12-17_0900_Foo_s42",
         "PPO-2026-12-19_0800_Bar", "2026-12-19_08-01-00_xBar", "PPO-2026-12-19_0700_Foo_s43"]


def _root() -> pathlib.Path:
    root = pathlib.Path(tempfile.mkdtemp())
    for n in NAMES:
        d = root / n / "params"
        d.mkdir(parents=True)
        (d / "task.txt").write_text("T")
    return root


def test_short_group_started():
    assert runs.short("PPO-2026-12-18_2124_Foo_s42") == "Foo_s42"
    assert runs.short("WM-2026-12-17_0900_Foo_s42") == "Foo_s42"
    assert runs.short("2026-12-18_21-23-00_Foo_s42") == "Foo_s42"
    assert runs.short("Foo_s42") == "Foo_s42"
    assert runs.seed_group("PPO-2026-12-19_0700_Foo_s43") == "Foo"
    assert runs.started("PPO-2026-12-18_2124_Foo") == "2026-12-18 21:24"
    assert runs.started("2026-12-18_21-23-00_Foo") == "2026-12-18 21:23:00"
    assert runs.started("Foo") == ""
    print("  [PASS] short names, seed groups and start times for both stamps")


def test_newest_by_start_time():
    root, saved = _root(), runs.RUNS_ROOT
    runs.RUNS_ROOT = root
    try:
        # by start time, not by name ("PPO-" / "WM-" would sort after every older stamp by name)
        assert runs.resolve("Foo_s42").name == "PPO-2026-12-18_2124_Foo_s42"
        # an exact name beats a longer name ending in it ("xBar" is newer but not "Bar")
        assert runs.resolve("Bar").name == "PPO-2026-12-19_0800_Bar"
        prior = [p.name for p in runs.prior_runs(root / "WM-2026-12-17_0900_Foo_s42", 6)]
        assert prior == ["2026-12-19_08-01-00_xBar", "PPO-2026-12-19_0800_Bar", "PPO-2026-12-19_0700_Foo_s43",
                         "PPO-2026-12-18_2124_Foo_s42", "2026-12-18_21-23-00_Foo_s42"], prior
    finally:
        runs.RUNS_ROOT = saved
    print("  [PASS] resolve() and prior_runs() take the newest by start time across both stamps")


if __name__ == "__main__":
    test_short_group_started()
    test_newest_by_start_time()
    print("ALL RUN-NAME TESTS PASSED")
