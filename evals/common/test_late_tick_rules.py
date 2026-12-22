"""CPU checks of evals/deploy/late_tick_rules.py's timing.

    python evals/common/test_late_tick_rules.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evals.deploy import late_tick_rules as L  # noqa: E402


def starts(rule, d, n=6):
    out = [0.0]
    for _ in range(n):
        out.append(L.next_start(out[-1], d, rule))
    return out


def test_steady_rates():
    assert starts("today", 4) == starts("A", 4) == [0, 10, 20, 30, 40, 50, 60]
    assert starts("today", 12) == starts("B", 12) == [0, 20, 40, 60, 80, 100, 120]
    assert starts("A", 12) == starts("C", 12) == [0, 12, 24, 36, 48, 60, 72]
    assert starts("today", 18)[:3] == [0, 20, 40] and starts("A", 18)[:3] == [0, 18, 36]
    assert starts("today", 27)[:3] == starts("C", 27)[:3] == [0, 30, 60]


def test_back_on_the_grid_after_one_slow_tick():
    assert L.next_start(0, 12, "A") == 12 and L.next_start(12, 4, "A") == 20 and L.next_start(20, 4, "A") == 30


def test_loads():
    d = L.durations("single27", np.random.default_rng(0), 6000)
    n = sum(d(t) == 27.0 for t in np.arange(0, 60000, 10.0))
    assert 10 < n < 32  # 60 s, one in 3 s
    d = L.durations("spells12", np.random.default_rng(0), 6000)
    assert 0.3 < np.mean([d(t) == 12.0 for t in np.arange(0, 60000, 10.0)]) < 0.5


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"[PASS] {name}")
