"""CPU checks (no simulator) of the warm start's torso hold (ArmTargetsCommandCfg.warm_start_torso_hold): the torso's solve
range is 0 through the warm start, widens with goal_ramp over arm_goal_ramp_steps after it, and is the full one after
the ramp, outside training and after a resume; the arms' bounds never change.

    python -m pytest evals/common/test_torso_hold.py -q        (or: python evals/common/test_torso_hold.py)

mdp/warm_start_ramp.py is loaded from its file, so the locomanipulation_game package (and Isaac Lab) is not imported.
"""

import importlib.util
import os

import torch

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                     "locomanipulation_game", "tasks", "locomanip_marl", "mdp", "warm_start_ramp.py")
_spec = importlib.util.spec_from_file_location("locomanip_warm_start_ramp", _PATH)
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)

# H1-2's upper-body solve limits as the paper task sets them (torso, then left and right 7), roughly
LOW = torch.tensor([-2.015, -2.80, 0.09, -2.28, -0.64, -2.62, -0.32, -1.04, -2.80, -3.12, -2.28, -0.64, -2.62, -0.32,
                    -1.04])
HIGH = torch.tensor([2.015, 1.23, 3.12, 2.63, 2.87, 2.36, 0.32, 1.04, 1.23, -0.09, 2.63, 2.87, 2.36, 0.32, 1.04])
RAMP = 20000


def bounds_at(goals_enabled, enabled_at, step, default=0.0):
    scale = W.goal_ramp(goals_enabled, enabled_at, step, RAMP)
    return W.torso_bounds(LOW, HIGH, default, scale)


def test_warm_start_holds_the_torso():
    for step in (0, 1, 5000, 245000):
        low, high = bounds_at(False, None, step)
        assert low[0] == 0.0 and high[0] == 0.0
        assert torch.equal(low[1:], LOW[1:]) and torch.equal(high[1:], HIGH[1:])


def test_range_widens_over_the_ramp():
    gate = 46560
    low, high = bounds_at(True, gate, gate)
    assert low[0] == 0.0 and high[0] == 0.0
    low, high = bounds_at(True, gate, gate + RAMP // 2)
    assert torch.isclose(low[0], LOW[0] / 2) and torch.isclose(high[0], HIGH[0] / 2)
    widths = [float(h[0] - lo[0]) for lo, h in (bounds_at(True, gate, gate + s) for s in range(0, RAMP + 1, 1000))]
    assert all(b >= a for a, b in zip(widths, widths[1:]))
    for step in (gate + RAMP, gate + RAMP + 1, gate + 10 * RAMP):
        low, high = bounds_at(True, gate, step)
        assert low is LOW and high is HIGH


def test_full_range_outside_training_and_after_resume():
    low, high = bounds_at(True, None, 0)  # outside training (goals on from the start) or resumed past the gate
    assert low is LOW and high is HIGH
    assert W.goal_ramp(True, 10, 10, 0) == 1.0  # no ramp


def test_default_outside_the_range_is_clamped_and_inputs_untouched():
    low0, high0 = LOW.clone(), HIGH.clone()
    low, high = W.torso_bounds(LOW, HIGH, 3.0, 0.0)
    assert low[0] == HIGH[0] and high[0] == HIGH[0]
    low, high = W.torso_bounds(LOW, HIGH, torch.tensor(0.1), 0.25)
    assert torch.isclose(low[0], 0.1 + 0.25 * (LOW[0] - 0.1))
    assert torch.isclose(high[0], 0.1 + 0.25 * (HIGH[0] - 0.1))
    assert torch.equal(LOW, low0) and torch.equal(HIGH, high0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
