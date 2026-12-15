"""CPU checks (no simulator) of the hip-roll drive's warm-start curriculum (HipRollDriveCfg.warm_start_rigid). Every env
is rigid through the warm start; the rigid share falls to rigid_prob with the arm goals' goal_ramp after it, and is
rigid_prob outside training (goal_ramp 1). A reset draws the flags of its envs only, at the share then.

    python -m pytest evals/common/test_drive_ramp.py -q        (or: python evals/common/test_drive_ramp.py)

mdp/warm_start_ramp.py is loaded from its file, so the locomanipulation_game package (and Isaac Lab) is not imported.
"""

import importlib.util
import os

import torch

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                     "locomanipulation_game", "tasks", "locomanip_marl", "mdp", "warm_start_ramp.py")
_spec = importlib.util.spec_from_file_location("locomanip_warm_start_ramp_drive", _PATH)
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)
RAMP = 20000


def share_at(goals_enabled, enabled_at, step, rigid_prob=0.2):
    return W.drive_rigid_prob(rigid_prob, W.goal_ramp(goals_enabled, enabled_at, step, RAMP))


def test_all_rigid_through_the_warm_start():
    for step in (0, 1, 40000, 245000):
        assert share_at(False, None, step) == 1.0


def test_share_ramps_down_to_rigid_prob_after_the_gate():
    gate = 50000
    shares = [share_at(True, gate, gate + d) for d in (0, 5000, 10000, 15000, 20000, 60000)]
    assert shares[0] == 1.0
    assert all(b <= a for a, b in zip(shares, shares[1:]))
    assert abs(shares[2] - 0.6) < 1e-9  # halfway: 1 - 0.5 x 0.8
    assert abs(shares[4] - 0.2) < 1e-9 and abs(shares[5] - 0.2) < 1e-9


def test_outside_training_and_resumed_use_rigid_prob():
    assert abs(share_at(True, None, 0) - 0.2) < 1e-9
    assert W.drive_rigid_prob(0.0, 1.0) == 0.0 and W.drive_rigid_prob(1.0, 0.3) == 1.0
    assert W.drive_rigid_prob(0.2, -1.0) == 1.0 and abs(W.drive_rigid_prob(0.2, 2.0) - 0.2) < 1e-9  # ramp clamped


def test_redraw_touches_the_reset_envs_only():
    g = torch.Generator().manual_seed(0)
    rigid = torch.ones(10000, dtype=torch.bool)
    ids = torch.arange(0, 10000, 2)
    W.redraw_rigid(rigid, ids, 0.2, generator=g)
    assert rigid[1::2].all()  # not reset: unchanged
    share = rigid[ids].float().mean().item()
    assert 0.18 < share < 0.22
    W.redraw_rigid(rigid, ids.tolist(), 1.0, generator=g)  # a list of ids too; prob 1: all rigid again
    assert rigid.all()
    W.redraw_rigid(rigid, [3, 7], 0.0, generator=g)
    assert not rigid[3] and not rigid[7] and int(rigid.sum()) == 9998


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
