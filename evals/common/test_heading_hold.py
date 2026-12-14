"""CPU checks (no simulator) of the legs' heading hold (mdp/heading_hold.py, mdp.heading_hold_exp,
ModalVelocityCommand.heading_hold_error): the gate (walks of pure translation only, past the command's first step),
the wrapped heading error, the kernel, and the target heading as the command integrates it (the pose target's yaw:
the low-passed commanded yaw rate summed from the pelvis's heading at the command's start).

    python -m pytest evals/common/test_heading_hold.py -q        (or: python evals/common/test_heading_hold.py)

heading_hold.py is loaded from its file, so the locomanipulation_game package (and Isaac Lab) is not imported.
"""

import importlib.util
import math
import os

import torch

_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                     "locomanipulation_game", "tasks", "locomanip_marl", "mdp", "heading_hold.py")
_spec = importlib.util.spec_from_file_location("locomanip_heading_hold", _FILE)
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)

MAX_WZ, MIN_SPEED, STD = 0.05, 0.1, 0.1


def test_gate():
    # rows: straight walk, sideways walk, turn in place, walk while turning, slight turn, stand, too slow, fresh
    cmd = torch.tensor([[0.4, 0.0, 0.0], [0.0, -0.3, 0.0], [0.0, 0.0, 0.6], [0.3, 0.1, 0.4], [0.3, 0.0, 0.04],
                        [0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.4, 0.0, 0.0]])
    walking = torch.tensor([True, True, True, True, True, False, True, True])
    fresh = torch.tensor([False] * 7 + [True])
    active = H.heading_hold_active(cmd, walking, fresh, MAX_WZ, MIN_SPEED)
    assert active.tolist() == [True, True, False, False, True, False, False, False]


def test_error_wraps():
    err = H.heading_error(torch.tensor([math.pi - 0.05, -math.pi + 0.05, 0.3]), torch.tensor([-math.pi + 0.05,
                                                                                              math.pi - 0.05, 0.1]))
    assert torch.allclose(err, torch.tensor([-0.1, 0.1, 0.2]), atol=1e-5)


def test_kernel():
    err = torch.tensor([0.0, STD, 2 * STD, 0.0])
    active = torch.tensor([True, True, True, False])
    k = H.heading_hold_kernel(err, active, STD)
    assert torch.allclose(k, torch.tensor([1.0, math.exp(-1.0), math.exp(-4.0), 0.0]), atol=1e-6)
    # the sign doesn't matter
    assert torch.allclose(H.heading_hold_kernel(-err, active, STD), k)


def test_drift_over_a_walk():
    """A 3 s straight walk at 100 Hz: the target holds the start heading (wz commanded 0); a pelvis drifting 0.15
    rad over it (the measured drift) ends at exp(-(0.15/0.1)^2) = 0.105 of the kernel, one holding its heading at 1."""
    dt, steps = 0.01, 300
    target = torch.tensor([0.7, 0.7])  # the pelvis's heading at the command's start
    yaw = target.clone()
    drift = torch.tensor([0.15 / (steps * dt), 0.0])  # rad/s
    cmd = torch.tensor([[0.4, 0.0, 0.0], [0.4, 0.0, 0.0]])
    walking, fresh = torch.tensor([True, True]), torch.tensor([False, False])
    total = torch.zeros(2)
    for _ in range(steps):
        target = target + cmd[:, 2] * dt  # ModalVelocityCommand._advance_pose_target's yaw
        yaw = yaw + drift * dt
        err = H.heading_error(yaw, target)
        total += H.heading_hold_kernel(err, H.heading_hold_active(cmd, walking, fresh, MAX_WZ, MIN_SPEED), STD)
    final = H.heading_hold_kernel(H.heading_error(yaw, target), torch.tensor([True, True]), STD)
    assert torch.allclose(final, torch.tensor([math.exp(-2.25), 1.0]), atol=1e-4)
    assert total[0] < 0.6 * total[1]


def test_target_follows_a_slight_turn():
    """A walk commanded with a slight turn (within the gate): the target turns with the command, so a pelvis turning
    at the commanded rate is paid in full."""
    dt, steps, wz = 0.01, 200, 0.04
    target = yaw = torch.tensor([0.0])
    for _ in range(steps):
        target = target + wz * dt
        yaw = yaw + wz * dt
    err = H.heading_error(yaw, target)
    assert H.heading_hold_kernel(err, torch.tensor([True]), STD).item() > 0.999


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
