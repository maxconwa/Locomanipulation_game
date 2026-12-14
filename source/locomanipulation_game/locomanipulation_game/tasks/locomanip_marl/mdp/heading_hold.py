"""The legs' heading hold (mdp.heading_hold_exp): on a walk commanded without a turn, the pelvis's heading kept on the
integral of the low-passed commanded yaw rate.

ModalVelocityCommand's pose target already carries that integral: it starts at the pelvis's pose at each command's
first step and advances every step by the low-passed command, yaw included. This module holds the gate and the kernel.
It is plain torch, so it can be tested on the CPU (evals/common/test_heading_hold.py).
"""

from __future__ import annotations

import torch


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def heading_hold_active(raw_command: torch.Tensor, walking: torch.Tensor, fresh: torch.Tensor, max_wz: float,
                        min_speed: float) -> torch.Tensor:
    """(n,): the heading hold applies. That is a walk command (walking, not a stand), past its first step (not fresh),
    whose sampled command (raw_command: vx, vy, wz, before the low-pass) moves at least min_speed (m/s) in xy and
    turns at most max_wz (rad/s): pure translation, so the term never fights the yaw-rate tracking."""
    speed = torch.norm(raw_command[:, :2], dim=1)
    return walking & ~fresh & (speed >= min_speed) & (raw_command[:, 2].abs() <= max_wz)


def heading_error(pelvis_yaw: torch.Tensor, target_yaw: torch.Tensor) -> torch.Tensor:
    """(n,): the pelvis's heading less the target's (rad, wrapped to [-pi, pi])."""
    return wrap_to_pi(pelvis_yaw - target_yaw)


def heading_hold_kernel(error: torch.Tensor, active: torch.Tensor, std: float) -> torch.Tensor:
    """exp(-(error / std)^2) where active, 0 elsewhere."""
    return torch.exp(-(error / std).square()) * active.float()
