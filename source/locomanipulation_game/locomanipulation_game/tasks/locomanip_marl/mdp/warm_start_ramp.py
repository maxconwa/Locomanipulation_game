"""The arm command's warm-start ramps as plain functions (ArmTargetsCommand.goal_ramp, ArmTargetsCommand._step_bounds),
free of Isaac Lab so that evals/common/test_torso_hold.py can load this file alone."""

from __future__ import annotations

import torch


def goal_ramp(goals_enabled: bool, enabled_at: int | None, step: int, ramp_steps: int) -> float:
    """0 through the warm start (goals_enabled False), then 0 -> 1 linearly over ramp_steps env steps from enabled_at;
    1 at once with no start step (outside training, resumed) or no ramp (ramp_steps <= 0)."""
    if not goals_enabled:
        return 0.0
    if enabled_at is None or ramp_steps <= 0:
        return 1.0
    return min(1.0, (step - enabled_at) / ramp_steps)


def torso_bounds(low: torch.Tensor, high: torch.Tensor, default: torch.Tensor | float,
                 scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(15,) solve bounds [torso, left 7, right 7] with the torso's range scaled about its default angle (clamped into
    the range) by scale: 0 holds the torso at its default, 1 (or more) returns low and high themselves; the arms'
    bounds are unchanged."""
    if scale >= 1.0:
        return low, high
    low, high = low.clone(), high.clone()
    mid = torch.as_tensor(default, dtype=low.dtype, device=low.device).clamp(min=low[0], max=high[0])
    scale = max(float(scale), 0.0)
    low[0] = mid + scale * (low[0] - mid)
    high[0] = mid + scale * (high[0] - mid)
    return low, high
