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


def goal_torso_tol(ws_tol: float, scale: float, low: float, high: float, default: float) -> float | None:
    """The largest stored torso angle (rad, from the default) a drawn arm goal's pool rows may have now
    (ArmTargetsCommandCfg.warm_start_goal_torso_tol): ws_tol while the torso is held (scale 0), widening with the
    torso's range (scale x its larger side from the default, clamped into [low, high]); None (every row) once the
    range is full (scale >= 1) or with ws_tol <= 0."""
    if ws_tol <= 0.0 or scale >= 1.0:
        return None
    mid = min(max(float(default), low), high)
    return max(ws_tol, max(float(scale), 0.0) * max(high - mid, mid - low))


def torso_window(rows: list[torch.Tensor], torso: list[torch.Tensor], center: float,
                 tol: float | None) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per arm, the rows (sorted by their stored torso angle, with those angles: sort_by_torso) whose angle is within
    tol of center: a slice, as the rows are sorted. tol None: the rows as they are. An arm with no row in the window
    keeps all of its rows (draw_torso_pairs then pairs by the nearest angle)."""
    if tol is None:
        return rows, torso
    out_rows, out_torso = [], []
    for r, t in zip(rows, torso):
        bounds = torch.tensor([center - tol, center + tol], dtype=t.dtype, device=t.device)
        lo = int(torch.searchsorted(t, bounds[:1]).item())
        hi = int(torch.searchsorted(t, bounds[1:], right=True).item())
        if hi > lo:
            r, t = r[lo:hi], t[lo:hi]
        out_rows.append(r)
        out_torso.append(t)
    return out_rows, out_torso
