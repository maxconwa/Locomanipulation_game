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


def goal_select_scale(torso_scale: float, frozen: bool, widen_scale: float | None = None) -> float:
    """The scale the warm start's goal window, cone and box are drawn at (goal_torso_tol, warm_start_row_mask): the
    torso's range scale; with widen_scale (ArmTargetsCommandCfg.goal_widen, goal_widening.py) the smaller of the two,
    so no row that needs the torso swung while it is held; with frozen (warm_start_goals_frozen, which wins) 0, the
    warm start's own set for good, while the torso's range still widens."""
    if frozen:
        return 0.0
    return float(torso_scale) if widen_scale is None else min(float(torso_scale), float(widen_scale))


def goal_angles(rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Wrist rotation matrices (..., 3, 3), stance frame -> (deg) the approach axis' (wrist +x) angle from forward and
    the wrist +z axis' angle from up: P14's approach_cone_deg / wrist_up_cone_deg measures."""
    approach = torch.rad2deg(torch.acos(rot[..., 0, 0].clamp(-1.0, 1.0)))
    up = torch.rad2deg(torch.acos(rot[..., 2, 2].clamp(-1.0, 1.0)))
    return approach, up


def warm_start_row_mask(approach: torch.Tensor, up: torch.Tensor, pos: torch.Tensor, scale: float, cone_deg: float,
                        box) -> torch.Tensor | None:
    """One arm's pool rows a goal may be drawn from now (ArmTargetsCommandCfg.warm_start_goal_cone_deg / _box): the
    approach and wrist-up angles (deg) within cone_deg, widening to 180 with scale, and the wrist position pos (n, 3;
    the right arm's y mirrored) inside box ((x0, x1), (y0, y1), (z0, z1), m), each bound widening toward +-2 m with
    scale. None (every row) once scale >= 1, or with neither restriction (cone_deg <= 0, box None)."""
    if scale >= 1.0 or (cone_deg <= 0.0 and box is None):
        return None
    s = max(float(scale), 0.0)
    mask = torch.ones(len(approach), dtype=torch.bool, device=approach.device)
    if cone_deg > 0.0:
        cone = cone_deg + s * (180.0 - cone_deg)
        mask &= (approach <= cone) & (up <= cone)
    if box is not None:
        for i, (low, high) in enumerate(box):
            mask &= (pos[:, i] >= low - s * (low + 2.0)) & (pos[:, i] <= high + s * (2.0 - high))
    return mask


def filter_rows(rows: list[torch.Tensor], torso: list[torch.Tensor],
                masks: list[torch.Tensor | None]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per arm, the rows (torso-sorted, with their angles) the mask (over the arm's whole pool) keeps, in order; an arm
    whose mask keeps none of them (or None) keeps all."""
    out_rows, out_torso = [], []
    for r, t, m in zip(rows, torso, masks):
        if m is not None:
            keep = m[r]
            if keep.any():
                r, t = r[keep], t[keep]
        out_rows.append(r)
        out_torso.append(t)
    return out_rows, out_torso


def drive_rigid_prob(rigid_prob: float, ramp: float) -> float:
    """The hip-roll drive's share of rigid envs now (HipRollDriveCfg.warm_start_rigid): 1 through the warm start (ramp
    0), then down to rigid_prob as ramp (the arm goals' goal_ramp) goes 0 -> 1."""
    ramp = min(max(float(ramp), 0.0), 1.0)
    return 1.0 - ramp * (1.0 - float(rigid_prob))


def ramped_delay_range(
    warm_start_range: tuple[int, int] | None, target_range: tuple[int, int], ramp: float
) -> tuple[int, int]:
    """Interpolate inclusive physics-substep delay bounds from warm_start_range (ramp 0) to target_range (ramp 1)."""
    if warm_start_range is None:
        return int(target_range[0]), int(target_range[1])
    r = min(max(float(ramp), 0.0), 1.0)
    lo = int(round(warm_start_range[0] + r * (target_range[0] - warm_start_range[0])))
    hi = int(round(warm_start_range[1] + r * (target_range[1] - warm_start_range[1])))
    return min(lo, hi), max(lo, hi)


def ramped_lowpass_alpha(target_alpha: float, ramp: float) -> float:
    """Interpolate one-pole low-pass alpha from 1.0 (unfiltered at ramp 0) to target_alpha (ramp 1)."""
    r = min(max(float(ramp), 0.0), 1.0)
    return 1.0 - r * (1.0 - float(target_alpha))


def ramped_threshold(warm_start_value: float, target_value: float, ramp: float) -> float:
    """Linearly interpolate a scalar threshold from warm_start_value (ramp 0) to target_value (ramp 1)."""
    r = min(max(float(ramp), 0.0), 1.0)
    return float(warm_start_value) + r * (float(target_value) - float(warm_start_value))


def redraw_rigid(rigid: torch.Tensor, env_ids, prob: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """rigid (num_envs,) with the flags of env_ids drawn again, each rigid with prob (in place; returned)."""
    ids = torch.as_tensor(env_ids, device=rigid.device, dtype=torch.long)
    rigid[ids] = torch.rand(len(ids), device=rigid.device, generator=generator) < prob
    return rigid
