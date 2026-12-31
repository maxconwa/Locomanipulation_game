"""Deterministic evaluation video program for PhysX evaluation (`evals/isaac/get_video.py`).

Full two-agent sequence:
  1. gantry        — hung on hoist, lowered onto feet, settled, rope released, brief free stand (arms at rest)
  2. walk          — 8 directions {forward, back, left, right, forward-left, forward-right, back-left, back-right},
                     turn in place left, turn in place right, then randomly sampled velocity commands (arms at rest)
  3. arms_still    — robot stands still while arms move to random goals drawn from the training distribution
  4. walk_and_arms — exact replay of phase 2's walking sequence while arms move to random training-distribution goals

Single-agent modes:
  - legs only: phases 1 + 2
  - arms only (pinned pelvis): phase 3
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Gantry lowering & release schedule (matches mdp/prepose.py parameters)
HANG_LIFT = 0.08     # m above floor at episode start
HANG_SLACK = 0.12    # m extra rope slack lowered after feet touch down
HANG_S = 1.0         # s held hung before lowering starts
LOWER_S = 2.0        # s to lower anchor by HANG_LIFT + HANG_SLACK
SETTLE_S = 1.0       # s settled on feet before releasing rope
RELEASE_S = 1.0      # s linear ramp of rope weight share 1 -> 0
FREE_STAND_S = 2.0   # s free standing after release before walking starts

DIAG = 1.0 / math.sqrt(2.0)


@dataclass(frozen=True)
class Segment:
    name: str
    phase: str                            # "gantry" | "walk" | "arms_still" | "walk_and_arms"
    cmd: tuple[float, float, float]       # (vx, vy, wz) in robot body frame
    start: float                          # s from video start
    duration: float                       # s
    arms_active: bool                     # False -> rest pose; True -> training-distribution arm goals

    @property
    def end(self) -> float:
        return self.start + self.duration


def hoist_params(params: dict) -> dict:
    """Configure mdp.prepose_reset for a deterministic gantry lower-and-release start."""
    fixed = lambda v: (v, v)  # noqa: E731
    out = dict(params)
    out.update(
        prob=1.0,
        hung_prob=1.0,
        partial_prob=0.0,
        lift_range=fixed(HANG_LIFT),
        release_now_prob=0.0,
        lower_prob=1.0,
        lower_start_range=fixed(HANG_S),
        lower_duration_range=fixed(LOWER_S),
        lower_slack_range=fixed(HANG_SLACK),
        settle_range=fixed(SETTLE_S),
        release_duration_range=fixed(RELEASE_S),
        sag_prob=0.0,
        fast_vel_prob=0.0,
        pitch_range=(0.0, 0.0),
        roll_range=(0.0, 0.0),
        joint_ranges={k: (0.0, 0.0) for k in params["joint_ranges"]},
    )
    return out


def _sample_random_commands(
    n: int,
    limits: tuple[float, float, float],
    seed: int,
    min_norm: float = 0.15,
) -> list[tuple[str, tuple[float, float, float]]]:
    """Sample n non-trivial (vx, vy, wz) commands uniformly inside the training velocity box."""
    rng = np.random.default_rng(seed)
    vx_max, vy_max, wz_max = limits
    cmds: list[tuple[str, tuple[float, float, float]]] = []
    for i in range(n):
        for _ in range(64):
            vx = float(rng.uniform(-vx_max, vx_max))
            vy = float(rng.uniform(-vy_max, vy_max))
            wz = float(rng.uniform(-wz_max, wz_max))
            if math.sqrt(vx * vx + vy * vy + (0.5 * wz) ** 2) >= min_norm:
                break
        cmds.append((f"random {i + 1}", (round(vx, 3), round(vy, 3), round(wz, 3))))
    return cmds


def walking_moves(
    limits: tuple[float, float, float] = (0.5, 0.5, 1.0),
    speed_scale: float = 0.8,
    random_cmds: int = 4,
    seed: int = 42,
) -> list[tuple[str, tuple[float, float, float]]]:
    """Exact walking move list: 8 directions, turn left, turn right, then random commands."""
    vx = round(limits[0] * speed_scale, 3)
    vy = round(limits[1] * speed_scale, 3)
    wz = round(limits[2] * speed_scale, 3)
    dx = round(vx * DIAG, 3)
    dy = round(vy * DIAG, 3)
    moves: list[tuple[str, tuple[float, float, float]]] = [
        ("forward", (+vx, 0.0, 0.0)),
        ("back", (-vx, 0.0, 0.0)),
        ("left", (0.0, +vy, 0.0)),
        ("right", (0.0, -vy, 0.0)),
        ("forward-left", (+dx, +dy, 0.0)),
        ("forward-right", (+dx, -dy, 0.0)),
        ("back-left", (-dx, +dy, 0.0)),
        ("back-right", (-dx, -dy, 0.0)),
        ("turn left", (0.0, 0.0, +wz)),
        ("turn right", (0.0, 0.0, -wz)),
    ]
    moves.extend(_sample_random_commands(random_cmds, limits, seed))
    return moves


def build_program(
    legs: bool,
    arms: bool,
    limits: tuple[float, float, float] = (0.5, 0.5, 1.0),
    *,
    speed_scale: float = 0.8,
    move_s: float = 3.0,
    stop_s: float = 1.5,
    random_cmds: int = 4,
    still_arm_goals: int = 5,
    arm_goal_s: float = 4.0,
    seed: int = 42,
) -> list[Segment]:
    """Build the ordered list of evaluation video segments."""
    if not (legs or arms):
        raise ValueError("build_program requires legs=True and/or arms=True")

    segs: list[Segment] = []
    t = 0.0

    def add(name: str, phase: str, cmd: tuple[float, float, float], dur: float, arms_active: bool) -> None:
        nonlocal t
        if dur <= 0.0:
            return
        segs.append(Segment(name=name, phase=phase, cmd=cmd, start=t, duration=dur, arms_active=arms_active))
        t += dur

    moves = walking_moves(limits=limits, speed_scale=speed_scale, random_cmds=random_cmds, seed=seed) if legs else []

    # Phase 1: gantry lower and release (arms at rest)
    if legs:
        add("gantry: hang", "gantry", (0.0, 0.0, 0.0), HANG_S, False)
        add("gantry: lowering", "gantry", (0.0, 0.0, 0.0), LOWER_S, False)
        add("gantry: settle", "gantry", (0.0, 0.0, 0.0), SETTLE_S, False)
        add("gantry: release", "gantry", (0.0, 0.0, 0.0), RELEASE_S, False)
        add("gantry: free standing", "gantry", (0.0, 0.0, 0.0), FREE_STAND_S, False)

        # Phase 2: walking sequence with arms at rest
        for name, cmd in moves:
            add(f"walk: {name}", "walk", cmd, move_s, False)
            add("walk: stop", "walk", (0.0, 0.0, 0.0), stop_s, False)

    # Phase 3: standing still while arms move to random training-distribution goals
    if arms and still_arm_goals > 0:
        for i in range(still_arm_goals):
            add(f"arms still: goal {i + 1}/{still_arm_goals}", "arms_still", (0.0, 0.0, 0.0), arm_goal_s, True)

    # Phase 4: replay exact walking sequence while arms move
    if legs and arms:
        for name, cmd in moves:
            add(f"walk + arms: {name}", "walk_and_arms", cmd, move_s, True)
            add("walk + arms: stop", "walk_and_arms", (0.0, 0.0, 0.0), stop_s, True)

    return segs


def duration(segs: list[Segment]) -> float:
    return segs[-1].end if segs else 0.0


def segment_at(segs: list[Segment], t: float) -> Segment:
    for seg in segs:
        if t < seg.end:
            return seg
    return segs[-1]


def arm_goal_steps(segs: list[Segment], dt: float, arm_goal_s: float) -> set[int]:
    """Policy step indices k at which a fresh training-distribution arm goal is drawn.

    Draws at the start of each `arms_still` segment, and every `arm_goal_s` seconds across `walk_and_arms`
    (starting immediately when `walk_and_arms` begins).
    """
    steps: set[int] = set()
    for seg in segs:
        if seg.phase == "arms_still":
            steps.add(int(round(seg.start / dt)))

    wa_segs = [s for s in segs if s.phase == "walk_and_arms"]
    if wa_segs and arm_goal_s > 0.0:
        t0, t_end = wa_segs[0].start, wa_segs[-1].end
        t = t0
        while t < t_end - 1e-6:
            steps.add(int(round(t / dt)))
            t += arm_goal_s
    return steps
