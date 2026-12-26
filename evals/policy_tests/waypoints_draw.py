"""waypoints.npz, drawn once from two earlier case files (python -m evals.policy_tests.waypoints_draw --turns turns/cases.npz
--hands fade/cases.npz --second fade/hands.npz --run <the run they were drawn from> --out waypoints.npz [--seed 3101]).

Of the earlier files it keeps every robot, start and hand goal as they are; a velocity command held for a time becomes the target
it leads to (arc). New here: the near, mid and far targets and the failing readings."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from evals.policy_tests import cases as K
from evals.policy_tests import waypoints as WP

SLOWEST, SLOWEST_TURN = 0.2, 0.3   # m/s, rad/s: the training side's law with its PICKED refuses slower limits; the commands of .12 m/s and .2 rad/s keep their target, not their speed
SIZES = {"near": 240, "mid": 120, "far": 120}
METRES = {"near": (0.05, 0.35), "mid": (0.35, 1.5), "far": (1.5, 4.0)}
HEADING = {"near": (0.1, 0.8), "mid": (0.1, math.pi), "far": (0.1, math.pi)}   # rad, either sign, every second target
SPEEDS = {"near": ((SLOWEST, 0.5), (0.22, 0.5), (0.30, 0.5)), "mid": ((0.5, 1.0),), "far": ((0.5, 1.0),)}   # m/s, rad/s: get_steps' and target_cases' limits
FAILING = {"near": 16, "mid": 24, "far": 24}   # walks repeated with each failing kind
FAULTS = dict(jump=(0.1, 1.0), runaway=(0.2, 2.0), late_s=(0.2, 0.6))   # m, m/s: short_moves.FAULTS; late: this much on top of its delay
LIKE = {"near": 0, "mid": 0, "far": 120}   # the first of the turns test's robots that each group meets
steps = lambda s: np.rint(np.asarray(s) / K.DT).astype(int)  # noqa: E731


def arc(command, seconds):
    """(n, 3): where a constant (vx, vy, wz) leads in `seconds`: x, y, heading in the starting frame (target_odometry.arc)."""
    turn = command[:, 2] * seconds
    small = np.abs(turn) < 1e-4
    safe = np.where(small, 1.0, turn)
    a, b = np.where(small, 1.0, np.sin(safe) / safe), np.where(small, turn / 2, (1.0 - np.cos(safe)) / safe)
    return np.stack([(command[:, 0] * a - command[:, 1] * b) * seconds, (command[:, 0] * b + command[:, 1] * a) * seconds, turn], 1)


def limits(command):
    """(n, 2) a move's own speed is the limit, at least SLOWEST and SLOWEST_TURN; the one it doesn't use as target_cases.py has it."""
    v, w = np.hypot(command[:, 0], command[:, 1]), np.abs(command[:, 2])
    return np.stack([np.where(v > 0, np.maximum(v, SLOWEST), 0.3), np.where(w > 0, np.maximum(w, SLOWEST_TURN), 0.5)], 1)


def walks(r) -> dict:
    out = {k: [] for k in ("rel", "limits", "group", "robot")}
    for name, n in SIZES.items():
        spread = lambda: r.permutation((np.arange(n) + r.uniform(size=n)) / n)  # noqa: E731,B023   one in each n-th part
        bearing, size = spread() * 2 * math.pi, spread() * (METRES[name][1] - METRES[name][0]) + METRES[name][0]
        half = r.permutation(n)   # every second one turns, half of these to each side
        turn = np.where(half % 2 == 0, 0.0, np.where(half % 4 == 1, 1.0, -1.0) * r.uniform(*HEADING[name], n))
        out["rel"].append(np.stack([size * np.cos(bearing), size * np.sin(bearing), turn], 1))
        out["limits"].append(np.array([SPEEDS[name][i % len(SPEEDS[name])] for i in range(n)]))
        out["group"].append(np.full(n, WP.GROUPS.index(name)))
        out["robot"].append(LIKE[name] + np.arange(n))
    return {k: np.concatenate(v) for k, v in out.items()}


def model(like: dict, cfg: dict, joints) -> dict:
    """The one model's values, (1, ...) each, for everything of the robots but their start and their hand goals."""
    p, shape = cfg["events"]["joint_friction"]["params"], lambda k: (1, *like[k].shape[1:])
    out = {k: np.ones(shape(k)) for k in ("friction_static", "friction_dynamic", "arm_mass_scale", "gain", "strength")}
    out |= {k: np.zeros(shape(k)) for k in ("torso_kg", "payload_kg", "encoder_rad", "imu_bias_deg", "imu_lag_s", "gyro_bias", "vib_gain", "vib_phase")}
    out |= {"vib_hz": np.array([20.0]), "drive_rigid": np.zeros(1, bool), "delay_steps": np.ones(1, int), "delay_s": np.array([float(cfg["sim"]["dt"])])}
    out |= {k: np.full((1, 2), x) for k, x in (("drive_J", 0.08), ("drive_k", 2000.0), ("drive_c", 10.0))}   # evals/mujoco/drive20.json
    out |= {k: np.array([[float(p[k].get(x, 0.0)) for x in joints]]) for k in ("coulomb_nm", "viscous_nms")}
    want = {k for k in like if not k.startswith(("start_", "goal_"))}
    if set(out) != want:
        raise SystemExit(f"the robots have other values now: {set(out) ^ want}")
    return out


def build(turns: dict, hands: dict, second: dict, cfg: dict, seed: int) -> dict:
    n, row = len(turns["test"]), ("test", "command", "on", "off", "end", "goal_at", "direction", "push_from", "push_to", "push_arm", "push_n")
    own = [k for k, v in turns.items() if v.ndim and len(v) == n and k not in row]
    for k in ("trip_low", "trip_high", "trip_dq", "trip_tau", "joints", "payload_offset"):
        if not np.array_equal(turns[k], hands[k]):
            raise SystemExit(f"the two files differ in {k}")
    assert (turns["goal_at"] == 0).all() and (hands["goal_at"] == 0).all() and (turns["push_from"] < 0).all() and (hands["push_from"] < 0).all()
    like = {k: np.concatenate([turns[k], hands[k]]) for k in own}
    rt, rf = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    one = walks(rt)
    nominal = WP.W.L.nominal(one["rel"], one["limits"])
    one["at"] = np.full(len(nominal), steps(WP.SETTLE_S))
    one["by"] = one["at"] + steps(np.ceil(1.3 * nominal + 3.0))
    one["end"], one["hands_at"] = one["by"] + steps(WP.STAND_S), np.full(len(nominal), -1)
    m = len(nominal)
    for name, c, first, new in (("turn", turns, 0, None), ("hands", hands, n, second["at"])):
        k = len(c["on"])
        more = {"rel": arc(c["command"], (c["off"] - c["on"]) * K.DT), "limits": limits(c["command"]), "group": np.full(k, WP.GROUPS.index(name)), "robot": first + np.arange(k),
                "at": c["on"], "by": c["end"] if new is None else new, "end": c["end"], "hands_at": np.full(k, -1) if new is None else new}
        one = {key: np.concatenate([one[key], more[key]]) for key in one}
    N = len(one["at"])
    # the walks that are repeated with a failing reading: spread over each group; the same moment, direction and size for each kind
    picks = np.concatenate([np.flatnonzero(one["group"] == WP.GROUPS.index(g))[np.linspace(0, SIZES[g] - 1, k).round().astype(int)] for g, k in FAILING.items()])
    p, angle, u = len(picks), rf.uniform(0, 2 * math.pi, len(picks)), rf.uniform(size=len(picks))
    assert picks.max() < m
    when = np.maximum(steps(rf.uniform(0.05, 1.0, p) * nominal[picks]), 1)   # from the target on; the nominal time includes the settling
    kinds, idx = np.tile(np.arange(1, len(WP.KINDS)), p), np.repeat(np.arange(p), len(WP.KINDS) - 1)
    size = sum((kinds == WP.KINDS.index(k)) * (FAULTS[k][0] + u[idx] * (FAULTS[k][1] - FAULTS[k][0])) for k in ("jump", "runaway"))
    late = (kinds == WP.KINDS.index("late")) * steps(FAULTS["late_s"][0] + u[idx] * (FAULTS["late_s"][1] - FAULTS["late_s"][0]))
    rows = np.r_[np.arange(N), np.arange(N), picks[idx]]
    pad = lambda x: np.concatenate([np.zeros((2 * N, *x.shape[1:]), x.dtype), x])  # noqa: E731
    out = {f"row_{k}": v[rows] for k, v in one.items()}
    out |= {"row_set": np.repeat([0, 1, 2], [N, N, len(idx)]), "row_twin": rows, "row_fault": pad(kinds), "row_fault_at": pad(when[idx]), "row_fault_late": pad(late),
            "row_fault_push": pad(size[:, None] * np.stack([np.cos(angle), np.sin(angle)], 1)[idx])}
    out = {k: v.astype(np.int16) if v.dtype.kind == "i" else v for k, v in out.items()}
    out |= {f"robot_{k}": v for k, v in like.items()} | {f"model_{k}": v for k, v in model(like, cfg, [str(x) for x in turns["joints"]]).items()}
    out |= {f"hands_{k}": second[k] for k in ("pose", "q", "drop")} | {k: turns[k] for k in ("trip_low", "trip_high", "trip_dq", "trip_tau", "joints", "payload_offset")}
    return out | {"seed": np.array(seed), "law": np.array(WP.sha(WP.FILES["law"])), "from_turns": np.array(K.digest(turns)), "from_hands": np.array(K.digest(hands))}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("turns", "hands", "second", "run", "out"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3101)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: the cases are drawn once; give another name")
    np.savez_compressed(a.out, **build(K.load(a.turns), K.load(a.hands), K.load(a.second), K.read_env(a.run), a.seed))
    c = WP.load(a.out)
    print(f"{a.out}: {c['digest']}, {a.out.stat().st_size / 1e6:.2f} MB, {len(c['row'])} rows, longest {c['end'].max() * K.DT:.0f} s, all together {c['end'].sum() * K.DT / 60:.0f} min")
    for s, name in enumerate(WP.SETS):
        key, what = ("fault", WP.KINDS) if name == "readings" else ("group", WP.GROUPS)
        of = lambda i: (c["set"] == s) & (c[key] == i)  # noqa: E731,B023
        print(f"  {name}: " + ", ".join(f"{x} {of(i).sum()} ({c['end'][of(i)].sum() * K.DT / 60:.0f} min)" for i, x in enumerate(what) if of(i).any()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
