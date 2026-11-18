"""The walking test's command schedule and its scoring, shared by its Isaac side (eval_sim2sim_walk.py) and its
MuJoCo side (eval_walk_mujoco.py). numpy only, so the Isaac tools can import it before AppLauncher.

A schedule is "stand:S" and "walk:S:vx:vy:wz" items (seconds; m/s and rad/s in the pelvis frame), run in order.
Each side records, per policy step, the item it is in, the pelvis velocity in its own heading frame (vx, vy, wz)
and whether that step counts (not within SETTLE_AFTER_FALL_S of a restart after a fall). A segment's score is the
mean velocity over its counted steps after TRANSIENT_S, and its tracking ratio: the mean velocity's component along
the command over the command's norm, taken on the linear part when the command moves and on the yaw rate when it
only turns. Stand segments report the mean speed instead.
"""

from __future__ import annotations

import json

import numpy as np

DEFAULT_SCHEDULE = ("stand:2,walk:8:0.5:0:0,stand:2,walk:6:-0.4:0:0,stand:2,walk:6:0:0.25:0,stand:2,walk:6:0:-0.25:0,"
                    "stand:2,walk:5:0:0:0.4,stand:2,walk:8:0.3:0:0.3,stand:2,walk:6:0.7:0:0,stand:2,walk:6:0.5:0:0,stand:2")
TRANSIENT_S = 1.0            # s at the start of each segment that don't count: the robot is still changing speed
SETTLE_AFTER_FALL_S = 2.0    # s after a restart that don't count


def parse_schedule(text: str) -> list[dict]:
    events = []
    for item in text.split(","):
        p = item.split(":")
        if p[0] == "stand":
            events.append({"cmd": [0.0, 0.0, 0.0], "duration": float(p[1])})
        elif p[0] == "walk":
            events.append({"cmd": [float(v) for v in p[2:5]], "duration": float(p[1])})
        else:
            raise ValueError(f"schedule item {item!r}: expected stand:S or walk:S:vx:vy:wz")
    return events


def event_index(events: list[dict], t: float) -> int:
    """The item running at time t (s since the start)."""
    starts = np.cumsum([0.0] + [e["duration"] for e in events])
    return int(np.searchsorted(starts, t + 1e-9, side="right") - 1)


def score(events: list[dict], ev: np.ndarray, vel: np.ndarray, counted: np.ndarray, falls: list[int],
          dt: float) -> list[dict]:
    """One env's segments. ev (T,) item per step, vel (T, 3) pelvis velocity, counted (T,) bool, falls: the item
    of each fall."""
    out = []
    for i, e in enumerate(events):
        idx = np.nonzero(ev == i)[0]
        idx = idx[int(round(TRANSIENT_S / dt)):]
        idx = idx[counted[idx]]
        cmd = np.asarray(e["cmd"])
        row = {"index": i, "cmd": e["cmd"], "falls": int(sum(f == i for f in falls)), "steps": int(len(idx))}
        if len(idx) == 0:
            out.append(row | {"vel": None, "ratio": None, "speed": None})
            continue
        v = vel[idx].mean(axis=0)
        row["vel"] = [round(float(x), 4) for x in v]
        if np.linalg.norm(cmd[:2]) > 1e-6:
            row["ratio"] = round(float(v[:2] @ cmd[:2] / (cmd[:2] @ cmd[:2])), 3)
        elif abs(cmd[2]) > 1e-6:
            row["ratio"] = round(float(v[2] / cmd[2]), 3)
        else:
            row["ratio"] = None
        row["speed"] = round(float(np.linalg.norm(v[:2])), 4)
        out.append(row)
    return out


def summarize(per_env: list[list[dict]]) -> list[dict]:
    """The mean over envs of each segment's velocity and ratio (envs where it has counted steps), falls summed."""
    rows = []
    for i, first in enumerate(per_env[0]):
        segs = [env[i] for env in per_env]
        has = [s for s in segs if s["vel"] is not None]
        row = {"index": i, "cmd": first["cmd"], "vel": None, "ratio": None, "speed": None,
               "falls": sum(s["falls"] for s in segs), "envs_counted": len(has)}
        if has:
            row["vel"] = [round(float(x), 4) for x in np.mean([s["vel"] for s in has], axis=0)]
            row["speed"] = round(float(np.mean([s["speed"] for s in has])), 4)
            if has[0]["ratio"] is not None:
                row["ratio"] = round(float(np.mean([s["ratio"] for s in has])), 3)
        rows.append(row)
    return rows


def write(path, side: str, meta: dict, per_env: list[list[dict]]) -> dict:
    result = {"side": side, **meta, "segments": summarize(per_env), "per_env": per_env}
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    return result


def table(results: list[dict]) -> str:
    """Walk segments side by side: command, then each result's mean velocity, tracking ratio and falls."""
    head = f"{'command vx vy wz':>20s}" + "".join(f" | {r['side']:>30s}" for r in results)
    lines = [head, "-" * len(head)]
    for i, seg in enumerate(results[0]["segments"]):
        cmd = "{:+.2f} {:+.2f} {:+.2f}".format(*seg["cmd"])
        cells = []
        for r in results:
            s = r["segments"][i]
            if s["vel"] is None:
                cells.append(f"{'no counted steps':>30s}")
                continue
            what = f"ratio {s['ratio']:+.2f}" if s["ratio"] is not None else f"drift {s['speed']:.2f} m/s"
            cells.append(f"{'{:+.2f} {:+.2f} {:+.2f}'.format(*s['vel'])}  {what:>13s}  {s['falls']}F".rjust(30))
        lines.append(f"{cmd:>20s}" + "".join(f" | {c}" for c in cells))
    return "\n".join(lines)
