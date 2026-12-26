"""Steps: does the robot end up where it was told to, and stay there? The moves of GOLEM's step skill and navigation.

    python -m evals.mujoco.legs.get_steps --export <dir> --out <base> [--colliders full|old] [--tau 0.25] [--mirrored]
        [--arms goal|rest]

Each robot stands for SETTLE_S holding one arm goal within standing reach (--arms rest: the arms at their rest pose), then does PER_EPISODE moves: one velocity command
(DIRECTIONS x SPEEDS) held for one of HOLDS seconds, then zero for STOP_S. Every move of the grid is done --repeats times, in
an order drawn per repeat.

**Where it should end.** The command's integral from the move's start, in the pelvis's horizontal frame there: speed x hold
time. A command low-pass delays the start and coasts at the stop by the same distance, so it moves this point nowhere, and
settings with different filters compare fairly.

`steps`: the walks of at most STEP_M and the turns of at most STEP_RAD asked, the moves the step skill makes; a move that ended
in a fall, or was never made after one, counts as an infinite miss there. Per move, the pelvis's pose over the last REST_S of the stop against that point: x (along the pelvis's heading at the start),
y (left) and yaw. `miss` is the horizontal distance. Also the travel after the command's end (walk-on), the travel along the
command over what was asked (ratio) and the pelvis's rms speed at rest. bias_right / bias_right_turn: minus the mean y / yaw
over all moves, whose directions are mirrored pairs: 0 for a robot without a side. Holds of at least STEADY_S also give the
steady velocity after SKIP_S (in the heading at each step) less the command: `steady`, forward, left and yaw rate. `phase` is
the gait clock's when the low-passed command falls under the standing gate.

Seeds: robot e starts from seed + e, so seeds closer than the number of episodes share most robots; use seeds 1000 apart.

--tau: another time constant of the command low-pass than the run's (s; 0: none). --mirrored: the legs' action is the mean of
the policy's and of its mirror image's (symmetry.LegsMirrorSpec, each with its own LSTM state): a policy without a side.

Legs that also see a target get the plain speeds with no target there: --target_inputs zero: all 8 inputs 0; neutral: no way left (0, cosine 1)
and the middle limits of the training, inputs they know; ahead: a target that stays AHEAD in front of the robot, the way the speed points,
with the speed as its limits (no lower than training's), and none left once the speed is 0; ahead_low: the same with the speed itself as the limits, however low, and pure turns as neutral. The json's `follow` is the steady speed done over the one asked, and its error.
"""

import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np

S = math.sqrt(0.5)
DIRECTIONS = {"forward": (1, 0, 0), "back": (-1, 0, 0), "left": (0, 1, 0), "right": (0, -1, 0), "forward_left": (S, S, 0),
              "forward_right": (S, -S, 0), "turn_left": (0, 0, 1), "turn_right": (0, 0, -1)}
SPEEDS = ((0.12, 0.2), (0.22, 0.3), (0.30, 0.5))  # m/s for the walks, rad/s for the turns
HOLDS = (0.7, 1.5, 3.0, 5.0)
SETTLE_S, STOP_S, REST_S, PER_EPISODE = 4.0, 3.0, 0.5, 6
STEADY_S, SKIP_S = 3.0, 1.5
STEP_M, STEP_RAD = 0.35, 0.6
GRID = [(d, s, h) for d in DIRECTIONS for s in range(len(SPEEDS)) for h in HOLDS]


def moves_of(episode: int, repeats: int, seed: int) -> list[tuple]:
    """The episode's PER_EPISODE moves: each repeat is a shuffled pass over GRID, cut into episodes."""
    per_repeat = len(GRID) // PER_EPISODE
    order = np.random.default_rng([seed, episode // per_repeat]).permutation(len(GRID))
    k = episode % per_repeat
    return [GRID[i] for i in order[k * PER_EPISODE:(k + 1) * PER_EPISODE]]


def command(move) -> np.ndarray:
    d, s, _ = move
    v, w = SPEEDS[s]
    return np.array(DIRECTIONS[d], float) * (v, v, w)


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def relative(start: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """pose (..., 3: x, y, yaw) in start's (3,) horizontal frame."""
    d, c, s = pose[..., :2] - start[:2], math.cos(start[2]), math.sin(start[2])
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], wrap(pose[..., 2] - start[2])], -1)


def steady(track: np.ndarray, cmd: np.ndarray, dt: float) -> list[float]:
    """The mean velocity over track (T, 3: x, y, yaw) in the heading at each step, less the command."""
    d, yaw = np.diff(track[:, :2], axis=0) / dt, track[:-1, 2]
    v = np.stack([np.cos(yaw) * d[:, 0] + np.sin(yaw) * d[:, 1], -np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 1],
                  wrap(np.diff(track[:, 2])) / dt], -1)
    return (v.mean(0) - cmd).tolist()


class PlainSpeed:
    """In the place of sim.walk (evals/common/target_walk.py): the sim's own low-passed velocity command, and target inputs that never change."""

    def __init__(self, sim, inputs):
        self.sim, self.inputs = sim, inputs

    @property
    def command(self):
        return self.sim.cmd_filtered[None]

    @property
    def walking(self):
        return np.array([bool(np.any(self.sim.vel_cmd))])

    def seen(self):
        v, low = np.asarray(self.sim.vel_cmd, float), self.inputs == "ahead_low"
        if TARGET_INPUTS[self.inputs] or (low and v[2] and not v[:2].any()):
            return np.array([TARGET_INPUTS["neutral" if low else self.inputs]])
        from evals.common.target_walk import L
        speed, turn = np.linalg.norm(v[:2]), abs(v[2])
        way = np.array([[*(v[:2] / max(speed, 1e-9) * AHEAD[0]), np.sign(v[2]) * AHEAD[1]]])
        return L.inputs(way, np.where(low & (np.array([[speed, turn]]) > 0), [[speed, turn]], np.maximum([[speed, turn]], L.least(L.PICKED["slowest"]))))

    def step(self, pose):
        pass


TARGET_INPUTS = {"zero": (0.0,) * 8, "neutral": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.35, 0.65), "ahead": None, "ahead_low": None}
AHEAD = (1.5, 1.0)  # m, rad


class Mirrored:
    """The mean of the legs policy's action and of its mirror image's."""

    def __init__(self, make_actor, spec):
        self.a, self.b, self.spec = make_actor(), make_actor(), spec

    def reset_state(self):
        self.a.reset_state()
        self.b.reset_state()

    def __call__(self, x):
        return 0.5 * (self.a(x) + self.spec.mirror_act(self.b(self.spec.mirror_obs(x))))


def mirror_spec(terms):
    from evals.mujoco import common as C
    file = C.REPO / "source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/symmetry.py"
    m = importlib.util.module_from_spec(importlib.util.spec_from_file_location("legs_symmetry", file))
    m.__spec__.loader.exec_module(m)
    return m.LegsMirrorSpec(terms)


def job(spec):
    import torch

    from evals.mujoco import runner as R
    from evals.mujoco.policy import combined_settings
    torch.set_num_threads(1)
    e, a = spec
    settings = combined_settings(a["export"], a["export"])
    if a["tau"] is not None:
        settings["command_filter_tau"] = a["tau"]
    sim = R.make_sim(settings, a["export"], a["export"], a["plant"], drive=a["drive"])
    if a["mirrored"]:
        sim.actors["legs"] = Mirrored(lambda: R.actor(a["export"], "legs"), mirror_spec(sim.obs_terms["legs"]))
    sim.track_moves, sim.no_distance, sim.odometry_case = True, a["no_distance"], (a["seed"], e)
    if "target" in sim.obs_terms["legs"]:
        sim.walk = PlainSpeed(sim, a["target_inputs"])
    sim.reset(np.random.default_rng(a["seed"] + e))
    R.reset_actors(sim)
    pool = R.GoalPool(settings)
    if a["arms"] == "goal":
        sim.set_arm_goal(*pool.draw(np.random.default_rng(a["seed"] + 10_000 + e), where=[(m & 1) != 0 for m in pool.masks]))
    n = lambda s: int(round(s / sim.policy_dt))  # noqa: E731
    obs, phase = sim.observations(), None

    def run(cmd, steps):
        nonlocal obs
        nonlocal phase
        out = np.zeros((steps, 3))
        sim.vel_cmd = np.asarray(cmd, float)
        for k in range(steps):
            before = math.atan2(*(float(x[0]) for x in sim.gait()))
            obs = sim.step(obs)
            if phase is None and not np.any(cmd) and np.linalg.norm(sim.observed_cmd()) < sim.zero_cmd_eps:
                phase = before
            if R.fell(sim):
                return None
            p, q = sim.root()
            out[k] = (*p[:2], math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        return out

    rows, last = [], run((0, 0, 0), n(SETTLE_S))
    for move in moves_of(e, a["repeats"], a["seed"]):
        row = {"episode": e, "direction": move[0], "speed": move[1], "hold": move[2], "fell": True}
        rows.append(row)
        if last is None:  # fell before: this move was never made
            row["made"] = False
            continue
        row["made"], start, cmd = True, last[-1], command(move)
        walk = run(cmd, n(move[2]))
        phase = None
        last = None if walk is None else run((0, 0, 0), n(STOP_S))
        if last is None:
            continue
        rest = last[-n(REST_S):]
        rel = relative(start, rest)
        end = np.array([rel[:, 0].mean(), rel[:, 1].mean(), math.atan2(np.sin(rel[:, 2]).mean(), np.cos(rel[:, 2]).mean())])
        asked = cmd * move[2]
        error = end - asked
        error[2] = wrap(error[2])
        on = relative(walk[-1], rest).mean(0)
        row.update(fell=False, error=error.tolist(), miss=float(np.hypot(*error[:2])), walk_on=float(np.hypot(*on[:2])),
                   ratio=float(end @ asked / (asked @ asked)),
                   phase=phase, steady=steady(walk[n(SKIP_S):], cmd, sim.policy_dt) if move[2] >= STEADY_S else None,
                   rest_speed=float(np.sqrt((np.diff(rest[:, :2], axis=0) ** 2).sum(1).mean()) / sim.policy_dt))
    return rows


def summary(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r["fell"]]
    E, miss = np.array([r["error"] for r in ok]), np.array([r["miss"] for r in ok])
    yaw = np.abs(E[:, 2])
    p = lambda x, q: float(np.percentile(x, q))  # noqa: E731
    out = {"moves": len(rows), "falls": sum(r["fell"] and r["made"] for r in rows), "not_made": sum(not r["made"] for r in rows),
           "miss_median": p(miss, 50), "miss_p95": p(miss, 95), "yaw_median": p(yaw, 50), "yaw_p95": p(yaw, 95),
           "share_3cm_005rad": float(((miss <= 0.03) & (yaw <= 0.05)).sum() / len(rows)),
           "share_4cm_008rad": float(((miss <= 0.04) & (yaw <= 0.08)).sum() / len(rows)),
           "walk_on_median": p([r["walk_on"] for r in ok], 50), "walk_on_p90": p([r["walk_on"] for r in ok], 90),
           "rest_speed_p95": p([r["rest_speed"] for r in ok], 95),
           "bias_forward": float(E[:, 0].mean()), "bias_right": float(-E[:, 1].mean()), "bias_right_turn": float(-E[:, 2].mean())}
    V = np.array([r["steady"] for r in ok if r["steady"] is not None])
    out["steady_bias"] = {"forward": float(V[:, 0].mean()), "right": float(-V[:, 1].mean()), "turn_right": float(-V[:, 2].mean())}
    out["follow"] = {}
    for d in DIRECTIONS:
        k = [r for r in ok if r["direction"] == d and r["steady"] is not None]
        if k:
            asked, off = np.array([command((d, r["speed"], 0)) for r in k]), np.array([r["steady"] for r in k])
            out["follow"][d] = {"n": len(k), "done": float(np.median(((asked + off) * asked).sum(1) / (asked**2).sum(1))),
                                "error": float(np.sqrt((off[:, :2] ** 2).sum(1).mean())), "turn_error": float(np.sqrt((off[:, 2] ** 2).mean()))}
    out["steps"] = {}
    for kind, limit in (("walks", STEP_M), ("turns", STEP_RAD)):
        short = [r for r in rows if ("turn" in r["direction"]) == (kind == "turns")
                 and SPEEDS[r["speed"]][kind == "turns"] * r["hold"] <= limit + 1e-9]
        far = np.array([math.inf if r["fell"] else r["miss"] for r in short])
        off = np.array([math.inf if r["fell"] else abs(r["error"][2]) for r in short])
        if len(short):
            q = lambda x, k: float(np.sort(x)[min(int(math.ceil(k * len(x))) - 1, len(x) - 1)])  # noqa: E731  (inf-safe)
            out["steps"][kind] = {"n": len(short), "miss_median": q(far, 0.5), "miss_p95": q(far, 0.95), "yaw_median": q(off, 0.5),
                                  "yaw_p95": q(off, 0.95), "share_4cm_008rad": float(((far <= 0.04) & (off <= 0.08)).mean())}
    out["directions"] = {}
    for d in DIRECTIONS:
        k = [i for i, r in enumerate(ok) if r["direction"] == d]
        if not k:  # a trial's few episodes
            continue
        out["directions"][d] = {"n": len(k), "miss_p95": p(miss[k], 95), "mean": E[k].mean(0).tolist(), "sd": E[k].std(0).tolist(),
                                "ratio": {f"{SPEEDS[s][0 if 'turn' not in d else 1]:g}": float(np.median(
                                    [ok[i]["ratio"] for i in k if ok[i]["speed"] == s])) for s in range(len(SPEEDS))
                                    if any(ok[i]["speed"] == s for i in k)}}
    return out


def markdown(res: dict) -> str:
    s, a = res["summary"], res["conditions"]
    head = (f"# Steps (mujoco): {a['export']}\n\n{s['moves']} moves, command filter {a['tau_used']:g} s, mirrored {a['mirrored']},"
            f" colliders {a['colliders']}, plant {a['plant']}, drive {a['drive']}, arms {a['arms']}, seed {a['seed']}.\n\n| | |\n|---|---|\n")
    cm = lambda x: f"{100 * x:.1f} cm"  # noqa: E731
    body = [("Distance from the asked stop point, median / p95", f"{cm(s['miss_median'])} / {cm(s['miss_p95'])}"),
            ("Heading error, median / p95", f"{s['yaw_median']:.3f} / {s['yaw_p95']:.3f} rad"),
            ("Moves within 3 cm and 0.05 rad", f"{100 * s['share_3cm_005rad']:.0f} %"),
            ("Moves within 4 cm and 0.08 rad", f"{100 * s['share_4cm_008rad']:.0f} %"),
            ("Travel after the command's end, median / p90", f"{cm(s['walk_on_median'])} / {cm(s['walk_on_p90'])}"),
            ("Mean error over mirrored moves: forward, right, turned right",
             f"{cm(s['bias_forward'])}, {cm(s['bias_right'])}, {s['bias_right_turn']:.3f} rad"),
            ("Steady velocity less the command, mean over mirrored moves: forward, right, turning right",
             f"{100 * s['steady_bias']['forward']:.1f}, {100 * s['steady_bias']['right']:.1f} cm/s,"
             f" {s['steady_bias']['turn_right']:.3f} rad/s"),
            ("Falls (moves never made after one)", f"{s['falls']} ({s['not_made']})")]
    for kind, v in s["steps"].items():
        body.insert(0, (f"**{'Walks' if kind == 'walks' else 'Turns'} of at most {f'{STEP_M} m' if kind == 'walks' else f'{STEP_RAD} rad'}"
                        f" ({v['n']})**: distance median / p95; heading median / p95; within 4 cm and 0.08 rad",
                        f"{cm(v['miss_median'])} / {cm(v['miss_p95'])}; {v['yaw_median']:.3f} / {v['yaw_p95']:.3f} rad;"
                        f" {100 * v['share_4cm_008rad']:.0f} %"))
    rows = ["", "| Direction | p95 miss | mean error x / y / yaw | sd | travelled / asked per speed |", "|---|---|---|---|---|"]
    for d, v in s["directions"].items():
        m, sd = v["mean"], v["sd"]
        rows.append(f"| {d} | {cm(v['miss_p95'])} | {100 * m[0]:+.1f} / {100 * m[1]:+.1f} cm / {m[2]:+.3f} |"
                    f" {100 * sd[0]:.1f} / {100 * sd[1]:.1f} cm / {sd[2]:.3f} | "
                    + ", ".join(f"{k}: {x:.2f}" for k, x in v["ratio"].items()) + " |")
    return head + "\n".join(f"| {k} | {v} |" for k, v in body) + "\n" + "\n".join(rows) + "\n"


def main() -> int:
    from concurrent.futures import ProcessPoolExecutor

    from evals.common import conditions as C
    from evals.mujoco import colliders as COL
    from evals.mujoco.policy import combined_settings
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", required=True, help="The policy's export folder (legs and arms).")
    p.add_argument("--out", required=True)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--episodes", type=int, help="Only the first N episodes (a trial).")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--tau", type=float)
    p.add_argument("--mirrored", action="store_true")
    p.add_argument("--no_distance", action="store_true", help="A policy that sees its distance to the target gets 0 instead.")
    p.add_argument("--target_inputs", default="zero", choices=list(TARGET_INPUTS), help="What legs that also see a target get in its inputs.")
    p.add_argument("--arms", default="goal", choices=["goal", "rest"])
    p.add_argument("--plant", default="robocasa", choices=["robocasa", "isaac"])
    p.add_argument("--drive", default="on", choices=["on", "off"])
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    COL.add_argument(p)
    a = p.parse_args()
    a.export = os.path.abspath(a.export)
    episodes = a.episodes or a.repeats * len(GRID) // PER_EPISODE
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for part in pool.map(job, [(e, vars(a)) for e in range(episodes)]) for r in part]
    used = float(combined_settings(a.export, a.export)["command_filter_tau"]) if a.tau is None else a.tau
    res = {"conditions": {**vars(a), "tau_used": used, "code_commit": C.commit()}, "summary": summary(rows), "moves": rows}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out + ".json", "w"))
    open(a.out + ".md", "w").write(markdown(res))
    print(markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
