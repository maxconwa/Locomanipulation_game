"""Targets: does the robot walk to an x, y, heading, stand there, and follow a route? In MuJoCo, on target_cases.py's file.

    python -m evals.mujoco.legs.get_targets --export <dir> --cases evals/common/target_cases.npz --out <base> [--only steps:16]
        [--picked | --gain 1 --slowest 1 --lowpass 0] [--correction off] [--robots varied] [--carry] [--hands] [--blind]

A policy trained on targets sees them; one trained on velocity commands is driven by the same law from the same odometry
(--gain, --slowest, --lowpass: its best values, picked on other cases). Scored over the last REST_S of each target's fixed
time. The law's settings are those the export was trained with, if it names any. miss: from where the user asked it, off the true start pose; miss_floor: from where the odometry put it. A target after a
fall was never tried and counts as failed. Trips: the safety layer's limits, looked at once a policy step."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from evals.common import target_cases as T
from evals.common.target_walk import GUARD, ODOMETRY, C, L, TargetWalk

REST_S, AT_REST = 0.5, 0.05
LOSE_S = 5.0  # s without a target (--lose)
HANDS_S, UNLOADED = 4.0, 0.05  # s per hand goal after arriving (--hands); a foot carries less than this share of the weight


def pose_of(sim):
    p, q = sim.root()
    return np.array([p[0], p[1], math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))])


def off_route(track, line):
    a, ab = line[:-1], np.diff(line, axis=0)
    t = np.clip(((track[:, None] - a) * ab).sum(2) / np.maximum((ab**2).sum(1), 1e-9), 0, 1)
    return np.linalg.norm(track[:, None] - a - t[..., None] * ab, axis=2).min(1)


def job(spec):
    import torch

    from evals.mujoco import runner as R
    from evals.mujoco.policy import combined_settings
    from evals.policy_tests.mujoco import trip_shares
    torch.set_num_threads(1)
    e, a = spec
    every = T_load(a["cases"])
    c = {k: v[e] for k, v in every.items() if v.ndim}
    settings = combined_settings(a["export"], a["export"])
    if settings.get("clock_rule"):
        raise SystemExit(f"{a['export']}: its gait clock runs on by a rule of its own training that isn't here; the scores would not be its own")
    if a["correction"] == "off":
        settings["arm_residual_scales"] = [0.0] * len(settings["arm_residual_scales"])
    sim = build(e, a, settings)
    seed, dt = int(every["seed"]), sim.policy_dt
    sim.odometry_case = (seed, e)  # a policy that reads its distance: the same delays and noise as in Isaac
    sim.walk = walk = TargetWalk(ODOMETRY, dt, [e], seed, gain=a["gain"], slowest=a["slowest"], lowpass_s=a["lowpass"], near=tuple(a["near"]) if a["near"] else None, settle_s=a["settle"], tries=a["tries"], turns=a["turns"], aim=tuple(a["aim"]), learn=a["learn"], guard=GUARD if a["guard"] else None,
                                 carry={**C.CARRY, "episodes": a["carry_share"]} if a["carry"] else None, final=a["final"], reopen=tuple(a["reopen"]) if a["reopen"] else None)
    (sim.start if a["robots"] == "varied" else sim.reset)(np.random.default_rng(seed + e))
    R.reset_actors(sim)
    walk.zeros = ((settings.get("target") or {}).get("law") or {}).get("none") == "zeros"
    if a["goals"]:
        g = T_load(a["goals"])
        sim.set_arm_goal(g["poses"][e], g["joints"][e])
    else:
        sim.set_arm_goal(*draw_goal(R.GoalPool(settings), seed, e))
    with np.load(a["limits"]) as f:
        limits = {k: f[k] for k in ("trip_low", "trip_high", "trip_dq", "trip_tau")}
    walk.give([pose_of(sim)], np.zeros((1, 1, 2)), 0.0, [1], [[0.5, 1.0]])
    obs, over, loads, weight = sim.observations(), False, [], float(sim.m.body_mass.sum() * -sim.m.opt.gravity[2])
    moves = hand_goals(a["limits"]) if a["hands"] else []
    least = L.least(a["slowest"])  # a slower limit was never kept: it is given as what the law makes of it
    n = lambda s: int(round(s / dt))  # noqa: E731

    def run(steps):
        nonlocal obs, over
        track, hands, asked, trips, came = np.zeros((steps, 3)), np.zeros(steps), np.zeros(steps, bool), 0, None
        for k in range(steps):
            if a["carry"]:
                push(sim, walk.force[0])
            obs = sim.step(obs)
            if R.fell(sim):
                return None
            track[k], hands[k] = pose_of(sim), R.wrist_errors(sim)[0].mean()
            asked[k] = np.linalg.norm(walk.command[0]) > 1e-6
            worst = trip_shares(sim.measured_q(), sim.measured_dq(), sim.last_tau, limits)[0]
            now = bool(worst[0] > 0 or (worst[1:] > 1).any())
            trips, over = trips + (now and not over), now
            if moves:
                loads.append(sim.foot_forces().min() / weight)
            came = came if came is not None or not walk.arrived[0] else k * dt
        return track, hands, asked, trips, came
    rows, standing = [], run(n(T.SETTLE_S))
    toppled = standing is None  # before its first target: that one counts as a fall
    for i in range(int(c["targets"])):
        row = {"robot": e, "group": T.GROUPS[int(c["group"])], "target": i, "distance": float(np.linalg.norm(c["points"][i, c["count"][i] - 1])), "turn": float(c["end"][i]),
               "seconds": float(c["seconds"][i]), "fell": True, "tried": standing is not None or (toppled and i == 0)}
        rows.append(row)
        if standing is None:
            continue
        start = pose_of(sim)
        walk.give([start], c["points"][i][None], c["end"][i], [c["count"][i]], [np.maximum(c["limits"][i], least)], clock=c["clock"][i])
        if a["lose"]:  # under way the target is taken away: how far does it go on, does it fall
            at = np.random.default_rng([seed, e, i, 80]).uniform(0.1, 0.7) * walk.plan[0, 2]
            standing = run(max(n(at), 1))
            row.update(lost=False, before=standing is None)
            if standing is None:
                continue
            if walk.arrived[0]:  # already there: nothing to lose
                row["fell"] = False
                continue
            lost_at, row["lost"], row["speed"] = pose_of(sim), True, float(np.linalg.norm(walk.command[0, :2]))
            walk.lose()
            standing = run(n(LOSE_S))
            if standing is not None:
                away, rest = np.linalg.norm(standing[0][:, :2] - lost_at[:2], axis=1), standing[0][-n(REST_S):]
                row.update(fell=False, went_on=float(away[-1]), went_on_most=float(away.max()), rest_speed=float(np.sqrt((np.diff(rest[:, :2], axis=0) ** 2).sum(1).mean()) / dt))
            continue
        standing = run(n(c["seconds"][i]))
        if standing is None:
            continue
        track, hands, asked, trips, came = standing
        rest = track[-n(REST_S):]
        mean = np.r_[rest[:, :2].mean(0), math.atan2(np.sin(rest[:, 2]).mean(), np.cos(rest[:, 2]).mean())]
        off = lambda goal: (float(np.linalg.norm(mean[:2] - goal[:2])), float(abs(L.wrap(mean[2] - goal[2]))))  # noqa: E731
        (miss, yaw), (floor, yaw_floor) = off(walk.asked[0]), off(walk.target[0])
        cos, sin = math.cos(start[2]), math.sin(start[2])
        line = start[:2] + np.r_[np.zeros((1, 2)), c["points"][i][:c["count"][i]]] @ np.array([[cos, sin], [-sin, cos]])
        ahead = walk.asked[0][:2] - start[:2]
        far = float(np.linalg.norm(ahead))
        past = (track[:, :2] - walk.asked[0][:2]) @ (ahead / far) if far > 0.01 else np.zeros(len(track))  # beyond the target, along the move
        row.update(past_most=float(past.max()), past_end=float(past[-n(REST_S):].mean()), bearing=float(math.atan2(*c["points"][i][c["count"][i] - 1][::-1])), fell=False, miss=miss, yaw=yaw, miss_floor=floor, yaw_floor=yaw_floor, came=came, restarts=int(walk.restarts[0]), trips=trips, hands=float(np.median(hands)),
                   rest_speed=float(np.sqrt((np.diff(rest[:, :2], axis=0) ** 2).sum(1).mean()) / dt), off_route=float(np.percentile(off_route(track[:, :2], line), 95)),
                   asked_at_rest=float(asked[-n(REST_S):].mean()), stopped=int(walk.why[0]) if a["guard"] else 0, quiet_s=float(np.argmax(asked[::-1]) if asked.any() else len(asked)) * dt)  # is it still asked to move; for how long it has not been
        second = track[-n(1.0):]
        row.update(sway=float(np.median(np.linalg.norm(np.diff(second[:, :2], axis=0), axis=1)) / dt),
                   still=bool(np.linalg.norm(second[:, :2] - second[0, :2], axis=1).max() < 0.03 and np.abs(L.wrap(second[:, 2] - second[0, 2])).max() < 0.03))
        if moves:  # the target stays, the hands go to two other goals
            walks, lifts, was = 0, 0, asked[-1]
            for j in range(2):
                sim.set_arm_goal(*moves[(7 * e + 2 * i + j) % len(moves)])
                loads.clear()
                standing = run(n(HANDS_S))
                if standing is None:
                    break
                walks += int((np.diff(np.r_[was, standing[2]].astype(int)) > 0).sum())
                low = np.array(loads) < UNLOADED
                lifts, was = lifts + int((np.diff(np.r_[False, low].astype(int)) > 0).sum()), standing[2][-1]
            row.update(hands_walks=walks, hands_lifts=lifts, hands_fell=standing is None)
    return rows


def blind(sim):
    """The legs' target inputs count for nothing: their weights are 0, as at the start of their training. The inputs at 0 would say something (the cosine of the heading left is 1 at the target)."""
    import torch
    terms, weights = sim.obs_terms["legs"], dict(sim.actors["legs"].net.named_parameters())
    if terms[-1] != "target":
        raise SystemExit("--blind: these legs have no target inputs, or not as their last ones")
    with torch.no_grad():
        for name in ("lstm.weight_ih_l0", "net.0.weight"):  # its MLP sees [h, inputs]
            weights[name][:, -L.INPUTS:] = 0.0


def build(e, a, settings):
    """The robot of case e: the nominal one, or with --robots varied one of the policy tests' (masses, payloads, friction, gains, delays, sensors)."""
    from evals.mujoco import runner as R
    from evals.mujoco.policy import actor
    if a["robots"] == "nominal":
        sim = R.make_sim(settings, a["export"], a["export"], a["plant"], drive=a["drive"])
    else:
        from evals.policy_tests import cases as K
        from evals.policy_tests.mujoco import CaseSim
        every = K.load(a["limits"])
        n = len(every["test"])
        sim = CaseSim({x: actor(a["export"], x) for x in ("legs", "arms")}, settings, {k: v[e % n] if v.ndim and len(v) == n else v for k, v in every.items()})
    if a["blind"]:
        blind(sim)
    return sim


def push(sim, share):
    """share (2,): the hidden force, forward and left, as a share of the weight, on the pelvis."""
    yaw, f = pose_of(sim)[2], np.asarray(share) * float(sim.m.body_mass.sum() * -sim.m.opt.gravity[2])
    f = np.array([math.cos(yaw) * f[0] - math.sin(yaw) * f[1], math.sin(yaw) * f[0] + math.cos(yaw) * f[1]])
    sim.pelvis_force = f  # CaseSim clears the outside forces itself
    sim.d.xfrc_applied[sim.pelvis, :2] = f


def hand_goals(path):
    """The policy tests' hand goals for standing robots."""
    from evals.policy_tests import cases as K
    c = T_load(path)
    of = np.flatnonzero((c["test"] == K.TESTS.index("reach")) & (c["goal_drop"] == 0))
    return [(c["goal_pose"][i], c["goal_q"][i]) for i in of]


def draw_goal(pool, seed, e):
    """A pair of hand goals reached at standing height."""
    return pool.draw(np.random.default_rng(seed + 10_000 + e), where=[(m & 1) != 0 for m in pool.masks])


def T_load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def summary(rows):
    out = {}
    q = lambda x, p: float(np.sort(x)[min(int(math.ceil(p * len(x))) - 1, len(x) - 1)])  # noqa: E731  (inf-safe)
    kinds = {"short walks": lambda r: r["group"] == "steps" and r["turn"] == 0 and r["distance"] <= 0.35 + 1e-9, "turns": lambda r: r["group"] == "steps" and r["turn"] != 0,
             "all short moves": lambda r: r["group"] == "steps", **{f"{d} m": (lambda r, d=d: r["group"] == "goals" and abs(r["distance"] - d) < 1e-6) for d in (2, 5, 10)},
             "paths": lambda r: r["group"] == "paths", "follow": lambda r: r["group"] == "follow"}
    for name, f in kinds.items():
        x = [r for r in rows if f(r)]
        if not x:
            continue
        g = lambda k: np.array([math.inf if r["fell"] else r[k] for r in x])  # noqa: E731,B023
        miss, yaw, floor, still = g("miss"), g("yaw"), g("miss_floor"), g("rest_speed") < AT_REST
        ok = [r for r in x if not r["fell"]]
        came = np.array([math.inf if r["fell"] or r["came"] is None else r["came"] for r in x])
        out[name] = {"targets": len(x), "falls": sum(r["fell"] and r["tried"] for r in x), "not_tried": sum(not r["tried"] for r in x), "miss_median": q(miss, .5), "miss_p95": q(miss, .95),
                     "yaw_p95": q(yaw, .95), "miss_floor_median": q(floor, .5), "miss_floor_p95": q(floor, .95), "within_4cm_008": float(((miss <= .04) & (yaw <= .08)).mean()),
                     "within_5cm_01": float(((miss <= .05) & (yaw <= .1)).mean()), "within_5cm_01_at_rest": float(((miss <= .05) & (yaw <= .1) & still).mean()), "between_4_and_6cm": float(((miss > .04) & (miss <= .06)).mean()),
                     "at_rest": float(still.mean()), "came": float(np.isfinite(came).mean()), "ended_there": float((still & (g("asked_at_rest") == 0) & (floor <= .08) & (g("yaw_floor") <= .12)).mean()),
                     "last_command_median": q(np.array([math.inf if r["fell"] else r["seconds"] - r["quiet_s"] for r in x]), .5), "last_command_p95": q(np.array([math.inf if r["fell"] else r["seconds"] - r["quiet_s"] for r in x]), .95), "seconds_median": q(came, .5), "restarts": float(np.mean([r["restarts"] for r in ok])) if ok else None,
                     "trips_per_min": 60 * sum(r["trips"] for r in ok) / max(sum(r["seconds"] for r in ok), 1e-9), "hands_cm": 100 * float(np.median([r["hands"] for r in ok])) if ok else None, "off_route_p95": q(g("off_route"), .95),
                     "sway_median": q(g("sway"), .5), "still_last_second": float(np.mean([not r["fell"] and r["still"] for r in x]))}
        h = [r for r in x if "hands_walks" in r]
        if h:
            out[name].update(hands_walks=float(np.mean([r["hands_walks"] > 0 for r in h])), hands_lifts=float(np.mean([r["hands_lifts"] > 0 for r in h])), hands_falls=sum(r["hands_fell"] for r in h))
    return out


def lost_summary(rows):
    x = [r for r in rows if r.get("lost")]
    ok, q = [r for r in x if not r["fell"]], lambda k, p: 100 * float(np.percentile([r[k] for r in ok], p)) if ok else None  # noqa: E731
    return {"targets": len(rows), "not_tried": sum(not r["tried"] for r in rows), "fell_before": sum(bool(r.get("before")) for r in rows), "lost": len(x), "fell_after": sum(r["fell"] for r in x),
            "went_on_cm": {p: q("went_on", p) for p in (50, 95, 100)}, "at_rest": float(np.mean([not r["fell"] and r["rest_speed"] < AT_REST for r in x])) if x else None,
            "speed_when_lost": float(np.median([r["speed"] for r in x])) if x else None}


def markdown(s, a):
    cm = lambda x: "fell" if x is None or math.isinf(x) else f"{100 * x:.1f}"  # noqa: E731
    head = ("| | targets | falls | miss median / 95 %, cm | from the odometry's place | heading 95 %, rad | within 4 cm, .08 | within 5 cm, .1, at rest | at rest | ended there | last command median / 95 %, s | off the route 95 %, cm | trips / min | hands, cm | pelvis's speed, last second, median, cm/s | under 3 cm, .03 rad in it |\n|" + "---|" * 16)
    body = [f"| {k} | {v['targets']} | {v['falls']} (+{v['not_tried']}) | {cm(v['miss_median'])} / {cm(v['miss_p95'])} | {cm(v['miss_floor_median'])} / {cm(v['miss_floor_p95'])} | {v['yaw_p95']:.2f} | {100 * v['within_4cm_008']:.0f} % |"
            f" {100 * v['within_5cm_01_at_rest']:.0f} % | {100 * v['at_rest']:.0f} % | {100 * v['ended_there']:.0f} % | {v['last_command_median']:.1f} / {v['last_command_p95']:.1f} | {cm(v['off_route_p95'])} | {v['trips_per_min']:.2f} | {v['hands_cm'] or math.nan:.1f} | {cm(v['sway_median'])} | {100 * v['still_last_second']:.0f} % |" for k, v in s.items()]
    if any("hands_walks" in v for v in s.values()):
        add = lambda v: f" {100 * v['hands_walks']:.0f} % | {100 * v['hands_lifts']:.0f} % | {v['hands_falls']} |" if "hands_walks" in v else " | | |"  # noqa: E731
        head = head.replace(" |\n|", " | hands moving: walks again | a foot unloads | falls |\n|") + "---|" * 3
    else:
        add = lambda v: ""  # noqa: E731
    body = [x + add(v) for x, v in zip(body, s.values())]
    return (f"# Targets (MuJoCo): {a['export']}\n\nMuJoCo {a['mujoco']}, cases {a['digest'][:12]}, hand goals {a['goals_digest'][:12]}, correction {a['correction']}, plant {a['plant']}, gain {a['gain']}, slowest {a['slowest']}, low-pass {a['lowpass']} s, near {a['near'] or 'as in the law'}, settle {a['settle']} s, tries {a['tries']}, turns {a['turns']}, aim {a['aim']}, learn {a['learn']}, guard {a['guard']}, final {a['final']} s, reopen {a['reopen']}, limits at least the law's slowest speeds, robots {a['robots']}, carried on {a['carry']} (share of the robots {a['carry_share']}), target inputs {'without weight' if a['blind'] else 'as trained'},"
            f" colliders {a['colliders']}, drive {a['drive']}, only {a['only'] or 'all'}, commit {a['commit']}.\n\n" + "\n".join([head, *body]) + "\n")


def main():
    from concurrent.futures import ProcessPoolExecutor

    import mujoco

    from evals.common import conditions
    from evals.mujoco import colliders as COL
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", required=True)
    p.add_argument("--cases", default=str(Path(T.__file__).with_name("target_cases.npz")))
    p.add_argument("--limits", default=str(Path(T.__file__).parents[1] / "policy_tests/cases.npz"), help="The case file with the safety layer's limits.")
    p.add_argument("--out", required=True)
    p.add_argument("--goals", help="The robots' hand goals (poses (448, 2, 7), joints (448, ...)), the same for every policy; default: drawn from the export's own pool.")
    p.add_argument("--write_goals", action="store_true", help="Only write --goals, from this export's pool.")
    p.add_argument("--only", help="A trial: <group>:<robots>,... e.g. steps:8,goals:12 (spread over the group).")
    p.add_argument("--picked", action="store_true", help="The law's settings picked for a policy trained on velocity commands (target_law.PICKED), for all of the options below that are not given.")
    p.add_argument("--gain", type=float)
    p.add_argument("--slowest", type=float)
    p.add_argument("--lowpass", type=float, default=0.0)
    p.add_argument("--near", type=float, nargs=4, metavar=("STOP", "START", "STOP_TURN", "START_TURN"), help="m, m, rad, rad: when it has arrived, when it corrects again; default: the law's.")
    p.add_argument("--settle", type=float, default=0.0, help="s it stands after arriving before it looks again.")
    p.add_argument("--tries", type=float, help="How often it corrects after arriving.")
    p.add_argument("--final", type=float, help="s: arrived this long, the move is over and it stands until the next target.")
    p.add_argument("--reopen", type=float, nargs=3, metavar=("M", "RAD", "S"), help="unless it is further off than this for this long.")
    p.add_argument("--carry", action="store_true", help="A hidden force carries the robot on at its stops, training's (mdp/target_carry.py), the same for every policy.")
    p.add_argument("--carry_share", type=float, default=C.CARRY["episodes"], help="with --carry: the share of the robots that are pushed at all, drawn once for each. Training's .6 hides the push in every median: 1 for a verdict on it.")
    p.add_argument("--robots", choices=["nominal", "varied"], default="nominal", help="varied: the robots of the policy tests' cases (--limits' file): masses, payloads, friction, gains, delays, sensors; on Isaac's plant, --plant and --drive don't count.")
    p.add_argument("--lose", action="store_true", help=f"Under way the target is taken away for {LOSE_S:g} s (GOLEM's state 'lost'): how far the robot goes on and whether it falls; nothing else is scored.")
    p.add_argument("--hands", action="store_true", help="After each target's time two other hand goals, standing at the target: does it start walking, does a foot unload.")
    p.add_argument("--blind", action="store_true", help="The legs' target inputs get weight 0: what does the policy make of them?")
    p.add_argument("--turns", type=float, help="corrections of the heading alone, with a budget of their own (default: they count as --tries).")
    p.add_argument("--aim", type=float, nargs=2, default=[0.0, 0.0], metavar=("FORWARD", "LEFT"), help="m, in the target's frame: aim there instead, for a policy that always ends beside.")
    p.add_argument("--learn", type=float, default=0.0, help="m: a correction aims beside by the error it stood with, at most this far from the target (needs --settle).")
    p.add_argument("--guard", action="store_true", help="Give a target up on a bad reading, too long a way or too long a time (target_walk.GUARD).")
    p.add_argument("--correction", choices=["on", "off"], default="on")
    p.add_argument("--plant", default="robocasa", choices=["robocasa", "isaac"])
    p.add_argument("--drive", default="on", choices=["on", "off"])
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    COL.add_argument(p)
    a = vars(p.parse_args())
    from evals.mujoco.common import load_deploy_cfg
    law = L.PICKED if a["picked"] else (load_deploy_cfg(a["export"]).get("target") or {}).get("law") or {}
    for k, usual in dict(gain=1.0, slowest=1.0, near=None, tries=math.inf, final=math.inf, reopen=None).items():
        a[k] = a[k] if a[k] is not None else law.get(k, usual)
    c = T_load(a["cases"])
    robots = list(range(len(c["group"])))
    if a["write_goals"]:
        from evals.mujoco import runner as R
        from evals.mujoco.policy import combined_settings
        pool = R.GoalPool(combined_settings(a["export"], a["export"]))
        poses, joints = zip(*(draw_goal(pool, int(c["seed"]), e) for e in robots))
        np.savez_compressed(a["goals"], poses=np.stack(poses), joints=np.stack(joints))
        print(T.digest(a["goals"]))
        return 0
    a["goals_digest"] = T.digest(a["goals"]) if a["goals"] else "the export's own pool"
    if a["only"]:
        robots = []
        for part in a["only"].split(","):
            g, k = part.split(":")
            of = np.flatnonzero(c["group"] == T.GROUPS.index(g))
            robots += [int(x) for x in of[np.linspace(0, len(of) - 1, min(int(k), len(of))).astype(int)]]
    robots.sort(key=lambda e: -c["seconds"][e].sum())  # the longest first
    a.update(mujoco=mujoco.__version__, digest=T.digest(a["cases"]), commit=str(conditions.commit()))
    with ProcessPoolExecutor(a["workers"]) as pool:
        rows = [r for x in pool.map(job, [(e, a) for e in robots]) for r in x]
    s = lost_summary(rows) if a["lose"] else summary(rows)
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(a["out"] + ".json").write_text(json.dumps({"conditions": a, "summary": s, "rows": rows}, indent=1))
    text = f"# Targets taken away (MuJoCo): {a['export']}\n\n{json.dumps(s, indent=1)}\n" if a["lose"] else markdown(s, a)
    Path(a["out"] + ".md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
