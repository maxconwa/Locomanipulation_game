"""The planned arm moves of the gate's planned part: python3 -m evals.deploy.golem.planned_moves <skill_goals.npz> <planned_moves.json>
(in GOLEM's ros container: it asks golem_ompl's planner and golem_safety's arm guard)

golem_skills plans some of its arm moves through golem_ompl: the postures 'prep' and 'staging', the aimed looks, and the
carry to a place's pre-release pose (the straight approach, descent and lift are not planned). skill_goals.npz has the goals
it sent in GOLEM's sim, with the measured grasp frames when each was sent. A move here is one of those: where the hands
really were (after a grasp, a release, a look), and where the skill then sent them.

The rule, set before any of them was run: of the moves that reached their goal, grouped by what they are (GROUPS), the one
with the longest way of a hand and the one with the median way. Ways under SAME_M are no moves, and a move within SAME_M of
one already taken is passed over. The OBSTACLES longest of them come again with a cube of CUBE_M in the way (planned.py puts
it half way along the path the planner gave without it), if their way is over OBSTACLE_WAY_M: twice the 0.12 m around the
start and the goal in which the planner ignores obstacles, plus the cube's diagonal (0.10 m).

Added on 2026-12-27 after the first runs, for the cube only: some recorded starts lie against the body (the skills had come
there by short direct moves), the arm guard keeps the hands from them, and a cube put on the way from a start the hands never
came to is in nobody's way. A cube move needs a start the hands can be brought to: golem_ompl plans there from 'prep', and at
the path's end golem_safety's arm guard sees at least START_ROOM_M between the arms and the body, in each of START_TRIES
tries. Where the longest move of a group has none, the group's next longest that has one (and is long enough) joins the moves,
without the cube and with it. No move was taken out.

planned_moves.json: {"moves": [{name, from (the npz's run and goal), start, goal: {arm: [x y z qw qx qy qz], pelvis frame},
way_m, cube}]}; an arm not in goal has no target."""
import json
import sys

import numpy as np

ARMS = ("left", "right")
SAME_M = 0.03
OBSTACLES, CUBE_M, OBSTACLE_WAY_M = 4, 0.06, 0.35
START_TRIES = 3
START_ROOM_M = 0.010   # m: the least room 46a8ce6d's controller, the last with the guard, lets a goal have (goal_planner.MIN_ROOM_M)
GUARD_MARGIN_M = -0.005   # m: the margin it gave the guard, whose spheres overestimate the links
TIMING = (1 / 30, 0.3, 5.0, None)   # s a waypoint, m/s of a hand, rad/s^2, the planner's own time limit: as golem_skills asks
# group -> whether a planned goal with this skill, phase, tag and set of arms is in it
GROUPS = {
    "prep, start of a skill": lambda skill, phase, tag, arms: phase == "prep" and skill != "grasp",
    "prep, start of a grasp": lambda skill, phase, tag, arms: phase == "prep" and skill == "grasp",
    "prep, after a release": lambda skill, phase, tag, arms: phase == "retreat",
    "staging left": lambda skill, phase, tag, arms: "staging left" in tag,
    "staging right": lambda skill, phase, tag, arms: "staging right" in tag,
    "aimed look left": lambda skill, phase, tag, arms: "look left" in tag,
    "aimed look right": lambda skill, phase, tag, arms: "look right" in tag,
    "carry left": lambda skill, phase, tag, arms: "planned carry" in tag and arms == (0,),
    "carry right": lambda skill, phase, tag, arms: "planned carry" in tag and arms == (1,),
}


def planner():
    """can_start(poses {arm index: [x y z qw qx qy qz]}): whether the hands can be brought there from 'prep', in every try."""
    from pathlib import Path
    from ament_index_python.packages import get_package_share_directory
    from golem_safety.arm_guard import ArmGuard
    from golem_control.lifecycle.ik_config import load_ik_config
    from golem_control.model.profile import load_profile
    from golem_ompl.arm_planner import ArmPlanner
    profile = load_profile("h12")
    plan = ArmPlanner(profile, load_ik_config("h12", "safety_split"))
    body = list(profile.body_joints)
    measured = np.zeros(len(body))
    measured[[body.index(n) for n in profile.enabled_joints]] = profile.named_configs["prep"]
    start = measured[plan.upper_index]
    guard = ArmGuard(profile.urdf_path, body, GUARD_MARGIN_M, 0.0, 1.0,
                     str(Path(get_package_share_directory("golem_safety"), "arm_guard", "h12_spheres.yaml")))

    def matrix(p):
        w, x, y, z = np.asarray(p[3:]) / np.linalg.norm(p[3:])
        m = np.eye(4)
        m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
        m[:3, 3] = p[:3]
        return m

    def can_start(poses):
        for _ in range(START_TRIES):
            try:
                found = plan.plan_pose_goal(measured, start, {ARMS[a]: matrix(p) for a, p in poses.items()}, TIMING)
                room = float(np.min(guard.room(plan.body_q(measured, found.path[-1])))) if len(found.path) else float("nan")
                print(f"  {found.outcome}, room {1e3 * room:.0f} mm", file=sys.stderr)
                if found.outcome != "planned" or not room >= START_ROOM_M:
                    return False
            except Exception as error:   # no solution, or refused
                print(f"  no plan: {type(error).__name__}: {error}", file=sys.stderr)
                return False
        return True
    return can_start


def select(data, can_start=lambda poses: True) -> list[dict]:
    """The moves, by the rule above."""
    planned = np.flatnonzero(data["planned"].astype(bool) & data["reached"].astype(bool))
    rows = []
    for i in planned:
        goal = {a: np.r_[data["pos_pelvis"][i, a], data["quat_pelvis"][i, a]] for a in range(2)}
        arms = tuple(a for a in range(2) if np.isfinite(goal[a]).all())
        start = data["meas_send"][i]
        if arms and np.isfinite(start).all():
            way = max(float(np.linalg.norm(start[a, :3] - goal[a][:3])) for a in arms)
            if way >= SAME_M:
                rows.append((i, arms, start, goal, way))
    moves, asked = [], {}

    def startable(r):
        if r[0] not in asked:
            asked[r[0]] = can_start({a: r[2][a] for a in range(2)})
            print(f"start of {r[0]} ({r[4]:.2f} m): {'yes' if asked[r[0]] else 'no'}", file=sys.stderr, flush=True)
        return asked[r[0]]
    def move(r, name):
        i, arms, start, goal, way = r
        return {"name": name, "from": f"{data['run'][i]}/{int(data['goal_idx'][i])}",
                "start": {ARMS[a]: np.round(start[a], 5).tolist() for a in range(2)},
                "goal": {ARMS[a]: np.round(goal[a], 5).tolist() for a in arms}, "way_m": round(way, 3), "cube": False,
                "_pose": np.concatenate([start[:, :3].ravel()] + [goal[a][:3] for a in arms]), "_row": r}

    def known(m):
        return any(len(m["_pose"]) == len(o["_pose"]) and np.abs(m["_pose"] - o["_pose"]).max() < SAME_M for o in moves)
    groups = {}
    for group, belongs in GROUPS.items():
        mine = sorted((r for r in rows if belongs(str(data["skill"][r[0]]), str(data["phase"][r[0]]), str(data["tag"][r[0]]), r[1])),
                      key=lambda r: (-r[4], r[0]))
        for r in ([mine[0], mine[len(mine) // 2]] if mine else []):
            made = move(r, group + (" (longest)" if r is mine[0] else " (median)"))
            if not known(made):
                moves.append(made)
        groups[group] = mine
    again = []
    for m in sorted((m for m in moves if m["way_m"] > OBSTACLE_WAY_M), key=lambda m: -m["way_m"])[:OBSTACLES]:
        if not startable(m["_row"]):
            group = m["name"].rsplit(" (", 1)[0]
            r = next((r for r in groups[group] if r[4] > OBSTACLE_WAY_M and startable(r)), None)
            if r is None:
                print(f"{group}: no cube, no start the hands can be brought to", file=sys.stderr)
                continue
            m = move(r, f"{group} (longest from a clear start)")
            moves.append(m)
        again.append({**m, "name": m["name"] + ", cube in the way", "cube": True})
    moves += again
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in moves]


if __name__ == "__main__":
    moves = select(np.load(sys.argv[1], allow_pickle=True), planner())
    with open(sys.argv[2], "w") as out:
        out.write("{\"moves\": [\n" + ",\n".join(json.dumps(m) for m in moves) + "\n]}\n")
