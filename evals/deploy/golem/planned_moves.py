"""The planned arm moves of the gate's planned part: python -m evals.deploy.golem.planned_moves <skill_goals.npz> > planned_moves.json

golem_skills plans some of its arm moves through golem_ompl: the postures 'prep' and 'staging', the aimed looks, and the
carry to a place's pre-release pose (the straight approach, descent and lift are not planned). skill_goals.npz has the goals
it sent in GOLEM's sim, with the measured grasp frames when each was sent. A move here is one of those: where the hands
really were (after a grasp, a release, a look), and where the skill then sent them.

The rule, set before any of them was run: of the moves that reached their goal, grouped by what they are (GROUPS), the one
with the longest way of a hand and the one with the median way. Ways under SAME_M are no moves, and a move within SAME_M of
one already taken is passed over. The OBSTACLES longest of them come again with a cube of CUBE_M in the way (planned.py puts
it half way along the path the planner gave without it), if their way is over OBSTACLE_WAY_M: twice the 0.12 m around the
start and the goal in which the planner ignores obstacles, plus the cube's diagonal (0.10 m).

planned_moves.json: {"moves": [{name, from (the npz's run and goal), start, goal: {arm: [x y z qw qx qy qz], pelvis frame},
way_m, cube}]}; an arm not in goal has no target."""
import json
import sys

import numpy as np

ARMS = ("left", "right")
SAME_M = 0.03
OBSTACLES, CUBE_M, OBSTACLE_WAY_M = 4, 0.06, 0.35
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


def select(data) -> list[dict]:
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
    moves = []
    for group, belongs in GROUPS.items():
        mine = sorted((r for r in rows if belongs(str(data["skill"][r[0]]), str(data["phase"][r[0]]), str(data["tag"][r[0]]), r[1])),
                      key=lambda r: (-r[4], r[0]))
        for r in ([mine[0], mine[len(mine) // 2]] if mine else []):
            i, arms, start, goal, way = r
            pose = np.concatenate([start[:, :3].ravel()] + [goal[a][:3] for a in arms])
            if any(len(pose) == len(m["_pose"]) and np.abs(pose - m["_pose"]).max() < SAME_M for m in moves):
                continue
            moves.append({"name": group + (" (longest)" if r is mine[0] else " (median)"), "from": f"{data['run'][i]}/{int(data['goal_idx'][i])}",
                          "start": {ARMS[a]: np.round(start[a], 5).tolist() for a in range(2)},
                          "goal": {ARMS[a]: np.round(goal[a], 5).tolist() for a in arms}, "way_m": round(way, 3), "cube": False, "_pose": pose})
    again = sorted((m for m in moves if m["way_m"] > OBSTACLE_WAY_M), key=lambda m: -m["way_m"])[:OBSTACLES]
    moves += [{**m, "name": m["name"] + ", cube in the way", "cube": True} for m in again]
    return [{k: v for k, v in m.items() if k != "_pose"} for m in moves]


if __name__ == "__main__":
    moves = select(np.load(sys.argv[1], allow_pickle=True))
    print("{\"moves\": [\n" + ",\n".join(json.dumps(m) for m in moves) + "\n]}")
