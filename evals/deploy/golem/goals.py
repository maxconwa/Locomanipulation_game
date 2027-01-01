"""The arm goals drive.py sends in the GOLEM check: python -m evals.deploy.golem.goals <export dir> <arm_goals.npz>

GOLEM's real skill goals: the first ARM_GOALS (default 40) reached goals of the first left_only run of SKILL_GOALS (an npz,
default logs/notes/align_tmp_2026-12/skill_goals.npz; recorded in GOLEM's sim), with the looks (goals
3-18) replaced by those GOLEM's main sends now (look_goals.json: where they come from). After them the old looks 13 and 14 as
a safety check: goals that put a wrist against the body, which the controller must stop (its arm guard) or refuse,
each reached for from 'prep' along its old way points. The old looks 5 and 18 are sent with them and only reported: how close the guard lets a wrist come decides whether they are stopped, and where they were reached nothing
touched (18: 23 mm or more between the gripper and the pelvis on the meshes).
Last, a goal for both hands just out of reach (OUT_OF_REACH), once standing and once walking (WALK): no start of any solver
converges on it, so it takes a controller's solver as long as it can take. The robot must stay up, engaged and commanded.

The npz, one row per goal: cmd (3,: the velocity command meanwhile, m/s, m/s, rad/s), poses (2, 7: each arm's grasp-frame pose in the pelvis frame, x y z qw qx qy qz; NaN: the arm not
in the goal), timeout (s), name, kind: "gate" (must be reached), "unsafe" (must be stopped or
refused), "reported" (either way, not judged), "out_of_reach" (must not be reached, nor bring the robot down), "way" (on the
way to one of those). Every goal goes
straight to the policy (a goal's plan flag is gone since GOLEM #227); the planned moves are planned.py's. Nothing is written for
an export that takes no arm goals."""
import json
import os
import sys
from pathlib import Path

import numpy as np

SKILL_GOALS = str(Path(__file__).resolve().parents[3] / "logs/notes/align_tmp_2026-12/skill_goals.npz")
LOOKS = Path(__file__).with_name("look_goals.json")
UNSAFE, REPORTED = (13, 14), (5, 18)  # of the old recording
# the old goals after the gate's: 'prep' (15), then the old moves to those looks
AFTER = (15, 3, 4, 5, 15, 12, 13, 14, 15, 16, 17, 18, 15)
PREP = 15
# m, pelvis frame: both grasp frames this far ahead at the shoulders' width, turned as at 'prep'
OUT_OF_REACH = ((1.1, 0.25, 0.25), (1.1, -0.25, 0.25))
OUT_OF_REACH_S = 4.0
WALK = (0.3, 0.0, 0.0)


def build(old: list[dict], looks: dict) -> dict:
    """The npz's arrays from the recorded goals (recorded()'s dicts) and look_goals.json."""
    still = (0.0, 0.0, 0.0)
    rows = [(g["poses"], g["timeout_s"], g["name"], "gate", still) for g in old]
    first, new = looks["first"], looks["goals"]
    if len(rows) >= first + len(new):  # fewer: a trial with some of the goals, as recorded
        rows[first:first + len(new)] = [(np.array([g["left"], g["right"]]), g["timeout"], f"look_goals.json:{g['name']}", "gate", still)
                                        for g in new]
        rows += [(old[i]["poses"], old[i]["timeout_s"], old[i]["name"], "unsafe" if i in UNSAFE else "reported" if i in REPORTED else "way", still) for i in AFTER]
        prep = old[PREP]
        far = np.array(prep["poses"], dtype=float)
        far[:, :3] = OUT_OF_REACH
        for how, cmd in (("standing", still), ("walking", WALK)):
            rows += [(far, OUT_OF_REACH_S, f"out of reach, {how}", "out_of_reach", cmd), (prep["poses"], prep["timeout_s"], prep["name"], "way", still)]
    poses, timeout, name, kind, cmd = zip(*rows)
    return {"poses": np.stack(poses), "timeout": np.array(timeout, float), "name": np.array(name),
            "kind": np.array(kind), "cmd": np.array(cmd, float)}


def recorded(path: str, count: int) -> list[dict]:
    """The first count reached goals of the first left_only run in the npz, in the order they were sent."""
    data = np.load(path, allow_pickle=True)
    run = min(set(data["run"][data["seq"] == "left_only"].tolist()), key=lambda r: (len(r), r))
    rows = np.flatnonzero((data["run"] == run) & data["reached"].astype(bool))
    rows = rows[np.argsort(data["goal_idx"][rows])][:count]
    out = []
    for i in rows:
        quat = data["quat_pelvis"][i]
        poses = np.concatenate([data["pos_pelvis"][i], quat / np.linalg.norm(quat, axis=1, keepdims=True)], axis=1)
        sent = np.isfinite(data["pos_pelvis"][i]).all(axis=1)
        if not np.isfinite(poses[sent]).all():
            raise SystemExit(f"{path}: goal {data['goal_idx'][i]} of {run} has a position without an orientation")
        poses[~sent] = np.nan
        out.append({"poses": poses, "timeout_s": float(data["timeout"][i]), "name": f"{run}/{int(data['goal_idx'][i])}:{data['phase'][i]}"})
    return out


def main():
    from evals.deploy.export_cfg import load_deploy_cfg
    if not load_deploy_cfg(sys.argv[1])["arm_goals"]:
        return
    path = os.environ.get("SKILL_GOALS") or SKILL_GOALS
    if not os.path.isfile(path):
        raise SystemExit(f"GOLEM's skill goals are not here: {path} (SKILL_GOALS=<skill_goals.npz>)")
    np.savez(sys.argv[2], **build(recorded(path, int(os.environ.get("ARM_GOALS", "40"))), json.loads(LOOKS.read_text())))


if __name__ == "__main__":
    main()
