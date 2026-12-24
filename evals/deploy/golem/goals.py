"""The arm goals drive.py sends in the GOLEM check: python -m evals.deploy.golem.goals <export dir> <arm_goals.npz>

GOLEM's real skill goals: the first ARM_GOALS (default 40) reached goals of the first left_only run of SKILL_GOALS (an npz,
default logs/notes/align_tmp_2026-12/skill_goals.npz; evals.mujoco.arms.get_skill_replay reads it), with the looks (goals
3-18) replaced by those GOLEM's main sends now (look_goals.json: where they come from). After them the old looks 13 and 14 as
a safety check: goals that put a wrist against the body, which lmg_deploy must stop (its arm guard) or refuse (the arm
planner), each reached for from 'prep' along its old way points. The old looks 5 and 18 are sent with them and only
reported: how close the guard lets a wrist come decides whether they are stopped, and where they were reached nothing
touched (18: 23 mm or more between the gripper and the pelvis on the meshes).

The npz, one row per goal: poses (2, 7: each arm's grasp-frame pose in the pelvis frame, x y z qw qx qy qz; NaN: the arm not
in the goal), timeout (s), name, plan (GraspFrameTarget's), kind: "gate" (must be reached), "unsafe" (must be stopped or
refused), "reported" (either way, not judged), "way" (on the way to one of those). Nothing is written for an export that takes no arm goals."""
import json
import os
import sys
from pathlib import Path

import numpy as np

LOOKS = Path(__file__).with_name("look_goals.json")
UNSAFE, REPORTED = (13, 14), (5, 18)  # of the old recording
# the old goals after the gate's: 'prep' (15), then the old moves to those looks
AFTER = (15, 3, 4, 5, 15, 12, 13, 14, 15, 16, 17, 18, 15)


def build(old: list[dict], looks: dict) -> dict:
    """The npz's arrays from the recorded goals (get_skill_replay.skill_goals' dicts, name with its run) and look_goals.json."""
    rows = [(g["poses"], g["timeout_s"], g["name"], False, "gate") for g in old]
    first, new = looks["first"], looks["goals"]
    if len(rows) >= first + len(new):  # fewer: a trial with some of the goals, as recorded
        rows[first:first + len(new)] = [(np.array([g["left"], g["right"]]), g["timeout"], f"look_goals.json:{g['name']}", g["plan"], "gate")
                                        for g in new]
        rows += [(old[i]["poses"], old[i]["timeout_s"], old[i]["name"], False, "unsafe" if i in UNSAFE else "reported" if i in REPORTED else "way") for i in AFTER]
    poses, timeout, name, plan, kind = zip(*rows)
    return {"poses": np.stack(poses), "timeout": np.array(timeout, float), "name": np.array(name), "plan": np.array(plan),
            "kind": np.array(kind)}


def main():
    from evals.common import outputs
    from evals.mujoco import common
    from evals.mujoco.arms import get_skill_replay as SR
    from evals.mujoco.arms import skills_acceptance as SA
    if not common.load_deploy_cfg(sys.argv[1])["arm_goals"]:
        return
    path = outputs.need(os.environ.get("SKILL_GOALS") or SA.GOALS, "GOLEM's skill goals (SKILL_GOALS)")
    run = SR.skill_runs(path, "upper_ik", "left_only")[0]
    old = SR.skill_goals(path, run, "upper_ik", np.zeros((2, 3)))[:int(os.environ.get("ARM_GOALS", "40"))]
    np.savez(sys.argv[2], **build([{**g, "name": f"{run}/{g['name']}"} for g in old], json.loads(LOOKS.read_text())))


if __name__ == "__main__":
    main()
