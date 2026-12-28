"""The gate's planned arm moves: which are taken (planned_moves.py), how far an arm is from a path (planned.py) and what fails
(planned_score.py). python -m evals.deploy.test_planned_moves"""
import json
from pathlib import Path

import numpy as np
import yaml

from evals.deploy.golem import planned as P
from evals.deploy.golem import planned_moves as M
from evals.deploy.golem import planned_score as S

MARKS = yaml.safe_load(Path(__file__).with_name("gate.yaml").read_text())["planned"]
MOVES = json.loads(Path(P.MOVES).read_text())["moves"]
GOOD = {"name": "a", "role": "goal", "ok": True, "halt": None, "cube": None, "wants_cube": False, "plans": 1, "again": 0, "refusals": [], "how": "success",
        "arm_off_m": 0.01, "hand_off_m": 0.01, "joint_off_rad": 0.1, "torso_turn_rad": 0.0, "path_room_m": None, "room_m": None}


def failed(stops=0, finished=True, wanted=1, **change):
    checks, invalid = S.judge([{**GOOD, **change}], finished, wanted, stops, MARKS)
    return [c["check"] for c in checks if not c["pass"]], invalid


def test_the_moves_are_planned_ones_of_every_kind():
    names = [m["name"] for m in MOVES]
    assert len(set(names)) == len(names) and {n.rsplit(" (", 1)[0] for n in names} == set(M.GROUPS)
    for m in MOVES:
        for pose in [*m["start"].values(), *m["goal"].values()]:
            assert abs(np.linalg.norm(pose[3:]) - 1) < 1e-3
        assert m["way_m"] >= (M.OBSTACLE_WAY_M if m["cube"] else M.SAME_M)
        if m["cube"]:   # the same move without the cube comes first: its path says where the cube goes
            assert names.index(m["name"].removesuffix(", cube in the way")) < names.index(m["name"])
    assert sum(m["cube"] for m in MOVES) >= 3 and M.CUBE_M == P.CUBE_M


def test_off_path_is_the_worst_part_at_the_nearest_place():
    path = np.array([[[x, 0.0, 0.0], [x, 1.0, 0.0]] for x in np.linspace(0, 1, 11)])
    on = path[3] + [0.0, 0.0, 0.0]
    one_part_off = path[3] + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.05]])
    parts_at_different_places = np.stack([path[0][0], path[10][1]])   # each on the path, never together
    got = P.off_path(np.stack([on, one_part_off, parts_at_different_places]), path)
    assert np.allclose(got, [0.0, 0.05, 0.5])


def test_room_is_negative_inside_the_cube():
    points = P.cube([0.0, 0.0, 0.0])
    assert np.isclose(np.abs(points).max(), P.CUBE_M / 2) and np.isclose(np.abs(points).max(1), P.CUBE_M / 2).all()
    assert np.isclose(P.room(np.array([[[0.13, 0.0, 0.0]]]), np.array([0.05]), points), 0.05)
    assert P.room(np.array([[[0.06, 0.0, 0.0]]]), np.array([0.05]), points) < 0


def test_a_good_move_passes():
    assert failed() == ([], [])


def test_each_mark_fails_its_own_check():
    assert failed(arm_off_m=0.031)[0] == ["arms by the checked path"]
    assert failed(hand_off_m=0.031)[0] == ["hands by the checked path"]
    assert failed(joint_off_rad=0.36)[0] == ["joints by the checked path"]
    assert failed(stops=1)[0] == ["no stop by the arm guard"]
    for change in ({"ok": False}, {"plans": 2, "again": 1, "refusals": ["no path"]}, {"plans": 0}):
        assert failed(**change)[0] == ["every goal planned at once and reached"]
    assert failed(finished=False)[0] == failed(wanted=2)[0] == ["every move run"]


def test_the_run_says_whether_its_controller_had_a_guard():
    import tempfile
    from evals.deploy.golem import controllers as C
    with tempfile.TemporaryDirectory() as t:
        assert C.guard_of(t) == C.chosen()["guard"]   # an older run
        for said, guard in (("yes", "ARM GUARD: "), ("no", None)):
            Path(t, "lmg_evals.yaml").write_text(f"controller: golem_control\narm_guard: {said}\npart: planned\n")
            assert C.guard_of(t) == guard


def test_a_controller_without_an_arm_guard_gets_no_pass_for_it():
    checks, _ = S.judge([], True, 0, None, MARKS)
    assert "no stop by the arm guard" not in [c["check"] for c in checks]


def test_a_second_candidate_of_the_same_goal_is_no_second_try():
    """Before GOLEM #227 the policy's node asks for paths to up to three joint solutions of one goal."""
    assert failed(plans=2, refusals=["no path"]) == ([], [])


def test_a_path_stands_in_the_world():
    """A pelvis that turns by 0.1 rad about z takes a point 0.5 m ahead of it 0.05 m aside."""
    R = P.turned(np.array([np.cos(0.05), 0.0, 0.0, np.sin(0.05)]))
    assert np.allclose(R @ [0.5, 0.0, 0.0], [0.5 * np.cos(0.1), 0.5 * np.sin(0.1), 0.0])


def test_the_plans_are_kept_by_the_server():
    """record_plans wraps the planner's callback, returns its answer and writes a line per plan."""
    import os
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp, "golem_ompl")
        package.mkdir()
        (package / "__init__.py").write_text("")
        (package / "planner_server.py").write_text("class PlannerServer:\n    def plan_callback(self, request, response):\n        response.message = 'ok'\n        return response\n")
        code = """if True:
            from types import SimpleNamespace as N
            from golem_ompl.planner_server import PlannerServer
            class Response: PLANNED = 1
            r = Response(); r.outcome = 1; r.trajectory = N(joint_names=['a'], points=[N(positions=[0.5])])
            s = PlannerServer(); s.get_clock = lambda: N(now=lambda: N(nanoseconds=2e9))
            assert s.plan_callback(N(measured=N(name=['a'], position=[0.1])), r).message == 'ok'"""
        env = {**os.environ, "PYTHONPATH": f"{Path(P.HERE, 'record_plans')}:{tmp}", "GATE_PLANS": f"{tmp}/plans.jsonl"}
        subprocess.run([sys.executable, "-c", code], env=env, check=True)
        got = P.plans(tmp, 0.0, 9.0)
        assert len(got) == 1 and got[0]["planned"] and got[0]["path"] == [[0.5]] and got[0]["measured"] == {"a": 0.1} and got[0]["asked"] == 2.0
        assert P.plans(tmp, 3.0, 9.0) == []


def test_a_refused_start_is_only_reported():
    assert failed(role="start", ok=False, refusals=["no path"])[0] == []


def test_nothing_measured_is_no_pass():
    assert failed(arm_off_m=None, hand_off_m=None, joint_off_rad=None)[0] == [
        "arms by the checked path", "hands by the checked path", "joints by the checked path"]


def test_a_go_past_the_cube_is_one_more_and_judged_as_a_move():
    past = {**GOOD, "past_cube": True, "how": "direct path"}
    last = {**GOOD, "wants_cube": True, "cube": [0.3, 0.0, 0.1], "path_room_m": 0.03, "room_m": 0.01}
    judged = lambda *moves: (lambda c, i: ([x["check"] for x in c if not x["pass"]], i))(*S.judge(list(moves), True, 1, 0, MARKS))  # noqa: E731
    assert judged(past, last) == ([], [])
    assert judged({**past, "hand_off_m": 0.5}, last) == (["hands by the checked path"], [])
    assert judged(past) == (["every move run"], [])   # the last go is missing


def test_the_cube_must_have_been_in_the_way():
    cube = {"wants_cube": True, "cube": [0.3, 0.0, 0.1], "path_room_m": 0.03, "room_m": 0.01}
    assert failed(**cube) == ([], [])
    assert failed(**{**cube, "room_m": -0.001})[0] == ["no arm in the cube"]
    assert failed(**{**cube, "how": "direct path"})[1] and failed(**{**cube, "path_room_m": 0.0})[1] and failed(**{**cube, "cube": None})[1]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"[PASS] {name}")
