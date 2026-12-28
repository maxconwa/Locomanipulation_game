"""The gate's arm goals (evals/deploy/golem/goals.py) and how score.py judges the unsafe ones. python -m evals.deploy.test_gate_goals"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from evals.deploy.golem import goals as G
from evals.deploy.golem import score

LOOKS = json.loads(G.LOOKS.read_text())


def old(n=40):
    return [{"poses": np.full((2, 7), float(i)), "timeout_s": 10.0 + i, "name": f"run/{i}"} for i in range(n)]


def test_the_looks_are_replaced_and_the_rest_stays():
    out = G.build(old(), LOOKS)
    gate = out["kind"] == "gate"
    assert gate.sum() == 40 and gate[:40].all() and len(LOOKS["goals"]) == 16 and LOOKS["first"] == 3
    kept = [i for i in range(40) if not 3 <= i <= 18]
    assert all((out["poses"][i] == i).all() and out["timeout"][i] == 10 + i for i in kept)
    for i, g in enumerate(LOOKS["goals"], 3):
        assert np.allclose(out["poses"][i], [g["left"], g["right"]]) and out["timeout"][i] == g["timeout"]


def test_the_unsafe_looks_follow_on_their_old_way():
    out = G.build(old(), LOOKS)
    after = [int(out["poses"][i][0, 0]) for i in range(40, 40 + len(G.AFTER))]
    assert after == list(G.AFTER)
    assert [a for a, k in zip(after, out["kind"][40:]) if k == "unsafe"] == [13, 14]
    assert [a for a, k in zip(after, out["kind"][40:]) if k == "reported"] == [5, 18]


def test_the_goals_out_of_reach_come_last_standing_then_walking():
    out = G.build(old(), LOOKS)
    k = 40 + len(G.AFTER)
    assert list(out["kind"][k:]) == ["out_of_reach", "way", "out_of_reach", "way"]
    assert not out["cmd"][:k + 2].any() and tuple(out["cmd"][k + 2]) == G.WALK and not out["cmd"][k + 3].any()
    assert np.linalg.norm(out["poses"][k][:, :3], axis=1).min() > 1.0 and (out["poses"][k + 1] == G.PREP).all()


def test_silent_legs_are_found_between_release_and_end():
    line = '[safety_node-25] [WARN] [{}] [safety_node]: {{"age": 0.2, "event": "input_quiet", "topic": "/safety/lowcmd_{}_in"}}\n'
    events = [{"name": "band_released", "wall": 100.0}, {"name": "end", "wall": 200.0}]
    with tempfile.TemporaryDirectory() as t:
        Path(t, "launch.log").write_text("".join(line.format(w, b) for w, b in (("99.0", "lower"), ("150.5", "lower"), ("151.0", "upper"), ("201.0", "lower"))))
        assert score.quiet_legs(t, events) == [150.5]


def test_late_ticks_fail_in_their_own_state():
    g = {"tick_over_ms": 10.0, "max_tick_over_share": 0.01, "max_tick_ms": 50.0}
    with tempfile.TemporaryDirectory() as t:
        assert score.tick_times(t, g) is None   # a run from before
        Path(t, "lmg_evals.yaml").write_text("part: program\nticks: recorded\n")
        assert score.tick_times(t, g) == {}
        rows = np.zeros((1000, 3))
        rows[:500] = [[1.0, 0.005, 0]] * 498 + [[1.0, 0.012, 0]] * 2
        rows[500:600] = [1.0, 0.025, 1]
        np.save(Path(t, "ticks.npy"), rows)
        got = score.tick_times(t, g)
        assert set(got) == {"fresh", "goal held"} and got["fresh"]["ticks"] == 500 and got["fresh"]["over_share"] == 0.004
        assert got["goal held"]["over_share"] == 1.0 and abs(got["goal held"]["max_ms"] - 25.0) < 1e-9


def test_the_nodes_ticks_are_timed():
    """A stand-in for golem_control's node module: only the ticks that ran a step are kept, with what went on."""
    with tempfile.TemporaryDirectory() as t:
        pkg = Path(t, "golem_control", "ros")
        pkg.mkdir(parents=True)
        Path(t, "golem_control", "__init__.py").write_text("")
        (pkg / "__init__.py").write_text("")
        (pkg / "whole_body_node.py").write_text("""import time
import numpy as np
class C:
    _step_count, _cmd_raw, goal_arm, searching = 0, np.zeros(3), np.zeros(2, bool), False
class WholeBodyControlNode:
    def __init__(self): self._ctrl, self.engaged = C(), False
    def _on_tick(self):
        time.sleep(0.002)
        if self.engaged: self._ctrl._step_count += 1
""")
        code = """from golem_control.ros.whole_body_node import WholeBodyControlNode
n = WholeBodyControlNode(); n._on_tick(); n.engaged = True; n._on_tick()
n._ctrl.goal_arm[0] = True; n._on_tick(); n._ctrl.searching = True; n._on_tick(); n._ctrl._cmd_raw[0] = 0.3; n._on_tick()"""
        env = {**os.environ, "PYTHONPATH": f"{Path(score.__file__).parent / 'record_plans'}:{t}", "GATE_TICKS": f"{t}/ticks.npy"}
        subprocess.run([sys.executable, "-c", code], env=env, check=True)
        rows = np.load(f"{t}/ticks.npy")
        rows = rows[rows[:, 0] > 0]
        assert rows[:, 2].tolist() == [0, 1, 2, 3] and (rows[:, 1] > 0.0019).all()


def test_the_split_stacks_steps_are_timed_and_told():
    with tempfile.TemporaryDirectory() as t:
        pkg = Path(t, "golem_control", "controllers")
        pkg.mkdir(parents=True)
        for d in (pkg.parent, pkg):
            (d / "__init__.py").write_text("")
        (pkg / "lower_policy.py").write_text("import time\nimport numpy\nclass PolicyRunner:\n    def step(self, x): time.sleep(0.002); return x + 1\n")
        code = "from golem_control.controllers.lower_policy import PolicyRunner as P\np = P()\nassert [p.step(k) for k in range(20)] == list(range(1, 21))"
        env = {**os.environ, "PYTHONPATH": f"{Path(score.__file__).parent / 'record_plans'}:{t}", "GATE_TICKS": f"{t}/ticks.npy"}
        subprocess.run([sys.executable, "-c", code], env=env, check=True)
        Path(t, "events.json").write_text(json.dumps({"events": [{"name": "band_released", "wall": 1.0}]}))
        got = score.step_times(t)
        assert set(got) == {"legs"} and got["legs"]["steps"] == 20 and got["legs"]["median_ms"] > 1.9 and got["legs"]["gap_median_ms"] >= got["legs"]["median_ms"]
        told = "\n".join(score.extras({"left_out": ["stops by the arm guard"], "steps": got}))
        assert "Left out: stops by the arm guard" in told and "Steps, legs: 20" in told


def test_how_the_robot_stood_after_the_last_goal():
    t = np.arange(0.0, 70.0, 0.1)
    pelvis = np.stack([np.where(t > 5.0, 0.001 * (t - 5.0), 3.0), 0 * t, 0 * t + 1.0], 1)   # still walking at first, then a slow drift
    events = [{"name": "arms_end", "sim": 3.5}, {"name": "stood_after_arms", "sim": 63.5}]
    got = score.stood(events, t, pelvis, np.cos(np.radians(0 * t + 2.0)), None)
    assert abs(got["m"] - 0.058) < 0.001 and abs(got["s"] - 58.0) < 0.2 and abs(got["tilt_deg"] - 2.0) < 1e-6
    assert score.stood(events[:1], t, pelvis, None, None) is None and score.stood(events, t, pelvis, None, 30.0) is None


def test_looks_are_poses_main_would_send():
    """Unit quaternions, and no direct look further than GOLEM's split (0.10 m, 0.35 rad) from the goal before it."""
    p = np.array([[g["left"], g["right"]] for g in LOOKS["goals"]])
    assert np.allclose(np.linalg.norm(p[..., 3:], axis=-1), 1, atol=1e-3)
    for i in range(1, len(p)):
        if not LOOKS["goals"][i]["plan"]:
            assert np.linalg.norm(p[i, :, :3] - p[i - 1, :, :3], axis=-1).max() < 0.11
            assert 2 * np.arccos(np.clip(np.abs((p[i, :, 3:] * p[i - 1, :, 3:]).sum(-1)), 0, 1)).max() < 0.40


def test_a_trial_with_few_goals_is_as_recorded():
    out = G.build(old(8), LOOKS)
    assert len(out["kind"]) == 8 and (out["kind"] == "gate").all() and (out["poses"][5] == 5).all()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"[PASS] {name}")
