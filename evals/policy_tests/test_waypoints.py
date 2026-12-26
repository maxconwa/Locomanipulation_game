"""waypoints.py, waypoints_mujoco.py and score_waypoints.py, without a simulator: a healthy reading is the port's own model bit for bit, the
failing ones do what they say and are noticed as the robot's own rule notices them, the case file is paired as it claims and holds the
earlier tests' robots, and the scorer gives the right numbers for made-up robots whose numbers are known."""
import argparse
import json
import math
import shutil
import sys
import types

import numpy as np
import pytest

from evals.common import target_walk as W
from evals.policy_tests import cases as K
from evals.policy_tests import score_waypoints as SW
from evals.policy_tests import waypoints as WP

C, DT = WP.load(), K.DT
own = WP.rows_of(C)


def walk(make, start, rel, steps, fault=None, limits=(0.5, 1.0)):
    """n points that follow the law's speed with a lag -> the object, the poses, what is seen, asked and read each step."""
    n = len(start)
    w, pose, v = make(n), np.array(start, float), np.zeros((n, 3))
    w.give(pose, np.array(rel, float)[:, None, :2], np.array(rel, float)[:, 2], np.ones(n, int), np.tile(limits, (n, 1)))
    if fault is not None:
        w.fail(np.ones(n, bool), *fault)
    seen, poses = [], []
    for _ in range(steps):
        w.step(pose)
        seen.append(np.c_[w.seen(), w.command, w.read])
        v += DT / 0.3 * (w.command - v)
        pose = W.L.place(pose, DT * v)
        poses.append(pose)
    return w, np.array(poses), np.array(seen)


def port(**k):
    return lambda n: W.TargetWalk(W.ODOMETRY, DT, np.arange(n), 7, points=2, **k)


def mine(rows=None, **k):
    return lambda n: WP.Walk(W.ODOMETRY, DT, np.arange(n) if rows is None else rows, 7, points=2, **k)


ARGS = dict(law_from=None, settings=None, gain=None, slowest=None, lowpass=0.0, correction="off", colliders="full")
PICKED = getattr(W.L, "PICKED", None)   # this checkout's law may be one with PICKED or an earlier one
TARGET = {"odometry": dict(W.ODOMETRY), **({"law": {k: list(v) if isinstance(v, tuple) else v for k, v in PICKED.items()}} if PICKED else {})}   # as a run's env.yaml has it
with_picked = pytest.mark.skipif(PICKED is None, reason="this checkout's law has no PICKED")
OTHER = """
globals().pop("PICKED", None)
GAIN, SLOWEST, STOP, START = 1.5, 0.2, 0.05, 0.1
TABLE = {"closed_s": 1.5, "band_m": (0.05, 0.1)}
"""
CLOSES = """

class TargetWalk(TargetWalk):   # a made-up rule with a state of its own: after closed_s at its target it asks for nothing more
    held = 0.0

    def give(self, *a, who=None, **k):
        super().give(*a, who=who, **k)
        self.held = np.where(np.ones(self.n, bool) if who is None else who, 0.0, self.held)

    def step(self, pose):
        old = self.command
        super().step(pose)
        done = np.broadcast_to(self.held >= L.TABLE["closed_s"], (self.n,))
        self.held = np.where(self.arrived | done, self.held + self.dt, 0.0)
        self.command = np.where(done[:, None], L.follow(old, 0.0 * old, self.dt), self.command)
        self.on, self.arrived = self.on & ~done[:, None], self.arrived | done
"""
REFUSES = CLOSES + """
    def _limits(self, limits):
        %s

    _give = give

    def give(self, pose, points, end, count, limits, **k):
        self._give(pose, points, end, count, self._limits(np.array(limits, float)), **k)
"""


def run_code(folder, law="", walk=CLOSES):
    """A checkout with a run's own law in it: this one's with other numbers and another rule."""
    for path, source, more in ((WP.LAW, W.L.__file__, OTHER + law), (WP.WALK, W.__file__, walk)):
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(open(source).read() + more + "\n")
    for f in WP.files_of(W)["others"].values():
        shutil.copy(f, (folder / WP.LAW).parent)
    return folder


@pytest.fixture(autouse=True)
def this_checkouts_law():
    kept = WP.W, WP.Walk, dict(WP.FILES), dict(WP.SETTINGS)
    WP.SETTINGS["walk"] = WP.walk_settings(argparse.Namespace(**ARGS), True, None)
    yield
    WP.W, WP.Walk = kept[:2]
    WP.FILES.update(kept[2])
    WP.SETTINGS.update(kept[3])


def failing(kind, n, at=100, late=0, push=(0.0, 0.0)):
    full = lambda x: np.full(n, x)  # noqa: E731
    return full(WP.KINDS.index(kind)), full(at), full(late), np.tile(push, (n, 1)).astype(float)


START, REL = np.random.default_rng(1).uniform(-1, 1, (2, 12, 3)) * (1, 1, 2)
AHEAD = np.tile((3.0, 0.0, 0.0), (12, 1))


@pytest.mark.parametrize("drive", [dict(), dict(gain=1.5, slowest=2.0), dict(lowpass_s=0.5), *([PICKED] if PICKED else [])])
def test_without_a_fault_it_is_the_ports_own_model(drive):
    a, b = walk(port(**drive), START, REL, 900), walk(mine(**drive), START, REL, 900)
    np.testing.assert_array_equal(a[2], b[2])
    assert not b[0].noticed.any() and (drive or b[0].arrived.all())   # a point with a lag may circle its target under another gain


@pytest.mark.parametrize("kind", WP.KINDS)
def test_one_for_all_is_all_for_one(kind):
    fault = failing(kind, 12, late=30, push=(0.5, -0.3))
    together = walk(mine(), START, REL, 400, fault)[2]
    for i in (0, 5, 11):
        alone = walk(mine([i]), START[i:i + 1], REL[i:i + 1], 400, [x[i:i + 1] for x in fault])[2]
        np.testing.assert_array_equal(together[:, i], alone[:, 0])


def test_the_failing_readings_are_what_they_say():
    read = lambda x: x[2][:, :, -3:-1]  # noqa: E731
    fine = walk(mine(), START, AHEAD, 300)
    none = walk(mine(), START, AHEAD, 300, failing("none", 12))
    assert (np.ptp(read(none)[101:], axis=0) == 0).all() and none[0].noticed.all()
    jump = walk(mine(), START, AHEAD, 300, failing("jump", 12, push=(0.6, 0.0)))
    assert jump[0].noticed.all()
    np.testing.assert_array_equal(fine[2][:100], jump[2][:100])   # the same until it fails
    late = walk(mine(), START, AHEAD, 300, failing("late", 12, late=10))
    assert (late[0].bad_age == late[0].delay + 10).all() and not late[0].noticed.any()
    assert walk(mine(), START, AHEAD, 300, failing("late", 12, late=50))[0].noticed.all()
    # on a robot held in its place the reading is exactly the jump, or the way run away, off the healthy one
    for kind, push, at, off in (("jump", (0.06, 0.0), 100, 0.06), ("runaway", (0.0, 0.5), 200, 0.5)):
        out = []
        for f in (failing("fine", 12), failing(kind, 12, push=push)):
            w = mine()(12)
            w.give(START, np.zeros((12, 1, 2)), 0.0, np.ones(12, int), np.tile((0.5, 1.0), (12, 1)))
            w.fail(np.ones(12, bool), *f)
            for _ in range(at + 1):
                w.step(START)
            w.due[:] = 0
            w.step(START)
            out.append(w.read)
        assert np.abs(np.hypot(*(out[1] - out[0])[:, :2].T) - off).max() < 0.011


def test_a_lost_reading_stops_the_robot_until_the_next_target():
    w, poses, seen = walk(mine(), START, AHEAD, 600, failing("none", 12, at=300))
    assert w.noticed.all() and not w.command.any() and np.abs(np.diff(poses[-100:], axis=0)).max() < 1e-3
    np.testing.assert_allclose(seen[-1][:, :6], np.tile((0, 0, 0, 0, 0, 1.0), (12, 1)))
    change = np.linalg.norm(np.diff(seen[300:, :, 8:10], axis=0), axis=2)
    assert change.max() < W.L.SLOWER * DT * 1.001 and np.linalg.norm(seen[290, :, 8:10], axis=1).min() > 0.2   # it was walking; from the failure on the speed comes down by the law's own limit, no step
    w.give(poses[-1], REL[:, None, :2], REL[:, 2], np.ones(12, int), np.tile((0.5, 1.0), (12, 1)))
    assert not w.noticed.any()


@pytest.mark.parametrize("kind,late,push", [("fine", 0, (0, 0)), ("none", 0, (0, 0)), ("late", 45, (0, 0)), ("jump", 0, (0.4, 0.1)), ("jump", 0, (0.08, 0)), ("runaway", 0, (1.6, 0)), ("runaway", 0, (0.3, 0))])
def test_it_is_noticed_when_the_robots_own_rule_notices(kind, late, push):
    """MoveTarget, the robot's code, gets the same readings with the same stamps."""
    robot = pytest.importorskip("evals.deploy.move_target")
    assert robot.LOSS == WP.LOSS
    for case in range(6):
        w = mine([case])(1)
        rule = robot.MoveTarget({"distance": {"pos_cap": 0.3, "yaw_cap": 0.5}}, DT, 0.03)
        pose, got, kept, notice = np.zeros((1, 3)), [], {}, w._notice
        w.give(pose, [[[2.0, 0.0]]], 0.0, [1], [[0.5, 1.0]])
        w.fail(np.ones(1, bool), *failing(kind, 1, at=150, late=late, push=push))
        rule._read((-int(w.delay[0]) * DT, *w.read[0]), 0.0, True)

        def spy(took, new, first, w=w, kept=kept, notice=notice):
            kept["reading"] = ((w.bad_k - int(w.bad_age[0])) * DT, *new[0]) if took[0] else None
            return notice(took, new, first)
        w._notice = spy
        for _ in range(500):
            w.step(pose)
            r = kept["reading"]
            rule._read(r if r is not None and (w.bad_k - 1) * DT - r[0] <= 0.3 + 1e-9 else None, DT, False)
            got.append((bool(w.noticed[0]), bool(rule.lost)))
            pose = pose + [[0.3 * DT, 0, 0]]
        a, b = np.array(got).T
        assert np.array_equal(a, b), (case, a.argmax(), b.argmax())


# ---------------------------------------------------------------- the run's own law

def ready(sees=True, target=None, **k):
    WP.prepare(argparse.Namespace(**{**ARGS, **k}), sees, (dict(TARGET) if "law_from" not in k else {"odometry": dict(W.ODOMETRY)}) if target is None else target)


def test_the_runs_own_law_is_the_one_that_runs(tmp_path):
    ready(law_from=run_code(tmp_path), target={"odometry": {**W.ODOMETRY, "noise": [0.001] * 3}, "gain": 1.5, "law": {"STOP": 0.05, "band_m": [0.05, 0.1]}, "shares": [1, 0], "tries": 3})
    assert WP.numbers()["START"] == 0.1 and WP.numbers()["TABLE.closed_s"] == 1.5 and WP.SETTINGS["not_in_law"] == ["tries"] and WP.FILES["law"] == tmp_path / WP.LAW
    said = WP.said(argparse.Namespace(**ARGS))
    assert said["sha_law"] == WP.sha(tmp_path / WP.LAW) != WP.sha(W.L.__file__) and said["sha_walk"] == WP.sha(tmp_path / WP.WALK) != WP.sha(W.__file__)
    c = {**C, "fault": 0 * C["fault"]}
    w, pose = WP.Walks(c, [0, 1]), np.zeros((2, 3))
    w.begin(pose)
    for k in range(700):
        w.before(k, pose)
        if k >= 200:
            pose = W.L.place(np.zeros((2, 3)), C["rel"][[0, 1]] * min((k - 200) / 100, 1))   # glides there in 1 s
        if k >= 600:                                       # carried away after that rule closed the move: the target is seen, no step is asked
            pose = pose + [0.3 * min((k - 600) / 60, 1), 0.0, 0.0]
        w.walk.step(pose)
    assert w.walk.o["noise"] == [0.001] * 3 and w.walk.arrived.all() and not w.walk.command.any() and np.hypot(*w.walk.seen()[:, :2].T).min() > 0.2 and not w.walk.noticed.any()


@pytest.mark.parametrize("law,walk,settings,words", [
    ("", CLOSES, {"gain": 1.0}, "gain: 1.0 in the settings, 1.5 in"),
    ("", CLOSES, {"law": {"table": {"closed_s": 2.0}}}, "closed_s: 2.0 in the settings, 1.5 in"),
    ("del follow", CLOSES, {}, "can't be used as README.md says: AttributeError|target_law.py: follow"),
    ("", CLOSES + "\n    def seen(self):\n        return np.zeros((self.n, 5))\n", {}, r"seen\(\): \(1, 5\)"),
    ("", CLOSES + "\n    def __init__(self, settings, *a, **k):\n        super().__init__(*a, **k)\n", {}, "can't be used as README.md says"),
    ("", CLOSES + "\n    def _reading(self, pose):\n        super()._reading(pose)\n        self.read = self.read + 1e-6\n", {}, "has to follow it"),
    ("", CLOSES + "\nODOMETRY = {**ODOMETRY, 'drift': 0.1}\n", {}, "the settings' odometry has"),
])
def test_a_law_that_lacks_something_or_disagrees_stops_the_runner(tmp_path, law, walk, settings, words):
    with pytest.raises(SystemExit, match=words):
        ready(law_from=run_code(tmp_path, law, walk), target={"odometry": dict(W.ODOMETRY), **settings})


@pytest.mark.parametrize("how,words", [('assert (limits[:, 0] >= 0.25).all(), "too slow"; return limits', "AssertionError: too slow"), ("return np.maximum(limits, [0.25, 0.0])", "it makes .0.25, 0.5. of them"), ("", "")])
def test_limits_the_law_refuses_stop_the_runner(tmp_path, how, words):
    ready(law_from=run_code(tmp_path, walk=REFUSES % how if how else CLOSES))
    near = WP.choose(C, ["one_model"], ["near"])
    if not how:
        return WP.check_limits(C, near)
    with pytest.raises(SystemExit, match=f"refuses(.|\\n)*0.2, 0.5. m/s, rad/s in 80 rows: {words}"):
        WP.check_limits(C, near)
    WP.check_limits(C, WP.choose(C, ["one_model"], ["far"]))   # rows it takes are run


def test_the_cases_ask_for_no_limit_under_the_laws_slowest():
    WP.check_limits(C, np.arange(len(C["row"])))
    assert C["limits"].min(0).tolist() == [0.2, 0.3] and (np.hypot(*C["rel"][:, :2].T) > 0).sum() > 1000


def test_a_velocity_policy_can_take_anothers_odometry(tmp_path):
    (tmp_path / "env.yaml").write_text("target:\n  odometry: {every: !!python/tuple [2, 4], delay_steps: [1, 3], noise: [0, 0, 0], offset: [0, 0, 0], offset_s: 5.0}\n" + (f"  law: {json.dumps(TARGET['law'])}\n" if PICKED else ""))
    ready(sees=False, target={}, settings=tmp_path / "env.yaml", gain=1.5, slowest=2.0)
    assert WP.SETTINGS["odometry"]["delay_steps"] == [1, 3]
    for bad, words in ((dict(gain=1.5), "sees its target"), (dict(settings=tmp_path / "env.yaml"), "sees its target"), (dict(target={}), 'no "target" key')):
        with pytest.raises(SystemExit, match=words):
            ready(**bad)
    with pytest.raises(SystemExit, match="target_law.py"):
        ready(law_from=tmp_path / "nowhere")


@with_picked
def test_all_of_picked_reaches_the_law_for_either_kind_of_policy():
    for how in (dict(), dict(sees=False), dict(sees=False, target={}), dict(sees=False, target={}, gain=PICKED["gain"], slowest=PICKED["slowest"])):
        WP.SETTINGS["walk"] = None
        ready(**how)
        w = WP.Walks(C, [0]).walk
        assert {k: getattr(w, k) for k in PICKED} == PICKED and w.alpha is None
    # factors, counted once: 1.5 x GAIN 1.0 and 2 x SLOWEST 0.1, whatever the module's constants say
    ask = lambda d: W.L.wanted(np.array([[d, 0.0, 0.0]]), np.zeros(1), np.ones((1, 2), bool), np.array([[0.5, 1.0]]), gain=w.gain, slowest=w.slowest, near=w.near)[0][0, 0]  # noqa: E731
    assert (W.L.GAIN, W.L.SLOWEST, W.L.STOP) == (1.0, 0.1, 0.03) and np.allclose((ask(0.2), ask(0.1)), (0.3, 0.2))
    said = WP.said(argparse.Namespace(**ARGS))
    assert json.loads(said["walk"]) == {**TARGET["law"], "lowpass_s": 0.0} and said["picked"] and all(f"PICKED.{k}" in said["law"] for k in PICKED)
    if hasattr(W, "C"):
        assert said["sha_others"] == f"target_carry {WP.sha(W.C.__file__)}"


@with_picked
@pytest.mark.parametrize("sees", [True, False])
def test_part_of_picked_or_another_value_stops_the_runner(sees):
    law, odometry = TARGET["law"], dict(W.ODOMETRY)
    cases = [({"law": {k: v for k, v in law.items() if k != gone}}, f"lack .'{gone}'. of the law's PICKED") for gone in law]
    cases += [({"law": {**law, k: v}}, f"{k}: .* in the run's settings, .* in target_law.PICKED") for k, v in dict(gain=1.0, slowest=0.2, near=[0.04, 0.08, 0.05, 0.1], tries=3, final=3.0, reopen=None).items()]
    cases += [({}, "lack .'final', 'gain', 'near', 'reopen', 'slowest', 'tries'."), (dict(law), "lack .'final'"), ({"law": {**law, "settle_s": 0.4}}, "law.settle_s: 0.4 in the settings, a setting of TargetWalk's that PICKED doesn't have"),
              ({"law": law, "START": 0.1}, "START: 0.1 in the settings, 0.06 in")]
    for settings, words in cases:
        with pytest.raises(SystemExit, match=words):
            ready(sees=sees, target={"odometry": odometry, **settings})
    ready(sees=sees, target={"odometry": odometry, "law": {**law, "settle_s": 0.0}, "carry": {"stop": 0.5, "final": 9.0}, "near": 0.3, "new_one": 1})
    assert WP.SETTINGS["not_in_law"] == ["carry.final", "carry.stop", "near", "new_one"]
    with pytest.raises(SystemExit, match="sees its target" if sees else "gain: 1.0 in the command line, 1.5 in target_law.PICKED"):
        ready(sees=sees, gain=1.0)


@with_picked
def test_a_finished_move_stays_finished_unless_carried_far():
    """15 cm: it stands and sees the true way; 36 cm: it walks back. Walk and TargetWalk alike, though each keeps a clock of its own."""
    for push, back in ((0.15, False), (0.36, True)):
        for make in (mine(**PICKED), port(**PICKED)):
            w, pose, v, asked = make(1), np.zeros((1, 3)), np.zeros((1, 3)), []
            w.give(pose, [[[0.3, 0.0]]], 0.0, [1], [[0.3, 0.5]])
            for k in range(1500):
                w.step(pose)
                v += DT / 0.1 * (w.command - v)
                pose = W.L.place(pose, DT * v) + (700 <= k < 790) * np.array([push / 90, 0.0, 0.0])
                asked.append(np.abs(w.command).sum())
                if k in (699, 900):
                    assert w.arrived.all() and w.command.any() == 0 or back and k == 900
            assert (max(asked[800:]) > 0) == back and (abs(pose[0, 0] - 0.3) < 0.1) == back


def test_once_lets_go_at_the_first_arrival():
    """Carried 15 or 36 cm away after it arrived, the robot asks for no speed any more; before that it walks as with all of PICKED."""
    both = []
    for push in (0.0, 0.15, 0.36):
        for how in ({}, {"tries": 0, "reopen": None}):
            w, pose, v, asked = port(**{**PICKED, **how})(1), np.zeros((1, 3)), np.zeros((1, 3)), []
            w.give(pose, [[[0.3, 0.0]]], 0.0, [1], [[0.3, 0.5]])
            first = None
            for k in range(1200):
                w.step(pose)
                v += DT / 0.1 * (w.command - v)
                pose = W.L.place(pose, DT * v)
                first = k if first is None and w.arrived.all() else first
                if first is not None and first + 60 <= k < first + 90:
                    pose = pose + np.array([push / 30, 0.0, 0.0])
                asked.append(w.command.copy())
            asked = np.concatenate(asked)
            both.append(asked[: first + 1])
            assert first is not None and (np.abs(asked[first + 60:]).max() == 0) == (bool(how) or push == 0.0)
        np.testing.assert_array_equal(both[-1], both[-2])


def test_a_name_that_is_taken_stops_the_runner(tmp_path):
    with pytest.raises(SystemExit, match="names of this test's own: .*'noticed'."):
        ready(law_from=run_code(tmp_path, walk=CLOSES + "\n    noticed = None\n"))


def test_both_layouts_and_nothing_else():
    assert WP.layout(["joint_pos", "target"]) and WP.layout(["velocity_commands", "joint_pos", "target"]) and not WP.layout(["velocity_commands", "joint_pos"])
    assert WP.follows(["velocity_commands", "joint_pos", "target"]) == "target and velocity_commands"
    for terms in (["joint_pos"], ["target", "joint_pos"], ["velocity_commands", "target", "joint_pos"], ["target", "velocity_commands"]):
        with pytest.raises(SystemExit, match="the legs' inputs must have"):
            WP.layout(terms)
    with pytest.raises(SystemExit, match="short moves"):
        WP.layout(["velocity_commands", "target_odometry"])


MAINS = ["base_ang_vel", "projected_gravity", "velocity_commands", "ee_targets", "joint_pos", "joint_vel", "actions", "gait_phase", "gait_phase_cos", "reward_share"]


@pytest.mark.parametrize("terms", [[t for t in MAINS if t != "velocity_commands"] + ["target"], MAINS + ["target"], MAINS])
def test_mujocos_own_observations_have_both_layouts(terms):
    """sim.py's observations() itself, on a stand-in for the robot: the law's speed and its inputs where the run's order has them."""
    try:
        from evals.mujoco import sim as M
    except (ImportError, OSError) as e:
        pytest.skip(f"no MuJoCo or CL_Assets here: {e}")
    sim = next(k for k in vars(M).values() if isinstance(k, type) and "observations" in vars(k))
    w = WP.Walks(C, [300])
    w.begin(np.zeros((1, 3)))
    for k in range(260):
        w.before(k, np.zeros((1, 3)))
        w.walk.step(np.zeros((1, 3)))
    z = np.zeros
    robot = types.SimpleNamespace(imu=lambda: (z(3), z(3)), NOISE=dict(ang_vel=0, grav=0, jpos=0, jvel=0), rng=np.random.default_rng(0), gait=lambda: (z(2), z(2)), wrist_poses_b=lambda: [np.eye(7)[3]] * 2, believed=[np.eye(7)[3]] * 2,
                                  measured_q=lambda: z(27), default=z(27), noisy_dq=lambda s: z(27), obs_terms={"legs": terms}, walk=w.walk, odometry_cfg=None, leg_scale=1.0, applied=z(27), leg_idx=np.arange(12), residual=z(15), reward_share={})
    robot.observed_cmd = lambda: sim.observed_cmd(robot)
    x, seen, speed = sim.observations(robot)["legs"], w.walk.seen()[0], w.walk.command[0]
    assert np.linalg.norm(speed) > 0.1 and len(x) == 91 + 3 * ("velocity_commands" in terms) + 8 * ("target" in terms)
    if "velocity_commands" in terms:
        np.testing.assert_array_equal(x[6:9], speed)
    if "target" in terms:
        np.testing.assert_array_equal(x[-8:], seen)   # with velocity_commands: entries 95 to 102


# ---------------------------------------------------------------- the case file

def test_the_file_is_small_and_paired_as_it_says():
    assert WP.FILE.stat().st_size < 1e6
    one, varied, bad = (np.flatnonzero(C["set"] == s) for s in range(3))
    assert len(one) == len(varied) == 920 and len(bad) == 256
    same = [k for k in own if k not in ("row", "set") and not k.startswith("fault") and (k.startswith(("start_", "goal_", "hands_")) or k in ("rel", "limits", "group", "robot", "at", "by", "end", "twin"))]
    drawn = [k for k in own if k not in same and k not in ("row", "set") and not k.startswith("fault")]
    assert len(drawn) == 22 and {"friction_static", "payload_kg", "strength", "gain", "delay_s"} <= set(drawn)
    for k in same:
        np.testing.assert_array_equal(C[k][one], C[k][varied])
        np.testing.assert_array_equal(C[k][bad], C[k][C["twin"][bad]])
    for k in drawn:
        assert (C[k][np.r_[one, bad]] == C[k][:1]).all() and len(np.unique(C[k][varied].reshape(920, -1), axis=0)) > 1, k
    kinds = C["fault"][bad].reshape(-1, 4)
    assert (kinds == [1, 2, 3, 4]).all() and (np.ptp(C["fault_at"][bad].reshape(-1, 4), axis=1) == 0).all() and not C["fault"][:1840].any()


def test_near_mid_and_far_go_all_round():
    rel, group = C["rel"][:920], C["group"][:920]
    for g, (low, high, n) in enumerate(((.05, .35, 240), (.35, 1.5, 120), (1.5, 4.0, 120))):
        x = rel[group == g]
        d, bearing = np.hypot(x[:, 0], x[:, 1]), np.arctan2(x[:, 1], x[:, 0])
        assert len(x) == n and d.min() >= low and d.max() <= high and (x[:, 2] == 0).sum() == n // 2 and (x[:, 2] > 0).sum() == n // 4
        assert np.histogram(bearing, 8, (-math.pi, math.pi))[0].min() >= n // 8 - 1
        assert len(set(C["robot"][:920][group == g].tolist())) == n   # each robot once in a group


def test_turns_and_hands_are_the_commands_they_came_from():
    turn, hands = (np.flatnonzero((C["set"] == 1) & (C["group"] == g)) for g in (3, 4))
    assert C["robot"][turn].tolist() == list(range(240)) and C["robot"][hands].tolist() == list(range(240, 440))
    x = C["rel"][turn]
    seconds = (C["end"] - 400 - C["at"])[turn] * DT
    rate = np.abs(x[:, 2]) / seconds
    np.testing.assert_allclose(C["limits"][turn, 1], np.maximum(rate, 0.3), atol=1e-9)   # its own rate, or the law's slowest
    assert set(rate.round(9)) == {0.2, 0.3, 0.5}
    assert not x[:, :2].any() and (x[:, 2] > 0).sum() == 120 and .09 < np.abs(x[:, 2]).min() and np.abs(x[:, 2]).max() < 1.51
    x, move = C["rel"][hands], (C["hands_at"] - 400 - C["at"])[hands] * DT
    walks = np.hypot(x[:, 0], x[:, 1]) > 0
    speed = np.hypot(x[:, 0], x[:, 1])[walks] / move[walks]
    np.testing.assert_allclose(C["limits"][hands, 0][walks], np.maximum(speed, 0.2), atol=1e-9)   # its own speed, or the law's slowest
    assert (speed < 0.2 - 1e-9).sum() == 51 and abs(speed.min() - 0.12) < 1e-9
    assert (x[walks, 2] == 0).all() and (C["end"] - C["hands_at"])[hands].tolist() == [1000] * 200 and (C["by"] == C["hands_at"])[hands].all()


def test_the_arc_is_where_a_constant_command_leads():
    from evals.policy_tests.waypoints_draw import arc
    command, pose = np.array([[.3, 0, 0], [0, .2, 0], [0, 0, .5], [.3, -.1, .4], [.2, .2, -.5]]), np.zeros((5, 3))
    for _ in range(20000):
        pose = W.L.place(pose, command * 1e-4)
    np.testing.assert_allclose(arc(command, np.full(5, 2.0)), pose, atol=1e-4)


def test_a_trials_rows_are_spread_and_sets_can_be_chosen():
    few = WP.choose(C, few=14)
    assert len(set(WP.cells(C)[few].tolist())) == 14 == len(few)
    assert set(C["group"][WP.choose(C, ["varied"], ["turn", "hands"])].tolist()) == {3, 4} and len(WP.choose(C, ["varied"], ["turn", "hands"])) == 440
    assert len(WP.choose(C, ["readings"])) == 256 and len(WP.choose(C, ["varied", "readings"], ["near"])) == 496 and len(WP.choose(C, None, ["near"])) == 480


def test_walks_gives_each_robot_its_own_target_for_one_or_for_all():
    rows = np.array([0, 200, 330, 480, 1000, 2095])
    pose, rec = np.random.default_rng(0).normal(size=(6, 3)), {}
    for mode in ("all", "single"):
        out = []
        for who in ([np.arange(6)] if mode == "all" else [[j] for j in range(6)]):
            w, seen = WP.Walks(C, rows[who]), []
            w.begin(pose[who])
            for k in range(260):
                w.before(k, pose[who])
                w.walk.step(pose[who])
                now = w.now()
                seen.append(np.c_[now["seen"], now["arrived"], now["lost"], w.floor])
            out.append(np.array(seen))
        rec[mode] = np.concatenate(out, 1)
    np.testing.assert_array_equal(rec["all"], rec["single"])
    last = rec["all"][-1]
    off = np.hypot(*(last[:, 5:7] - W.L.place(pose, C["rel"][rows])[:, :2]).T)
    assert np.isnan(rec["all"][199, :, 5:]).all() and np.isfinite(last[:, 5:]).all() and off.max() < 0.06   # the odometry's own error


# ---------------------------------------------------------------- the scorer

def glide(tmp_path, name, rows, change=lambda i, r: None, sim="mujoco", **k):
    """A recording of robots that glide to the asked place in 2 s and stand there; change(i, r) spoils row i, r["fell"] its fall."""
    tapes, fell, floor = {k: [] for k in WP.RECORDED}, [], []
    for i in rows:
        at, end = int(C["at"][i]), int(C["end"][i])
        t = np.clip((np.arange(end) - at + 1) / 200.0, 0, 1)
        p, r = C["rel"][i] * t[:, None], WP.tape((end,)) | {"fell": -1}
        r["pelvis"][:] = np.c_[p[:, :2], np.ones(end), p[:, 2], np.zeros(end)]
        r["arrived"][:], r["feet"][:], r["hands"][:] = (t == 0) | (t >= 1), 300, 0.004
        change(int(i), r)
        fell.append(r["fell"])
        floor.append(C["rel"][i])
        for key in WP.RECORDED:
            tapes[key].append(r[key])
    a = argparse.Namespace(**ARGS)
    f = tmp_path / f"{name}_{sim}_{len(rows)}_{rows[0]}.npz"
    WP.save(f, C, rows, tapes, [len(x) if y < 0 else y for x, y in zip(tapes["feet"], fell)], fell, np.array(floor), **{"simulator": sim, "policy": name, "sees_target": False, "follows": "velocity_commands", "commit": "x", **WP.said(a), **k})
    return f


def test_a_perfect_robot_is_perfect(tmp_path):
    rows = WP.choose(C, few=56)
    sc = SW.Scores(C, {"BEST": [glide(tmp_path, "BEST", rows)]}, trial=True)
    for i, o in sc.R["BEST", "mujoco"].items():
        assert o["miss"] < 1e-3 and o["yaw"] < 1e-5 and o["still_late"] == o["within_4_08"] == 100 and o["fell"] == o["trips"] == o["again"] == 0
        assert (o["still_23"] == 100 or math.isnan(o["still_23"])) and abs(o["came"] - 1.99) < 0.011 and 0 < o["there"] <= 2.0
        if C["group"][i] == 4:
            assert o["lift"] == o["step"] == o["hands_again"] == o["hands_walk"] == 0 and o["place"] < 1e-3 and abs(o["hands_mm"] - 4) < 0.01
        if C["group"][i] == 3:
            assert o["far"] == 0
    words, js = SW.report(sc, "BEST", True)
    assert "**NO**" not in words and "A TRIAL" in words and all(v[-1] for v in js["marks"].values())


def test_each_fault_of_a_robot_shows_where_it_belongs(tmp_path):
    hands, near, turn = (np.flatnonzero((C["set"] == 1) & (C["group"] == g))[:6].tolist() for g in (4, 0, 3))
    fell_early, off = near[:2]
    lifts, restless, fell_hands, wakes = hands[:4]

    def change(i, r):
        by, at = int(C["by"][i]), int(C["hands_at"][i])
        if i == fell_early:
            r["fell"] = 260
        if i == off:
            r["pelvis"][400:, 0] += 0.10          # after it had been there
        if i == lifts:
            r["feet"][at + 50:at + 62] = 2.0
        if i == restless:
            r["arrived"][by - 150:by - 120] = 0
            r["pelvis"][by - 200:by, 1] += 0.05 * np.sin(np.arange(200) / 10)
        if i == fell_hands:
            r["pelvis"][at + 300:, 2], r["fell"] = 0.3, at + 300
        if i == wakes:
            r["arrived"][at + 100:at + 250] = 0
            r["arrived"][at + 400:at + 450] = 0
        if i == turn[0]:
            r["pelvis"][300:350, 0] -= 0.2
        if i == turn[1]:
            r["trip"][[100, 101, 300]] = 1
    r = SW.Scores(C, {"X": [glide(tmp_path, "X", near + turn, change), glide(tmp_path, "X", hands, change)]}, trial=True).R["X", "mujoco"]   # two files of one policy
    assert r[fell_early]["fell"] == 100 and math.isinf(r[fell_early]["miss"]) and r[fell_early]["still_late"] == 0 and math.isnan(r[fell_early]["lift"])
    assert abs(r[off]["miss"] - 10) < 0.01 and math.isinf(r[off]["there"]) and r[off]["within_5_1"] == 0
    assert r[lifts]["lift"] == r[lifts]["step"] == 100 and abs(r[lifts]["longest"] - 0.12) < 1e-9 and r[lifts]["again"] == 0
    assert r[restless]["again"] == 100 and r[restless]["still_late"] == 0 and r[restless]["sway"] > 5 and r[restless]["hands_again"] == 0
    assert r[fell_hands]["hands_fell"] == r[fell_hands]["lift"] == 100 and math.isinf(r[fell_hands]["place"]) and r[fell_hands]["miss"] < 1e-3
    assert r[wakes]["hands_again"] == 100 and abs(r[wakes]["hands_walk"] - 2.0) < 1e-9 and r[wakes]["again"] == 0
    assert 19.9 < r[turn[0]]["far"] < 20.1 and r[turn[0]]["miss"] < 1e-3 and r[turn[1]]["trips"] == 2


def test_the_earlier_formulas_stand_beside_the_recorded_robots(tmp_path):
    rows = WP.choose(C, ["varied"], ["turn", "hands"])
    first = int(rows[C["group"][rows] == 4][0])

    def change(i, r):
        if C["group"][i] == 3:
            r["pelvis"][300, 1] += 0.1 if i != rows[0] else 0.5
            if i == rows[1]:
                r["fell"] = 400
        elif i == first:
            at = int(C["hands_at"][i])
            r["feet"][at + 5:at + 25] = 0
            r["feet"][at + 60:at + 70] = 0
    words = "\n".join(SW.beside(SW.Scores(C, {"X": [glide(tmp_path, "X", rows, change)]}), "mujoco"))
    x = [line for line in words.splitlines() if line.startswith("| X |")]
    assert x[0].startswith("| X | 1 | 10.0 / 10.0 / 50.0 |") and x[1].startswith("| X | 200 | 0 | 0 | 0 | 0.00 / 0.00 / 0.30 | 0.00 / 0.00 / 0.20 |")
    assert "| BEST, velocity, recorded | 5 | 20.0 / 57.4 / 106.7 |" in words and "| 197 | 1 | 30 | 7 | 0.00 / 0.24 / 1.76 |" in words   # table.md, steps.md


def test_ranges_are_paired_safe_with_falls_and_count_robots():
    x = np.random.default_rng(0).normal(10, 3, 200)
    v, lo, hi = SW.ranges(x + 1, "mean", x)
    assert abs(v - 1) < 1e-9 and abs(lo - 1) < 1e-9 and abs(hi - 1) < 1e-9
    y = np.r_[x, np.full(4, np.inf)]
    assert math.isfinite(SW.ranges(y, "p95")[0]) and math.isinf(SW.stat(y, "max")) and SW.text(math.inf, 1) == "never"
    hits = [(lambda q: q[1] <= 30 <= q[2])(SW.ranges(100.0 * (np.random.default_rng(s).uniform(size=128) < .3), "mean", seed=s)) for s in range(200)]
    assert 0.9 <= np.mean(hits) <= 0.985
    # the same robots twice say no more than once
    width = lambda q: q[2] - q[1]  # noqa: E731
    alone, twice = SW.ranges(x, "mean"), SW.ranges(np.r_[x, x], "mean", robot=np.r_[np.arange(200), np.arange(200)])
    assert abs(width(twice) / width(alone) - 1) < 0.05


def test_paired_over_robots_is_ranges_when_each_robot_has_one_row():
    r = np.random.default_rng(3)
    x, y = r.normal(10, 3, 200), r.normal(9, 3, 200)
    x[:4] = np.inf
    for kind in ("mean", "median", "p95"):
        a, b = SW.paired(np.where(np.isinf(x), 30, x) if kind == "mean" else x, y, kind, np.arange(200)), SW.ranges(np.where(np.isinf(x), 30, x) if kind == "mean" else x, kind, y)
        assert abs(a[0] - b[0]) < 1e-9 and np.abs(np.subtract(a[1:], b[1:])).max() < 0.35 * (b[2] - b[1])
    assert SW.paired(x, x, "p95", np.arange(200)) == (0.0, 0.0, 0.0)
    once, twice = SW.paired(y, y + r.normal(0, 1, 200), "mean", np.arange(200)), None
    twice = SW.paired(np.r_[y, y], np.r_[y, y] + 1, "median", np.r_[np.arange(200), np.arange(200)])
    assert once[1] < once[0] < once[2] and np.allclose(twice, -1)


def test_the_training_sides_marks(tmp_path):
    rows = WP.choose(C, ["varied"])
    turns, hands = (rows[C["group"][rows] == g] for g in (3, 4))

    def worse(i, r):
        if i in turns[:20]:
            r["pelvis"][300, 1] += 0.4       # 8 % of the turns go 40 cm
        if i in hands[:20]:
            r["pelvis"][int(C["hands_at"][i]) + 100:, 0] += 0.09
        if i in rows[:60]:
            r["fell"] = 250
        if C["group"][i] < 3:
            r["pelvis"][250:, 1] += 0.02
    sc = SW.Scores(C, {"BEST": [glide(tmp_path, "BEST", rows)], "NEW": [glide(tmp_path, "NEW", rows, worse)]})
    words, js = SW.fixed_table(sc, "BEST")
    ok = {k.split("|")[0]: v[-1] for k, v in js.items() if "|NEW|" in k}
    assert list(ok.values()) == [False, True, False, False, False, False] and len(js) == 8 and abs(js["turns, farthest way in any direction, 95 %, cm|NEW|mujoco"][0] - 40) < 0.1
    same = SW.fixed_table(SW.Scores(C, {"BEST": [glide(tmp_path, "BEST", rows)], "NEW": [glide(tmp_path, "NEW", rows)]}), "BEST")[1]
    assert all(v[-1] for v in same.values())
    assert SW.FIXED in SW.report(sc, "BEST", False)[0]


def test_other_cases_half_groups_and_other_ways_are_refused(tmp_path):
    rows = WP.choose(C, ["varied"], ["turn"])
    good = glide(tmp_path, "X", rows)
    SW.Scores(C, {"X": [good]})
    with pytest.raises(SystemExit, match="other cases"):
        SW.Scores(C | {"digest": np.array("another")}, {"X": [good]})
    with pytest.raises(SystemExit, match="only some"):
        SW.Scores(C, {"X": [glide(tmp_path, "X", rows[:5])]})
    with pytest.raises(SystemExit, match="another way"):
        SW.Scores(C, {"X": [good, glide(tmp_path, "X", WP.choose(C, ["varied"], ["hands"]), walk=json.dumps({"gain": 9.0}))]})


def test_a_failing_reading_is_compared_with_the_same_walk(tmp_path):
    row = int(np.flatnonzero(C["set"] == 2)[0])   # four kinds of one walk, and the walk itself

    def change(i, r):
        at = int(C["at"][i] + C["fault_at"][i])
        if C["fault"][i] in (1, 3):
            r["lost"][at + 30:] = 1
        if C["fault"][i] == 4:
            r["pelvis"][at:, 0] += 1.0
    sc = SW.Scores(C, {"X": [glide(tmp_path, "X", [int(C["twin"][row]), *range(row, row + 4)], change)]}, trial=True)
    f = sc.F["X", "mujoco"]
    assert [f[row + k]["noticed"] for k in range(4)] == [100, 0, 100, 0] and abs(f[row]["after"] - 0.3) < 1e-9
    assert f[row + 3]["off"] > 50 and f[row]["fine_off"] < 1e-3
    assert "REPORT ONLY" in SW.fault_table(sc, "mujoco")[0][0]
    assert "runaway" in "\n".join(SW.fault_table(sc, "mujoco")[0])


# ---------------------------------------------------------------- MuJoCo's runner, with a point in the robot's place

class Point:
    """What waypoints_mujoco.job needs of CaseSim: a point that follows the speed asked."""
    late = None

    def __init__(self, actors, settings, c):
        self.obs_terms, self.m, self.goals, self.c = {"legs": settings["legs_obs_terms"]}, None, [], c
        self.actors, self.pose, self.v, self.worst, self.walk, self.k = {}, np.zeros(3), np.zeros(3), np.array([-1.0, 0, 0]), None, 0

    def start(self, rng):
        pass

    def root(self):
        x, y, a = self.pose
        return np.array([x, y, 1.0]), np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])

    def observations(self):
        parts = {"joint_pos": np.zeros(27), "target": self.walk.seen()[0], "velocity_commands": self.walk.command[0]}
        return np.concatenate([parts[t] for t in self.obs_terms["legs"]])

    def set_arm_goal(self, pose, q, drop):
        self.goals.append(self.k)
        assert np.shape(pose) == (2, 7) and np.shape(q) == (15,)

    def step(self, obs):
        self.v += DT / 0.3 * (self.walk.command[0] - self.v)
        self.pose = W.L.place(self.pose[None], DT * self.v[None])[0]
        self.k += 1
        self.walk.step(self.pose[None])
        type(self).late = self
        return self.observations()

    def foot_forces(self):
        return np.array([300.0, 310.0])


SETTINGS = {}   # the export's, for one test


@pytest.fixture
def runner(monkeypatch):
    SETTINGS.clear()
    SETTINGS.update(legs_obs_terms=["joint_pos", "target"], target={"odometry": dict(W.ODOMETRY)})
    for name, what in (("evals.mujoco.runner", {"reset_actors": lambda sim: None}),
                       ("evals.mujoco.policy", {"actor": lambda *a: None, "combined_settings": lambda *a: dict(SETTINGS)}),
                       ("evals.mujoco.colliders", {"add_argument": lambda p: p.add_argument("--colliders", default="full")}),
                       ("evals.policy_tests.mujoco", {"CaseSim": Point, "FALL_HEIGHT": .55, "FALL_TILT": .8, "collision_shapes": lambda m: "none"})):
        fake = types.ModuleType(name)
        fake.__dict__.update(what)
        monkeypatch.setitem(sys.modules, name, fake)
        parent, leaf = name.rsplit(".", 1)
        monkeypatch.setattr(sys.modules.get(parent) or __import__(parent, fromlist=["x"]), leaf, fake, raising=False)
    monkeypatch.delitem(sys.modules, "evals.policy_tests.waypoints_mujoco", raising=False)
    import evals.policy_tests.waypoints_mujoco as M
    monkeypatch.setattr(M, "wrist_misses", lambda sim, spare: np.array([.003, .005]))
    yield M
    sys.modules.pop("evals.policy_tests.waypoints_mujoco", None)


@pytest.mark.parametrize("own", [False, True])   # the checkout's own law as it is, with its PICKED if it has them; or a changed one from elsewhere
@pytest.mark.parametrize("terms", [["joint_pos", "target"], ["velocity_commands", "joint_pos", "target"], ["velocity_commands", "joint_pos"]])
def test_the_runner_end_to_end_with_a_point(runner, monkeypatch, tmp_path, terms, own, capfd):
    out = tmp_path / "p.npz"
    SETTINGS["legs_obs_terms"] = terms
    if own:
        SETTINGS["target"] = dict(TARGET)
    if "target" not in terms:
        SETTINGS.pop("target")
    law = [] if own else ["--law-from", str(run_code(tmp_path / "run"))]
    monkeypatch.setattr(sys, "argv", ["x", "--export", str(tmp_path), "--out", str(out), "--few", "28", "--workers", "1", *law])
    assert runner.main() == 0
    assert "fall" not in capfd.readouterr().out
    with np.load(out) as f:
        assert str(f["follows"]) == WP.follows(terms) and str(f["sha_law"]) == WP.sha(W.L.__file__ if own else tmp_path / "run" / WP.LAW)
        assert ('"START": 0.1,' in str(f["law"])) != own and json.loads(str(f["walk"])) == ({**TARGET.get("law", {"gain": 1.0, "slowest": 1.0}), "lowpass_s": 0.0} if own else {"gain": 1.0, "slowest": 1.0, "lowpass_s": 0.0})
    sc = SW.Scores(C, {"P": [out]}, trial=True)
    rows = {i: r for i, r in sc.R["P", "mujoco"].items() if C["set"][i] < 2}
    # OTHER's law is content at 5 cm and starts again beyond 10; this checkout's, 3 and 6, leaves the same point 2.5 cm off
    assert len(sc.R["P", "mujoco"]) == 28 and all(r["fell"] == 0 for r in rows.values())
    assert np.median([r["miss"] for r in rows.values()]) < 10 and np.mean([r["law_arrived"] for r in rows.values()]) > 85 and abs(next(r["hands_mm"] for r in rows.values() if r["hands_mm"] == r["hands_mm"]) - 4) < .01
    assert "1. Arrive" in SW.report(sc, "BEST", True)[0]


def test_the_runner_gives_both_hand_goals_at_their_steps(runner, tmp_path):
    a = argparse.Namespace(**ARGS | dict(export=None, cases=WP.FILE, law_from=run_code(tmp_path)))
    runner.begin(a)
    i = int(np.flatnonzero((C["set"] == 1) & (C["group"] == 4))[0])
    row, rec, steps, fell, floor, _ = runner.job((i, a))
    assert Point.late.goals == [0, int(C["hands_at"][i])] and steps == C["end"][i] and fell == -1 and np.isfinite(floor).all() and rec["pelvis"].shape == (steps, 5)
    SETTINGS["legs_obs_terms"] = ["joint_vel_of_another_robot", "target"]
    with pytest.raises(SystemExit, match="an input this simulator doesn't have"):
        runner.job((i, a))
    for terms, words in ((["target", "joint_pos"], "as the last one"), (["joint_pos"], "must have velocity_commands")):
        SETTINGS["legs_obs_terms"] = terms
        with pytest.raises(SystemExit, match=words):
            runner.begin(a)


def test_aim_shifts_where_it_walks_in_the_targets_own_frame():
    """A robot that follows the speed comes to stand beside the target by the aim, turned with the target; without one, on the target."""
    for aim in ((0.0, 0.0), (-0.06, 0.03)):
        w, pose, v = port(**{**PICKED, "aim": aim})(1), np.zeros((1, 3)), np.zeros((1, 3))
        w.give(pose, [[[0.5, 0.2]]], np.pi / 2, [1], [[0.3, 0.5]])
        for _ in range(1500):
            w.step(pose)
            v += DT / 0.1 * (w.command - v)
            pose = W.L.place(pose, DT * v)
        x, y, yaw = *w.points[0, 0], w.end[0]                               # the target as the odometry has it; forward is the room's left there
        assert abs(yaw - np.pi / 2) < 0.05 and np.hypot(x - 0.5, y - 0.2) < 0.05
        c, s = np.cos(yaw), np.sin(yaw)
        meant = [x + c * aim[0] - s * aim[1], y + s * aim[0] + c * aim[1], yaw]
        np.testing.assert_allclose(W.L.way(w._here(pose), np.array([meant])), w.way, atol=1e-3)
        assert w.arrived.all() and np.linalg.norm(w.way[0, :2]) < 0.08


def test_let_go_gives_up_a_target_the_robot_walks_away_from():
    """Robot 0 walks as asked; robot 1 is carried backwards at .4 m/s from 1 s after its target on: it is told to stand once it is .3 m too far, and the target stays given up."""
    c = WP.take(WP.load(), np.array([0, 0]))
    out = {}
    try:
        for let_go, still in ((None, False), (0.3, False), ("still", True)):
            WP.SETTINGS["let_go"], WP.SETTINGS["let_go_still"] = 0.3 if still else let_go, still
            w, pose, v, got = WP.Walks(c, np.arange(2)), np.zeros((2, 3)), np.zeros((2, 3)), []
            w.begin(pose)
            at = int(c["at"][0])
            for k in range(900):
                w.before(k, pose)
                w.walk.step(pose)
                v += DT / 0.1 * (w.walk.command - v)
                pose = W.L.place(pose, DT * v)
                if at + 100 <= k < at + 600:
                    pose[1, 0] -= DT * 0.4 * np.sign(c["rel"][1, 0])
                got.append(np.c_[pose, w.walk.command, w.now()["lost"], np.linalg.norm(w.walk.way[:, :2], axis=1), w.walk.arrived])
            out[let_go] = np.array(got)
    finally:
        WP.SETTINGS["let_go"], WP.SETTINGS["let_go_still"] = None, False
    a, b = out[None], out[0.3]
    np.testing.assert_array_equal(a[:, 0], b[:, 0])                     # a walk that goes well: nothing changes
    assert not a[:, :, 6].any() and not b[:, 0, 6].any()
    first = int(np.argmax(b[:, 1, 6] == 2))
    np.testing.assert_array_equal(a[:first, 1, :6], b[:first, 1, :6])
    assert at + 100 < first < at + 500 and (b[first:, 1, 6] == 2).all()
    left = at + int(np.flatnonzero(b[at:first, 1, 8])[-1]) + 1            # it had arrived: from the step it walks again the smallest way counts anew
    assert b[first, 1, 7] - b[left:first, 1, 7].min() > 0.3 - 1e-9 >= b[first - 1, 1, 7] - b[left:first - 1, 1, 7].min() - 0.012
    assert np.abs(a[first + 60:at + 600, 1, 3:5]).max() > 0.1            # without it the robot is asked to come back all the time
    s = out["still"]
    np.testing.assert_array_equal(s[:, 0], a[:, 0])
    np.testing.assert_array_equal(s[:first, 1], b[:first, 1])
    assert (s[first:, 1, 6] == 2).all() and (s[first + 60:, 1, 3:6] == 0).all() and (s[first + 1:, 1, 7] == 0).all()   # no target: a way of 0, no speed


def test_hold_keeps_the_inputs_of_the_arrival_until_a_new_target():
    c = WP.take(WP.load(), np.arange(2))
    WP.SETTINGS["hold"], free = True, []
    try:
        both = [WP.Walks(c, np.arange(2))]
        WP.SETTINGS["hold"] = False
        both.append(WP.Walks(c, np.arange(2)))
        for w in both:
            pose, v, out = np.zeros((2, 3)), np.zeros((2, 3)), []
            w.begin(pose)
            for k in range(900):
                w.before(k, pose)
                w.walk.step(pose)
                v += DT / 0.1 * (w.walk.command - v)
                pose = W.L.place(pose, DT * v)
                out.append(np.c_[w.walk.seen(), w.walk.arrived, w.walk.command])
            free.append(np.array(out))
    finally:
        WP.SETTINGS["hold"] = False
    held, plain = free
    at = int(c["at"][0])
    for i in range(2):
        first = at + int(np.argmax(plain[at:, i, 8] > 0))
        assert first > at + 20
        np.testing.assert_array_equal(held[at:first + 1, i], plain[at:first + 1, i])     # the same up to the arrival
        assert (held[first:, i, :8] == held[first, i, :8]).all() and np.ptp(plain[first:, i, :8], 0).max() > 1e-3
        assert (held[:at, i, :8] == held[0, i, :8]).all()                                # and on "stay here"
