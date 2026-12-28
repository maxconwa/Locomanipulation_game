"""Training for targets from a policy that already walks (waypoint.py): it starts as exactly that policy, the law's rules for the
end of a move, the hidden force, the readings' faults, the costs, and who learns when."""
import copy
import json
import math
import os
from types import SimpleNamespace as NS

import jax
import jax.numpy as jp
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from locomanipulation_mjx import config, ppo, rewards, target, waypoint  # noqa: E402
from locomanipulation_mjx.shared import REPO  # noqa: E402
from locomanipulation_mjx.velocity import yaw_of  # noqa: E402

BASE, CFG = config.load(100), waypoint.apply(config.load(100))
START = REPO / "logs/skrl/locomanip_marl/PPO-2026-12-22_2023_MJX_100Hz_corrected"
OLD, NEW = {"legs": 94, "arms": 119, "critic": 140}, {"legs": 102, "arms": 119, "critic": 152}
ACTIONS, DT = {"legs": 12, "arms": 15}, 0.01
start = pytest.mark.skipif(not START.exists(), reason="the run it starts from is not here")


@pytest.fixture(scope="module", autouse=True)
def float32():
    """As in training; other test files switch the whole process to float64."""
    was = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", was)


def quat(yaw):
    return jp.stack([jp.cos(yaw / 2), 0 * yaw, 0 * yaw, jp.sin(yaw / 2)], 1)


def begun(n):
    """The old learner with agent_79152 and the new one widened from it."""
    nets = torch.load(START / "checkpoints/agent_79152.pt", map_location="cpu", weights_only=False)
    old, new = ppo.Learner(BASE, OLD, ACTIONS, n), ppo.Learner(CFG, NEW, ACTIONS, n)
    key = jax.random.PRNGKey(0)
    a = ppo.from_torch(old.init(key), nets)
    return old, a, new, waypoint.begin(ppo.widen(ppo.from_torch(new.init(key), nets), NEW, waypoint.scalers(CFG)), CFG)


# ------------------------------------------------------------ the start

def test_the_old_inputs_keep_their_places_and_the_new_ones_come_last():
    terms = lambda c, g: [k for k, v in c["observations"][g].items() if isinstance(v, dict)]  # noqa: E731
    assert terms(CFG, "legs") == [*terms(BASE, "legs"), "target"] and terms(CFG, "critic") == [*terms(BASE, "critic"), "target_distance"]
    assert terms(CFG, "arms") == terms(BASE, "arms")


def test_the_options_leave_the_others_alone():
    assert BASE == config.load(100)
    plain = target.apply(config.load(100))
    assert not {"law", "carry", "faults", "costs", "kernels_fixed"} & set(plain["target"]) and "waypoint" not in plain
    c = target.TargetCommand(plain, DT)
    assert not c.law and not c.final and not c.carry and not c.faults and not c.fixed


def test_the_mirror_covers_the_speed_and_the_target():
    learner, one = ppo.Learner(CFG, NEW, ACTIONS, 64), ppo.Learner(BASE, OLD, ACTIONS, 64)
    perm, sign = learner.mirror[:2]
    assert sorted(perm) == list(range(102)) and perm[-8:].tolist() == list(range(94, 102)) and sign[-8:].tolist() == [1, -1, 1, -1, -1, 1, 1, 1]
    np.testing.assert_array_equal(perm[:94], one.mirror[0])
    np.testing.assert_array_equal(sign[:94], one.mirror[1])
    at = 6  # after the gyro and the gravity: the speed
    assert perm[at:at + 3].tolist() == [6, 7, 8] and sign[at:at + 3].tolist() == [1, -1, -1]


@start
def test_at_the_start_it_is_the_old_policy():
    n = 32
    old, a, new, b = begun(n)
    rng, ma, mb, worst = np.random.default_rng(0), old.memory(), new.memory(), 0.0
    for t in range(40):
        obs = {g: rng.normal(np.asarray(a[k][s]["mean"]), 1.5 * np.sqrt(np.asarray(a[k][s]["var"])), (n, OLD[g])).astype(np.float32) for g, k, s in (("legs", "legs", "obs"), ("arms", "arms", "obs"), ("critic", "legs", "state"))}
        more = {**obs, "legs": np.c_[obs["legs"], rng.normal(0, 2, (n, 8))].astype(np.float32), "critic": np.c_[obs["critic"], rng.normal(0, 2, (n, 12))].astype(np.float32)}
        (x, ma), (y, mb) = old.act(a, obs, ma), new.act(b, more, mb)
        pairs = [(x["mean"], y["mean"]), *((x["value"][g], y["value"][g]) for g in ppo.AGENTS), *zip(jax.tree.leaves(ma), jax.tree.leaves(mb))]
        worst = max(worst, *(float(jp.abs(p - q).max()) for p, q in pairs))
    print(f"largest difference of a mean, a value or a hidden state over 40 steps: {worst:.2e}")
    assert worst < 2e-5
    for g in ppo.AGENTS:
        assert float(b[g]["t"]["policy"]) == 0 and all(not np.asarray(x).any() for x in jax.tree.leaves((b[g]["m"], b[g]["v"])))
    assert float(jp.exp(new.log_std(b["legs"]["params"]["policy"])).max()) <= 0.3 + 1e-6 and float(b["legs"]["lr"]) == pytest.approx(1e-4)


def test_walking_away_costs_more_than_standing_and_nothing_changes_at_the_target():
    f = rewards.TERMS["track_asked_cycle_exp"]
    old, new = (waypoint.apply(config.load(100), wide=w)["rewards"]["legs"]["track_lin_vel_xy"] for w in (0.0, 0.5))
    assert "wide" not in old["params"] and old == waypoint.apply(config.load(100))["rewards"]["legs"]["track_lin_vel_xy"] and old["weight"] == new["weight"]

    def pay(term, asked, does):  # per second, after a whole window of the same
        n, m = len(does), {"samples": jp.zeros((len(does), 70, 6)), "count": jp.zeros(len(does))}
        for _ in range(70):
            s = NS(root_vel_b=jp.array(does), root_omega_b=jp.zeros((n, 3)), command=jp.array([asked] * n), lin_vel_std=0.15, ang_vel_std=0.5)
            out, m = f(s, None, m, **term["params"])
        return term["weight"] * np.asarray(out)
    does = [[-0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]]
    a, b = (pay(t, [0.2, 0.0, 0.0], does) for t in (old, new))
    print("asked .2 m/s, does -.1, 0, .1, .2 m/s: before", a.round(3), "now", b.round(3))
    assert -0.03 < a[0] < 0 and b[0] < -0.3 and a[1] == b[1] == 0.0 and (np.diff(b) > 0.3).all() and b[3] == pytest.approx(a[3], abs=1e-5)
    sway = [[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [-0.05, 0.05, 0.0], [0.2, 0.0, 0.0]]
    for asked in ([0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.0, 0.6]):  # at the target, all but there, only a turn asked for
        np.testing.assert_array_equal(pay(old, asked, sway), pay(new, asked, sway))


def test_the_clock_goes_on_where_the_ramps_stood():
    c = waypoint.clock_of({"step": 79152, "enabled": True, "enabled_at": 37800, "streak": 0})
    assert c["step"] == 0 and c["step"] - c["enabled_at"] == 79152 - 37800
    with pytest.raises(ValueError):
        waypoint.clock_of({"step": 100, "enabled": False, "enabled_at": 0, "streak": 0})


# ------------------------------------------------------------ who learns

@start
def test_first_only_the_critics_learn_then_the_legs_and_never_the_arms():
    n, T = 8, 48
    _, _, learner, s = begun(n)
    r, f = np.random.default_rng(1), lambda *x: jp.asarray(np.random.default_rng(2).normal(0, 1, x), jp.float32)  # noqa: E731
    obs = {g: f(T, n, NEW[g]) for g in NEW}
    done = jp.asarray(r.random((T, n)) < 0.02, jp.float32)
    roll = {"obs": obs, "action": {}, "log_prob": {}, "value": {}, "streams": {g: {k: f(T, n) * 0.1 for k in ("own", "track", "cross")} for g in ppo.AGENTS},
            "lambda": {g: jp.full((T, n), 0.5) for g in ppo.AGENTS}, "terminated": done, "truncated": 0 * done, "memory": learner.memory()}
    for g in ppo.AGENTS:
        p = s[g]["params"]["policy"]
        mean = learner.actor_sequence(p, ppo.scale(s[g]["obs"], obs[g]), learner.memory()[g], 1.0 - done)
        roll["action"][g] = mean + jp.exp(learner.log_std(p)) * f(*mean.shape)
        roll["log_prob"][g] = learner.log_prob(mean, learner.log_std(p), roll["action"][g])
        roll["value"][g] = learner.value(s, g, obs["critic"])
    update = jax.jit(lambda s, hold: learner.update(s, roll, obs["critic"][-1], {g: jp.full(n, 0.5) for g in ppo.AGENTS}, False, hold))
    same = lambda a, b: all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))  # noqa: E731
    held, _ = update(s, jp.asarray(True))
    free, log = update(s, jp.asarray(False))
    for out, legs_stay in ((held, True), (free, False)):
        for g in ppo.AGENTS:
            assert same(out[g]["params"]["policy"], s[g]["params"]["policy"]) == (legs_stay or g == "arms")
            assert not same(out[g]["params"]["value"], s[g]["params"]["value"])
            assert same((out[g]["obs"], out[g]["state"]), (s[g]["obs"], s[g]["state"]))  # the scalers stay
    assert float(held["legs"]["lr"]) == float(s["legs"]["lr"]) and float(free["legs"]["lr"]) <= 5e-4 + 1e-9
    new = np.asarray(held["legs"]["params"]["value"][0]["weight"])[:, -12:]
    assert np.abs(new).max() > 0 and np.isfinite(new).all() and all(np.isfinite(float(v)) for v in log["legs"].values())


# ------------------------------------------------------------ the command

def walk(steps, n=256, change=None, move=None, **more):
    """A point that does what it is asked. move(t, stand, yaw): metres it is shifted besides, (N, 3)."""
    cfg = copy.deepcopy(CFG)
    for k, v in (change or {}).items():
        cfg["target"][k] = {**cfg["target"].get(k, {}), **v} if isinstance(v, dict) else v
    c = target.TargetCommand(cfg, DT)
    s = c.reset(c.init(n), jp.ones(n, bool), jp.zeros(n, bool), None)

    def one(carry, i):
        s, pose, v = carry
        s = c.step(s, jp.concatenate([pose[:, :2], jp.ones((n, 1))], 1), quat(pose[:, 2]), v, i, c.draw(jax.random.fold_in(jax.random.PRNGKey(3), i), n, jp.zeros(n, bool)), jp.ones((), bool), 1.0)
        e = s["env"]
        out = {k: e[k] for k in ("stand", "restart", "reopened", "arrived", "raw", "command", "tried", "quiet", "age", "kind", "limits", "way", "missed", "ended", "target")}
        out |= {"force": c.carried(s) if c.carry else jp.zeros((n, 2)), "around": e["carry"]["around"] if c.carry else jp.zeros(n), "read": e["odom"]["read"], "blind": e["odom"]["blind"], "offset": e["odom"]["offset"],
                "pose": pose, "stage": jp.stack([s["all"]["stage"][k] for k in ("lin", "ang")])}
        if c.losing:
            out["without"] = e["without"]
        if c.plain:
            out |= {"plain": e["plain"], "speed": e["speed"], "seen": c.odometry(s), "critic": c.target_error(s, jp.concatenate([pose[:, :2], jp.ones((n, 1))], 1), quat(pose[:, 2])),
                    "off": c.pose_error(s, jp.concatenate([pose[:, :2], jp.ones((n, 1))], 1), quat(pose[:, 2]))[0]}
        v = v + DT / 0.3 * (e["command"] - v)
        if move is not None:
            pose = pose + move(i, e)
        cos, sin = jp.cos(pose[:, 2]), jp.sin(pose[:, 2])
        return (s, pose + DT * jp.stack([cos * v[:, 0] - sin * v[:, 1], sin * v[:, 0] + cos * v[:, 1], v[:, 2]], 1), v), out
    s["all"]["stage"] = {"lin": jp.asarray(5, jp.int32), "ang": jp.asarray(6, jp.int32)}
    (s, *_), out = jax.lax.scan(one, (s, jp.zeros((n, 3)), jp.zeros((n, 3))), jp.arange(steps))
    return c, jax.tree.map(np.asarray, out)


@pytest.fixture(scope="module")
def run():
    return walk(6000)


def test_the_law_runs_at_the_picked_settings(run):
    c, o = run
    p = target.L.PICKED
    assert c.law == {k: p[k] for k in ("gain", "slowest", "near")} and set(c.final) == {"tries", "final", "reopen"}
    assert o["limits"][..., 0].min() >= 0.2 and o["limits"][..., 1].min() >= 0.3 and set(np.unique(o["kind"])) == set(range(5))
    asked = np.linalg.norm(o["raw"][..., :2], axis=-1)
    assert o["tried"].max() <= p["tries"]
    ended, missed = o["ended"].sum(), o["missed"].sum()
    print(f"{ended} ended, {missed} missed, restarts per arrival {o['restart'].sum() / o['arrived'].sum():.2f}, fastest asked {asked.max():.2f}")
    assert missed / (ended + missed) < 0.02


def test_the_kernels_stages_stay(run):
    assert (run[1]["stage"] == [5, 6]).all()


def test_the_force_comes_only_after_stops(run):
    o = run[1]
    on = np.abs(o["force"]).max(2) > 0
    stop = np.zeros_like(on)
    stop[1:] = (o["raw"][1:] == 0).all(2) & (o["raw"][:-1] != 0).any(2)
    since = np.zeros(on.shape, int) + 10**6
    for t in range(1, len(on)):
        since[t] = np.where(stop[t], 0, since[t - 1] + 1)
    c = waypoint.C.CARRY
    begins = on[1:] & ~on[:-1]
    assert begins.sum() > 300 and (since[1:][begins] <= c["delay"][1] / DT + 2).all() and on[(since > 200)].sum() == 0
    size = np.linalg.norm(o["force"], axis=2)
    top = waypoint.C.largest(c)
    assert size.max() <= top + 1e-6 and np.abs(np.diff(size, axis=0)).max() < top * math.pi * DT / c["seconds"][0] * 1.05  # smooth
    have = (o["around"][-1] > 0).mean()
    forward = (o["force"][..., 0] > 0)[on].mean()
    print(f"{begins.sum()} pushes, {100 * have:.0f} % of the robots have them, {100 * forward:.0f} % straight ahead")
    assert not on[:, o["around"][-1] == 0].any() and abs(have - c["episodes"]) < 0.1 and abs(forward - c["forward"]) < 0.08


def test_a_lost_target_leaves_no_way_and_no_speed_until_the_next():
    """What GOLEM's walk_target.py gives the policy then: inputs of a way of 0 with the old limits, the speed run down by the law's own follow()."""
    on = waypoint.apply(config.load(100), lost=0.3)["target"]["losing"]
    assert "losing" not in CFG["target"] and "slow" not in CFG["target"]["odometry"]
    _, o = walk(3000, change={"losing": on})
    gone = o["without"]
    begin, end = gone[1:] & ~gone[:-1], ~gone[1:] & gone[:-1]
    assert begin.sum() > 100 and (np.linalg.norm(o["raw"][:-1][begin], axis=1) > 0).all()  # only under way
    assert (o["way"][gone] == 0).all() and (o["raw"][gone] == 0).all() and o["stand"][gone].all()
    np.testing.assert_array_equal(o["limits"][1:][begin], o["limits"][:-1][begin])
    for i, e in np.argwhere(begin):
        last = np.flatnonzero(end[i:, e])
        if len(last):
            assert on["hold_s"][0] - 2 * DT <= last[0] * DT <= on["hold_s"][1] + 2 * DT
        speed = o["command"][i:i + 150, e]
        for a, b in zip(speed[:3], speed[1:4]):
            np.testing.assert_allclose(b, target.L.follow(a[None], np.zeros((1, 3)), DT)[0], atol=1e-5)
        assert len(speed) < 150 or (speed[-1] == 0).all()
    assert (o["kind"][1:][end] != target.STILL).mean() > 0.8  # and then another one
    print(f"{begin.sum()} lost, {100 * gone.mean():.1f} % of the time without a target")


def test_plain_speeds_and_targets_take_turns():
    cfg = waypoint.apply(config.load(100), lost=0.3, plain_speeds=0.3)["target"]
    assert "plain" not in CFG["target"]
    law = waypoint.apply(config.load(100), plain_speeds=0.3)["target"]["law"]
    assert law == {**target.L.PICKED, "none": "zeros"} and CFG["target"]["law"] == target.L.PICKED
    c, o = walk(6000, n=384, change={"losing": cfg["losing"], "plain": cfg["plain"]})
    P, G, S = o["plain"], o["without"], o["stand"]
    print(f"plain {100 * P.mean():.1f} % of the time ({100 * P[:300].mean():.1f} at first), without a target {100 * G.mean():.1f} %")
    assert 0.25 < P.mean() < 0.4 and not (P & G).any()
    # the inputs: all 0 without a target, whichever way it is without; never with one
    assert (o["seen"][P | G] == 0).all() and (o["seen"][~(P | G)][:, 6:] >= np.array([0.2, 0.3]) - 1e-6).all()
    # the speed: main's draws through main's low-pass, and the law's own ramp for a target
    now, before = P[1:], o["command"][:-1]
    np.testing.assert_allclose(o["command"][1:][now], (before + c.alpha * (o["speed"][1:] - before))[now], atol=1e-6)
    rest = ~P[1:] & ~P[:-1]
    np.testing.assert_allclose(o["command"][1:][rest][:5000], target.L.follow(before[rest][:5000], o["raw"][1:][rest][:5000], DT), atol=1e-5)
    speed = o["speed"][P]
    assert np.abs(speed[:, :2]).max() <= 0.5 and np.abs(speed[:, 2]).max() <= 1.0 and 0.15 < (speed == 0).all(1).mean() < 0.35
    assert (S[P] == (speed == 0).all(1)).all() and not o["ended"][1:][P[:-1]].any() and not o["missed"][1:][P[:-1]].any()
    # both changes happen while walking, and the speed goes on from where it was
    to, back = P[1:] & ~P[:-1], ~P[1:] & P[:-1]
    under_way = to & ~S[:-1] & (np.linalg.norm(o["command"][:-1], axis=-1) > 0.1)
    assert to.sum() > 100 and back.sum() > 100 and under_way.sum() > 20 and (back & (np.linalg.norm(o["command"][:-1], axis=-1) > 0.1)).sum() > 50
    assert np.linalg.norm(np.diff(o["command"], axis=0), axis=-1)[to].max() <= c.alpha * np.linalg.norm([1.0, 1.0, 2.0]) + 1e-6  # the low-pass, no jump
    # what is paid: walking has no place to be at; standing it is where the speed led it, and the critic sees the way back there
    assert (o["off"][P & ~S] == 0).all() and np.median(o["off"][P & S]) > 0 and np.percentile(o["off"][P & S], 95) < 0.25
    assert (o["critic"][P & ~S][:, :8] * np.array([1, 1, 1, 1, 1, 0, 1, 1]) == 0).all() and (o["critic"][P][:, 6:8] == 0).all()


def test_a_reached_target_and_no_target_differ_in_the_inputs():
    at = target.L.inputs(np.zeros((1, 3)), np.array([target.L.least(target.L.PICKED["slowest"])]))
    assert np.abs(at - target.L.nothing(1)).max() >= 0.3 and (target.L.nothing(1) == 0).all()


def test_slow_readings_come_in_their_share_of_the_episodes_and_leave_the_others():
    slow = waypoint.apply(config.load(100), slow=0.1)
    a, b = (target.TargetCommand(c, DT) for c in (CFG, slow))
    x, y = (c.draw(jax.random.PRNGKey(1), 20000, None) for c in (a, b))
    late, same = np.asarray(y["odom"]["delay"]), np.asarray(x["odom"]["delay"] == y["odom"]["delay"])
    assert (~same).mean() == pytest.approx(0.1, abs=0.01) and late[~same].min() >= 15 and late.max() == 25
    y["odom"]["delay"] = x["odom"]["delay"]
    assert all(np.array_equal(p, q) for p, q in zip(jax.tree.leaves(x), jax.tree.leaves(y)))
    assert b.init(2)["env"]["odom"]["past"].shape[1] == 26


def test_dropouts_and_jumps_are_as_often_and_as_big_as_asked():
    n, steps = 256, 4000
    o = walk(steps, n, change=dict(odometry=dict(noise=(0.0,) * 3, offset=(0.0,) * 3, offset_s=1e9, every=(1, 1), delay_steps=(0, 0)), faults=dict(start_jump=0.0)))[1]
    minutes, f = n * steps * DT, waypoint.FAULTS
    begin = (o["blind"][1:] > 0) & (o["blind"][:-1] <= 0)
    by = np.linalg.norm(np.diff(o["offset"][..., :2], axis=0), axis=2)
    jump = by > 0
    print(f"dropouts {begin.sum() / minutes:.3f}/s, longest {o['blind'].max():.2f} s; jumps {jump.sum() / minutes:.3f}/s, {100 * by[jump].mean():.1f} cm on average, {100 * by.max():.1f} at most")
    assert begin.sum() / minutes == pytest.approx(f["drop_rate"], rel=0.1) and 0.45 < o["blind"].max() <= 0.5
    assert jump.sum() / minutes == pytest.approx(f["jump_rate"], rel=0.15) and by.max() <= 0.05 + 1e-5 and by[jump].mean() == pytest.approx(0.025, rel=0.1)
    held = np.abs(np.diff(o["read"], axis=0)).max(2)[o["blind"][1:] > 0]
    assert held.max() == 0.0  # no reading during a dropout


def test_a_jump_in_the_step_a_target_is_given_shifts_the_reading_against_the_target():
    calm = dict(odometry=dict(noise=(0.0,) * 3, offset=(0.0,) * 3, offset_s=1e9, every=(1, 1), delay_steps=(0, 0)))
    see = lambda jump: walk(2, 256, change={**calm, "faults": dict(drop_rate=0.0, jump_rate=0.0, start_jump=jump), "shares": (0.0, 0.0, 1.0, 0.0, 0.0)})[1]  # noqa: E731
    a, b = see(0.0), see(1.0)
    by = np.linalg.norm(b["offset"][0, :, :2], axis=1)
    assert not a["offset"].any() and by.max() > 0.04 and (by > 0).all()
    np.testing.assert_allclose(b["read"][0, :, :2], b["offset"][0, :, :2], atol=1e-6)      # the robot stands at 0: the reading is off by the jump
    seen = np.linalg.norm(b["way"][0, :, :2] - a["way"][0, :, :2], axis=1)
    np.testing.assert_allclose(seen, by, atol=1e-5)                                         # and so is the way to the target, in the same step
    np.testing.assert_allclose(b["target"][0], a["target"][0], atol=1e-6)                   # the place the rewards use is where it was


LONG = dict(hold_s=(1e3, 1e3), shares=(0.0, 1.0, 0.0, 0.0, 0.0), cancel_share=0.0, faults=dict(drop_rate=0.0, jump_rate=0.0, start_jump=0.0),
            odometry=dict(noise=(0.0,) * 3, offset=(0.0,) * 3))


def shoved(metres, after):
    """Shoved along +x, `after` s after it arrived; not those that had corrected before. One that opens again starts to count afresh,
    so it can be shoved again, but only in the first 12 of the 30 s: all have time to walk back. Of the shoved ones: how far they are off at the end, and what they did."""
    push = lambda i, e: jp.where((jp.abs(e["quiet"] - after) < 0.4 * DT)[:, None] & (e["tried"] == 0)[:, None] & (i < 1200), jp.array([metres, 0.0, 0.0]), 0.0)  # noqa: E731
    o = walk(3000, 128, change=LONG, move=push)[1]
    hits = (np.linalg.norm(np.diff(o["pose"][..., :2], axis=0), axis=2) > 0.9 * metres).sum(0)
    assert (hits > 0).mean() > 0.6
    o = {k: v[:, hits > 0] for k, v in o.items() if k != "stage"}
    return np.linalg.norm(o["way"][-1, :, :2], axis=1), o


def test_after_two_seconds_the_move_is_over_unless_it_is_pushed_far():
    off, o = shoved(0.15, 3.0)
    final = o["quiet"][:-1] >= 2.0
    far = np.linalg.norm(o["way"][..., :2], axis=2).max(0, where=np.r_[[final[0]], final], initial=0.0) > 0.20  # with what it was off before
    again = (o["restart"][1:] & final).any(0)
    assert np.median(off) > 0.10 and final.any(0).all() and far.mean() < 0.2 and not again[~far].any()  # it stays, and sees that it is off
    off, o = shoved(0.30, 3.0)
    assert np.percentile(off, 95) < 0.08 and o["reopened"].any(0).all() and o["stand"][-1].all()
    off, o = shoved(0.15, 1.0)  # before that it corrects, but for one shoved across the target to less than 8 cm on its other side
    assert np.percentile(off, 95) < 0.08 and o["restart"].any(0).mean() > 0.95 and not o["reopened"].any()


# ------------------------------------------------------------ steps at the table: --step_targets, --long_stands, --standing_costs, --tilt, --arms_off, --ramps_over

BEST = REPO / "logs/skrl/locomanip_marl/PPO-2026-12-21_0347_PaperV3_100Hz"
TABLE = dict(wide=0.5, hand_goals=(0.2, 0.2), plain_speeds=0.3, steps=0.5, long_stands=0.5, standing_costs=(2.0, 2.0), tilt=1.25, arms_off=True)


def test_the_new_options_are_off_by_default_and_change_only_their_own():
    off = waypoint.apply(config.load(100), steps=0.0, long_stands=0.0, standing_costs=(0.0, 0.0), tilt=0.0, arms_off=False, late=None)
    assert off == CFG and "stands" not in CFG["target"] and not {"pelvis_turning_standing", "foot_lifted_standing"} & set(CFG["rewards"]["legs"])
    assert config.load(100) == BASE

    def changed(a, b, at=""):
        if isinstance(a, dict) and isinstance(b, dict):
            return {p for k in {**a, **b} for p in changed(a.get(k), b.get(k), f"{at}/{k}")}
        return set() if a == b else {at}
    new = lambda **k: changed(CFG, waypoint.apply(config.load(100), **k))  # noqa: E731
    assert new(steps=0.5) == {"/target/shares", "/target/short_m", "/target/long_m"} and new(long_stands=0.5) == {"/target/stands"}
    assert new(standing_costs=(2.0, 0.0)) == {"/rewards/legs/pelvis_turning_standing"} and new(standing_costs=(0.0, 2.0)) == {"/rewards/legs/foot_lifted_standing"}
    assert new(tilt=1.25) == {"/lowstate_imu/quat_bias_deg/pitch"} and new(tilt=0.5) == set() and new(late=3.0) == {"/target/costs/late"}
    assert new(arms_off=True) == {"/actions/arm_pos/residual_integrate_gain"}
    with pytest.raises(ValueError):
        waypoint.apply(config.load(100), steps=0.96)


def test_half_of_the_targets_are_steps_all_round_and_half_are_held_long():
    cfg = waypoint.apply(config.load(100), steps=0.5, long_stands=0.5)
    shares = cfg["target"]["shares"]
    old = CFG["target"]["shares"]
    assert sum(shares) == pytest.approx(1.0) and shares[1] == 0.5 and shares[0] == old[0]
    np.testing.assert_allclose(np.array(shares[2:]) / shares[2], np.array(old[2:]) / old[2])
    a, b = (target.TargetCommand(c, DT).draw(jax.random.PRNGKey(1), 20000, None) for c in (CFG, cfg))
    step = np.asarray(b["rel"][:, target.SHORT])
    size, bearing = np.linalg.norm(step[:, :2], axis=1), np.degrees(np.arctan2(step[:, 1], step[:, 0]))
    assert 0.05 <= size.min() < 0.051 and 0.34 < size.max() <= 0.35 + 1e-6 and 0.35 <= np.linalg.norm(b["rel"][:, target.LONG, :2], axis=1).min()
    exact = [(np.abs((bearing - d + 180) % 360 - 180) < 0.01).mean() for d in range(0, 360, 45)]
    print("share of the steps in each of the eight directions:", np.round(exact, 3))
    assert min(exact) > 0.05 and max(exact) < 0.075  # half of them, evenly; the rest anywhere
    hold, before = np.asarray(b["hold"]), np.asarray(a["hold"])
    long = hold > 6.0
    assert long.mean() == pytest.approx(0.5, abs=0.02) and hold.max() <= 20.0 and np.median(hold[long]) == pytest.approx(13.0, abs=0.4)
    np.testing.assert_array_equal(hold[~long], before[~long])
    same = {k: v for k, v in b.items() if k not in ("rel", "hold")}
    assert all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves({k: a[k] for k in same}), jax.tree.leaves(same)))


def test_with_all_of_it_the_shares_of_the_time_are_as_asked():
    cfg = waypoint.apply(config.load(100), **TABLE)["target"]
    c, o = walk(9000, n=384, change={k: cfg[k] for k in ("shares", "short_m", "long_m", "stands", "plain")})
    P, S = o["plain"], o["stand"]
    ended, missed = o["ended"].sum(), o["missed"].sum()
    given = (o["age"][1:] < o["age"][:-1]) | (o["kind"][1:] != o["kind"][:-1])
    run = np.zeros(S.shape[1])
    longest = 0.0
    for t in range(len(S)):
        run = np.where(S[t] & ~P[t], run + DT, 0.0)
        longest = max(longest, run.max())
    print(f"plain {100 * P[3000:].mean():.1f} % of the time, standing at a target {100 * (S & ~P)[3000:].mean():.1f} %, longest {longest:.1f} s, {ended} ended, {missed} missed, {given.sum()} new ones")
    assert 0.24 < P[3000:].mean() < 0.37 and 18.0 < longest < 45.0 and missed / (ended + missed) < 0.02 and (S & ~P)[3000:].mean() > 0.35


def pay(name, params, command, rate=0.0, feet=(300.0, 300.0), steps=300):
    """A leg term at each step. command, rate: numbers or f(step); feet: N, left and right, or f(step)."""
    f, L = rewards.TERMS[name], NS(window=70, step_dt=DT, zero_cmd_eps=BASE["zero_cmd_eps"])
    m = jax.tree.map(lambda v: jp.asarray(v)[None].astype(jp.float32), rewards.MEMORY[name](L, params))
    at, out = lambda v, t: v(t) if callable(v) else v, []  # noqa: E731
    for t in range(steps):
        s = NS(command=jp.array([[at(command, t), 0.0, 0.0]]), root_omega_b=jp.array([[0.0, 0.0, at(rate, t)]]), foot_force=jp.array([[[[0.0, 0.0, x] for x in at(feet, t)]]]))
        v, m = f(s, L, m, **params)
        out.append(float(v[0]))
    return np.array(out)


def test_turning_costs_only_a_robot_that_stands():
    p, name = waypoint.STANDING["turn"], "pelvis_turning_standing"
    grace = int(round(p["after"] / DT))
    assert p["after"] >= BASE["gait_period"]  # then the mean holds nothing from before
    still, slow, fast, walks = pay(name, p, 0.0), pay(name, p, 0.0, 0.02), pay(name, p, 0.0, -0.2), pay(name, p, 0.2, 0.5)
    assert not still.any() and not walks.any() and not fast[:grace - 1].any() and fast[grace + 1:].min() > 0.99 and 0.1 < slow[-1] < 0.2
    sways = pay(name, p, 0.0, lambda t: 0.3 * math.sin(2 * math.pi * t / 35))  # to and fro twice a cycle
    assert sways.max() < 0.02
    again = pay(name, p, lambda t: 0.2 if 150 <= t < 160 else 0.0, 0.2)  # a correction: the grace starts afresh
    assert again[149] > 0.99 and not again[150:160 + grace - 1].any() and again[-1] > 0.99


def test_a_lifted_foot_costs_only_a_robot_that_stands():
    p, name = waypoint.STANDING["lift"], "foot_lifted_standing"
    grace = int(round(p["after"] / DT))
    one = pay(name, p, 0.0, feet=(0.0, 600.0))
    assert not pay(name, p, 0.0).any() and not pay(name, p, 0.2, feet=(0.0, 600.0)).any() and not one[:grace - 1].any() and (one[grace + 1:] == 1.0).all()
    assert (pay(name, p, 0.0, feet=(600.0, 4.0))[grace + 1:] == 1.0).all() and not pay(name, p, 0.0, feet=(600.0, 6.0)).any()


def test_arriving_still_pays_with_the_costs():
    """The rates of agent_79152 (COSTS). --measure prints the same for the policy the run starts from."""
    rate, late = dict(walking=9.69, standing=13.32, late=10.35), waypoint.COSTS["late"]
    a = {(w, h): waypoint.ahead(**rate, cost=late, hold=h, way=w) for w in (2, 12) for h in (4, 13, 20)}
    print({k: round(v, 2) for k, v in a.items()})
    assert a[2, 4] == pytest.approx(1.0, abs=0.05) and a[12, 4] == pytest.approx(1.0, abs=0.1) and min(a.values()) > 0.3
    assert 0.0 < waypoint.ahead(**rate, cost=0.0, hold=4, way=12) < 0.15
    worst = rate["standing"] - sum(TABLE["standing_costs"])  # turning and stepping all the time while it stands
    assert worst > rate["late"] - late


def test_a_start_without_a_clock_needs_the_word_that_its_ramps_are_over():
    c = waypoint.clock_of({"enabled": True}, ramps_over=True)
    assert c["enabled"] and c["step"] == 0 and c["enabled_at"] <= -10**6
    for old, over in (({"enabled": True}, False), ({"enabled": False}, True), ({"step": 9, "enabled": True, "enabled_at": 3, "streak": 0}, True)):
        with pytest.raises(ValueError):
            waypoint.clock_of(old, over)


def test_measured_scalers_replace_the_built_in_ones():
    r = np.random.default_rng(0)
    x, y = r.normal(0.5, 2.0, (5000, 8)), r.normal(0.5, 2.0, (5000, 12))
    new = json.loads(json.dumps(waypoint.measured({"legs": np.stack([x.mean(0), (x**2).mean(0)]), "critic": np.stack([y.mean(0), (y**2).mean(0)])}, "a test")))
    s = waypoint.scalers(CFG, new)
    signs = np.array(target.MIRROR)
    assert s["legs"]["mean"].shape == (8,) and s["critic"]["mean"].shape == (12,) and new["measured_with"] == "a test"
    assert (s["legs"]["mean"][signs < 0] == 0).all() and s["critic"]["mean"][11] == 0 and s["critic"]["mean"][8] != 0
    np.testing.assert_allclose(s["legs"]["mean"][signs > 0], x.mean(0)[signs > 0])
    np.testing.assert_allclose(s["legs"]["var"], np.where(signs < 0, (x**2).mean(0), x.var(0)))
    bare = waypoint.scalers(waypoint.apply(config.load(100), carry=False), new)  # without the hidden force the critic has two inputs less
    assert bare["critic"]["mean"].shape == (10,)
    with pytest.raises(ValueError):
        waypoint.scalers(CFG, {**new, "legs": {"mean": [0.0] * 7, "std": [1.0] * 7}})


@pytest.mark.skipif(not (BEST / "checkpoints/agent_124800.pt").exists(), reason="BEST is not here")
def test_it_starts_as_exactly_best():
    """BEST comes from Isaac: no clock, no Adam state. Whatever the new inputs say, the widened policy and critics do what BEST does."""
    n, cfg = 32, waypoint.apply(config.load(100), **TABLE)
    nets = torch.load(BEST / "checkpoints/agent_124800.pt", map_location="cpu", weights_only=False)
    state = torch.load(BEST / "curriculum/state_124800.pt", map_location="cpu", weights_only=False)["env_state"]
    assert "clock" not in state and state["arm_goals_enabled"]
    old, new = ppo.Learner(BASE, OLD, ACTIONS, n), ppo.Learner(cfg, NEW, ACTIONS, n)
    a = ppo.from_torch(old.init(jax.random.PRNGKey(0)), nets)
    b = waypoint.begin(ppo.widen(ppo.from_torch(new.init(jax.random.PRNGKey(0)), nets), NEW, waypoint.scalers(cfg)), cfg)
    rng, ma, mb, worst = np.random.default_rng(0), old.memory(), new.memory(), 0.0
    for t in range(40):
        obs = {g: rng.normal(np.asarray(a[k][s]["mean"]), 1.5 * np.sqrt(np.asarray(a[k][s]["var"])), (n, OLD[g])).astype(np.float32) for g, k, s in (("legs", "legs", "obs"), ("arms", "arms", "obs"), ("critic", "legs", "state"))}
        more = {**obs, "legs": np.c_[obs["legs"], rng.normal(0, 2, (n, 8))].astype(np.float32), "critic": np.c_[obs["critic"], rng.normal(0, 2, (n, 12))].astype(np.float32)}
        (x, ma), (y, mb) = old.act(a, obs, ma), new.act(b, more, mb)
        worst = max(worst, float(jp.abs(x["mean"] - y["mean"]).max()), *(float(jp.abs(x["value"][g] - y["value"][g]).max()) for g in ppo.AGENTS))
    print(f"largest difference of a mean or a value over 40 steps: {worst:.2e}")
    assert worst < 2e-5 and float(jp.exp(new.log_std(b["legs"]["params"]["policy"])).max()) <= 0.3 + 1e-6


# ------------------------------------------------------------ stopping by itself

def test_the_early_stop():
    past = lambda rates: [{"step": 48 * (i + 1), "falls": r} for i, r in enumerate(rates)]  # noqa: E731
    assert not waypoint.too_many_falls(past([0.8] * 104), 0, 0.3)            # the first 5,000 steps
    assert waypoint.too_many_falls(past([1.2] * 11), 0, 0.3)
    assert waypoint.too_many_falls(past([0.1] * 104 + [0.5] * 22), 0, 0.3)
    assert not waypoint.too_many_falls(past([0.9] * 104 + [0.1] * 22), 0, 0.3)


def test_the_stop_before_contacts_are_dropped():
    assert not waypoint.too_many_rows(153, 200) and not waypoint.too_many_rows(190, 200) and waypoint.too_many_rows(191, 200) and waypoint.too_many_rows(250, 200)


def test_the_guard_against_fading():
    def past(reward, lin_err, falls):
        first, then = dict(reward=1.0, lin_err=0.1, falls=0.2, cos=0.9, action_change=-1.0), dict(reward=reward, lin_err=lin_err, falls=falls, cos=0.9, action_change=-1.0)
        return [{"step": s, **(first if s < 20000 else then)} for s in range(48, 30049, 48)]
    assert not waypoint.fading(past(1.0, 0.1, 0.2)) and not waypoint.fading(past(0.9, 0.1, 0.2))
    assert waypoint.fading(past(0.9, 0.12, 0.2)) and waypoint.fading(past(1.0, 0.12, 0.3)) and not waypoint.fading(past(0.9, 0.12, 0.3)[:600])


def test_a_continued_run_keeps_what_fading_compares_with(tmp_path):
    good, bad = dict(reward=1.0, lin_err=0.1, falls=0.2, cos=0.9, action_change=-1.0), dict(reward=0.3, lin_err=0.3, falls=1.2, cos=0.9, action_change=-1.0)
    rows = [{"step": s, **(good if s < 40000 else bad)} for s in range(48, 48001, 48)]
    file = tmp_path / "past.json"
    assert waypoint.history(file, 38400) == []
    file.write_text(json.dumps(rows))
    kept, later = waypoint.history(file, 38400), rows[800:]
    assert kept[-1]["step"] == 38400 and later[0]["step"] == 38448 and waypoint.reference(kept)
    assert waypoint.fading(kept + later) == waypoint.fading(rows) != ""
    assert not waypoint.fading(later) and not waypoint.reference(later)  # why it is kept: without it nothing is ever worse


def test_the_plant_of_a_run_is_read_from_its_folder(tmp_path):
    line, file = "physics 100 Hz, MuJoCo steps in each 4, soles points, impratio 20", tmp_path / "backend.txt"
    assert waypoint.physics_of(file) == ""
    file.write_text(f"locomanipulation_mjx\ncommit 1af851e\n{line}, arm goal slots 96\nstarts from x\n")
    assert waypoint.physics_of(file) == line == waypoint.plant(f"{line}, arm goal slots 8\n")


# ------------------------------------------------------------ in the whole env

def test_the_costs_and_the_force_in_the_env():
    if not os.environ.get("LMG_GOAL_POOL"):
        pytest.skip("LMG_GOAL_POOL: a run's arm_goal_pool.pt")
    from locomanipulation_mjx.env import Env
    n = 8
    env = Env(torch.load(os.environ["LMG_GOAL_POOL"], map_location="cpu", weights_only=False), n, cfg=CFG, slots=8, inner=4, soles="points", speed_cap=True, grippers="isaac", friction="stickslip")
    S, out = env.init(jax.random.PRNGKey(0), clock={"step": 0, "enabled": True, "enabled_at": -40000, "streak": 0})
    assert {k: v.shape[1] for k, v in out["obs"].items()} == NEW
    act = np.zeros((n, 27), np.float32)
    for _ in range(3):
        S, out = env.step(S, act, act)
    kept = jax.device_get(S)

    def pay(steps=1, **flags):
        S = jax.tree.map(jp.asarray, copy.deepcopy(kept))
        S["velocity"]["env"].update({k: jp.asarray(v) for k, v in flags.items() if k != "carry"})
        if "carry" in flags:
            S["velocity"]["env"]["carry"] = {**S["velocity"]["env"]["carry"], **flags["carry"]}
        for _ in range(steps):
            S, out = env.step(S, act, act)
        return np.asarray(out["own"]["legs"]), np.asarray(S["data"].qvel[:, :2]), np.asarray(yaw_of(S["data"].qpos[:, 3:7]))
    no, yes = np.zeros(n, bool), np.arange(n) % 2 == 0
    base = dict(restart=no, reopened=no, missed=no)
    zero, *_ = pay(**base)
    costs = CFG["target"]["costs"]
    np.testing.assert_allclose(zero - pay(**{**base, "restart": yes})[0], costs["restart"] * yes, atol=1e-5)
    np.testing.assert_allclose(zero - pay(**{**base, "missed": yes})[0], costs["missed"] * yes, atol=1e-5)
    np.testing.assert_allclose(zero, pay(**{**base, "restart": yes, "reopened": yes})[0], atol=1e-5)  # walking back after a push costs nothing
    force = {"t": jp.full(n, 0.5), "seconds": jp.ones(n), "peak": jp.asarray(np.c_[0.1 * yes, 0 * yes], jp.float32)}
    (_, v0, yaw), (_, v1, _) = pay(5, **base), pay(5, carry=force, **base)
    along = ((v1 - v0) * np.stack([np.cos(yaw), np.sin(yaw)], 1)).sum(1)
    print("pelvis's speed after .05 s of 10 % of the weight, m/s:", along.round(3))
    assert (along[yes] > 0.02).all() and np.abs(along[~yes]).max() < 1e-3


def test_all_of_it_in_the_env():
    """The arms' correction stays 0, the pitch error is as wide as asked, the two costs are charged to a robot that stands, and nothing breaks."""
    if not os.environ.get("LMG_GOAL_POOL"):
        pytest.skip("LMG_GOAL_POOL: a run's arm_goal_pool.pt")
    from locomanipulation_mjx.env import Env
    jax.clear_caches()  # the compiled env of the test before: two of them need over 6 GB
    n, cfg = 8, waypoint.apply(config.load(100), **TABLE)
    env = Env(torch.load(os.environ["LMG_GOAL_POOL"], map_location="cpu", weights_only=False), n, cfg=cfg, slots=8, inner=4, soles="points", speed_cap=True, grippers="isaac", friction="stickslip")
    S, out = env.init(jax.random.PRNGKey(0), clock=waypoint.clock_of({"enabled": True}, ramps_over=True))
    assert {k: v.shape[1] for k, v in out["obs"].items()} == NEW and float(env._ramps(S["warm"])[0]) == 1.0
    q = env.imu.draw(jax.random.PRNGKey(5), 20000)["bias_quat"]
    pitch = np.degrees(np.arcsin(np.clip(2 * np.asarray(q[:, 0] * q[:, 2] - q[:, 3] * q[:, 1]), -1, 1)))
    assert 1.2 < pitch.max() < 1.27 and -1.27 < pitch.min() < -1.2
    names = env.rewards["legs"].names
    i = [names.index(k) for k in ("pelvis_turning_standing", "foot_lifted_standing")]
    assert (np.array(env.rewards["legs"].weights)[i] == -2.0).all()
    rng = np.random.default_rng(0)
    for _ in range(4):
        act = rng.normal(0, 0.3, (n, 27)).astype(np.float32)
        S, out = env.step(S, act, act)
        assert not np.asarray(S["env"]["arm"]["residual"]).any()
        assert all(np.isfinite(np.asarray(v)).all() for v in (*out["obs"].values(), *out["reward"].values())) and not int(out["log"]["broken"])
    stood = {**S["velocity"]["env"], **{k: jp.zeros_like(S["velocity"]["env"][k]) for k in ("command", "raw")}, "stand": jp.ones(n, bool)}
    S["velocity"]["env"] = stood
    for k in ("pelvis_turning_standing", "foot_lifted_standing"):
        S["rewards"]["legs"][k]["stood"] = jp.full(n, 5.0)
    S["data"] = S["data"].replace(qpos=S["data"].qpos.at[:, 2].add(0.3), qvel=S["data"].qvel.at[:, 5].set(3.0))  # in the air, turning
    S, out = env.step(S, act, act)
    terms = np.asarray(out["log"]["terms"]["legs"])[i]
    print("turning and lifted feet, in the air:", terms.round(3))
    assert terms[0] < 0.0 and terms[1] == pytest.approx(-2.0)
