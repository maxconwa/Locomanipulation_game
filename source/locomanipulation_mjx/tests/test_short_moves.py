"""short_moves.py: what each variant adds, on hand-made robots whose misses are known."""
import types

import jax
import jax.numpy as jp
import numpy as np
import pytest

from locomanipulation_mjx import config, rewards as R, short_moves, velocity

CFG = config.load(100)
N = 4
L = types.SimpleNamespace(window=70)


def command(variant=1, **odometry):
    cfg = short_moves.apply(CFG, variant)
    if odometry:
        cfg["short_moves"]["odometry"].update(odometry)
    return velocity.VelocityCommand(cfg, 0.01)


def ordinary(raw, left, stand=False, n=N):
    return {"left": jp.full(n, left), "raw": jp.tile(jp.asarray(raw, float), (n, 1)), "stand": jp.full(n, stand)}


def short(port, raw, left, stop, take=True, n=N):
    out = {"take": jp.full(n, take), "raw": jp.tile(jp.asarray(raw, float), (n, 1)), "left": jp.full(n, left), "stop": jp.full(n, stop)}
    return {**out, "odom": port.draw_short(jax.random.PRNGKey(3), n)["odom"]} if port.short["odometry"] else out


def quat(yaw):
    return jp.stack([jp.cos(yaw / 2), 0 * yaw, 0 * yaw, jp.sin(yaw / 2)], 1)


def drive(port, raw, left, stop, share, yaw0=0.7, practice=True, seconds=None):
    """A stand of 0.5 s, then one short move and its stop, by a robot that covers `share` of its commanded way exactly.
    -> per step: the pose, the state."""
    s = port.init(N)
    s = port.reset(s, jp.ones(N, bool), jp.zeros(N, bool), ordinary((0, 0, 0), 0.5, True))
    pose, out = jp.tile(jp.array([1.0, -2.0, yaw0]), (N, 1)), []
    step = jax.jit(lambda s, pose, k: port.step(s, jp.c_[pose[:, :2], jp.ones(N)], quat(pose[:, 2]), jp.zeros((N, 3)), k,
                                                {**ordinary((0.4, 0, 0), 9.0), "short": short(port, raw, left, stop)}, practice))
    for k in range(int(round((seconds or 0.5 + left + stop - 0.1) / 0.01))):
        s = step(s, pose, k)
        out.append((pose, s))
        pose = velocity.ahead(pose, 0.01 * share * s["env"]["command"])
    return out


def test_the_target_survives_the_stop():
    """Asked for 0.2 m, went 0.1 m, stopped: the rewards must see the missing 0.1 m through the stop."""
    port = command(2)
    out = drive(port, (0.2, 0.0, 0.0), 1.0, 4.0, share=0.5)
    pose, s = out[-1]
    e = s["env"]
    assert bool(e["hold"].all()) and bool(e["stand"].all()) and not bool(e["short"].any()) and not bool(e["fresh"].any())
    root = jp.c_[pose[:, :2], jp.ones(N)]
    dist, yaw, active = port.pose_error(s, root, quat(pose[:, 2]))
    assert np.allclose(dist, 0.1, atol=2e-3) and np.allclose(yaw, 0, atol=1e-5) and bool(active.all())
    state = types.SimpleNamespace(pose_error=(dist, yaw, active), change=0.0)
    p = short_moves.apply(CFG, 2)["rewards"]["legs"]["pose_target_linear"]["params"]
    assert np.allclose(R.TERMS["pose_target_linear"](state, L, **p), 0.1, atol=2e-3)
    state.change = 1.0
    assert np.allclose(R.TERMS["pose_target_linear"](state, L, **p), 0.3, atol=6e-3)
    # what the critic sees: ahead by 0.1 m, in the robot's own frame
    seen = port.target_error(s, root, quat(pose[:, 2]))
    assert np.allclose(seen[:, :4], [0.1, 0, 0, 1], atol=2e-3) and np.allclose(seen[:, 4], e["left"])
    # the miss is already visible while it still walks and as the stop begins
    active = [bool(port.pose_error(s, jp.c_[q[:, :2], jp.ones(N)], quat(q[:, 2]))[2].all()) for q, s in out]
    first = next(i for i, (_, s) in enumerate(out) if bool(s["env"]["hold"].all()))
    assert all(active[first:]) and not any(active[51:first])


def test_an_ordinary_stop_still_starts_where_the_robot_is():
    port = velocity.VelocityCommand(CFG, 0.01)  # main's: no short moves
    s = port.reset(port.init(N), jp.ones(N, bool), jp.zeros(N, bool), ordinary((0.2, 0, 0), 1.0))
    pose = jp.zeros((N, 3))
    for k in range(300):
        s = port.step(s, jp.c_[pose[:, :2], jp.ones(N)], quat(pose[:, 2]), jp.zeros((N, 3)), k, ordinary((0, 0, 0), 9.0, True))
        pose = velocity.ahead(pose, 0.005 * s["env"]["command"])
    dist, _, active = port.pose_error(s, jp.c_[pose[:, :2], jp.ones(N)], quat(pose[:, 2]))
    assert bool(active.all()) and float(dist.max()) < 0.055  # only half of the filter's 0.1 m tail: the 0.1 m walked short is gone


@pytest.mark.parametrize("raw,left", [((0.0, -0.2, 0.0), 0.7), ((-0.15, 0.1, 0.3), 2.0), ((0.0, 0.0, 0.3), 0.5)])
def test_an_exact_move_ends_on_the_target(raw, left):
    pose, s = drive(command(2), raw, left, 4.0, share=1.0)[-1]
    seen = command(2).target_error(s, jp.c_[pose[:, :2], jp.ones(N)], quat(pose[:, 2]))
    assert np.abs(np.asarray(seen[:, :3])).max() < 5e-3
    assert np.allclose(s["env"]["target"][:, 2] - 0.7, raw[2] * left, atol=5e-3)
    if raw[2] == 0:  # speed x time, get_steps' stop point, the filter's tail included
        assert np.allclose(jp.linalg.norm(s["env"]["target"][:, :2] - jp.array([1.0, -2.0]), axis=1), np.hypot(*raw[:2]) * left, atol=5e-3)


def test_after_the_stop_the_target_moves_on():
    out = drive(command(1), (0.2, 0, 0), 1.0, 1.0, share=0.5, seconds=2.6)
    pose, s = out[-1]
    assert bool(s["env"]["short"].all()) or not bool(s["env"]["hold"].any())
    assert float(jp.linalg.norm(s["env"]["target"][:, :2] - pose[:, :2], axis=1).max()) < 0.02


def test_no_short_move_before_its_time_or_at_an_episodes_start():
    port = command(1)
    out = drive(port, (0.2, 0, 0), 1.0, 1.0, share=0.5, practice=False)
    assert not any(bool((s["env"]["short"] | s["env"]["hold"]).any()) for _, s in out)
    s = port.reset(out[-1][1], jp.ones(N, bool), jp.zeros(N, bool), port.draw(jax.random.PRNGKey(0), N, jp.zeros(N, bool)))
    assert not bool((s["env"]["short"] | s["env"]["hold"]).any())


def test_draws():
    n, key, off = 200000, jax.random.PRNGKey(5), velocity.VelocityCommand(CFG, 0.01)
    port, c = command(3), short_moves.PRACTICE
    walked = jp.zeros(n, bool)
    a, b = off.draw(key, n, walked), port.draw(key, n, walked)
    assert all((np.asarray(a[k]) == np.asarray(b[k])).all() for k in a)  # the ordinary commands are the control's
    d = jax.tree.map(np.asarray, b["short"])
    turn = (d["raw"][:, :2] == 0).all(1)
    speed = np.linalg.norm(d["raw"][~turn, :2], axis=1)
    assert abs(turn.mean() - c["turn_share"]) < 0.005 and abs(d["take"].mean() - c["share"]) < 0.005
    assert speed.min() > c["speed"][0] - 1e-6 and speed.max() < c["speed"][1] + 1e-6
    assert np.abs(d["raw"][:, :2].mean(0)).max() < 2e-3 and abs(d["raw"][:, 2].mean()) < 2e-3  # no side is preferred
    assert abs(np.median(d["left"][~turn]) - np.sqrt(np.prod(c["length_s"]))) < 0.03 and d["left"][turn].max() < c["turn_length_s"][1] + 1e-6
    assert abs(d["odom"]["blind"].mean() - short_moves.ODOMETRY["blind"]) < 0.005
    assert (d["odom"]["delay"].min(), d["odom"]["delay"].max()) == short_moves.ODOMETRY["delay_steps"]


def track(component, v, c, change, std, steps=70, **still):
    """The term over `steps` of constant or given speeds. v, c: (steps, 3) or (3,)."""
    p = {**short_moves.apply(CFG, 1)["rewards"]["legs"]["track_lin_vel_xy" if component == "lin_xy" else "track_ang_vel_z"]["params"]}
    assert p["component"] == component
    if not still.get("new", True):
        p.pop("still")
    m = {k: jp.broadcast_to(jp.asarray(x), (1, *np.shape(x))) for k, x in R.MEMORY["track_velocity_cycle_exp"](L, p).items()}
    v, c = (np.broadcast_to(np.asarray(x, float), (steps, 3)) for x in (v, c))
    out = []
    for a, b in zip(v, c):
        s = types.SimpleNamespace(root_vel_b=jp.asarray(a)[None], root_omega_b=jp.asarray(a)[None], command=jp.asarray(b)[None], lin_vel_std=std, ang_vel_std=std, change=change)
        r, m = R.TERMS["track_velocity_cycle_exp"](s, L, m, **p)
        out.append(float(r[0]))
    return np.array(out)


def test_standing_still_earns_nothing_on_a_slow_command():
    for component, c, std in (("lin_xy", (0.1, 0, 0), 0.15), ("lin_xy", (0, -0.2, 0), 0.25), ("ang_z", (0, 0, 0.3), 0.3)):
        old, new = (track(component, (0, 0, 0), c, x, std)[-1] for x in (0.0, 1.0))
        assert old > 0.3 and abs(new) < 1e-6, (old, new)
        assert track(component, (0, 0, 0), c, 0.0, std)[-1] == pytest.approx(track(component, (0, 0, 0), c, 0.0, std, new=False)[-1], abs=1e-7)
        floor = 1 - np.exp(-(np.linalg.norm(c) / std) ** 2)
        assert track(component, c, c, 1.0, std)[-1] == pytest.approx(min(floor / 0.3, 1.0), abs=1e-5)
    wrong_way = track("lin_xy", (-0.1, 0, 0), (0.1, 0, 0), 1.0, 0.15)[-1]
    assert wrong_way < 0


def test_unchanged_where_it_should_be():
    for v, c in (((0.4, 0, 0), (0.5, 0, 0)), ((0.02, 0, 0), (0, 0, 0))):  # a fast walk, a stand
        assert track("lin_xy", v, c, 1.0, 0.15)[-1] == pytest.approx(track("lin_xy", v, c, 0.0, 0.15)[-1], abs=1e-4)
    # a perfect 0.7 s move earns in full although the command changes within the cycle
    c = np.zeros((140, 3))
    c[:, 0] = 0.2 * (1 - np.exp(-np.arange(140) / 50.0))
    c[70:, 0] = c[70, 0] * np.exp(-np.arange(70) / 50.0)
    new = track("lin_xy", c, c, 1.0, 0.15, steps=140)
    asked = np.array([np.mean(c[max(0, i - 69):i + 1, 0]) for i in range(140)])
    full = np.minimum((1 - np.exp(-(asked / 0.15) ** 2)) / 0.3, 1.0)
    assert np.allclose(new[asked >= 0.0501], full[asked >= 0.0501], atol=1e-4)


def test_odometry_without_errors_is_the_truth_and_blind_is_zero():
    exact = dict(delay_steps=(0, 0), noise=(0, 0, 0), offset=(0, 0, 0), every=1, blind=0.0)
    port = command(3, **exact)
    out = drive(port, (0.1, -0.15, 0.2), 1.5, 2.0, share=0.6)
    for pose, s in out[::40]:
        truth = port.target_error(s, jp.c_[pose[:, :2], jp.ones(N)], quat(pose[:, 2]))[:, :3]
        assert np.allclose(port.odometry(s), truth, atol=1e-5)
    assert float(jp.abs(port.odometry(out[-1][1])).max()) > 0.05
    port = command(3, blind=1.0)
    assert all(float(jp.abs(port.odometry(s)).max()) == 0 for _, s in drive(port, (0.2, 0, 0), 1.0, 1.0, share=0.5)[::20])


def test_odometrys_error_has_the_size_asked_for_and_does_not_grow():
    port, n = command(3, blind=0.0), 3000
    s = port.reset(port.init(n), jp.ones(n, bool), jp.zeros(n, bool), ordinary((0, 0, 0), 99.0, True, n))
    step = jax.jit(lambda s, k: port.step(s, jp.zeros((n, 3)), quat(jp.zeros(n)), jp.zeros((n, 3)), k,
                                          {**ordinary((0, 0, 0), 99.0, True, n), "short": port.draw_short(jax.random.fold_in(jax.random.PRNGKey(1), k), n)}))
    spread = {}
    for k in range(3001):
        s = step(s, k)
        if k in (100, 1000, 3000):
            spread[k] = np.asarray(port.odometry(s)).std(0)
    assert (spread[100] < spread[1000]).all() and np.allclose(spread[3000], np.hypot(0.01 * np.sqrt(2), 0.005 * np.sqrt(2)), rtol=0.08)
    assert np.allclose(spread[1000], spread[3000], rtol=0.12)


def test_critic_input_is_cut_and_empty_without_a_target():
    port = command(2)
    s = port.init(N)
    s = {**s, "env": {**s["env"], "fresh": jp.zeros(N, bool), "stand": jp.array([True, True, False, False]), "short": jp.array([False, False, True, False]),
                      "target": jp.tile(jp.array([3.0, 4.0, 2.0]), (N, 1)), "left": jp.full(N, 2.5)}}
    seen = np.asarray(port.target_error(s, jp.zeros((N, 3)), quat(jp.zeros(N))))
    assert np.allclose(seen[:3], [0.36, 0.48, 1.0, 1.0, 2.5]) and np.allclose(seen[3], [0, 0, 0, 0, 2.5])


def test_the_mirror_knows_the_new_input():
    from locomanipulation_mjx import ppo
    a = ppo.Learner(CFG, {"legs": 95, "arms": 1, "critic": 1}, {"legs": 12, "arms": 15}, 4)
    b = ppo.Learner(short_moves.apply(CFG, 3), {"legs": 98, "arms": 1, "critic": 1}, {"legs": 12, "arms": 15}, 4)
    k = len(a.mirror[0])
    assert (b.mirror[0][:k] == a.mirror[0]).all() and (b.mirror[1][:k] == a.mirror[1]).all()
    assert list(b.mirror[0][k:]) == [k, k + 1, k + 2] and list(b.mirror[1][k:]) == [1, -1, -1]


def test_planned_end():
    assert short_moves.planned_end(52512, 100000, 48, 200016) == 152544  # the control's warm start
    assert short_moves.planned_end(72000, 100000, 48, 200016) == 172032 and short_moves.planned_end(110000, 100000, 48, 200016) == 200016


def test_variants_add_up():
    names = lambda c, g: [k for k, v in c["observations"][g].items() if isinstance(v, dict)]  # noqa: E731
    one, two, three = (short_moves.apply(CFG, v) for v in (1, 2, 3))
    assert "short_moves" not in CFG and "still" not in CFG["rewards"]["legs"]["track_lin_vel_xy"]["params"]
    assert names(one, "critic") == names(CFG, "critic") and names(two, "critic") == names(three, "critic") == names(CFG, "critic") + ["target_distance"]
    assert names(two, "legs") == names(CFG, "legs") and names(three, "legs") == names(CFG, "legs") + ["target_odometry"]
    assert not [d for d in config.differences(two, three) if "short_moves" not in d and "target_odometry" not in d]
