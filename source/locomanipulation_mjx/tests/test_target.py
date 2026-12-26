"""Training for targets (target.py): a point that does what it is asked is taken to its targets, the target stays on the floor,
nothing the policy sees comes from the true pose, the new reward terms, the mirror."""
import jax
import jax.numpy as jp
import numpy as np
import pytest
from types import SimpleNamespace as NS

from locomanipulation_mjx import config, ppo, rewards, target
from locomanipulation_mjx.observations import Group
from locomanipulation_mjx.velocity import yaw_of

CFG = target.apply(config.load(100))
N, DT = 256, 0.01


@pytest.fixture(scope="module", autouse=True)
def float32():
    """As in training; other test files switch the whole process to float64."""
    was = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", was)


def quat(yaw):
    return jp.stack([jp.cos(yaw / 2), 0 * yaw, 0 * yaw, jp.sin(yaw / 2)], 1)


def walk(steps, practice=True, cfg=CFG, lag=0.3, noise=True, band=1.0, push=None, turns=1.0, sideways=1.0):
    cfg = {**cfg, "target": {**cfg["target"]}}
    if not noise:
        cfg["target"]["odometry"] = {**cfg["target"]["odometry"], "noise": (0.0,) * 3, "offset": (0.0,) * 3}
    c = target.TargetCommand(cfg, DT)
    s = c.reset(c.init(N), jp.ones(N, bool), jp.zeros(N, bool), None)

    def one(carry, i):
        s, pose, v = carry
        z = jp.concatenate([pose[:, :2], jp.ones((N, 1))], 1)
        s = c.step(s, z, quat(pose[:, 2]), v, i, c.draw(jax.random.fold_in(jax.random.PRNGKey(3), i), N, None), jp.asarray(practice), band)
        e = s["env"]
        out = {k: e[k] for k in ("target", "stand", "ended", "missed", "restart", "arrived", "miss", "kind", "command", "at", "fresh", "way", "age", "limits", "lost", "been", "deadline", "hold", "width")}
        out |= {"pose": pose, "obs": c.odometry(s), "critic": c.target_error(s, z, quat(pose[:, 2])), "stage": s["all"]["stage"]["lin"], "stage_ang": s["all"]["stage"]["ang"]}
        v = v + DT / lag * (e["command"] * jp.array([1.0, sideways, turns]) - v)
        if push is not None:  # shoved aside while it stands
            pose = pose + jp.where((e["stand"] & (jp.arange(N) % 2 == 0) & (i % push == 0))[:, None], jp.array([0.1, 0.0, 0.0]), 0.0)
        cos, sin = jp.cos(pose[:, 2]), jp.sin(pose[:, 2])
        pose = pose + DT * jp.stack([cos * v[:, 0] - sin * v[:, 1], sin * v[:, 0] + cos * v[:, 1], v[:, 2]], 1)
        return (s, pose, v), out
    start = jp.asarray(np.random.default_rng(0).uniform(-3, 3, (N, 3)), jp.float32)
    (s, *_), out = jax.lax.scan(one, (s, start, jp.zeros((N, 3))), jp.arange(steps))
    return c, s, jax.tree.map(np.asarray, out)


@pytest.fixture(scope="module")
def run():
    return walk(6000)


def test_a_point_gets_to_its_targets(run):
    _, _, o = run
    ended, missed = o["ended"].sum(), o["missed"].sum()
    miss, yaw = o["miss"][o["ended"]].T
    print(f"{ended} ended, {missed} missed, miss {100 * np.median(miss):.1f} / {100 * np.percentile(miss, 95):.1f} cm, heading p95 {np.percentile(yaw, 95):.3f}, "
          f"within 5 cm and .1 {((miss < .05) & (yaw < .1)).mean():.3f}, restarts per arrival {o['restart'].sum() / o['arrived'].sum():.2f}, standing {o['stand'].mean():.2f}")
    assert ended > 800 and missed / (ended + missed) < 0.02
    assert ((miss < 0.05) & (yaw < 0.1)).mean() > 0.9 and set(np.unique(o["kind"])) == set(range(5))


def test_the_target_stays_on_the_floor(run):
    o = run[2]
    moved = np.abs(np.diff(o["target"], axis=0)).max(2) > 1e-5
    new = (o["age"][1:] == 0) | (np.diff(o["at"], axis=0) != 0)
    assert moved.any() and not (moved & ~new).any()


def test_commands_keep_to_the_limits_and_change_gently(run):
    o = run[2]
    c = o["command"]
    assert np.linalg.norm(c[..., :2], axis=-1).max() <= 0.5 + 1e-5 and np.abs(c[..., 2]).max() <= 1.0 + 1e-5
    still = ~o["fresh"][1:]
    assert np.linalg.norm(np.diff(c[..., :2], axis=0), axis=-1)[still].max() < 1.01 * DT and np.abs(np.diff(c[..., 2], axis=0)).max() < 2.02 * DT


def test_without_errors_the_policy_and_the_critic_see_the_same_place():
    o = walk(1500, noise=False)[2]
    still = np.abs(np.diff(o["pose"], axis=0)).max(2) < 1e-5   # at rest a late reading is the pose
    rest = np.stack([still[i - 40:i].all(0) for i in range(40, len(still))])
    a, b = o["obs"][41:][rest], o["critic"][41:, :, :8][rest]
    assert len(a) > 1000
    np.testing.assert_allclose(a, b, atol=2e-3)


def test_before_the_warm_start_ends_only_far_targets_turns_and_stands():
    o = walk(3000, practice=False)[2]
    assert set(np.unique(o["kind"])) == {target.STILL, target.LONG, target.TURN}


def test_the_kernels_stage_moves_with_a_robot_that_follows(run):
    old = CFG["commands"]["base_velocity"]
    cfg = {**CFG, "commands": {**CFG["commands"], "base_velocity": {**old, "kernel_window_segments": 100}}}
    assert walk(5000, cfg=cfg)[2]["stage"][-1] >= 4


def test_a_robot_that_does_not_turn_does_not_narrow_the_turns_kernel():
    """The run of 24 Dec 2026 stopped on this: corrections at .15 rad/s counted as hits."""
    def stages(turns, **follows):
        cfg = {**CFG, "commands": {**CFG["commands"], "base_velocity": {**CFG["commands"]["base_velocity"], "kernel_window_segments": 100}},
               "target": {**CFG["target"], "kernel_follows": {**CFG["target"]["kernel_follows"], **follows}}}
        return walk(4000, practice=False, cfg=cfg, turns=turns, band=4.0)[2]["stage_ang"][-1]
    assert stages(0.03, ang=0.1, share=-np.inf) >= 2  # the rule before
    assert stages(0.03) == 0
    assert stages(1.0) >= 4


def test_a_robot_that_does_not_step_sideways_does_not_narrow_the_walks_kernel():
    def stages(sideways, side_count):
        cfg = {**CFG, "commands": {**CFG["commands"], "base_velocity": {**CFG["commands"]["base_velocity"], "kernel_window_segments": 100}},
               "target": {**CFG["target"], "kernel_follows": {**CFG["target"]["kernel_follows"], "side_count": side_count}}}
        return walk(4000, cfg=cfg, sideways=sideways, band=4.0)[2]["stage"][-1]
    assert stages(0.3, 10**9) >= 2  # not judged apart
    assert stages(0.3, 5) == 0
    assert stages(1.0, 5) >= 3


def test_tracking_pays_the_asked_speed_and_not_standing():
    f = rewards.TERMS["track_asked_cycle_exp"]
    n, cmd = 3, jp.array([[0.1, 0.0, 0.0]] * 3)
    m = {"samples": jp.zeros((n, 70, 6)), "count": jp.zeros(n)}
    for _ in range(70):
        s = NS(root_vel_b=jp.array([[0.1, 0, 0], [0.0, 0, 0], [0.05, 0, 0]]), root_omega_b=jp.zeros((n, 3)), command=cmd, lin_vel_std=0.2)
        out, m = f(s, None, m, "", "lin_xy", dict(lin=0.05, ang=0.1))
    assert out[1] == pytest.approx(0.0, abs=1e-6) and out[0] > out[2] > out[1] and out[0] > 0.7


def test_standing_beside_a_far_target_is_not_paid_as_walking():
    """The law asks for the turn first and no walking yet: only turning that way earns the walking's pay."""
    f = rewards.TERMS["track_asked_cycle_exp"]
    way, limits = np.array([[0.0, 3.0, 0.0]]), np.array([[0.5, 0.6]])
    want = target.L.wanted(way, np.zeros(1), np.ones((1, 2), bool), limits)[0][0]
    assert np.linalg.norm(want[:2]) < 0.05 and want[2] > 0.5
    turned = jp.array([0.0, 0.5, 1.0, -0.5]) * want[2]
    m = {"samples": jp.zeros((4, 70, 6)), "count": jp.zeros(4)}
    for _ in range(70):
        s = NS(root_vel_b=jp.zeros((4, 3)), root_omega_b=jp.stack([0 * turned, 0 * turned, turned], 1), command=jp.tile(jp.asarray(want), (4, 1)), lin_vel_std=0.5)
        out, m = f(s, None, m, "", "lin_xy", dict(lin=0.05, ang=0.1))
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0, -0.5], atol=0.02)
    s, m = NS(**{**vars(s), "command": jp.zeros((4, 3)), "root_omega_b": jp.zeros((4, 3))}), {"samples": jp.zeros((4, 70, 6)), "count": jp.zeros(4)}
    np.testing.assert_allclose(f(s, None, m, "", "lin_xy", dict(lin=0.05, ang=0.1))[0], 1.0)  # at the target: standing is right


def test_coming_closer_always_pays():
    d = jp.linspace(0.0, 1.0, 200)
    s = lambda yaw: NS(change=1.0, pose_error=(d, 0 * d, None), heading_error=(0 * d + yaw, None))  # noqa: E731
    f = rewards.TERMS["target_closeness"]
    v = np.asarray(f(s(0.0), None))
    assert (np.diff(v) <= 1e-7).all() and v[-1] == 0 and v[0] == pytest.approx(0.6 + 0.458 * 0.5) and np.abs(np.diff(v)).max() < 0.01
    assert (np.asarray(f(s(0.3), None)) <= v + 1e-7).all()


def test_the_mirror_of_the_new_input():
    names = [k for k, v in CFG["observations"]["legs"].items() if isinstance(v, dict)]
    assert names[-1] == "target" and "velocity_commands" not in names
    learner = ppo.Learner(CFG, {"legs": 99, "arms": 119, "critic": 1}, {"legs": 12, "arms": 15}, 64)
    perm, sign = learner.mirror[0], learner.mirror[1]
    assert len(perm) == 99 and sorted(perm) == list(range(99))
    assert perm[-8:].tolist() == list(range(91, 99)) and sign[-8:].tolist() == [1, -1, 1, -1, -1, 1, 1, 1]


def test_the_heading_error_is_zero_when_it_faces_the_way(run):
    c, s, _ = run
    e = {**s["env"], "target": jp.array([[3.0, 0.0, 2.0]] * N), "ahead": jp.zeros(N)}
    err, _ = c.heading_error({"env": e}, quat(jp.zeros(N)), jp.zeros((N, 3)))
    np.testing.assert_allclose(err, 0.0, atol=1e-6)


def test_arrived_starts_wide_and_ends_at_the_laws_own():
    way, on = jp.array([[0.10, 0.0, 0.1]] * 2), jp.ones((2, 2), bool)
    f = lambda band: target.L.wanted(way, jp.zeros(2), on, jp.ones((2, 2)), jp, jp.full((2, 2), band))[1]  # noqa: E731
    assert not np.asarray(f(4.0)).any() and np.asarray(f(1.0)).all()


def test_a_wide_arrival_does_not_end_a_short_move_at_birth():
    o = walk(3000, band=4.0)[2]
    short = (o["kind"] == target.SHORT) & (o["age"] == 0) & ~o["been"]
    born = (o["kind"] == target.SHORT) & (o["age"] == 0) & o["been"]
    assert short.sum() > 50 and born.sum() < 0.15 * short.sum()


def test_a_robot_shoved_off_its_target_goes_back_and_keeps_it():
    o = walk(5000, push=400)[2]
    print(f"restarts {o['restart'].sum()}, lost {o['lost'].sum()}, ended {o['ended'].sum()}, missed {o['missed'].sum()}")
    assert o["restart"].sum() > 200 and o["lost"].sum() < 0.05 * o["restart"].sum()
