"""The arm goals beside main's ArmTargetsCommand: which pool rows are open, what gets drawn, and every step's state when
the port is given main's draws. Needs a goal pool of the paper task: LMG_GOAL_POOL, or a run's under logs/ or
paper_results/."""
import os
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
torch = pytest.importorskip("torch")

import isaac_stub  # noqa: E402
from test_rewards import CFG, NS, T  # noqa: E402
from test_velocity import base_class  # noqa: E402

from locomanipulation_mjx import arm_goals as G  # noqa: E402
from locomanipulation_mjx.kinematics import main_kinematics  # noqa: E402
from locomanipulation_mjx.shared import CL_ASSETS, REPO, asset  # noqa: E402

C = CFG["commands"]["arm_targets"]
NAMES = [C["torso_joint_name"], *C["joint_names"][0], *C["joint_names"][1]]
N = 48


def soft_limits():
    f, out = CFG["scene"]["robot"]["soft_joint_pos_limit_factor"], {}
    for n, (lo, hi) in asset("h1_2_limits").load_stops().items():
        out[n] = ((lo + hi) / 2 - f * (hi - lo) / 2, (lo + hi) / 2 + f * (hi - lo) / 2)
    return out


def find_pool():
    given = os.environ.get("LMG_GOAL_POOL")
    places = [Path(given)] if given else sorted([*REPO.glob("logs/skrl/*/*/arm_goal_pool.pt"), *REPO.glob("paper_results/*/arm_goal_pool.pt")])
    for path in places:
        try:
            pool = torch.load(path, map_location="cpu", weights_only=False)
            return path, pool, G.ArmGoals(CFG, pool, soft_limits(), np.zeros(15), 0.01, slots=N)
        except Exception:  # an LFS pointer, or another recipe's pool
            if given:
                raise
            continue
    return None


FOUND = find_pool() if isaac_stub.available() else None
pytestmark = pytest.mark.skipif(FOUND is None, reason="needs an Isaac Lab checkout and a goal pool (LMG_GOAL_POOL)")


@pytest.fixture(scope="module")
def main(tmp_path_factory):
    """Main's command term on fake robots; ._env, .robot.data are filled by the tests."""
    torch.set_default_dtype(torch.float64)
    path, _, _ = FOUND
    cls = isaac_stub.load("mdp.commands").ArmTargetsCommand
    base = base_class(N)

    class Base(base):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.metrics = {}
    cls.__bases__ = (Base,)
    soft, joints = soft_limits(), NAMES
    data = NS(default_joint_pos=torch.zeros(N, 15), soft_joint_pos_limits=T([soft[n] for n in joints]).expand(N, -1, -1))
    robot = NS(data=data, find_bodies=lambda name: ([["left_wrist_yaw_link", "right_wrist_yaw_link"].index(name)], None),
               find_joints=lambda names, preserve_order=False: ([joints.index(n) for n in names], names))
    log = tmp_path_factory.mktemp("run")
    os.symlink(Path(path).resolve(), log / C["pool_file"])
    velocity = NS(command=torch.zeros(N, 3))
    env = NS(num_envs=N, device="cpu", step_dt=0.01, common_step_counter=0, _sim_step_counter=0, support_share=lambda: torch.zeros(N),
             cfg=NS(log_dir=str(log), zero_cmd_eps=CFG["zero_cmd_eps"]), scene={"robot": robot},
             command_manager=NS(get_term=lambda name: velocity), _ground_map=NS(height=lambda xy: torch.zeros(N)))
    cfg = {**C, "kinematics_urdf": str(CL_ASSETS / "ros_assets/h1_2_magpie.urdf"),
           "kinematics_spheres": str(CL_ASSETS / "curobo_assets/h1_2_magpie_curobo.yml"), "goal_widen": NS(**C["goal_widen"])}
    built = isaac_stub.load("mdp.arm_kinematics").ArmKinematics.sample_reachable
    isaac_stub.load("mdp.arm_kinematics").ArmKinematics.sample_reachable = None  # the saved pool must be the one used
    term = cls(NS(**cfg), env)
    isaac_stub.load("mdp.arm_kinematics").ArmKinematics.sample_reachable = built
    # built in double, as the port runs here: rounded constants alone move the rotation error by 1e-4 rad near the goal
    term._kin = main_kinematics()
    term._drops, term.rest_pose_b = term._drops.double(), term.rest_pose_b.double()
    term._pool_poses, term._pool_joints = ([x.double() for x in v] for v in (term._pool_poses, term._pool_joints))
    term.velocity = velocity
    return term


def set_scale(term, level, scale):
    term.level, term.goals_enabled = level, scale > 0
    term.goals_enabled_at, term._env.common_step_counter = 0, int(round(scale * C["arm_goal_ramp_steps"]))


def main_rows(term):
    rows, torso, _ = term._eligible_rows()
    m = isaac_stub.load("mdp.warm_start_ramp")
    rows, torso = m.torso_window(rows, torso, 0.0, term._goal_torso_tol())
    return m.filter_rows(rows, torso, term._warm_start_masks())[0]


@pytest.mark.parametrize("level, scale", [(1, 0.0), (1, 0.37), (4, 0.62), (7, 1.0), (10, 1.0), (10, 0.004)])
def test_eligible_rows_are_mains(main, level, scale):
    set_scale(main, level, scale)
    _, pool, port = FOUND
    ok = np.asarray(port.eligible(level, scale)[0])
    for arm, want in enumerate(main_rows(main)):
        order = np.argsort(pool["joints"][arm][:, 0].numpy(), kind="stable")
        assert set(order[ok[arm]]) == set(want.tolist()), (arm, ok[arm].sum(), len(want))


@pytest.mark.parametrize("level, scale", [(1, 0.0), (10, 1.0)])
def test_fresh_draws_match_mains_distribution(main, level, scale):
    _, _, port = FOUND
    set_scale(main, level, scale)
    m, n = isaac_stub.load("mdp.arm_kinematics"), 3000
    goal, q, drop = (np.asarray(x) for x in jax.jit(port.fresh, static_argnums=1)(jax.random.PRNGKey(1), n, level, scale))
    torch.manual_seed(0)
    rows, torso, allowed = main._eligible_rows()
    w = isaac_stub.load("mdp.warm_start_ramp")
    rows, torso = w.filter_rows(*w.torso_window(rows, torso, 0.0, main._goal_torso_tol()), main._warm_start_masks())
    k = C["pair_retries"] + 1
    r = m.draw_torso_pairs(rows, torso, C["pair_torso_tol"], (k, n))
    pair = main._combine_pool_q(main._pool_joints[0][r[0]], main._pool_joints[1][r[1]]).double()
    common = main._pool_masks[0][r[0]] & main._pool_masks[1][r[1]] & allowed
    bad = main._kin.collides(pair.reshape(k * n, 15)).view(k, n) | (common == 0)
    pick, col = torch.where(bad.all(0), k - 1, (~bad).double().argmax(0)), torch.arange(n)
    theirs = torch.stack([p[x[pick, col]] for p, x in zip(main._pool_poses, r)], 1).numpy()
    their_q, their_drop = pair[pick, col].numpy(), None
    alone = [main._lowest_drop(main._pool_masks[a][r[a][pick, col]]) for a in range(2)]
    both = common[pick, col]
    their_drop = torch.where(both > 0, main._lowest_drop(both), torch.maximum(*alone)).numpy()
    clash = lambda x: main._kin.collides(T(x).double()).double().mean().item()  # noqa: E731
    assert abs(clash(q) - clash(their_q)) < 0.02 and abs((drop > 0).mean() - (their_drop > 0).mean()) < 0.04
    from scipy.stats import ks_2samp
    for name, a, b in [("torso", q[:, 0], their_q[:, 0]), ("drop", drop.round(3), their_drop.round(3))] + [
            (f"arm {i} axis {j}", goal[:, i, j], theirs[:, i, j]) for i in range(2) for j in range(3)]:
        assert ks_2samp(a, b).pvalue > 1e-4, name


def test_the_skills_postures_and_near_goals_get_their_shares_and_the_rest_stays():
    """With the shares off the draw is today's; with them on every other goal is still the very same one."""
    import copy

    from locomanipulation_mjx import waypoint
    path, pool, port = FOUND
    n, key, base = 20000, jax.random.PRNGKey(7), CFG["commands"]["arm_targets"]

    def draw(shares):
        cfg = waypoint.apply(CFG, hand_goals=shares)
        assert ("more" in cfg["commands"]["arm_targets"]) == any(shares) and "more" not in base
        g = G.ArmGoals(cfg, pool, soft_limits(), np.zeros(15), 0.01, slots=N)
        return g, [np.asarray(x) for x in jax.jit(g.fresh, static_argnums=1)(key, n, 10, 1.0)]
    today = [np.asarray(x) for x in jax.jit(port.fresh, static_argnums=1)(key, n, 10, 1.0)]
    for a, b in zip(today, draw((0.0, 0.0))[1]):
        np.testing.assert_array_equal(a, b)
    g, (pose, q, drop) = draw((0.05, 0.10))
    other = (pose != today[0]).any((1, 2))
    assert other.mean() == pytest.approx(0.15, abs=0.01)
    np.testing.assert_array_equal(q[~other], today[1][~other])
    want = np.clip(np.array(waypoint.HAND_GOALS["postures"]["joints"]), g.low, g.high)
    far = np.abs(q[:, None] - want).max(2)
    which, close = far.argmin(1), far.min(1) < 0.25
    assert (close & other).mean() == pytest.approx(0.05, abs=0.006) and (drop[close & other] == 0).all()
    np.testing.assert_allclose(np.bincount(which[close & other], minlength=5) / (close & other).sum(), np.array([2, 1, 1, 1, 1]) / 6, atol=0.05)
    at = np.asarray(g.arms.wrists(jp.asarray(q[close & other])))
    np.testing.assert_allclose(at[..., :3], pose[close & other][..., :3], atol=1e-5)
    x, z = pose[other & ~close, :, 0], pose[other & ~close, :, 2]
    assert (x < 0.10).all()
    np.testing.assert_allclose([(z < 0).all(1).mean(), ((z >= 0) & (z < 0.3)).all(1).mean(), (z >= 0.3).all(1).mean()], [1 / 3] * 3, atol=0.04)
    clash = lambda q: float(np.asarray(g.arms.collides(jp.asarray(q))).mean())  # noqa: E731
    print("arms collide:", {k: round(clash(v), 4) for k, v in dict(today=today[1], postures=q[close & other], near=q[other & ~close]).items()})
    assert clash(q[other]) < 0.02


def test_segments_are_short_reached_and_in_the_box():
    _, _, port = FOUND
    m, c = 200, C
    goal, q, drop = port.fresh(jax.random.PRNGKey(2), m, 10, 1.0)
    goal, q = goal.astype(jp.float64), q.astype(jp.float64)
    arms = np.random.default_rng(0).random((m, 2)) < 0.6
    low, high = port.bounds(1.0)
    new, sol, found = (np.asarray(x) for x in jax.jit(port.segments)(jax.random.PRNGKey(3), goal, drop, q, arms, low, high))
    assert found[arms.any(1)].mean() > 0.5
    goal, new, sol, drop, arms = np.asarray(goal)[found], new[found], sol[found], np.asarray(drop)[found], arms[found]
    pinch = lambda g: g[..., :3] + np.asarray(G.mv(G.matrix_from_quat(jp.asarray(g[..., 3:])), port.arms.grasp_offset))  # noqa: E731
    dist = np.linalg.norm(pinch(new) - pinch(goal), axis=-1)
    turn = np.asarray(G.rotation_angle(jp.asarray(new[..., 3:]), jp.asarray(goal[..., 3:])))
    assert dist.max() <= c["segment_max_dist"] + 1e-5 and turn.max() <= c["segment_max_angle"] + 1e-3
    assert dist[arms].min() > 0 and (new[~arms] == goal[~arms]).all()
    raised = new.copy()
    raised[..., 2] += drop[:, None]
    pos, rot = port.arms.miss(sol, raised)
    assert float(pos.max()) < c["reach_check_pos_tol"] and float(rot.max()) < c["reach_check_rot_tol"]
    assert not np.asarray(port.arms.collides(sol)).any()


def test_states_match_main_given_its_draws(main):
    """600 steps on wandering robots whose wrists go to their goals, through draws, segments, resets, the gantry and the
    curriculum. Main's draws replace the port's; everything between them must agree."""
    _, _, port = FOUND
    window, main.cfg.curriculum_window = main.cfg.curriculum_window, 40
    main.cfg.resampling_time_range = (0.4, 1.0)  # short goals, for many of them
    port.c = {**port.c, "curriculum_window": 40}
    set_scale(main, 1, 0.0)
    term, data, rng = main, main.robot.data, np.random.default_rng(4)
    torch.manual_seed(5)
    fields = {"goal": "believed_b", "goal_v": "goal_v", "seed": "seed_q", "arm_mode": "arm_mode", "held": "held",
              "rest": "rest_goal", "needs_legs": "needs_legs", "z_offset": "z_offset", "left": "time_left",
              "segment_ok": "segment_ok", "segment": "segment_goal", "walked": "walked", "hold": "hold_time", "hold5": "hold5",
              "reached": "goal_reached", "reached5": "reached5", "age": "goal_age"}
    root, yaw, tilt, share = np.c_[np.zeros((N, 2)), np.full(N, 0.98)], np.zeros(N), np.zeros(N), np.zeros(N)
    grab = lambda: {k: jp.asarray(T(getattr(term, v)).numpy()) for k, v in fields.items()}  # noqa: E731
    drawn, levels, segments, holds = {}, [], 0, 0
    real = term._resample

    def recording(ids):
        real(ids)
        drawn.setdefault("ids", []).append(torch.as_tensor(ids).clone())
        drawn["state"] = {k: v.copy() for k, v in ((k, T(getattr(term, v)).numpy()) for k, v in fields.items())}
    term._resample = recording
    s, wrists = port.init(N), np.tile(port.rest, (N, 1, 1))

    @jax.jit
    def compiled(s, due, state, root, quat, wrists, still, hung, enabled, ramp):
        serve = lambda key, e, *_: G.where(due, {**e, **state}, e)  # noqa: E731
        return port.step(s, None, root, quat, jp.zeros(N), wrists, still, hung, enabled, ramp, serve=serve)
    try:
        for step in range(600):
            done = np.ones(N, bool) if step == 0 else rng.random(N) < 0.002
            share = np.where(done, (rng.random(N) < 0.3) * 0.5, np.maximum(share - 0.01, 0.0))
            root[:, :2] += rng.normal(0, 0.003, (N, 2))
            root[:, 2] = 0.95 + 0.02 * np.sin(step / 30)
            yaw, tilt = yaw + rng.normal(0, 0.01, N), 0.95 * tilt + rng.normal(0, 0.01, N)
            quat = np.asarray(G.quat_mul(jp.stack([jp.cos(yaw / 2), 0 * yaw, 0 * yaw, jp.sin(yaw / 2)], 1),
                                         jp.stack([jp.cos(tilt / 2), jp.sin(tilt / 2), 0 * tilt, 0 * tilt], 1)))
            term.velocity.command = T(np.where(rng.random(N) < 0.02, 0.3, 0.0)[:, None] * np.ones((1, 3)))
            still = term.velocity.command.norm(dim=1).numpy() < CFG["zero_cmd_eps"]
            data.__dict__.update(root_pos_w=T(root), root_quat_w=T(quat), body_pos_w=T(wrists[..., :3]), body_quat_w=T(wrists[..., 3:]))
            term._env.support_share = lambda: T(share)
            term._env._sim_step_counter = step
            if step == 150:
                term.goals_enabled, term.goals_enabled_at = True, 0
            term._env.common_step_counter = step * 40
            enabled, ramp = term.goals_enabled, term.goal_ramp
            drawn.clear()
            if done.any():  # main draws at the reset, the port in the step that follows: give it the state main has then
                term.invalidate_errors()
                term.segment_ok[T(done)] = False
                term._resample(torch.as_tensor(np.flatnonzero(done)))
                now = grab()
                s = {"env": {**s["env"], **{k: jp.where(done.reshape((-1,) + (1,) * (v.ndim - 1)), v, s["env"][k]) for k, v in now.items()}},
                     "all": s["all"]}
                drawn.clear()
            term._env._sim_step_counter += 0.5  # a fresh errors() cache
            term.compute(0.01)
            ids = torch.cat(drawn["ids"]).unique().numpy() if drawn else np.zeros(0, int)
            state = drawn.get("state")

            due = np.zeros(N, bool)
            due[ids] = True
            want = (np.asarray(s["env"]["left"]) - 0.01 <= 0.0) | (np.asarray(s["env"]["held"]) & (share <= 0.0))
            assert (due == want).all(), (step, "other envs due")
            state = state or {k: np.asarray(s["env"][k]) for k in fields}
            s = compiled(s, due, state, root, quat, wrists, still, share > 0, enabled, ramp)
            for k, v in grab().items():
                assert np.abs(np.asarray(s["env"][k]).astype(float) - np.asarray(v).astype(float)).max() < 1e-6, (step, k)
            assert np.abs(np.asarray(s["env"]["seed_error"]) - term.seed_error.numpy()).max() < 1e-6, step
            assert (np.asarray(s["env"]["just_reached"]) == term.just_reached.numpy()).all(), step
            assert int(s["all"]["level"]) == term.level, step
            # the solution starts from the last one, so rounding builds up over steps: compared step by step
            s["env"]["seed"] = jp.asarray(T(term.seed_q).numpy())
            levels.append(term.level)
            segments, holds = segments + int(term.segment_goal[ids].sum()), holds + int(term.held.sum())
            # some robots reach their goals, late in the test few do, so the level moves both ways
            target = np.asarray(port.targets_w(s["env"], jp.asarray(root), jp.asarray(quat), jp.zeros(N)))
            good = np.arange(N) % 8 > 0 if step < 400 else np.arange(N) % 8 == 0
            wrists = np.where(good[:, None, None], target, wrists)
    finally:
        term._resample, main.cfg.curriculum_window, port.c = real, window, C
        main.cfg.resampling_time_range = C["resampling_time_range"]
    assert segments > 5 and holds > 0 and np.diff(levels).max() > 0 and np.diff(levels).min() < 0, (segments, holds, set(levels))


def test_slots_serve_everyone_in_turn():
    """More envs due than slots: new episodes first, the rest wait on what they have, and nobody is forgotten."""
    _, pool, _ = FOUND
    n, slots = 60, 16
    port = G.ArmGoals(CFG, pool, soft_limits(), np.zeros(15), 0.01, slots=slots)
    root, quat = jp.tile(jp.array([0.0, 0, 0.98]), (n, 1)), jp.tile(jp.array([1.0, 0, 0, 0]), (n, 1))
    hung = jp.arange(n) < 5
    step = jax.jit(lambda s, k, hung: port.step(s, k, root, quat, jp.zeros(n), jp.tile(port.rest, (n, 1, 1)), jp.ones(n, bool), hung, True, 1.0))
    s, on = port.init(n), []
    for i in range(6):
        s = step(s, jax.random.PRNGKey(i), hung)
        on.append(int(s["env"]["arm_mode"].sum()))
        waits = np.asarray(~s["env"]["arm_mode"])
        assert np.allclose(np.asarray(s["env"]["goal"])[waits], port.rest)
    assert on == [16, 32, 48, 55, 55, 55] and np.asarray(s["env"]["held"])[:5].all()
    s = step(s, jax.random.PRNGKey(9), jp.zeros(n, bool))  # the gantry lets go
    e = {k: np.asarray(v) for k, v in s["env"].items()}
    assert e["arm_mode"].all() and not e["held"].any() and not e["waiting"].any()
    assert (e["left"] >= 3.9).all() and (e["left"] <= 8.0).all()
    assert np.median(e["seed_error"][~e["rest"]]) < 0.005
    s["env"]["left"] = jp.where(jp.arange(n) < 30, 0.0, s["env"]["left"])  # 30 timers end at once, 4 envs reset
    before = np.asarray(s["env"]["goal_v"])
    s = port.reset(s, jp.arange(n) >= 56)
    s = step(s, jax.random.PRNGKey(10), jp.zeros(n, bool))
    e = {k: np.asarray(v) for k, v in s["env"].items()}
    assert not e["waiting"][56:].any() and (e["age"][56:] == 0).all(), "new episodes go first"
    late = np.flatnonzero(e["left"] <= 0.0)
    assert len(late) == 30 - (slots - 4) and (e["goal_v"][late] == before[late]).all() and e["arm_mode"][late].all()


def test_a_goal_waiting_for_a_slot_is_judged_once():
    _, _, port = FOUND
    n = 8
    s, ones = port.init(n), jp.ones(n, bool)
    s["env"].update(arm_mode=ones, waiting=~ones, left=jp.full(n, 0.005))
    root, quat = jp.tile(jp.array([0.0, 0, 0.98]), (n, 1)), jp.tile(jp.array([1.0, 0, 0, 0]), (n, 1))
    for _ in range(5):  # nobody is served
        s = port.step(s, None, root, quat, jp.zeros(n), jp.tile(port.rest, (n, 1, 1)), ones, ~ones, True, 1.0, serve=lambda k, e, *_: e)
    assert float(s["all"]["n"][0]) == n


# ------------------------------------------------------------ curriculum_raise, on the saved pool: its top 17 cm made the raise

RAISE = 0.17


@pytest.fixture(scope="module")
def raised():
    cfg = {**CFG, "commands": {**CFG["commands"], "arm_targets": {**C, "curriculum_raise": RAISE, "unified_pinch_z": [C["unified_pinch_z"][0], C["unified_pinch_z"][1] - RAISE]}}}
    pool = {**FOUND[1], "settings": {**FOUND[1]["settings"], "curriculum_raise": RAISE}}
    return cfg, pool, G.ArmGoals(cfg, pool, soft_limits(), np.zeros(15), 0.01, slots=N)


def pinch_z(goal):
    R = np.asarray(G.matrix_from_quat(jp.asarray(goal[..., 3:])))
    offset = np.asarray(FOUND[2].arms.grasp_offset)
    return goal[..., 2] + np.einsum("...j,...j->...", R[..., 2, :], np.broadcast_to(offset, goal[..., :3].shape))


@pytest.mark.parametrize("level", [1, 5, 10])
def test_raised_goals_open_by_level(raised, main, level):
    cfg, pool, port = raised
    c = cfg["commands"]["arm_targets"]
    top = c["unified_pinch_z"][1] + (level - 1) / 9 * RAISE
    ok = np.asarray(port.eligible(level, 1.0)[0])
    keep = {k: getattr(main.cfg, k) for k in ("curriculum_raise", "unified_pinch_z")}
    try:
        main.cfg.curriculum_raise, main.cfg.unified_pinch_z, main._eligible = RAISE, c["unified_pinch_z"], None
        set_scale(main, level, 1.0)
        for arm, want in enumerate(main_rows(main)):
            order = np.argsort(pool["joints"][arm][:, 0].numpy(), kind="stable")
            assert set(order[ok[arm]]) == set(want.tolist())
        assert main._pinch_top() == pytest.approx(top)
    finally:
        for k, v in keep.items():
            setattr(main.cfg, k, v)
        main._eligible = None
    z = [np.asarray(port.pool["pinch_z"][a])[ok[a]] for a in range(2)]
    goal, q, drop = (np.asarray(x) for x in jax.jit(port.fresh, static_argnums=1)(jax.random.PRNGKey(4), 2000, level, 1.0))
    assert max(x.max() for x in z) <= top + 2e-6 and pinch_z(goal).max() <= top + 1e-5
    if level == 10:
        assert all((x > c["unified_pinch_z"][1]).any() for x in z)
    low, high = port.bounds(1.0)
    as64 = lambda x: jp.asarray(x, jp.float64)  # noqa: E731
    moved, _, found = port.segments(jax.random.PRNGKey(5), as64(goal), as64(drop), as64(q), jp.ones((2000, 2), bool), low, high, level)
    assert np.asarray(found).any() and pinch_z(np.asarray(moved))[np.asarray(found)].max() <= top + 1e-5


@pytest.mark.parametrize("level", [1, 5, 10])
def test_mains_segments_stay_under_the_level(raised, main, level):
    """Isaac's _segment_moves from goals of the last level, so at 1 and 5 some start above the bound (the level fell)."""
    cfg, _, port = raised
    c = cfg["commands"]["arm_targets"]
    goal, q, drop = (T(np.asarray(x)).double() for x in jax.jit(port.fresh, static_argnums=1)(jax.random.PRNGKey(6), N, 10, 1.0))
    state = ("goal_v", "z_offset", "seed_q")
    keep = {k: getattr(main, k).clone() for k in state}, {k: getattr(main.cfg, k) for k in ("curriculum_raise", "unified_pinch_z")}
    try:
        main.cfg.curriculum_raise, main.cfg.unified_pinch_z = RAISE, c["unified_pinch_z"]
        set_scale(main, level, 1.0)
        main.goal_v, main.z_offset, main.seed_q = goal.clone(), -drop.clone(), q.clone()
        torch.manual_seed(3)
        moved = main._segment_moves(torch.arange(N), torch.ones(N, 2, dtype=torch.bool)).numpy()
        z = pinch_z(main.goal_v.numpy())[moved]
        assert moved.any() and z.max() <= main._pinch_top() + 1e-5
    finally:
        for k, v in keep[0].items():
            setattr(main, k, v)
        for k, v in keep[1].items():
            setattr(main.cfg, k, v)
        main._eligible = None


def test_a_pool_of_another_raise_is_refused(raised):
    cfg, pool, _ = raised
    for c, p in ((CFG, pool), (cfg, FOUND[1])):
        with pytest.raises(ValueError, match="curriculum_raise"):
            G.ArmGoals(c, p, soft_limits(), np.zeros(15), 0.01, slots=N)


@pytest.mark.parametrize("in_reach, level", [(False, 1), (True, 2)])
def test_the_level_moves_on_its_judged_goals(in_reach, level):
    """Ten goals end: the six normal ones reached, the four low ones not."""
    c = {**C, "curriculum_window": 6, "curriculum_judge_in_reach": in_reach}
    port = G.ArmGoals({**CFG, "commands": {**CFG["commands"], "arm_targets": c}}, FOUND[1], soft_limits(), np.zeros(15), 0.01, slots=N)
    s, low = port.init(10), jp.arange(10) >= 6
    s["env"].update(arm_mode=jp.ones(10, bool), waiting=jp.zeros(10, bool), left=jp.full(10, 0.005), needs_legs=low, reached5=~low)
    far = jp.full((10, 2), 9.0)
    _, a = port._judge(s, far, far, jp.ones(10, bool), jp.asarray(True))
    assert int(a["level"]) == level
    np.testing.assert_allclose(np.asarray(a["share"])[:4], [0.6, 0.0, 1.0, 0.6], atol=1e-6)
