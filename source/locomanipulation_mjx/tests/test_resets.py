"""Starts and outside forces: the gantry against main's prepose_reset, the draws against the config."""
import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from locomanipulation_mjx import bodies, config, model, resets  # noqa: E402
from locomanipulation_mjx.shared import asset  # noqa: E402

CFG, N = config.load(100), 6000
P = CFG["events"]["prepose"]["params"]


@pytest.fixture(scope="module")
def made():
    m = model.training_spec(CFG).compile()
    joints = [m.joint(j).name for j in range(1, m.njnt)]

    class L:
        default_q = np.array([next((v for k, v in {"hip_pitch": -0.375, "knee": 0.697, "ankle_pitch": -0.322}.items() if k in n), 0.0) for n in joints])

        def j(names):
            from locomanipulation_mjx.rewards import match
            return match(names, joints)
    L.joints = joints
    stops = asset("h1_2_limits").load_stops()
    soft = np.array([[(a + b) / 2 - 0.45 * (b - a), (a + b) / 2 + 0.45 * (b - a)] for a, b in (stops[n] for n in joints)])
    fk = bodies.Bodies(m, ["pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link"])
    r = resets.Resets(CFG, L, soft, fk, jp.full(N, 68.0 * 9.81))
    qpos, qvel, g = r.draw(jax.random.PRNGKey(0), N)
    return m, L, soft, fk, r, qpos, qvel, {k: np.asarray(v) for k, v in g.items()}


def test_starts(made):
    m, L, soft, fk, r, qpos, qvel, g = made
    q, on = np.asarray(qpos)[:, 7:], g["active"]
    assert abs(on.mean() - P["prob"]) < 0.02 and (q >= soft[:, 0] - 1e-9).all() and (q <= soft[:, 1] + 1e-9).all()
    free = np.asarray(jp.clip(L.default_q, soft[:, 0], soft[:, 1]))
    assert np.abs(q[~on] - free).max() <= 0.05 + 1e-9 and np.abs(np.asarray(qpos)[~on, :2]).max() <= 0.5
    sole = np.asarray(r.lowest_sole(fk(qpos, qvel)))
    hung = on & (g["share"] == 1.0)
    assert np.allclose(sole[on & ~hung], P["clearance"], atol=1e-9)
    assert sole[hung].min() >= P["clearance"] - 1e-9 and sole[hung].max() <= P["clearance"] + P["lift_range"][1] + 1e-9
    for share, want in ((hung[on].mean(), P["hung_prob"]), (((g["share"] > 0) & ~hung)[on].mean(), P["partial_prob"]),
                        ((g["lower_drop"] > 0)[hung].mean(), P["lower_prob"])):
        assert abs(share - want) < 0.06
    assert (g["share"][~on] == 0).all()
    tilt = np.asarray(jax.vmap(lambda q: q)(qpos))[:, 3:7]
    assert np.allclose(np.linalg.norm(tilt, axis=1), 1.0)
    # the drawn velocity is the pelvis's centre of mass's
    com = np.asarray(fk(qpos, qvel).vel[:, 0])
    lim = np.array([CFG["events"]["reset_base"]["params"]["velocity_range"][a][1] for a in "xyz"])
    assert (np.abs(com) <= lim + 1e-9).all() and (np.abs(com).max(0) > 0.95 * lim).all()


def test_gantry_matches_main(made):
    torch = pytest.importorskip("torch")
    import isaac_stub
    if not isaac_stub.available():
        pytest.skip("needs an Isaac Lab checkout")
    from types import SimpleNamespace as NS
    torch.set_default_dtype(torch.float64)
    m, L, soft, fk, r, qpos, qvel, g = made
    T, rng, n = (lambda x: torch.as_tensor(np.array(x))), np.random.default_rng(1), N  # noqa: E731
    qpos = qpos.at[:, :3].add(rng.normal(0, 0.05, (n, 3)))
    links = fk(qpos, jp.asarray(rng.normal(0, 0.5, (n, 33))))
    b, t = r.hook_body, rng.uniform(0, 6, n)
    quat = np.asarray(links.quat[:, b])
    lever = np.asarray(resets.quat_apply(links.quat[:, b], jp.asarray(fk.com[b])))
    data = NS(body_link_pos_w=T(links.pos), body_link_quat_w=T(links.quat), body_link_ang_vel_w=T(links.omega),
              body_link_lin_vel_w=T(np.asarray(links.vel) - np.cross(np.asarray(links.omega), np.asarray(resets.quat_apply(links.quat, jp.asarray(fk.com))))),
              body_com_pos_w=T(np.asarray(links.pos) + np.asarray(resets.quat_apply(links.quat, jp.asarray(fk.com)))))
    sent = {}
    robot = NS(data=data, num_instances=n, device="cpu", permanent_wrench_composer=NS(
        set_forces_and_torques=lambda forces, torques, **k: sent.update(f=forces.clone(), t=torques.clone())))
    main = object.__new__(isaac_stub.load("mdp.prepose").prepose_reset)
    main.__dict__.update(robot=robot, _support_body=b, _support_point=T(P["support_point"]), share0=T(g["share"]), weight=T(r.weight),
                         release_start=T(g["release_start"]), release_duration=T(g["release_duration"]), anchor=T(g["anchor"]),
                         lower_start=T(g["lower_start"]), lower_duration=T(g["lower_duration"]), lower_drop=T(g["lower_drop"]),
                         _forces=torch.zeros(n, 1, 3), _torques=torch.zeros(n, 1, 3), _pushing=False,
                         _gains=tuple(P[k] for k in ("support_stiffness", "support_damping", "tether_stiffness", "tether_damping")))
    main.apply_support(T(t))
    got, want = np.asarray(r.rope(g, t, links)), torch.cat([sent["f"][:, 0], sent["t"][:, 0]], 1).numpy()
    assert np.abs(got - want).max() < 1e-6 and (np.abs(want).max(1) > 0).mean() > 0.05
    assert np.allclose(np.asarray(r.share(g, t)), main.support_share(T(t)).numpy()) and quat.shape and lever.shape


def test_pushes(made):
    m, L, soft, fk, r, qpos, qvel, g = made
    p = CFG["events"]["wrist_contact"]["params"]
    push, n = resets.Pushes(CFG, 0.01), 4000
    s, step, holding = push.init(n), jax.jit(push.step), jp.arange(n) % 4 > 0
    starts, forces, was = 0, [], np.zeros(n, bool)
    for i in range(1500):
        s = step(s, jax.random.PRNGKey(i), holding)
        on = np.asarray(s["on"])
        new = on & ~was
        starts, was = starts + new.sum(), on
        forces.append(np.asarray(s["force"])[new])
        assert not on[~np.asarray(holding)].any()
    f = np.concatenate(forces)
    size = np.linalg.norm(f, axis=1)
    lo, hi = p["force_range"]
    assert lo <= size.min() and size.max() <= hi and abs(size.mean() - (lo + hi) / 2) < 0.4
    cone = -f[:, 2] / size > np.cos(np.radians(p["down_cone_deg"]))
    assert abs(cone.mean() - (p["down_prob"] + (1 - p["down_prob"]) * (1 - np.cos(np.radians(30))) / 2)) < 0.03
    free = (holding.sum() * 15.0) / 60.0  # env minutes; a push of 2 s takes some of them
    assert 0.8 < starts / (p["rate_per_min"] * float(free)) < 1.0
    # the wrench is the force at the pinch point: checked with MuJoCo's own mapping
    links, k = fk(qpos[:4], qvel[:4]), [4, 5]
    s4 = {"left": jp.ones(4), "on": jp.ones(4, bool), "arm": jp.array([0, 1, 0, 1]), "force": jp.asarray(f[:4])}
    w, d = np.asarray(push.wrench(s4, links.pos[:, k], links.quat[:, k], jp.asarray(fk.com[k]))), mujoco.MjData(m)
    for i in range(4):
        d.qpos[:] = qpos[i]
        mujoco.mj_forward(m, d)
        arm = int(s4["arm"][i])
        body, a, c = fk.ids[k[arm]], np.zeros(m.nv), np.zeros(m.nv)
        point = d.xpos[body] + d.xmat[body].reshape(3, 3) @ p["offset"]
        mujoco.mj_applyFT(m, d, f[i], np.zeros(3), point, body, a)
        mujoco.mj_applyFT(m, d, w[i, arm, :3], w[i, arm, 3:], d.xipos[body], body, c)
        assert np.allclose(a, c, atol=1e-9) and (w[i, 1 - arm] == 0).all()
