"""The observation terms, the sensors' models and the safety checks against main's, on random states."""
import ast
import math
import types

import jax
import jax.numpy as jp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
torch = pytest.importorskip("torch")

import isaac_stub  # noqa: E402
from test_rewards import CFG, FakeEnv, N, NS, T, isaac_params, layout, random_state  # noqa: E402

from locomanipulation_mjx import observations as O, rewards as R, safety, sensors  # noqa: E402
from locomanipulation_mjx.shared import TASK  # noqa: E402

pytestmark = pytest.mark.skipif(not isaac_stub.available(), reason="needs an Isaac Lab checkout (ISAACLAB_PATH)")


@pytest.fixture(autouse=True)
def double():
    torch.set_default_dtype(torch.float64)


def order_in_main():
    """Each group's terms in the order main's config class declares them, a base class's first."""
    tree = ast.parse((TASK / "locomanip_marl_env_cfg.py").read_text())
    top = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MarlObservationsCfg")
    classes = {n.name: n for n in top.body if isinstance(n, ast.ClassDef)}

    def fields(name):
        out = [f for b in classes[name].bases if getattr(b, "id", None) in classes for f in fields(b.id)]
        for n in classes[name].body:
            t = n.targets[0] if isinstance(n, ast.Assign) else n.target if isinstance(n, ast.AnnAssign) else None
            if t is not None and t.id not in out:
                out.append(t.id)
        return out
    groups = {n.target.id if isinstance(n, ast.AnnAssign) else n.targets[0].id: n.value for n in top.body
              if isinstance(n, (ast.Assign, ast.AnnAssign))}
    return {g: fields(v.func.id) for g, v in groups.items()}


def test_term_order_is_mains():
    for group, want in order_in_main().items():
        got = [k for k, v in CFG["observations"][group].items() if isinstance(v, dict)]
        assert got == want, f"{group}: the snapshot's order is not main's; renew it (dump_config.py)"


def test_terms_match_main():
    rng = np.random.default_rng(1)
    L = layout(rng)
    env, s = FakeEnv(L), random_state(rng, L, 7, None)
    env.fill(s, np.zeros(N, bool))
    J, unit = len(L.joints), lambda q: q / np.linalg.norm(q, axis=-1, keepdims=True)
    n = lambda *shape: rng.normal(0, 1, (N, *shape))  # noqa: E731
    goal, true = (np.concatenate([n(2, 3), unit(n(2, 4))], -1) for _ in range(2))
    offset, rotor_q, rotor_dq, filtered = 0.02 * n(J), s.q + 0.01 * n(J), s.dq + n(J), n(5)
    hips, low = [L.joints.index(f"{x}_hip_roll_joint") for x in ("left", "right")], [0, 3, 5, 8, 11]
    q, dq = s.q.copy(), s.dq.copy()
    q[:, hips], dq[:, hips] = rotor_q[:, hips], rotor_dq[:, hips]
    dq[:, low] = filtered
    o = O.Readings(gyro=n(3), gravity=n(3), joint_pos=q + offset, joint_vel=dq, goal=goal, true_goal=true,
                   applied={"joint_pos": n(12), "arm_pos": n(15)}, share={"legs": rng.random(N), "arms": rng.random(N)})
    robot = env.scene["robot"]
    robot.data.default_joint_vel = torch.zeros(N, J)
    env.encoder_offset, env.joint_vel_lowpass, env.joint_vel_lowpass_ids = T(offset), NS(output=T(filtered)), low
    env.hip_roll_drive = NS(joint_indices=hips, reported=lambda a, b: (T(rotor_q[:, hips]), T(rotor_dq[:, hips])))
    env.lowstate_imu = NS(gyro=T(o.gyro), projected_gravity=lambda: T(o.gravity))
    arm, share = env.command_manager.get_term("arm_targets"), NS(lambda_of=lambda a: T(o.share[a]))
    arm.__dict__.update(believed_b=T(goal), true_targets_in_root=lambda: T(true), robot=robot)
    terms = env.command_manager.get_term
    env.command_manager.get_term = lambda name: share if name == "reward_share" else terms(name)
    for name in ("joint_pos", "arm_pos"):
        env.action_manager.get_term(name).applied_actions = T(o.applied[name])
    for group in CFG["observations"]:
        port = O.Group(CFG, group, L)
        for k, got in jax.jit(port.parts)(s, o).items():
            t = CFG["observations"][group][k]
            module, f = t["func"].split(":")
            m = "isaaclab_real_observations" if module.startswith("isaaclab") else module.split("locomanip_marl.")[1]
            want = getattr(isaac_stub.load(m), f)(env, **isaac_params(L, t["params"])).numpy()
            assert got.shape == want.shape and np.abs(np.asarray(got) - want).max() < 1e-9, f"{group}.{k}"


def test_noise_has_mains_spread():
    rng = np.random.default_rng(2)
    L = layout(rng)
    noise = CFG["observations"]["legs"]["joint_vel"]["noise"]
    x = np.tile(rng.normal(0, 2, 27), (40000, 1))
    d = np.asarray(O._noise(noise, jax.random.PRNGKey(0), jp.asarray(x))) - x
    assert np.allclose(d.std(0), np.array(noise["floor"]) + np.array(noise["per_speed"]) * np.abs(x[0]), rtol=0.03)
    noise = CFG["observations"]["legs"]["joint_pos"]["noise"]
    d = np.asarray(O._noise(noise, jax.random.PRNGKey(0), jp.zeros((40000, 27))))
    assert d.min() >= noise["n_min"] and d.max() <= noise["n_max"] and abs(d.std() - noise["n_max"] / math.sqrt(3)) < 1e-4
    assert L is not None


@pytest.mark.parametrize("dt", [0.01, 0.002])
def test_imu_matches_main(dt, monkeypatch):
    m, rng = isaac_stub.load("lowstate_imu"), np.random.default_rng(3)
    c = types.SimpleNamespace(**CFG["lowstate_imu"])
    theirs = m.LowstateImu(c, CFG["gyro_lowpass_hz"], dt, N, "cpu")
    ours = sensors.Imu(CFG["lowstate_imu"], CFG["gyro_lowpass_hz"], dt)
    s = ours.draw(jax.random.PRNGKey(0), N)
    assert ours.depth == theirs.depth
    # the draws are inside main's ranges and use them up
    for key, attr in (("gyro_bias", "gyro_bias"), ("vib_gain", "vib_gain"), ("vib_hz", "vib_hz"), ("vib_phase", "vib_phase")):
        a, b = np.asarray(s[key]), getattr(theirs, attr).numpy()
        span = b.max(0) - b.min(0)
        assert (np.abs(a.max(0) - b.max(0)) < 0.1 * span).all() and (np.abs(a.min(0) - b.min(0)) < 0.1 * span).all(), key
    assert set(np.unique(s["lag"])) == set(np.unique(theirs.lag.numpy()))
    for key, attr in (("bias_quat", "bias_quat"), ("lag", "lag"), ("gyro_bias", "gyro_bias"), ("vib_gain", "vib_gain"),
                      ("vib_hz", "vib_hz"), ("vib_phase", "vib_phase")):
        setattr(theirs, attr, T(s[key]))
    fed = []
    monkeypatch.setattr(m.torch, "randn_like", lambda x: T(fed[-1]))
    monkeypatch.setattr(m.torch, "randn", lambda *a, **k: T(fed[-1]))
    for _ in range(40):
        quat = rng.normal(0, 1, (N, 4))
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        omega, rate = rng.normal(0, 1, (N, 3)), np.abs(rng.normal(0, 0.1, N))
        fed.append(rng.normal(0, 1, (N, 3)))
        theirs.target_rate = T(rate)
        theirs.sample(T(quat), T(omega))
        s = ours.sample(s, quat, omega, rate, fed[-1])
        assert np.abs(np.asarray(s["gyro"]["y"]) - theirs.gyro.numpy()).max() < 1e-6
        fed.append(rng.normal(0, 1, (N, 2)))
        assert np.abs(np.asarray(ours.gravity(s, fed[-1])) - theirs.projected_gravity().numpy()).max() < 1e-6


def test_lowpass_float32_is_enough():
    jax.config.update("jax_enable_x64", False)
    try:
        matrices, rng = sensors.butter2(8.0, 0.01), np.random.default_rng(4)
        f, y, dy = sensors.lowpass_init(4, 3), None, None
        for _ in range(3000):
            u = rng.normal(0, 3, (4, 3))
            f = sensors.lowpass(f, jp.asarray(u, jp.float32), matrices)
            ad, bd = matrices
            y, dy = (u, 0 * u) if y is None else (ad[0, 0] * y + ad[0, 1] * dy + bd[0] * u, ad[1, 0] * y + ad[1, 1] * dy + bd[1] * u)
        assert f["y"].dtype == jp.float32 and np.abs(np.asarray(f["y"]) - y).max() < 1e-4
    finally:
        jax.config.update("jax_enable_x64", True)


def test_estop_and_fall_match_main():
    g, rng = isaac_stub.load("golem_safety"), np.random.default_rng(5)
    L = layout(rng)
    env, port = FakeEnv(L), safety.Estop(CFG, L)
    for scale in (0.3, 1.0):
        s = random_state(rng, L, 3, None)
        s.q, s.dq, s.q_target = s.q * scale, s.dq * scale, s.q * scale + 0.1 * rng.normal(0, 1, s.q.shape)
        env.fill(s, np.zeros(N, bool))
        monitor = g.GolemEstopMonitor(env.scene["robot"], NS(**CFG["golem_estop"]), N, "cpu")
        for fresh in (True, False):  # main skips the torque check once after a reset
            monitor.clear()
            monitor.update()
            got = port(s.q, s.dq, s.q_target, jp.full(N, fresh))
            for body in ("legs", "arms"):
                want = monitor.tripped_by(body).numpy()
                assert (np.asarray(got[body]) == want).all(), (body, fresh)
    p = CFG["terminations"]["fell"]["params"]
    quat = rng.normal(0, 0.5, (N, 4)) + [1, 0, 0, 0]
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    force, own, held = (rng.normal(0, 1, (N, 3)) * (rng.random((N, 1)) < 0.3) for _ in range(2)), None, rng.random(N) < 0.2
    net, own = force
    sensors_ = {"contact_forces": NS(data=NS(net_forces_w=T(net + own)[:, None])),
                "self_contact_pelvis": NS(data=NS(force_matrix_w=T(own)[:, None, None]))}
    scene = type("Scene", (dict,), {})(robot=NS(data=NS(root_quat_w=T(quat))))
    scene.sensors = sensors_
    fake = NS(scene=scene, support_share=lambda: T(held.astype(float)))
    want = isaac_stub.load("mdp.terminations").pelvis_contact_or_tilt(fake, NS(name="contact_forces", body_ids=[0]), p["max_roll"], p["max_pitch"]).numpy()
    got = np.asarray(safety.fell(quat, net, held, p["max_roll"], p["max_pitch"]))
    assert 0.1 < want.mean() < 0.95 and (got == want).all()


def test_the_encoders_velocity_is_the_joints_movement():
    """What main's policy reads as joint velocity: env.encoder_joint_vel when the env measures it (joint_vel_from_motion),
    PhysX's otherwise, a sprung hip roll's rotor in either case."""
    read = isaac_stub.load("hip_roll_drive").reported_joint_state
    q, physx, moved = (torch.arange(8.0).reshape(2, 4) + k for k in (0, 10, 20))
    drive = NS(joint_indices=[1], reported=lambda a, b: (a + 100, torch.stack([b[0] * 0 - 1, b[1]])))  # env 1: rigid
    assert read(NS(), q, physx)[1] is physx and read(NS(encoder_joint_vel=None), q, physx)[1] is physx
    assert read(NS(encoder_joint_vel=moved), q, physx)[1] is moved
    dq = read(NS(encoder_joint_vel=moved, hip_roll_drive=drive), q, physx)[1]
    want = moved.clone()
    want[0, 1] = -1
    assert torch.equal(dq, want) and moved[0, 1] == 21  # the env's own reading is left as it was


def test_the_torque_bound_reads_the_encoders_velocity(monkeypatch):
    """The targets' torque bound uses the velocity the policy reads (as lmg_deploy's does), PhysX's when it gets none."""
    actions = isaac_stub.load("mdp.actions")
    ones = torch.ones(2, 4)
    data = NS(joint_pos=0.1 * ones, joint_vel=2 * ones, default_joint_stiffness=100 * ones, default_joint_damping=5 * ones)
    monkeypatch.setattr(actions, "motor_effort_limits", lambda asset: 40 * ones)
    for vel, qd in ((None, 2.0), (3 * ones, 3.0)):
        low, high = actions.torque_bounds(NS(data=data), [1, 3], 0.5, vel)
        assert low.shape == (2, 2)
        assert torch.allclose(low, torch.tensor(0.1 + (5 * qd - 20) / 100))
        assert torch.allclose(high, torch.tensor(0.1 + (5 * qd + 20) / 100))
