"""The legs' targets, the command delay, the motors and the hip rolls' drive against main's."""
import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
torch = pytest.importorskip("torch")

import isaac_stub  # noqa: E402
from test_rewards import CFG, N, NS, T, layout  # noqa: E402

from locomanipulation_mjx import actuation as A  # noqa: E402

pytestmark = pytest.mark.skipif(not isaac_stub.available(), reason="needs an Isaac Lab checkout (ISAACLAB_PATH)")


def test_nominal_covers_every_joint_once():
    joints = [n for a in ("joint_pos", "arm_pos") for n in CFG["actions"][a]["joint_names"]]
    m = A.nominal(CFG, joints)
    assert (m["kp"] > 0).all() and (m["effort"] < 1000).all()
    assert {n for n, i in zip(joints, m["implicit"]) if i} == {"left_wrist_roll_joint", "right_wrist_roll_joint"}


def test_leg_targets_match_main():
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(0)
    L, main = layout(rng), isaac_stub.load("mdp.actions")
    hard = np.stack([rng.uniform(-1.5, -0.2, 27), rng.uniform(0.2, 1.5, 27)], 1)
    port, c = A.LegTargets(CFG, L, hard), CFG["actions"]["joint_pos"]
    q, dq, action = rng.normal(0, 0.5, (N, 27)), rng.normal(0, 6, (N, 27)), rng.normal(0, 3, (N, 12))
    one = torch.ones(N, 1)
    data = NS(joint_pos=T(q), joint_vel=T(dq), joint_pos_limits=T(hard).expand(N, -1, -1), joint_effort_limits=one * T(L.effort),
              default_joint_stiffness=one * T(L.kp), default_joint_damping=one * T(L.kd))
    term = object.__new__(main.BoundedJointPositionAction)
    ids = [int(i) for i in port.i]
    low, high = main.position_bounds(NS(data=data), ids, c["joint_names"], c["target_margin"], c["joint_limits"])
    term.__dict__.update(cfg=NS(**c), _asset=NS(data=data, actuators={}), _joint_ids=ids, _lower=low, _upper=high,
                         _raw_actions=torch.zeros(N, 12), _scale=T(port.scale), _offset=T(port.offset), _held=False,
                         _lowpass_alpha=1.0, _env=NS())
    term.process_actions(T(action))
    target, beyond = port(action, q, dq)
    assert np.abs(np.asarray(target) - term._applied.numpy()).max() < 1e-12
    assert np.abs(np.asarray(beyond) - term.beyond_bounds.numpy()).max() < 1e-12
    assert np.abs(np.asarray(port.in_action_units(target)) - term.applied_actions.numpy()).max() < 1e-12
    free = action * port.scale + port.offset
    assert 0.05 < np.mean(np.asarray(target) != free) < 0.99  # both bounded and free targets seen


@pytest.mark.parametrize("decimation, high", [(1, 3), (5, 14)])
def test_delay_reaches_back_the_right_steps(decimation, high):
    """A target set at policy step t acts from substep t x decimation + delay on: checked against the plain timeline."""
    rng = np.random.default_rng(1)
    delay = rng.integers(0, high + 1, N)
    cfg = {"action_delay_range": [0, high], "action_delay_warm_start_range": None, "decimation": decimation}
    start = rng.normal(0, 1, (N, 4))
    history, sent = np.repeat(start[:, None], A.history_depth(cfg), 1), []
    for t in range(12):
        sent.append(rng.normal(0, 1, (N, 4)))
        history = A.push_targets(history, sent[-1])
        for k in range(decimation):
            got = np.asarray(A.delayed(history, delay, k, decimation))
            for e in range(N):
                at = (t * decimation + k - delay[e]) // decimation
                assert np.array_equal(got[e], sent[at][e] if at >= 0 else start[e]), (t, k, delay[e])


@pytest.mark.parametrize("dt", [0.01, 0.002])
def test_hip_roll_drive_matches_main(dt):
    torch.set_default_dtype(torch.float64)
    rng, main = np.random.default_rng(2), isaac_stub.load("hip_roll_drive")
    port = A.HipRollDrive({"sim": {"dt": dt}})
    assert port.steps == main.rotor_substeps(dt)
    u = lambda r: rng.uniform(*r, (N, 2))  # noqa: E731
    c = CFG["hip_roll_drive"]
    s = {"pos": rng.normal(0, 0.1, (N, 2)), "vel": rng.normal(0, 1, (N, 2)), "inertia": u(c["rotor_inertia_range"]),
         "spring": u(c["stiffness_range"]), "damper": u(c["damping_range"]), "rigid": rng.random(N) < 0.3}
    th, thd, kp, kd, limit = T(s["pos"]), T(s["vel"]), rng.uniform(150, 250, (N, 2)), rng.uniform(5, 9, (N, 2)), 60.0 + u((0, 100))
    fn = jax.jit(port.__call__)
    for _ in range(50):
        target, q, dq = rng.normal(0, 0.3, (N, 2)), rng.normal(0, 0.1, (N, 2)), rng.normal(0, 1, (N, 2))
        s, motor, link = fn(s, target, q, dq, kp, kd, limit)
        th, thd, want_motor, want_link = main._integrate_rotors(
            th, thd, T(target), torch.zeros(N, 2), torch.zeros(N, 2), T(q), T(dq), T(kp), T(kd), T(limit), T(s["spring"]),
            T(s["damper"]), 1.0 / T(s["inertia"]), T(s["rigid"]), dt / port.steps, port.steps)
        for a, b in ((s["pos"], th), (s["vel"], thd), (motor, want_motor), (link, want_link)):
            assert np.abs(np.asarray(a) - b.numpy()).max() < 1e-8 * max(1.0, np.abs(b.numpy()).max())


def test_reported_hip_rolls_match_main():
    """What the encoders read after the physics step: the rotor on a sprung hip roll, the link's state now on a rigid one."""
    rng, n = np.random.default_rng(5), 64
    main = isaac_stub.load("hip_roll_drive").SeriesElasticActuator
    x = {k: rng.normal(size=(n, 2)).astype(np.float32) for k in ("pos", "vel", "q", "dq")}
    rigid = rng.random(n) < 0.5
    fake = NS(placed=torch.ones(n, dtype=torch.bool), rigid=torch.tensor(rigid), rotor_pos=torch.tensor(x["pos"]),
                                 rotor_vel=torch.tensor(x["vel"]))
    want = main.reported(fake, torch.tensor(x["q"]), torch.tensor(x["dq"]))
    got = A.HipRollDrive.reported({"pos": x["pos"], "vel": x["vel"], "rigid": rigid}, x["q"], x["dq"])
    for a, b in zip(got, want):
        np.testing.assert_array_equal(np.asarray(a), b.numpy())
