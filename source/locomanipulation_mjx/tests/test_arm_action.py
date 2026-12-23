"""The arms' action beside main's IKPostureArmAction over many steps, the arms following their targets."""
import jax
import jax.numpy as jp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
torch = pytest.importorskip("torch")

import isaac_stub  # noqa: E402
from test_rewards import CFG, NS, T, layout  # noqa: E402

from locomanipulation_mjx import arm_action, kinematics as KM  # noqa: E402
from locomanipulation_mjx.maths import quat_apply, quat_mul  # noqa: E402

pytestmark = pytest.mark.skipif(not isaac_stub.available(), reason="needs an Isaac Lab checkout (ISAACLAB_PATH)")
N, STEPS = 64, 500


def test_matches_main_step_by_step():
    torch.set_default_dtype(torch.float64)
    rng, c = np.random.default_rng(0), CFG["actions"]["arm_pos"]
    L, kin = layout(rng), KM.main_kinematics()
    arms, main = KM.Arms(kin), isaac_stub.load("mdp.actions")
    hard = np.stack([np.full(27, -2.0), np.full(27, 2.0)], 1)
    port = arm_action.ArmAction(CFG, L, hard, arms)
    i, one = port.i, torch.ones(N, 1)
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
    root, tilt = rng.normal(0, 1, (N, 3)), unit(rng.normal(0, 0.1, (N, 4)) + [1, 0, 0, 0])
    gravity_b = np.asarray(quat_apply(jp.asarray(tilt * [1, -1, -1, -1]), jp.tile(jp.array([0, 0, -1.0]), (N, 1))))
    # main's action term on a fake robot: only its wrists' poses, joints and PhysX's Jacobians are read
    data = NS(root_pos_w=T(root), root_quat_w=T(tilt), projected_gravity_b=T(gravity_b), joint_effort_limits=one * T(L.effort),
              default_joint_stiffness=one * T(L.kp), default_joint_damping=one * T(L.kd), joint_pos_limits=T(hard).expand(N, -1, -1))
    view = NS()
    robot = NS(data=data, actuators={}, is_fixed_base=False, root_physx_view=view)
    goal_term = NS(_kin=kin)
    env = NS(step_dt=0.01, command_manager=NS(get_term=lambda name: goal_term), sim=NS(cfg=NS(gravity=(0, 0, -9.81))))
    names, ids = c["joint_names"], [int(x) for x in i]
    z, cls = lambda *s: torch.zeros(N, *s), main.IKPostureArmAction  # noqa: E731
    low, high = main.position_bounds(robot, ids, names, c["target_margin"], c["joint_limits"])
    q = rng.uniform(-0.3, 0.3, (N, 27))
    cols = [list(range(1, 8)), list(range(8, 15))]
    weight = torch.tensor([1.0, 1, 1] + [c["rot_weight"]] * 3)
    joint_weight = torch.ones(15)
    joint_weight[0] = c["torso_integral_weight"]
    theirs = object.__new__(cls)
    theirs.__dict__.update(
        cfg=NS(**c), _asset=robot, _env=env, num_envs=N, device="cpu", _joint_ids=ids, _joint_names=names, _lower=low, _upper=high,
        _raw_actions=z(15), _residual=z(15), _rest=z(15), _scale=T(port.scale), _arm_cols=cols, _torso_col=0, _upper_cols=list(range(15)),
        _upper_jac_cols=[x + 6 for x in ids], _body_ids=[0, 1], _jac_body_ids=[0, 1], _ik_lower=low + c["limit_margin"],
        _ik_upper=high - c["limit_margin"], _row_weight12=weight.repeat(2), _eye12=torch.eye(12) * c["integral_damping"] ** 2,
        _upper_joint_weights=joint_weight, _ik_q=T(q[:, i]), _traj_v=z(15), _frozen=torch.zeros(N, dtype=torch.bool),
        _settled_steps=torch.zeros(N, dtype=torch.long), _settle_steps=port.settle, _kp_nominal=one * T(L.kp[i]), _gravity=z(15),
        _integral=z(15), _integral_leak=port.leak["integral"], _residual_leak=port.leak["residual"])
    s, step = port.init(jp.asarray(q[:, i])), jax.jit(port.__call__)
    jac, wrists = jax.jit(lambda q: arms.jacobian_at(q, port.com)), jax.jit(arms.wrists)
    rot, seen = KM.matrix_from_quat(jp.asarray(tilt)), {"frozen": 0, "released": 0}
    dq, was = np.zeros((N, 27)), np.zeros(N, bool)
    for t in range(STEPS):
        if t % 170 == 0:  # new goals: reachable, a few not quite
            seed = np.clip(rng.uniform(-0.8, 0.8, (N, 15)), port.low + 0.06, port.high - 0.06)
            goal = np.array(wrists(jp.asarray(seed)))
            error = np.where(rng.random(N) < 0.1, 0.05, 0.0)
            mode = rng.random(N) < 0.95
        ramp = min(t / 200, 1.0)
        J, w = np.asarray(jac(jp.asarray(q[:, i]))), np.asarray(wrists(jp.asarray(q[:, i])))
        full = np.zeros((N, 2, 6, 33))
        full[:, :, :3][..., np.array(ids) + 6] = np.einsum("nij,najk->naik", rot, J[:, :, :3])
        full[:, :, 3:][..., np.array(ids) + 6] = np.einsum("nij,najk->naik", rot, J[:, :, 3:])
        view.get_jacobians = lambda: T(full)
        pos_w = root[:, None] + np.asarray(quat_apply(jp.asarray(tilt)[:, None], jp.asarray(w[..., :3])))
        quat_w = np.asarray(quat_mul(jp.broadcast_to(jp.asarray(tilt)[:, None], (N, 2, 4)), jp.asarray(w[..., 3:])))
        data.__dict__.update(joint_pos=T(q), joint_vel=T(dq), body_pos_w=T(pos_w), body_quat_w=T(quat_w))
        goal_term.__dict__.update(goal_ramp=ramp, torso_range_scale=ramp, seed_q=T(seed), believed_b=T(goal), seed_error=T(error), arm_mode=T(mode))
        action = rng.normal(0, 0.5, (N, 15)) * (t % 170 < 60) * (np.arange(N) % 2 == 0)[:, None]  # half stay quiet and settle
        theirs.process_actions(T(action))
        s, target = step(s, action, {"seed": jp.asarray(seed), "goal": jp.asarray(goal), "seed_error": jp.asarray(error), "arm_mode": jp.asarray(mode)},
                         q, dq, gravity_b, ramp)
        for k, v in (("residual", "_residual"), ("target", "_ik_q"), ("velocity", "_traj_v"), ("integral", "_integral"),
                     ("frozen", "_frozen"), ("settled", "_settled_steps")):
            assert np.abs(np.asarray(s[k]).astype(float) - getattr(theirs, v).double().numpy()).max() < 1e-7, (t, k)
        assert np.abs(np.asarray(target) - theirs._applied.numpy()).max() < 1e-7, t
        frozen = np.asarray(s["frozen"])
        seen["frozen"], seen["released"] = seen["frozen"] + (frozen & ~was).sum(), seen["released"] + (was & ~frozen).sum()
        was = frozen
        # the joints go to their targets less the sag the gravity offset is there for, so the goals are met
        settled = np.asarray(target) + np.asarray(arms.gravity_torques(jp.asarray(q[:, i]), jp.asarray(gravity_b * 9.81))) / L.kp[i]
        new = q.copy()
        new[:, i] += 0.3 * (settled - q[:, i])
        dq, q = (new - q) / 0.01, new
    assert seen["frozen"] > 10 and seen["released"] > 5, seen
