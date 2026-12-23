"""The training plant: the links' kinematics against MuJoCo's, and the startup and motor draws."""
import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from locomanipulation_mjx import actuation, bodies, config, model, randomize  # noqa: E402

CFG, N = config.load(100), 300
LINKS = ["pelvis", "torso_link", "left_hip_roll_link", "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
         "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link"]


@pytest.fixture(scope="module")
def m():
    return model.training_spec(CFG).compile()


def test_plant_has_the_tasks_joints(m):
    names = [m.joint(j).name for j in range(1, m.njnt)]
    assert set(names) == {n for a in ("joint_pos", "arm_pos") for n in CFG["actions"][a]["joint_names"]} and m.nv == 33
    assert [m.actuator(i).name for i in range(m.nu)] == names and m.opt.timestep == CFG["sim"]["dt"]
    assert abs(m.body_mass.sum() - 67.995) < 0.01


def test_links_match_mujoco(m):
    rng, d = np.random.default_rng(0), mujoco.MjData(m)
    qpos, qvel = rng.normal(0, 0.5, (20, m.nq)), rng.normal(0, 2, (20, m.nv))
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    fk = bodies.Bodies(m, LINKS)
    out = fk(jp.asarray(qpos), jp.asarray(qvel))
    for i in range(20):
        d.qpos[:], d.qvel[:] = qpos[i], qvel[i]
        mujoco.mj_forward(m, d)
        for k, b in enumerate(fk.ids):
            jac, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacBodyCom(m, d, jac, jacr, b)
            assert np.allclose(out.pos[i, k], d.xpos[b], atol=1e-10)
            assert np.allclose(abs(np.dot(out.quat[i, k], d.xquat[b])), 1.0, atol=1e-10)
            assert np.allclose(out.vel[i, k], jac @ qvel[i], atol=1e-9) and np.allclose(out.omega[i, k], jacr @ qvel[i], atol=1e-9)


def test_startup_draws(m):
    before = {f: getattr(m, f).copy() for f in randomize.FIELDS}
    f, drawn = randomize.startup(CFG, m, N, seed=0)
    assert all((getattr(m, k) == v).all() for k, v in before.items()), "the model is left as it was"
    e, torso, wrist, elbow = CFG["events"], m.body("torso_link").id, m.body("left_wrist_yaw_link").id, m.body("left_elbow_link").id
    add = f["body_mass"][:, torso] - m.body_mass[torso]
    lo, hi = e["add_torso_mass"]["params"]["mass_distribution_params"]
    assert lo <= add.min() < lo + 0.2 and hi - 0.2 < add.max() <= hi
    ratio = f["body_mass"][:, elbow] / m.body_mass[elbow]
    assert 0.8 <= ratio.min() < 0.83 and 1.32 < ratio.max() <= 1.35
    assert np.allclose(f["body_inertia"][:, elbow], ratio[:, None] * m.body_inertia[elbow])
    assert abs((drawn["payload"] == 0).mean() - 0.5) < 0.06 and 0.95 < drawn["payload"].max() <= 1.0
    # a payload at the pinch point: the centre of mass is the two's
    load, link = drawn["payload"][:, 0], f["body_mass"][:, wrist] - drawn["payload"][:, 0]
    com = (link[:, None] * m.body_ipos[wrist] + load[:, None] * e["hand_payload"]["params"]["offset"]) / (link + load)[:, None]
    assert np.allclose(f["body_ipos"][:, wrist], com) and np.allclose(drawn["com_shift"][:, 0], com - m.body_ipos[wrist])
    assert (drawn["com_shift"][load == 0, 0] == 0).all()
    assert 0.1 <= drawn["friction"].min() and drawn["friction"].max() <= 1.25 and len(np.unique(drawn["friction"])) <= 64
    knee, p = m.joint("left_knee_joint").dofadr[0], e["joint_friction"]["params"]
    loss = f["dof_frictionloss"][:, knee] / p["coulomb_nm"]["left_knee_joint"]
    assert 0.5 <= loss.min() < 0.55 and 1.45 < loss.max() <= 1.5 and (f["dof_frictionloss"][:, :6] == 0).all()
    assert (f["dof_damping"][:, m.joint("left_hip_roll_joint").dofadr[0]] == 0).all()  # the series drive has its own
    assert np.allclose(f["body_subtreemass"][:, 1], f["body_mass"][:, 1:].sum(1))


def test_motor_scales():
    class L:
        joints = [n for a in ("joint_pos", "arm_pos") for n in CFG["actions"][a]["joint_names"]]
    motors = actuation.nominal(CFG, L.joints)
    L.kp, L.kd, L.effort = motors["kp"], motors["kd"], motors["effort"]
    s = {k: np.asarray(v) for k, v in randomize.MotorScales(CFG, L, motors["implicit"]).draw(jax.random.PRNGKey(0), 20000).items()}
    ankle, hip, roll = (L.joints.index(f"left_{j}_joint") for j in ("ankle_pitch", "hip_pitch", "wrist_roll"))
    strength, gain = s["effort"] / L.effort, s["kp"] / L.kp / (s["effort"] / L.effort)
    assert np.allclose(s["kp"] / L.kp, s["kd"] / L.kd) and (s["kp"][:, roll] == L.kp[roll]).all()
    for i, (lo, hi) in ((ankle, (0.5, 1.2)), (hip, (0.8, 1.2))):
        assert lo <= gain[:, i].min() < lo + 0.01 and hi - 0.01 < gain[:, i].max() <= hi + 1e-9
        assert 0.85 <= strength[:, i].min() and strength[:, i].max() <= 1.15
