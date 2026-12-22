"""The upper body's kinematics against main's ArmKinematics, on the task's own limits and solver settings."""
import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
torch = pytest.importorskip("torch")

from locomanipulation_mjx import config, kinematics as KM  # noqa: E402
from locomanipulation_mjx.shared import task  # noqa: E402

N = 200
T = lambda x: torch.as_tensor(np.array(x))  # noqa: E731


@pytest.fixture(scope="module")
def pair():
    kin = KM.main_kinematics()
    limits = config.load(100)["actions"]["arm_pos"]["joint_limits"]
    names = ["torso_joint"] + [f"{a}_{j}_joint" for a in kin.ARMS for j in kin.JOINTS]
    low, high = np.array([limits[n] for n in names]).T
    rng = np.random.default_rng(0)
    return kin, KM.Arms(kin), low, high, rng.uniform(low, high, (N, 15)), rng


def test_frames_jacobian_gravity(pair):
    kin, arms, _, _, q, rng = pair
    p_t, R_t = kin._torso_frame(T(q[:, 0]))
    p, R = kin._arm_links(T(q))
    (_, _), (pj, Rj) = arms.frames(q)
    assert np.abs(np.asarray(pj) - p.numpy()).max() < 1e-12 and np.abs(np.asarray(Rj) - R.numpy()).max() < 1e-12
    J = kin._coupled_jacobian(p_t, R_t, p, R).numpy()
    assert np.abs(np.asarray(arms.jacobian(q)).reshape(N, 12, 15) - J).max() < 1e-12
    g = rng.normal(0, 5, (N, 3))
    assert np.abs(np.asarray(arms.gravity_torques(q, g)) - kin.gravity_torques(T(q), T(g)).numpy()).max() < 1e-9
    eps = 1e-6  # and the Jacobian is the derivative of the wrists' positions
    for k in (0, 3, 12):
        dq = np.zeros(15)
        dq[k] = eps
        num = (np.asarray(arms.wrists(q + dq)) - np.asarray(arms.wrists(q - dq)))[..., :3] / (2 * eps)
        assert np.abs(num - np.asarray(arms.jacobian(q))[:, :, :3, k]).max() < 1e-7


@pytest.mark.parametrize("iters", [1, 20])
def test_solve(pair, iters):
    kin, arms, low, high, q, rng = pair
    goal = np.asarray(arms.wrists(q))
    start = np.clip(q + rng.normal(0, 0.4, q.shape), low, high)
    want = kin.solve(T(goal), T(start), T(low), T(high), iters=iters).numpy()
    got = np.asarray(arms.solve(goal, start, low, high, iters))
    err = np.abs(got - want).max(1)
    assert np.median(err) < 1e-9 and (err < 1e-6).mean() > 0.98, np.sort(err)[-6:]
    if iters == 20:
        reached = np.linalg.norm(np.asarray(arms.wrists(got))[..., :3] - goal[..., :3], axis=-1).max(1)
        assert (reached < 0.01).mean() > 0.5


def test_solve_float32_reaches_as_well_as_float64(pair):
    kin, arms, low, high, q, rng = pair
    goal, start = np.asarray(arms.wrists(q)), np.clip(q + rng.normal(0, 0.3, q.shape), low, high)
    f = lambda x: x.astype(np.float32)  # noqa: E731
    miss = lambda s: np.linalg.norm(np.asarray(arms.wrists(np.asarray(s, np.float64)))[..., :3] - goal[..., :3], axis=-1).max(1)  # noqa: E731
    a, b = miss(arms.solve(f(goal), f(start), f(low), f(high), 20)), miss(arms.solve(goal, start, low, high, 20))
    assert abs((a < 0.005).mean() - (b < 0.005).mean()) < 0.03


def test_collides(pair):
    kin, arms, _, _, q, _ = pair
    want = kin.collides(T(q)).numpy()
    assert 0.02 < want.mean() < 0.98 and (np.asarray(arms.collides(q)) == want).all()
    assert task("mdp/arm_kinematics") is not None
