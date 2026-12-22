"""CPU checks of evals/mujoco/arms/walking_steady_hand.py (program, shake, criteria) and of the arm variants.

    python evals/common/test_walking_steady_hand.py        (or: python -m pytest evals/common/test_walking_steady_hand.py -q)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evals.mujoco.arms import variants as V  # noqa: E402
from evals.mujoco.arms import walking_steady_hand as W  # noqa: E402


def test_program():
    a, g = W.program(3, 7000, 0.01)
    b, _ = W.program(3, 7000, 0.01)
    assert np.array_equal(a, b) and len(a) == round((W.SETTLE_S + W.PER_EPISODE * (W.MOVE_S + W.STOP_S)) / 0.01)
    assert not a[g == -1].any() and not a[g == 2].any() and (a[g == 1][:, 2] != 0).all() and (a[g == 0][:, 2] == 0).all()
    assert all(abs(m[0]) <= 0.5 and abs(m[1]) <= 0.5 and abs(m[2]) <= 1.0 for m in W.MOVES)
    seen = {tuple(x) for e in range(96) for x in np.unique(W.program(e, 7000, 0.01)[0], axis=0) if np.any(x)}
    assert len(seen) == len(W.MOVES)


def test_shake():
    t = np.arange(0, 6, 0.01)
    still = np.zeros((len(t), 2, 3)); still[:, :, 0] = 0.4 * t[:, None]  # noqa: E702 - a constant velocity
    assert W.shake(still, 0.01)[100:].max() < 1e-6
    f = 1.5  # Hz, well under the low-pass: |a| peaks at A w^2
    x = np.zeros((len(t), 2, 3)); x[:, :, 2] = 0.01 * np.sin(2 * np.pi * f * t)[:, None]  # noqa: E702
    assert abs(W.shake(x, 0.01)[200:].max() / (0.01 * (2 * np.pi * f) ** 2) - 1) < 0.05


def test_criteria():
    r = lambda e, s, falls=0, stop=1.0: {"falls": falls, "groups": {  # noqa: E731
        g: {"error_p95_mm": (e if g != "stop" else 50 * stop), "shake_p95": (s if g != "stop" else 2.0)} for g in W.GROUPS}}
    y = r(50, 2.0)
    assert W.better(r(40, 2.0), y)[0] and W.better(r(50, 1.6), y)[0] and W.better(r(40, 2.1), y)[0]
    for x in (r(41, 2.0), r(40, 2.2), r(50, 2.0), r(40, 2.0, falls=1), r(40, 2.0, stop=1.1)):
        assert not W.better(x, y)[0]


def _export():
    found = sorted((Path(__file__).resolve().parents[2] / "logs/evals").glob("PPO-*/mujoco/exports/export_*/export.yaml"))
    return found[0].parent if found else None


def test_variants_differ_only_in_the_arms():
    export = _export()
    if export is None:
        print("  [SKIP] no export on this machine")
        return
    from evals.mujoco import runner as R

    def run(variant, prediction=None):
        sim, settings = V.make_sim(export, export, variant, prediction=prediction)
        sim.reset(np.random.default_rng(0))
        R.reset_actors(sim)
        sim.set_arm_goal(*R.GoalPool(settings).draw(np.random.default_rng(1)))
        obs, q = sim.observations(), []
        for k in range(150):
            sim.vel_cmd = np.array([0.3, 0, 0])
            obs = sim.step(obs)
            q.append(np.r_[sim.d.qpos.copy(), sim.believed.ravel()])
        return np.array(q)
    ik, zero = run("ik"), run("ik_prediction", {"lead_s": 0.0, "gait_gain": 0.0})
    assert np.allclose(ik, zero, atol=1e-9)  # no prediction: the base controller
    assert not np.allclose(ik, run("policy"), atol=1e-3)
    assert not np.allclose(ik, run("ik_prediction", {"lead_s": 0.05, "gait_gain": 0.1, "gait_lead_s": 0.05}), atol=1e-4)
    assert not np.allclose(ik, run("ik_prediction", {"accel_gain": 1.0}), atol=1e-4)


def test_the_acceleration_offset_cancels_a_steady_push():
    """A pelvis accelerating at a feels gravity g - a: the offset is ik's for that gravity, and gravity itself is left alone."""
    export = _export()
    if export is None:
        print("  [SKIP] no export on this machine")
        return
    sim, _ = V.make_sim(export, export, "ik_prediction", prediction={"accel_gain": 1.0})
    sim.reset(np.random.default_rng(0))
    g, R = sim.m.opt.gravity.copy(), np.eye(3)
    for k in range(200):
        sim.d.qvel[0:3] = [2.0 * k * sim.policy_dt, 0, 0]
        out = sim._gravity_offset(R)
    assert np.allclose(sim._accel, [2.0, 0, 0], atol=1e-3) and np.array_equal(sim.m.opt.gravity, g)
    sim.prediction = {**V.PREDICTION}
    sim.m.opt.gravity[:] = g - np.array([2.0, 0, 0])
    assert np.allclose(out, sim._gravity_offset(R), atol=1e-6)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"[PASS] {name}")
