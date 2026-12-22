"""CPU checks of evals/mujoco/arms/sudden_hand_load.py: the weight's schedule, the event metrics, the simulated weight.

    python evals/common/test_sudden_hand_load.py        (or: python -m pytest evals/common/test_sudden_hand_load.py -q)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evals.mujoco.arms import sudden_hand_load as P  # noqa: E402

DT = 0.01


def test_weight_ramps_on_and_off():
    w = [P.weight_at(t, 5.0, 12.0, 0.8) for t in (4.9, 5.15, 5.3, 8.0, 12.15, 12.3, 15.0)]
    assert np.allclose(w, [0, 0.4, 0.8, 0.8, 0.4, 0, 0])


def test_event_metrics():
    t = np.arange(0, 12, DT)
    err = 0.01 + np.where(t >= 5, 0.04 * np.exp(-(t - 5) / 0.5), 0.0)  # 40 mm, back within 5 mm after 0.5 ln 8 = 1.04 s
    e = P.event(err, DT, 5.0)
    assert abs(e["before"] - 0.01) < 1e-9 and abs(e["peak"] - 0.04) < 1e-9 and abs(e["recover"] - 1.04) < 0.02
    never = P.event(np.where(t >= 5, 0.05, 0.01), DT, 5.0)
    assert never["recover"] == P.EVENT_S
    assert P.event(np.full(len(t), 0.01), DT, 5.0) == {"before": 0.01, "peak": 0.0, "recover": 0.0} or \
        abs(P.event(np.full(len(t), 0.01), DT, 5.0)["recover"]) == 0.0


def test_a_late_rise_is_not_a_recovery():
    t = np.arange(0, 12, DT)
    err = 0.01 + np.where((t >= 6) & (t < 7), 0.03, 0.0)  # inside the band for 1 s, out for 1 s, back at 2 s
    assert abs(P.event(err, DT, 5.0)["recover"] - 2.0) < 0.02


def test_smooth_is_the_mean_over_a_gait_period():
    t = np.arange(0, 7, DT)
    s = P.smooth(0.02 + 0.01 * np.sin(2 * np.pi * t / 0.7), 70)
    assert np.allclose(s[70:], 0.02, atol=1e-9)


def test_criteria():
    g = lambda peak, rec, before: {"peak_p95_mm": peak, "recover_median_s": rec, "before_median_mm": before}  # noqa: E731
    r = lambda *v, falls=0: {"falls": falls, "groups": {k: g(*v) for k in ("standing_both", "walking_both")}}  # noqa: E731
    base = r(50, 2.0, 5)
    assert P.better(r(40, 1.6, 7), base)[0]
    for worse in (r(41, 1.6, 5), r(40, 1.7, 5), r(40, 1.6, 7.1), r(40, 1.6, 5, falls=1)):
        assert not P.better(worse, base)[0]


def test_same_episodes_for_every_policy():
    a, b = ([P.plan(e, 9000) for e in range(120)] for _ in range(2))
    assert a == b and sum(p["walking"] for p in a) == 60
    assert {p["kg"] for p in a if p["walking"]} == {p["kg"] for p in a if not p["walking"]} == {*P.WEIGHTS, P.OUT_OF_RANGE_KG}


def test_the_weight_is_a_mass_on_the_hand():
    import mujoco
    m, bodies = P.model()
    base = mujoco.MjModel.from_xml_path(str(P.Path(__file__).parents[2] / "third_party/CL_Assets/mujoco_assets/h1_2_magpie.xml"))
    assert abs(m.body_mass.sum() - base.body_mass.sum()) < 1e-4 and m.nq == base.nq
    d = mujoco.MjData(m)
    d.qpos[:7] = [0, 0, 1.5, 1, 0, 0, 0]
    j = m.joint("left_shoulder_pitch_joint")
    mujoco.mj_forward(m, d)
    tau0 = d.qfrc_bias[j.dofadr[0]]
    P.set_weight(m, bodies[0], 1.0)
    mujoco.mj_forward(m, d)
    lever = d.xpos[bodies[0]] - d.xanchor[m.joint("left_shoulder_pitch_joint").id]
    want = float(np.dot(np.cross(lever, [0, 0, 9.81]), d.xaxis[m.joint("left_shoulder_pitch_joint").id]))
    assert abs((d.qfrc_bias[j.dofadr[0]] - tau0) - want) < 1e-3 and abs(want) > 1.0


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"[PASS] {name}")
