"""CPU checks (no simulator) of the wrists' passive friction (LocoManipMarlEnvCfg.wrist_coulomb_decel / wrist_viscous_rate,
mdp/joint_friction.py): the fit's tables name exactly the six wrist joints with positive values, the torques are the
decelerations and rates times the inertia (so a coast-down from v0 under the Coulomb term alone takes v0 / A whatever
the inertia), the per-env scale stays in its range and spreads over it, None gives ones, a bad range is refused, and the
env cfg wires the event with GolemSysID's tables and the 0.7-1.3 scale, before the mass and payload draws.

    python -m pytest evals/common/test_wrist_friction.py -q        (or: python evals/common/test_wrist_friction.py)

mdp/joint_friction.py is loaded from its file, so the locomanipulation_game package (and Isaac Lab) is not imported;
the cfg is read from its source.
"""

import importlib.util
import os
import re

import torch

_TASK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                     "locomanipulation_game", "tasks", "locomanip_marl")
_spec = importlib.util.spec_from_file_location("locomanip_joint_friction", os.path.join(_TASK, "mdp", "joint_friction.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)
WRISTS = sorted(f"{s}_wrist_{j}_joint" for s in ("left", "right") for j in ("roll", "pitch", "yaw"))


def test_tables_name_the_six_wrists():
    assert sorted(F.WRIST_COULOMB_DECEL) == WRISTS and sorted(F.WRIST_VISCOUS_RATE) == WRISTS
    assert all(v > 0 for v in F.WRIST_COULOMB_DECEL.values()) and all(v >= 0 for v in F.WRIST_VISCOUS_RATE.values())


def test_torques_are_decel_times_inertia():
    inertia = torch.tensor([[0.012, 0.022, 0.021], [0.024, 0.044, 0.042]])
    a, b = torch.tensor([18.8, 18.9, 23.4]), torch.tensor([5.0, 6.4, 0.5])
    f, v = F.wrist_friction_values(inertia, a, b)
    assert torch.allclose(f, inertia * a) and torch.allclose(v, inertia * b)
    # the Coulomb stop time v0 / (f / I) does not depend on the inertia
    t = 0.8 / (f / inertia)
    assert torch.allclose(t[0], t[1]) and torch.allclose(t[0], 0.8 / a)
    fs, _ = F.wrist_friction_values(inertia, a, b, torch.full_like(inertia, 1.3))
    assert torch.allclose(fs, 1.3 * f)


def test_cross_check_with_the_5070_numbers():
    """With I ~ roll .012, pitch .022, yaw .021 the torques land on the alignment session's cross-check table."""
    I = {"roll": 0.012, "pitch": 0.022, "yaw": 0.021}
    expect = {"left_wrist_roll_joint": 0.23, "right_wrist_roll_joint": 0.33, "left_wrist_pitch_joint": 0.42,
              "right_wrist_pitch_joint": 0.22, "left_wrist_yaw_joint": 0.49, "right_wrist_yaw_joint": 0.20}
    for n, f in expect.items():
        assert abs(F.WRIST_COULOMB_DECEL[n] * I[n.split("_")[2]] - f) < 0.015, n


def test_scale_draw():
    g = torch.Generator().manual_seed(0)
    s = F.friction_scale_draw(4096, 6, (0.7, 1.3), generator=g)
    assert s.shape == (4096, 6) and float(s.min()) >= 0.7 and float(s.max()) <= 1.3
    assert abs(float(s.mean()) - 1.0) < 0.01 and float(s.std()) > 0.15
    assert not torch.allclose(s[:, 0], s[:, 1])
    assert torch.all(F.friction_scale_draw(3, 6, None) == 1.0)
    for bad in ((1.3, 0.7), (-0.1, 1.0)):
        try:
            F.friction_scale_draw(2, 6, bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} accepted")


def test_cfg_wires_the_event():
    src = open(os.path.join(_TASK, "locomanip_marl_env_cfg.py")).read()
    assert re.search(r"^WRIST_FRICTION_SCALE_RANGE = \(0\.7, 1\.3\)$", src, re.M)
    assert "wrist_coulomb_decel: dict[str, float] = WRIST_COULOMB_DECEL" in src
    assert "func=mdp.wrist_friction_from_decel" in src
    # before the mass and payload draws: the friction is the motor's, from the nominal (bare-gripper) inertia
    assert src.index("wrist_friction = EventTerm") < src.index("arm_link_mass = EventTerm")
    assert src.index("wrist_friction = EventTerm") < src.index("hand_payload = EventTerm")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
