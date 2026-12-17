"""CPU checks (no simulator) of the 27-joint mode-1 measured passive friction
(LocoManipMarlEnvCfg.joint_coulomb_nm / joint_viscous_nms, mdp/joint_friction.py):

  - tables cover all 27 H1-2 body joints from assets/h1_2_joint_dynamics.yaml (2026-12-16 mode-1 SysID),
  - hip-roll passive link viscous damping is zeroed in Isaac (handled by SeriesElasticActuator damper c),
  - per-env independent Coulomb/viscous scaling stays in range and spreads over it, None gives ones,
  - bad ranges are refused,
  - the env cfg wires events.joint_friction before arm_link_mass and hand_payload.

    python -m pytest evals/common/test_wrist_friction.py -q        (or: python evals/common/test_wrist_friction.py)

mdp/joint_friction.py is loaded from its file, so the locomanipulation_game package (and Isaac Lab) is not imported;
the cfg is read from its source.
"""

import importlib.util
import os
import re

import torch

_TASK = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
    "locomanipulation_game", "tasks", "locomanip_marl",
)
_spec = importlib.util.spec_from_file_location("locomanip_joint_friction", os.path.join(_TASK, "mdp", "joint_friction.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)
WRISTS = sorted(f"{s}_wrist_{j}_joint" for s in ("left", "right") for j in ("roll", "pitch", "yaw"))


def test_tables_cover_all_27_joints_with_mode1_values():
    assert len(F.JOINT_COULOMB_NM) == 27 and set(F.JOINT_COULOMB_NM) == set(F.JOINT_VISCOUS_NMS)
    assert all(v > 0 for v in F.JOINT_COULOMB_NM.values())
    assert all(v >= 0 for v in F.JOINT_VISCOUS_NMS.values())
    # Hip rolls carry gear damping c in SeriesElasticActuator; link viscous stays 0 in Isaac
    assert F.JOINT_VISCOUS_NMS["left_hip_roll_joint"] == 0.0
    assert F.JOINT_VISCOUS_NMS["right_hip_roll_joint"] == 0.0
    # Mode-1 wrist Coulomb friction is 0.05-0.30 N m (not the invalid 2026-12-15 mode-0 brake ~0.4-0.5 N m)
    for w in WRISTS:
        assert 0.04 <= F.JOINT_COULOMB_NM[w] <= 0.35, (w, F.JOINT_COULOMB_NM[w])


def test_joint_friction_values_scaling():
    c_nom = torch.tensor([1.73, 0.91, 0.21])
    v_nom = torch.tensor([0.05, 0.05, 0.26])
    c_scale = torch.tensor([[0.5, 1.0, 1.5], [1.2, 0.8, 1.0]])
    v_scale = torch.tensor([[1.5, 0.5, 1.0], [0.7, 1.3, 0.9]])
    c, v = F.joint_friction_values(c_nom, v_nom, c_scale, v_scale)
    assert c.shape == (2, 3) and v.shape == (2, 3)
    assert torch.allclose(c, c_nom * c_scale)
    assert torch.allclose(v, v_nom * v_scale)
    c_only, v_only = F.joint_friction_values(c_nom, v_nom, c_scale, None)
    assert torch.allclose(c_only, c_nom * c_scale)
    assert torch.allclose(v_only, v_nom.unsqueeze(0).expand(2, 3))


def test_scale_draw():
    g = torch.Generator().manual_seed(0)
    s = F.friction_scale_draw(4096, 27, F.JOINT_FRICTION_SCALE_RANGE, generator=g)
    lo, hi = F.JOINT_FRICTION_SCALE_RANGE
    assert s.shape == (4096, 27) and float(s.min()) >= lo and float(s.max()) <= hi
    assert abs(float(s.mean()) - 0.5 * (lo + hi)) < 0.015 and float(s.std()) > 0.2
    assert not torch.allclose(s[:, 0], s[:, 1])
    assert torch.all(F.friction_scale_draw(3, 27, None) == 1.0)
    for bad in ((1.5, 0.5), (-0.1, 1.0)):
        try:
            F.friction_scale_draw(2, 27, bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} accepted")


def test_cfg_wires_the_event():
    src = open(os.path.join(_TASK, "locomanip_marl_env_cfg.py")).read()
    assert "joint_coulomb_nm: dict[str, float] = JOINT_COULOMB_NM" in src
    assert "joint_viscous_nms: dict[str, float] = JOINT_VISCOUS_NMS" in src
    assert "func=mdp.joint_friction_from_measured" in src
    # before the mass and payload draws
    assert src.index("joint_friction = EventTerm") < src.index("arm_link_mass = EventTerm")
    assert src.index("joint_friction = EventTerm") < src.index("hand_payload = EventTerm")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
