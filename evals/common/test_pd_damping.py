"""CPU checks of assets/h1_2.py PD gains against 2026-12-16 measured inertias and GOLEM safety caps.

    python evals/common/test_pd_damping.py
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
import types
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "source" / "locomanipulation_game" / "locomanipulation_game"

# Measured total reflected inertias (kg*m^2) from 2026-12-16 SysID (report §2.1)
MEASURED_I = {
    "left_ankle_pitch_joint": 0.0632,
    "right_ankle_pitch_joint": 0.0690,
    "left_ankle_roll_joint": 0.0639,
    "right_ankle_roll_joint": 0.0547,
    "left_knee_joint": 0.3174,
    "right_knee_joint": 0.3115,
    "torso_joint": 0.60,  # mid free/fixed CRBA + armature
    "left_wrist_roll_joint": 0.0105,
    "right_wrist_roll_joint": 0.0113,
    "left_wrist_pitch_joint": 0.0062,
    "right_wrist_pitch_joint": 0.0060,
    "left_wrist_yaw_joint": 0.0182,
    "right_wrist_yaw_joint": 0.0168,
}


def _load_h1_2():
    class _Cfg:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    for mname, attrs in (
        ("isaaclab", {}),
        ("isaaclab.sim", {"clone": lambda f: f, "UsdFileCfg": _Cfg, "PreviewSurfaceCfg": _Cfg,
                          "RigidBodyPropertiesCfg": _Cfg, "ArticulationRootPropertiesCfg": _Cfg}),
        ("isaaclab.actuators", {"IdealPDActuator": type("IdealPDActuator", (), {}),
                                "IdealPDActuatorCfg": _Cfg, "ImplicitActuatorCfg": _Cfg}),
        ("isaaclab.assets", {"ArticulationCfg": type("ArticulationCfg", (_Cfg,), {"InitialStateCfg": _Cfg})}),
        ("isaaclab.utils", {"configclass": lambda cls: cls}),
    ):
        mod = types.ModuleType(mname)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[mname] = mod

    def _load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    hd = _load("locomanipulation_game.assets.h1_2_dynamics", PKG / "assets" / "h1_2_dynamics.py")
    lmg = types.ModuleType("locomanipulation_game")
    lmg.__path__ = [str(PKG)]  # lab/ is imported from the folder
    assets = types.ModuleType("locomanipulation_game.assets")
    assets.__path__ = [str(PKG / "assets")]
    assets.h1_2_dynamics = hd
    sys.modules["locomanipulation_game"] = lmg
    sys.modules["locomanipulation_game.assets"] = assets
    h1_2 = _load("locomanipulation_game.assets.h1_2", PKG / "assets" / "h1_2.py")
    return h1_2, hd


def _lookup(table, joint: str) -> float:
    if not isinstance(table, dict):
        return float(table)
    for pat, val in table.items():
        if re.fullmatch(pat, joint):
            return float(val)
    raise KeyError(joint)


def test_gains_within_golem_safety_caps_and_well_damped():
    h1_2, hd = _load_h1_2()
    dyn = hd.load_dynamics()
    kp_map, kd_map = {}, {}
    for gname in ("legs", "feet", "torso", "arms"):
        act = h1_2._ACTUATORS[gname]
        for j in act.joint_names_expr:
            kp_map[j] = _lookup(act.stiffness, j)
            kd_map[j] = _lookup(act.damping, j)

    # Check against GOLEM's safety caps (kp_max=500, kd_max=30 across all H1-2 presets)
    kp_max, kd_max = 500.0, 30.0
    golem = Path(os.environ.get("GOLEM", os.path.expanduser("~/GOLEM")))
    safety_dir = golem / "core_ws" / "src" / "golem_safety" / "config" / "h12"
    if safety_dir.is_dir():
        for cfg_path in safety_dir.glob("*.yaml"):
            clip = yaml.safe_load(cfg_path.read_text())["limits"]["clip"]
            kp_max = min(kp_max, float(clip["kp_max"]))
            kd_max = min(kd_max, float(clip["kd_max"]))
    for j in h1_2.ALL_JOINTS_NAMES:
        assert 0.0 < kp_map[j] <= kp_max, (j, kp_map[j], kp_max)
        assert 0.0 < kd_map[j] <= kd_max, (j, kd_map[j], kd_max)

    # Check ankle roll/pitch, knee, torso, wrist closed-loop damping ratios under measured inertias
    for j, inertia in MEASURED_I.items():
        b_pass = dyn[j]["damping"]
        zeta = (kd_map[j] + b_pass) / (2.0 * math.sqrt(kp_map[j] * inertia))
        if "_ankle_roll_" in j:
            assert 0.45 <= zeta <= 0.70, (j, zeta)
        elif "_ankle_pitch_" in j:
            assert 0.55 <= zeta <= 0.85, (j, zeta)
        elif "_knee_" in j:
            assert 0.45 <= zeta <= 0.70, (j, zeta)
        elif j == "torso_joint":
            assert 0.40 <= zeta <= 0.70, (j, zeta)
        elif "_wrist_" in j:
            assert 0.75 <= zeta <= 2.0, (j, zeta)


def test_torque_authority_preserved():
    h1_2, _ = _load_h1_2()
    # Torso kp * scale == 20.0 Nm (unchanged from 500 * 0.04)
    torso_kp = _lookup(h1_2._ACTUATORS["torso"].stiffness, "torso_joint")
    torso_scale = _lookup(h1_2.ARMS_RESIDUAL_SCALE, "torso_joint")
    assert abs(torso_kp * torso_scale - 20.0) < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
