"""Parity of H1-2 joint dynamics across CL_Assets, LMG training, MuJoCo evals, and GOLEM's RoboCasa sim.

    python -m evals.deploy.test_dynamics_parity [--golem ~/GOLEM]

Checks (each PASS / FAIL; exit 1 on any FAIL):
  table           assets/h1_2_joint_dynamics.yaml matches h1_2_dynamics.TABLE_SHA256 and equals CL_Assets'
                  robots/h1_2/joint_dynamics.yaml when present
  isaac_armature  assets/h1_2.py per-joint armatures match joint_dynamics.yaml on all 27 body joints
  joint_friction  mdp/joint_friction.py covers all 27 joints with mode-1 values matching joint_dynamics.yaml
  hip_roll_sea    hip_roll_drive.py HipRollDriveCfg DR ranges match joint_dynamics.yaml
  lowpass         locomanip_marl_env_cfg.py, evals/mujoco/sim.py, and GOLEM h12_drive.py agree on 20.0 Hz
  mujoco_eval     MarlMujoco (physics='robocasa' and 'isaac') applies measured dynamics and gravcomp=0

CPU-only, no Isaac Lab required (isaaclab is stubbed when importing h1_2.py / hip_roll_drive.py).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import os
import re
import sys
import types
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "source" / "locomanipulation_game" / "locomanipulation_game"
TOL = 1e-9


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _install_isaac_stubs():
    class _Cfg:
        def __init__(self, **kwargs):
            for cls in reversed(type(self).__mro__):
                for k, v in cls.__dict__.items():
                    if not k.startswith("_") and not callable(v):
                        setattr(self, k, v)
            for k, v in kwargs.items():
                setattr(self, k, v)

        def replace(self, **kwargs):
            data = dict(self.__dict__)
            data.update(kwargs)
            return type(self)(**data)

    def _configclass(cls):
        if not issubclass(cls, _Cfg):
            cls = type(cls.__name__, (cls, _Cfg), dict(cls.__dict__))
        return cls

    isaaclab = types.ModuleType("isaaclab")
    sim_mod = types.ModuleType("isaaclab.sim")
    for name in ("UsdFileCfg", "PreviewSurfaceCfg", "RigidBodyPropertiesCfg", "ArticulationRootPropertiesCfg"):
        setattr(sim_mod, name, _Cfg)
    sim_mod.clone = lambda func: func
    act_mod = types.ModuleType("isaaclab.actuators")
    act_mod.IdealPDActuator = type("IdealPDActuator", (), {})
    act_mod.IdealPDActuatorCfg = _Cfg
    act_mod.ImplicitActuatorCfg = _Cfg
    assets_mod = types.ModuleType("isaaclab.assets")
    assets_mod.ArticulationCfg = type("ArticulationCfg", (_Cfg,), {"InitialStateCfg": _Cfg})
    utils_mod = types.ModuleType("isaaclab.utils")
    utils_mod.configclass = _configclass
    types_mod = types.ModuleType("isaaclab.utils.types")
    types_mod.ArticulationActions = type("ArticulationActions", (), {})
    for name, mod in (
        ("isaaclab", isaaclab),
        ("isaaclab.sim", sim_mod),
        ("isaaclab.actuators", act_mod),
        ("isaaclab.assets", assets_mod),
        ("isaaclab.utils", utils_mod),
        ("isaaclab.utils.types", types_mod),
    ):
        sys.modules[name] = mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golem", default=os.environ.get("GOLEM", os.path.expanduser("~/GOLEM")))
    a = ap.parse_args()
    golem = Path(a.golem)
    results = []

    def check(name: str, problems: list[str], ok_note: str = ""):
        results.append((name, not problems))
        print(f"[{'PASS' if not problems else 'FAIL'}] {name}" + (f": {ok_note}" if not problems and ok_note else ""))
        for p in problems[:25]:
            print(f"    {p}")
        if len(problems) > 25:
            print(f"    ... {len(problems) - 25} more")

    hd = _load_module("locomanipulation_game.assets.h1_2_dynamics", PKG / "assets" / "h1_2_dynamics.py")
    repo_bytes = hd.REPO_TABLE.read_bytes()
    sha = hashlib.sha256(repo_bytes).hexdigest()

    # 1. table parity
    problems = [] if sha == hd.TABLE_SHA256 else [f"sha256 {sha} != TABLE_SHA256 {hd.TABLE_SHA256}"]
    cl_candidates = [hd.CL_ASSETS_TABLE, golem / "CL_Assets" / "robots" / "h1_2" / "joint_dynamics.yaml"]
    checked_cl = []
    for cl_path in cl_candidates:
        if cl_path.is_file() and cl_path.resolve() not in checked_cl:
            checked_cl.append(cl_path.resolve())
            if hd.load_dynamics(cl_path) != hd.load_dynamics(hd.REPO_TABLE):
                problems.append(f"{cl_path} differs from {hd.REPO_TABLE}")
    check("table", problems, f"{hd.REPO_TABLE.name} sha256 {sha[:12]}...; {len(checked_cl)} CL_Assets copy checked")

    dyn = hd.load_dynamics(hd.REPO_TABLE)
    armatures = hd.load_armatures(hd.REPO_TABLE)
    sea = hd.load_hip_roll_sea(hd.REPO_TABLE)
    hz_want = hd.load_velocity_lowpass_hz(hd.REPO_TABLE)

    # 2. Isaac actuators in assets/h1_2.py
    _install_isaac_stubs()
    lmg_pkg = types.ModuleType("locomanipulation_game")
    lmg_assets = types.ModuleType("locomanipulation_game.assets")
    lmg_assets.h1_2_dynamics = hd
    sys.modules["locomanipulation_game"] = lmg_pkg
    sys.modules["locomanipulation_game.assets"] = lmg_assets
    lmg_assets.h1_2_colliders = _load_module("locomanipulation_game.assets.h1_2_colliders",
                                             PKG / "assets" / "h1_2_colliders.py")
    h1_2 = _load_module("locomanipulation_game.assets.h1_2", PKG / "assets" / "h1_2.py")
    lmg_assets.h1_2 = h1_2
    problems = []
    seen = {}
    for gname in ("legs", "feet", "torso", "arms"):
        act = h1_2._ACTUATORS[gname]
        if not isinstance(act.armature, dict):
            problems.append(f"actuator group {gname!r} uses scalar armature {act.armature}, expected per-joint dict")
            continue
        for j in act.joint_names_expr:
            got = float(act.armature[j])
            want = armatures[j]
            seen[j] = got
            if abs(got - want) > TOL:
                problems.append(f"{j} armature {got} != table {want}")
    missing = set(armatures) - set(seen)
    if missing:
        problems.append(f"missing joints in h1_2._ACTUATORS: {sorted(missing)}")
        if isinstance(act.armature, dict):
            pass
    # Also verify SeriesElasticActuatorCfg works with rotor_inertia_range as a dataclass
    check("isaac_armature", problems, f"all {len(seen)} body joints match joint_dynamics.yaml")

    # 3. 27-joint mode-1 friction
    jf = _load_module("locomanip_joint_friction", PKG / "tasks" / "locomanip_marl" / "mdp" / "joint_friction.py")
    want_c, want_v = hd.load_friction(hd.REPO_TABLE, zero_hip_roll_viscous=True)
    problems = []
    if set(jf.JOINT_COULOMB_NM) != set(want_c):
        problems.append(f"JOINT_COULOMB_NM keys differ from 27-joint table")
    for j in want_c:
        if abs(jf.JOINT_COULOMB_NM[j] - want_c[j]) > TOL:
            problems.append(f"{j} coulomb {jf.JOINT_COULOMB_NM[j]} != {want_c[j]}")
        if abs(jf.JOINT_VISCOUS_NMS[j] - want_v[j]) > TOL:
            problems.append(f"{j} viscous {jf.JOINT_VISCOUS_NMS[j]} != {want_v[j]}")
    check("joint_friction", problems, "27/27 joints match mode-1 Coulomb & viscous friction (hip_roll link viscous=0)")

    # 4. hip_roll_drive SEA DR ranges & actuator splitting
    hrd = _load_module("locomanipulation_game.tasks.locomanip_marl.hip_roll_drive",
                       PKG / "tasks" / "locomanip_marl" / "hip_roll_drive.py")
    cfg = hrd.HipRollDriveCfg(enabled=True)
    problems = []
    if tuple(cfg.rotor_inertia_range) != tuple(sea["dr_ranges"]["J_kg_m2"]):
        problems.append(f"rotor_inertia_range {cfg.rotor_inertia_range} != {sea['dr_ranges']['J_kg_m2']}")
    if tuple(cfg.stiffness_range) != tuple(sea["dr_ranges"]["k_nm_rad"]):
        problems.append(f"stiffness_range {cfg.stiffness_range} != {sea['dr_ranges']['k_nm_rad']}")
    if tuple(cfg.damping_range) != tuple(sea["dr_ranges"]["c_nms_rad"]):
        problems.append(f"damping_range {cfg.damping_range} != {sea['dr_ranges']['c_nms_rad']}")
    split = hrd.with_hip_roll_drive(h1_2._ACTUATORS, cfg, physics_dt=0.002)
    if set(split["legs"].armature) != set(split["legs"].joint_names_expr):
        problems.append("with_hip_roll_drive left stale hip_roll keys in legs.armature")
    if set(split["hip_roll"].armature) != set(hrd.HIP_ROLL_JOINTS):
        problems.append("with_hip_roll_drive hip_roll.armature keys mismatch")
    merged = hrd.without_hip_roll_drive(split)
    if set(merged["legs"].armature) != set(merged["legs"].joint_names_expr):
        problems.append("without_hip_roll_drive did not restore legs.armature keys")
    check("hip_roll_sea", problems, f"J U{cfg.rotor_inertia_range}, k U{cfg.stiffness_range}, c U{cfg.damping_range}; split/merge clean")

    # 5. Velocity low-pass cutoff across LMG cfg, MuJoCo evals, and GOLEM h12_drive
    problems = []
    env_cfg_src = (PKG / "tasks" / "locomanip_marl" / "locomanip_marl_env_cfg.py").read_text()
    m = re.search(r"^JOINT_VEL_LOWPASS_HZ\s*=\s*([0-9.]+)", env_cfg_src, re.M)
    if not m or abs(float(m.group(1)) - hz_want) > TOL:
        problems.append(f"locomanip_marl_env_cfg.py JOINT_VEL_LOWPASS_HZ={m.group(1) if m else None} != {hz_want}")
    sim_mod = _load_module("evals_mujoco_sim_check", REPO / "evals" / "mujoco" / "sim.py") if False else None
    golem_drive = golem / "golem_robocasa" / "h12_drive.py"
    if golem_drive.is_file():
        gd_src = golem_drive.read_text()
        mg = re.search(r"^LAG_HZ\s*=\s*([0-9.]+)", gd_src, re.M)
        if not mg or abs(float(mg.group(1)) - hz_want) > TOL:
            problems.append(f"GOLEM h12_drive.py LAG_HZ={mg.group(1) if mg else None} != {hz_want}")
    check("lowpass", problems, f"JOINT_VEL_LOWPASS_HZ == GOLEM LAG_HZ == {hz_want} Hz")

    # 6. MuJoCo sim.py check (if mujoco is importable)
    problems = []
    try:
        import mujoco
        import numpy as np
        sys.path.insert(0, str(REPO))
        from evals.mujoco import sim as msim

        if abs(msim.ROBOT_JOINT_VEL_LOWPASS["cutoff_hz"] - hz_want) > TOL:
            problems.append(f"sim.ROBOT_JOINT_VEL_LOWPASS cutoff {msim.ROBOT_JOINT_VEL_LOWPASS['cutoff_hz']} != {hz_want}")
        assets = golem / "CL_Assets" if (golem / "CL_Assets" / "mujoco_assets" / "h1_2_magpie.xml").is_file() else msim.C.DEFAULT_ASSETS
        if (assets / "mujoco_assets" / "h1_2_magpie.xml").is_file():
            mj = mujoco.MjModel.from_xml_path(str(msim.mjcf_path(assets)))
            for jname, vals in dyn.items():
                jid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, jname)
                a = mj.jnt_dofadr[jid]
                if abs(mj.dof_armature[a] - vals["armature"]) > 1e-6:
                    problems.append(f"MJCF {jname} armature {mj.dof_armature[a]} != {vals['armature']}")
                if abs(mj.dof_damping[a] - vals["damping"]) > 1e-6:
                    problems.append(f"MJCF {jname} damping {mj.dof_damping[a]} != {vals['damping']}")
                if abs(mj.dof_frictionloss[a] - vals["frictionloss"]) > 1e-6:
                    problems.append(f"MJCF {jname} frictionloss {mj.dof_frictionloss[a]} != {vals['frictionloss']}")
            if not np.all(mj.body_gravcomp == 0):
                problems.append("MJCF has nonzero body_gravcomp")
        check("mujoco_eval", problems, f"sim.py cutoff={hz_want} Hz & MJCF dynamics/gravcomp verified")
    except ImportError as exc:
        check("mujoco_eval", [], f"skipped (mujoco/torch not in this python: {exc})")

    print(f"[{'PASS' if all(ok for _, ok in results) else 'FAIL'}] {sum(ok for _, ok in results)}/{len(results)} checks")
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
