"""CPU checks (no simulator) of the robot's colliders: "full" by default, an old run and old results as they were, the shapes
and excluded pairs on the USD (needs pxr: Isaac Sim's omni.usd.libs on PYTHONPATH) and in MuJoCo (needs mujoco); a check
whose package is missing is skipped.

    python -m pytest evals/common/test_colliders.py -q
"""

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

from evals.common import conditions as C

PKG = Path(__file__).resolve().parents[2] / "source/locomanipulation_game/locomanipulation_game"
TASK = PKG / "tasks/locomanip_marl"


def _module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = _module(TASK / "run_files.py")
HC = _module(PKG / "assets/h1_2_colliders.py")


def _names() -> dict:
    """assets/h1_2.py's name lists, without Isaac Lab."""
    keep = [n for n in ast.parse((PKG / "assets/h1_2.py").read_text()).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "").endswith(("_NAMES", "_NAME"))]
    ns = {}
    exec(compile(ast.Module(keep, []), "h1_2", "exec"), ns)
    return ns


def _run(tmp_path, text):
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / "env.yaml").write_text(text)
    return str(tmp_path)


def _cfg():
    cfg = types.SimpleNamespace(colliders="full", synced=[])
    cfg.sync_derived = lambda: cfg.synced.append(cfg.colliders)
    return cfg


@pytest.mark.parametrize("text, colliders", [("decimation: 1\n", "old"), ("colliders: full\n", "full"),
                                             ("colliders: old\n", "old")])
def test_a_run_is_rebuilt_with_its_own(tmp_path, monkeypatch, text, colliders):
    monkeypatch.setattr(sys, "argv", ["eval"])
    cfg = _cfg()
    R.run_colliders(cfg, _run(tmp_path, text))
    assert cfg.colliders == colliders and cfg.synced == [colliders]


def test_the_command_line_stays(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval", "env.colliders=full"])
    cfg = _cfg()
    R.run_colliders(cfg, _run(tmp_path, "decimation: 1\n"))
    assert cfg.colliders == "full"


def test_full_by_default_and_every_rebuild_reads_the_run():
    assert '    colliders: str = "full"\n' in (TASK / "locomanip_marl_env_cfg.py").read_text()
    assert "run_colliders(env_cfg, run_dir)" in (TASK / "run_files.py").read_text().split("def evaluation_cfgs")[1]


def test_old_results_keep_their_hash_and_file():
    old = dict(num_envs=125, seed=7)
    assert C.conditions_hash({**old, **C.colliders_condition("old")}) == C.conditions_hash(old)
    assert C.conditions_hash({**old, **C.colliders_condition("full")}) != C.conditions_hash(old)
    assert (C.colliders_suffix("old"), C.colliders_suffix("full")) == ("", "_full")


def test_every_link_is_a_priced_self_contact_and_none_is_a_fall():
    n = _names()
    links = n["COLLISION_LINK_NAMES"]
    assert set(links) == set(n["ALL_LINKS_NAMES"]) and set(HC.ADDED) <= set(links)
    # the fall check takes off what the pelvis's sensor sees: the first link's, filtered against all that follow
    assert links[0] == n["PELVIS_LINK_NAME"]
    assert {x for pair in HC.EXCLUDED for x in pair} <= set(links)


def test_the_shapes_on_the_usd():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(PKG.parents[2] / "third_party/CL_Assets/isaac_assets/robots/h1_2_magpie/h1_2_magpie.usd"))
    root = stage.GetDefaultPrim()

    def masses():
        out = {}
        for p in stage.Traverse():
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                m = UsdPhysics.MassAPI(p)
                out[p.GetName()] = (m.GetMassAttr().Get(), m.GetCenterOfMassAttr().Get(), m.GetDiagonalInertiaAttr().Get(),
                                    m.GetPrincipalAxesAttr().Get())
        return out

    before = masses()
    HC.add_colliders(root)
    assert masses() == before
    assert all(not root.GetChild(link).GetChild("collisions").IsActive() for link in HC.REPLACED)
    boxes = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.guide])
    for link, shapes in HC.ADDED.items():
        assert before[link][0] > 0 and min(before[link][2]) > 0  # explicit: PhysX derives nothing from the new shapes
        body = root.GetChild(link)
        for i, c in enumerate(shapes):
            prim = body.GetChild(f"added_collider_{i}")
            assert prim.HasAPI(UsdPhysics.CollisionAPI)
            half = c["half_sizes"] if c["type"] == "box" else [
                c["length"] / 2 if a == c["axis"] else c["radius"] for a in "XYZ"]
            r = boxes.ComputeRelativeBound(prim, body).ComputeAlignedRange()
            assert list(r.GetMin()) == pytest.approx([x - h for x, h in zip(c["center"], half)], abs=1e-6), (link, i)
            assert list(r.GetMax()) == pytest.approx([x + h for x, h in zip(c["center"], half)], abs=1e-6), (link, i)
    pairs = {(p.GetName(), t.name) for p in root.GetChildren() if p.HasAPI(UsdPhysics.FilteredPairsAPI)
             for t in UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets()}
    assert pairs == set(HC.EXCLUDED)


def test_the_shapes_in_mujoco():
    mujoco = pytest.importorskip("mujoco")
    np = pytest.importorskip("numpy")
    from evals.mujoco import colliders as K

    old, full = K.robot_spec(colliders="old").compile(), K.robot_spec(colliders="full").compile()
    for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
        np.testing.assert_allclose(getattr(full, field), getattr(old, field), atol=1e-12)

    def colliding(m, foot):
        return {m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)
                if m.geom_contype[g] and ("ankle_roll" in m.body(m.geom_bodyid[g]).name) == foot}

    links = {K.mjcf_name(x) for x in _names()["COLLISION_LINK_NAMES"]}
    assert colliding(full, False) == {x for x in links if "ankle_roll" not in x} | {"world"}
    assert colliding(full, True) == colliding(old, True) == {x for x in links if "ankle_roll" in x}

    def contacts(joints):
        d = mujoco.MjData(full)
        d.qpos[2] = 2.0
        for name, q in joints.items():
            d.qpos[full.joint(name).qposadr[0]] = q
        mujoco.mj_forward(full, d)
        return K.self_contacts(full, d)

    stance = {f"{s}_{j}_joint": q for s in ("left", "right")
              for j, q in (("hip_pitch", -0.375), ("knee", 0.697), ("ankle_pitch", -0.322))}
    assert contacts({}) == contacts(stance) == {}
    hand_on_thigh = {"left_shoulder_pitch_joint": 0.0, "left_shoulder_roll_joint": -0.15, "left_elbow_joint": 1.5}
    assert contacts({**stance, "left_shoulder_yaw_joint": -1.2, **hand_on_thigh}) != {}


def test_the_mjcf_with_golems_colliders():
    """An MJCF changed as CL_Assets c2f4475 changed it gives the same two models; any other colliders are refused."""
    mujoco = pytest.importorskip("mujoco")
    from evals.mujoco import colliders as K

    path = str(K.C.DEFAULT_ASSETS / "mujoco_assets" / "h1_2_magpie.xml")
    s = mujoco.MjSpec.from_file(path)
    for g in [g for g in s.geoms if g.contype and g.parent.name in ("pelvis", "left_hip_pitch_link")]:
        s.delete(g)
    s.body("left_hip_yaw_link").add_geom(name="col_left_hip_yaw_link_9", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                         size=[0.05, 0.04, 0], contype=1, conaffinity=1, mass=0.0)
    s.add_exclude(bodyname1="left_hip_yaw_link", bodyname2="right_hip_yaw_link")
    assert K.signature(s) != K.MJCF_SIGNATURE
    K._original(s)
    assert K.signature(s) == K.MJCF_SIGNATURE
    assert [(e.bodyname1, e.bodyname2) for e in s.excludes] == K.MJCF_EXCLUDED
    s.body("torso_link").add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0, 0])
    with pytest.raises(ValueError, match="CL_Assets"):
        K._original(s)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
