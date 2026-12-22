"""The H1-2 as a MuJoCo model for training: CL_Assets' MJCF with one of these collider sets.

    "isaac"  the 26 links' colliders Isaac trains with (data/colliders_isaac.json, scripts/extract_colliders.py)
    "mjcf"   the MJCF's own: feet, pelvis sphere, left hip pitch, wrists and grippers only

MuJoCo leaves out pairs of a link and its parent, as PhysX does for links that share a joint."""
import functools
import json

import mujoco
import numpy as np

from .config import DATA
from .shared import CL_ASSETS

MJCF = CL_ASSETS / "mujoco_assets" / "h1_2_magpie.xml"
COLLIDERS = ("isaac", "mjcf")
# the USD's names for the links the MJCF names differently
MJCF_NAME = {"lg_left_finger": "leftg_left_finger_combined", "lg_right_finger": "leftg_right_finger_combined",
             "rg_left_finger": "left_finger_combined", "rg_right_finger": "right_finger_combined"}


@functools.cache
def isaac_colliders() -> dict:
    return json.loads((DATA / "colliders_isaac.json").read_text())


def mjcf_name(link: str) -> str:
    return MJCF_NAME.get(link, link)


def spec(colliders: str = "isaac") -> mujoco.MjSpec:
    if colliders not in COLLIDERS:
        raise ValueError(f"colliders {colliders!r}: one of {COLLIDERS}")
    s = mujoco.MjSpec.from_file(str(MJCF))
    if colliders == "mjcf":
        return s
    for g in s.geoms:
        if g.parent.name != "world":
            g.contype = g.conaffinity = 0
    for pair in list(s.excludes):  # the MJCF leaves out torso - shoulder roll; the USD filters no pair
        s.delete(pair)
    for link, shapes in isaac_colliders()["colliders"].items():
        body = s.body(mjcf_name(link))
        for i, c in enumerate(shapes):
            name = f"col_{link}" + (f"_{i}" if i else "")
            # massless (the links keep their inertials), group 3: hidden by default
            kw = dict(name=name, contype=1, conaffinity=1, mass=0.0, group=3)
            if c["type"] == "cylinder":
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=c["fromto"], size=[c["radius"], 0, 0], **kw)
            else:
                s.add_mesh(name=name, uservert=np.asarray(c["vertices"]).ravel())
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **kw)
    return s


def self_contacts(m: mujoco.MjModel, d: mujoco.MjData) -> dict[tuple[str, str], float]:
    """Link pairs in contact, without the world, and their deepest penetration (m)."""
    out = {}
    for c in d.contact:
        a, b = (m.body(m.geom_bodyid[g]).name for g in c.geom)
        if "world" not in (a, b):
            out[tuple(sorted((a, b)))] = max(out.get(tuple(sorted((a, b))), 0.0), -float(c.dist))
    return out


def training_spec(cfg: dict, colliders: str = "isaac") -> mujoco.MjSpec:
    """spec() as the training plant: the free pelvis and 27 joints (the gripper hinges locked open, as Isaac's stiff drives
    hold them), measured stops, nominal armatures, one torque motor per joint, a floor, implicit joint damping."""
    from .actuation import nominal
    from .shared import asset
    s = spec(colliders)
    for seq in (s.actuators, s.sensors, s.equalities):
        for x in list(seq):
            s.delete(x)
    for j in list(s.joints):
        if "hinge" in j.name:
            s.delete(j)
    joints = [j for j in s.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
    names, stops = [j.name for j in joints], asset("h1_2_limits").load_stops()
    motors = nominal(cfg, names)
    for j, a in zip(joints, motors["armature"]):
        j.range, j.limited, j.armature = stops[j.name], 1, a
        act = s.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        i = names.index(j.name)
        if motors["implicit"][i]:  # its ctrl is the position target, its damping integrated implicitly (Isaac's drive)
            act.gainprm[0], act.biastype = motors["kp"][i], mujoco.mjtBias.mjBIAS_AFFINE
            act.biasprm[1], act.biasprm[2] = -motors["kp"][i], -motors["kd"][i]
            act.forcelimited, act.forcerange = 1, [-motors["effort"][i], motors["effort"][i]]
    for g in s.geoms:
        if g.contype and g.parent.name != "world":
            g.priority = 1  # the robot's friction, not the floor's (Isaac multiplies by the floor's 1.0)
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in s.geoms):
        s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    s.option.timestep = cfg["sim"]["dt"]
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return s
