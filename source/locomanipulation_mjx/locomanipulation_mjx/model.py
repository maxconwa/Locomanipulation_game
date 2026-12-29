"""The H1-2 as a MuJoCo model for training: CL_Assets' MJCF with one of these collider sets.

    "full"   every link collides, as in Isaac's training since 2026-12-22: the USD's own shapes and the ones main adds, with
             main's excluded pairs (assets/h1_2_colliders.py)
    "isaac"  main's "old": the USD's own shapes, 26 links (data/colliders_isaac.json, scripts/extract_colliders.py)
    "mjcf"   the MJCF's own: feet, pelvis sphere, left hip pitch, wrists and grippers only

MuJoCo leaves out pairs of a link and its parent, as PhysX does for links that share a joint."""
import functools
import json

import mujoco
import numpy as np

from .config import DATA
from .shared import CL_ASSETS, REPO, asset, literal

MJCF = CL_ASSETS / "mujoco_assets" / "h1_2_magpie.xml"
COLLIDERS = ("full", "isaac", "mjcf")
OF_CFG = {"full": "full", "old": "isaac"}  # main's env cfg colliders -> the set here
URDF = CL_ASSETS / "ros_assets" / "h1_2_magpie.urdf"  # the USD Isaac trains with was converted from it
SOLES = ("mesh", "points", "block")  # what the floor meets under the feet; block: main's flat foot, for the other links too
GRIPPERS = ("mjcf", "isaac")  # whose masses the grippers have: the MJCF's (its meshes at 1000 kg/m^3, visual and collision both) or the URDF's, as the USD
# the USD's names for the links the MJCF names differently
MJCF_NAME = {"lg_left_finger": "leftg_left_finger_combined", "lg_right_finger": "leftg_right_finger_combined",
             "rg_left_finger": "left_finger_combined", "rg_right_finger": "right_finger_combined"}


@functools.cache
def isaac_colliders() -> dict:
    return json.loads((DATA / "colliders_isaac.json").read_text())


def mjcf_name(link: str) -> str:
    return MJCF_NAME.get(link, link)


def _original(s: mujoco.MjSpec) -> mujoco.MjSpec:
    """The MJCF's colliders as before CL_Assets c2f4475 put GOLEM's on it (evals/mujoco/colliders.py, which refuses any other change)."""
    import sys
    if str(REPO) not in sys.path:
        sys.path.append(str(REPO))
    from evals.mujoco import colliders
    return colliders._original(s)


def spec(colliders: str = "full") -> mujoco.MjSpec:
    if colliders not in COLLIDERS:
        raise ValueError(f"colliders {colliders!r}: one of {COLLIDERS}")
    s = _original(mujoco.MjSpec.from_file(str(MJCF)))
    if colliders == "mjcf":
        return s
    for g in s.geoms:
        if g.parent.name != "world":
            g.contype = g.conaffinity = 0
    for pair in list(s.excludes):  # the MJCF leaves out torso - shoulder roll; the USD filters no pair
        s.delete(pair)
    usd, more = isaac_colliders()["colliders"], asset("h1_2_colliders")
    added, replaced, excluded = (more.ADDED, more.REPLACED, more.EXCLUDED) if colliders == "full" else ({}, (), {})
    for link in dict.fromkeys([*usd, *added]):
        body, shapes = s.body(mjcf_name(link)), [*([] if link in replaced else usd.get(link, [])), *added.get(link, [])]
        for i, c in enumerate(shapes):
            name = f"col_{link}" + (f"_{i}" if i else "")
            # massless (the links keep their inertials), group 3: hidden by default
            kw = dict(name=name, contype=1, conaffinity=1, mass=0.0, group=3)
            if c["type"] == "cylinder":  # Isaac has the added ones as 16-sided prisms inside them, at most 1.3 mm thinner
                ends = c.get("fromto")
                if ends is None:
                    half = np.eye(3)["XYZ".index(c["axis"])] * c["length"] / 2
                    ends = [*(np.array(c["center"]) - half), *(np.array(c["center"]) + half)]
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=ends, size=[c["radius"], 0, 0], **kw)
            elif c["type"] == "box":
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=c["center"], size=c["half_sizes"], **kw)
            else:
                s.add_mesh(name=name, uservert=np.asarray(c["vertices"]).ravel())
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **kw)
    for a, b in excluded:
        s.add_exclude(bodyname1=mjcf_name(a), bodyname2=mjcf_name(b))
    return s


def self_contacts(m: mujoco.MjModel, d: mujoco.MjData) -> dict[tuple[str, str], float]:
    """Link pairs in contact, without the world, and their deepest penetration (m)."""
    out = {}
    for c in d.contact:
        a, b = (m.body(m.geom_bodyid[g]).name for g in c.geom)
        if "world" not in (a, b):
            out[tuple(sorted((a, b)))] = max(out.get(tuple(sorted((a, b))), 0.0), -float(c.dist))
    return out


SOLE = [(0.1316, 0.038, -0.045), (0.1316, -0.038, -0.045), (-0.0759, 0.038, -0.045), (-0.0759, -0.038, -0.045),
        (0.1708, 0.022, -0.0443), (0.1708, -0.022, -0.0443)]  # the foot collider's lowest corners and its toe, ankle_roll frame


def sole_block():
    """main's flat foot (lab/usd.py block_feet): the sole's outline in the ankle_roll frame, and its bottom's height."""
    outline = literal("../../lab/usd", "OUTLINE")
    return outline, literal("../../lab/usd", "SOLE")[0][2]


def block_feet(s: mujoco.MjSpec):
    """main's feet="block": a flat block of the sole's outline, 3 cm high, in place of each foot's mesh."""
    outline, z = sole_block()
    for side in ("left", "right"):
        foot = next(g for g in s.geoms if g.name == f"col_{side}_ankle_roll_link")
        mesh = s.add_mesh(name=f"block_{side}", uservert=np.array([(x, y, h) for h in (z, z + 0.03) for x, y in outline]).ravel())
        foot.meshname = mesh.name


def points_under_soles(s: mujoco.MjSpec, radius: float = 0.005, sole=SOLE):
    """The floor meets six small spheres on each sole, not the foot's mesh: MuJoCo Warp's plane-mesh contact keeps only the
    vertices within 1 mm of the deepest, so a sole tilted 0.3 deg loses its far edge. The mesh still meets the other links."""
    for g in s.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.contype = g.conaffinity = 5
        elif g.contype:
            foot = g.parent.name.endswith("ankle_roll_link")
            g.contype, g.conaffinity = (2, 2) if foot else (1, 3)
    for side in ("left", "right"):
        for i, (x, y, z) in enumerate(sole):
            s.body(f"{side}_ankle_roll_link").add_geom(name=f"sole_{side}_{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0],
                                                       pos=[x, y, z + radius], contype=4, conaffinity=0, mass=0.0, group=3, priority=1)


def isaac_grippers(s: mujoco.MjSpec):
    """The grippers' 18 links with the inertials Isaac trains with: the URDF's, 0.05 kg at each link's origin, 0.45 kg a hand
    against the MJCF's 0.506. The arms' gravity feed-forward (kinematics.Arms) is made for the URDF's too."""
    import xml.etree.ElementTree as ET
    for link in ET.parse(URDF).getroot().findall("link"):
        side, _, part = link.get("name").partition("_")
        if side not in ("lg", "rg"):
            continue
        mounts = {"lg_mount": "gripper_attachment_L", "rg_mount": "gripper_attachment"}
        name = mounts.get(link.get("name")) or MJCF_NAME.get(link.get("name")) or ("leftg_" if side == "lg" else "") + part
        i, b = link.find("inertial"), s.body(name)
        o, I = i.find("origin"), {k: float(v) for k, v in i.find("inertia").attrib.items()}
        assert not any(I[k] for k in ("ixy", "ixz", "iyz")) and not any(float(v) for v in o.get("rpy", "0 0 0").split()), name
        b.explicitinertial, b.mass, b.ipos, b.iquat = True, float(i.find("mass").get("value")), [float(v) for v in o.get("xyz").split()], [1, 0, 0, 0]
        b.inertia = [I["ixx"], I["iyy"], I["izz"]]


def training_spec(cfg: dict, colliders: str | None = None, soles: str = "mesh", grippers: str = "mjcf") -> mujoco.MjSpec:
    """spec() as the training plant: the free pelvis and 27 joints (the gripper hinges locked open, as Isaac's stiff drives
    hold them), measured stops, nominal armatures, one torque motor per joint, a floor, implicit joint damping."""
    from .actuation import nominal
    if grippers not in GRIPPERS:
        raise ValueError(f"grippers {grippers!r}: one of {GRIPPERS}")
    s = spec(colliders or OF_CFG[cfg["colliders"]])
    if grippers == "isaac":
        isaac_grippers(s)
    for seq in (s.actuators, s.sensors, s.equalities):
        for x in list(seq):
            s.delete(x)
    for j in list(s.joints):
        if "hinge" in j.name:
            s.delete(j)
    joints = [j for j in s.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
    for j in s.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            j.armature = 0.0  # the MJCF's default 0.1 sits on the pelvis too, 0.1 kg m^2 PhysX doesn't have: it slowed the torso and hip yaws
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
    if soles not in SOLES:
        raise ValueError(f"unknown soles {soles!r}: one of {SOLES}")
    if soles == "points":
        points_under_soles(s)
    if soles == "block":  # a flat block touches a flat floor with its corners only, so the points are the block, at any tilt
        block_feet(s)
        outline, z = sole_block()
        points_under_soles(s, sole=[(x, y, z) for x, y in outline])
    s.option.timestep = cfg["sim"]["dt"]
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return s
