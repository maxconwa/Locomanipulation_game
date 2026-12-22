"""The H1-2 MJCF with a named collider set, for what CL_Assets' h1_2_magpie.xml cannot show: its torso (with the head),
knees and upper arms have no collider. Needs mujoco and numpy only.

    "mjcf"        the MJCF as it is: the scorecards and the deploy gate
    "isaac"       the 26 links' colliders training has (colliders_isaac.json, extract_colliders.py), and no others
    "isaac+palm"  those, and each hand's palm, which training does not have: the MJCF's wrist_yaw_link slice and a box
                  over the gripper's mount and base plates (PALM_BOX, LMG 4090's SuperMimic)

The loader and the "isaac" set are the MuJoCo port's (feat/mjwarp-jax 02c80b6). On 4096 random arm poses its contacts
agreed with PhysX's in 99.2% of them; contact forces do not compare. MuJoCo leaves out a link and its parent, as PhysX
does for links that share a joint.
"""

import functools
import json
from pathlib import Path

import mujoco
import numpy as np

from evals.mujoco import common as C

COLLIDERS = ("mjcf", "isaac", "isaac+palm")
# the USD's names for the links the MJCF names differently
MJCF_NAME = {"lg_left_finger": "leftg_left_finger_combined", "lg_right_finger": "leftg_right_finger_combined",
             "rg_left_finger": "left_finger_combined", "rg_right_finger": "right_finger_combined"}
PALM_BOX = {"pos": (0.124, 0.0, 0.004), "size": (0.045, 0.070, 0.022)}  # m, wrist_yaw_link frame; half sizes


@functools.cache
def isaac_colliders() -> dict:
    return json.loads((Path(__file__).with_name("colliders_isaac.json")).read_text())


def mjcf_name(link: str) -> str:
    return MJCF_NAME.get(link, link)


def subtree(body) -> list:
    return [body] + [b for child in body.bodies for b in subtree(child)]


def spec(colliders: str = "isaac", keep_feet: bool = False, assets: Path = C.DEFAULT_ASSETS) -> mujoco.MjSpec:
    """The MJCF's MjSpec with one of COLLIDERS; the added geoms are named col_<link>, massless, in group 3. keep_feet:
    the feet keep the MJCF's own geoms, so the ground contact is the scorecards'."""
    if colliders not in COLLIDERS:
        raise ValueError(f"colliders {colliders!r}: one of {COLLIDERS}")
    s = mujoco.MjSpec.from_file(str(assets / "mujoco_assets" / "h1_2_magpie.xml"))
    if colliders == "mjcf":
        return s
    palm = colliders == "isaac+palm"
    for g in s.geoms:
        body = g.parent.name
        kept = body == "world" or (keep_feet and "ankle_roll" in body) or (palm and "wrist_yaw" in body)
        if not kept:
            g.contype = g.conaffinity = 0
    for pair in list(s.excludes):  # the MJCF leaves out torso - shoulder roll; the USD filters no pair
        s.delete(pair)
    for link, shapes in isaac_colliders()["colliders"].items():
        if keep_feet and "ankle_roll" in link:
            continue
        body = s.body(mjcf_name(link))
        for i, c in enumerate(shapes):
            name = f"col_{link}" + (f"_{i}" if i else "")
            kw = dict(name=name, contype=1, conaffinity=1, mass=0.0, group=3)
            if c["type"] == "cylinder":
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=c["fromto"], size=[c["radius"], 0, 0], **kw)
            else:
                s.add_mesh(name=name, uservert=np.asarray(c["vertices"]).ravel())
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, **kw)
    if palm:
        for side in ("left", "right"):
            hand = s.body(f"{side}_wrist_yaw_link")
            hand.add_geom(name=f"col_{side}_palm", type=mujoco.mjtGeom.mjGEOM_BOX, pos=PALM_BOX["pos"],
                          size=PALM_BOX["size"], contype=1, conaffinity=1, mass=0.0, group=3)
            for finger in subtree(hand)[1:]:  # the palm never against its own fingers
                s.add_exclude(bodyname1=hand.name, bodyname2=finger.name)
    return s


def model(colliders: str = "isaac", keep_feet: bool = False, assets: Path = C.DEFAULT_ASSETS) -> mujoco.MjModel:
    return spec(colliders, keep_feet, assets).compile()


def self_contacts(m: mujoco.MjModel, d: mujoco.MjData) -> dict[tuple[str, str], float]:
    """Link pairs in contact, without the world, and their deepest penetration (m)."""
    out = {}
    for c in d.contact:
        a, b = sorted(m.body(m.geom_bodyid[g]).name for g in c.geom)
        if "world" not in (a, b) and a != b:
            out[a, b] = max(out.get((a, b), 0.0), -float(c.dist))
    return out
