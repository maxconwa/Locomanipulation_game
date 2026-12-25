"""The robot's colliders in the MuJoCo evals.

    "full"  every link collides, with the shapes training has: the USD's own (colliders_isaac.json, read from
            h1_2_magpie.usd by locomanipulation_mjx/scripts/extract_colliders.py) and the added ones (assets/h1_2_colliders.py). The
            feet keep the MJCF's, so the ground contact is as before
    "old"   the MJCF's own: the feet, a sphere in the pelvis, the left hip pitch, the wrists and the grippers (the evals from
            before 2026-12-22)

Both are the same whichever CL_Assets is loaded: _original undoes what its c2f4475 changed in the MJCF (GOLEM's shapes for
every link, col_*, in place of the pelvis's sphere and the left hip pitch's mesh), and any other colliders are refused.

As PhysX, MuJoCo skips the pairs a joint links; "full" also skips h1_2_colliders.EXCLUDED, instead of
the MJCF's own exclusions. The evals' --colliders sets the process's choice (and its workers')."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np

from . import common as C

ENV = "LMG_EVAL_COLLIDERS"  # --colliders' value, for the workers and the evals a script starts
# the USD's names for the links the MJCF names differently
MJCF_NAME = {"lg_left_finger": "leftg_left_finger_combined", "lg_right_finger": "leftg_right_finger_combined",
             "rg_left_finger": "left_finger_combined", "rg_right_finger": "right_finger_combined"}


def _table():
    import importlib.util
    file = C.REPO.joinpath("source", "locomanipulation_game", "locomanipulation_game", "assets", "h1_2_colliders.py")
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HC = _table()


def selected() -> str:
    """The process's colliders: --colliders', "full" without one."""
    colliders = os.environ.get(ENV, "full")
    if colliders not in HC.COLLIDER_SETS:
        raise ValueError(f"colliders {colliders!r}: one of {HC.COLLIDER_SETS}")
    return colliders


class _Select(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        os.environ[ENV] = values
        setattr(namespace, self.dest, values)


def add_argument(p):
    p.add_argument("--colliders", action=_Select, choices=HC.COLLIDER_SETS, default=selected(),
                   help="full: every link collides, as in training; old: the MJCF's few shapes, for the scores from before"
                        " 2026-12-22.")


@functools.cache
def usd_colliders() -> dict:
    return json.loads(Path(__file__).with_name("colliders_isaac.json").read_text())["colliders"]


def mjcf_name(link: str) -> str:
    return MJCF_NAME.get(link, link)


# up to CL_Assets 71d1216: the MJCF's excluded pairs, and the signature of its colliding geoms
MJCF_SIGNATURE = "eb2e7665dab3a5a0"
MJCF_EXCLUDED = [("torso_link", "left_shoulder_roll_link"), ("torso_link", "right_shoulder_roll_link")]


def _original(s: mujoco.MjSpec) -> mujoco.MjSpec:
    """The MJCF with its colliders and excluded pairs as up to CL_Assets 71d1216."""
    G = mujoco.mjtGeom
    for g in [g for g in s.geoms if g.name.startswith("col_")]:
        s.delete(g)
    for mesh in [x for x in s.meshes if x.name.startswith("col_")]:
        s.delete(mesh)
    kw = dict(contype=1, conaffinity=1, rgba=[0.1, 0.1, 0.1, 1])
    pelvis, hip = s.body("pelvis"), s.body("left_hip_pitch_link")
    if not any(g.type == G.mjGEOM_SPHERE for g in pelvis.geoms):
        pelvis.add_geom(type=G.mjGEOM_SPHERE, size=[0.05, 0, 0], **kw)
    if not any(g.contype for g in hip.geoms):
        hip.add_geom(type=G.mjGEOM_MESH, meshname="left_hip_pitch_link", **kw)
    for pair in list(s.excludes):
        s.delete(pair)
    for a, b in MJCF_EXCLUDED:
        s.add_exclude(bodyname1=a, bodyname2=b)
    found = signature(s)
    if found != MJCF_SIGNATURE:
        raise ValueError(f"the MJCF's own colliders are not the ones the evals know ({found} != {MJCF_SIGNATURE}): a change in"
                         " CL_Assets that _original does not undo")
    return s


def signature(s: mujoco.MjSpec) -> str:
    """A hash of the colliding geoms (body, type, size, mesh, pose, contact settings), in the spec's order."""
    num = (lambda v: [None if np.isnan(x) else round(float(x), 9) + 0.0 for x in np.atleast_1d(v)])
    rows = [[g.parent.name, int(g.type), g.meshname, num(g.size), num(g.pos), num(g.quat), num(g.fromto), g.contype,
             g.conaffinity, g.condim, num(g.friction), num(g.solref), num(g.solimp), num(g.margin), num(g.gap)]
            for g in s.geoms if g.contype or g.conaffinity]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


def robot_spec(assets: Path = C.DEFAULT_ASSETS, colliders: str | None = None) -> mujoco.MjSpec:
    """The CL_Assets MJCF with the colliders (None: selected()). The added geoms are col_<link>_<i>, massless, group 3."""
    s = _original(mujoco.MjSpec.from_file(str(assets / "mujoco_assets" / "h1_2_magpie.xml")))
    if (colliders or selected()) == "old":
        return s
    for g in s.geoms:
        if g.parent.name != "world" and "ankle_roll" not in g.parent.name:
            g.contype = g.conaffinity = 0
    for pair in list(s.excludes):
        s.delete(pair)
    G = mujoco.mjtGeom
    for link in dict.fromkeys([*usd_colliders(), *HC.ADDED]):
        if "ankle_roll" in link:
            continue
        body = s.body(mjcf_name(link))
        own = [] if link in HC.REPLACED else usd_colliders().get(link, [])
        for i, c in enumerate([*own, *HC.ADDED.get(link, [])]):
            name = f"col_{link}_{i}"
            kw = dict(name=name, contype=1, conaffinity=1, mass=0.0, group=3)
            if c["type"] == "hull":
                s.add_mesh(name=name, uservert=np.asarray(c["vertices"]).ravel())
                body.add_geom(type=G.mjGEOM_MESH, meshname=name, **kw)
            elif c["type"] == "box":
                body.add_geom(type=G.mjGEOM_BOX, pos=c["center"], size=c["half_sizes"], **kw)
            else:
                if "fromto" in c:
                    ends = c["fromto"]
                else:
                    half = np.eye(3)["XYZ".index(c["axis"])] * c["length"] / 2
                    ends = [*(np.array(c["center"]) - half), *(np.array(c["center"]) + half)]
                body.add_geom(type=G.mjGEOM_CYLINDER, fromto=ends, size=[c["radius"], 0, 0], **kw)
    for a, b in HC.EXCLUDED:
        s.add_exclude(bodyname1=mjcf_name(a), bodyname2=mjcf_name(b))
    return s


def self_contacts(m: mujoco.MjModel, d: mujoco.MjData) -> dict[tuple[str, str], float]:
    """The robot's link pairs in contact and their deepest penetration (m)."""
    out = {}
    for c in d.contact:
        a, b = sorted(m.body(m.geom_bodyid[g]).name for g in c.geom)
        if "world" not in (a, b) and a != b:
            out[a, b] = max(out.get((a, b), 0.0), -float(c.dist))
    return out
