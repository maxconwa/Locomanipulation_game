"""The colliders both simulators add to the H1-2 so that every link collides (colliders "full"; "old": each simulator's
own model from before 2026-12-22). One table for both: Isaac adds it to the USD at spawn (assets/h1_2.spawn_h1_2), the
MuJoCo evals to the MJCF beside the USD's own shapes (evals/mujoco/colliders.py).

ADDED: link -> shapes in the link's frame (m), sized from the link's mesh; massless. The USD had nothing on the hip yaw,
ankle pitch and wrist yaw links, the gripper's base plates disabled (the palm box covers them, the cranks and the rockers),
and on the knee links a cylinder of 4 cm radius and 20 cm length, thinner than the shin and half its length.

EXCLUDED: the link pairs that never collide besides the ones a joint links (which both simulators skip), with the reason.
No simulator imports at module level.
"""

import math

COLLIDER_SETS = ("full", "old")
PRISM_SIDES = 16  # a cylinder's in Isaac, where PhysX has no cylinder on the GPU: its own ones slow the training step


def _box(center, half_sizes) -> dict:
    return {"type": "box", "center": center, "half_sizes": half_sizes}


def _cylinder(center, radius, length, axis) -> dict:
    return {"type": "cylinder", "center": center, "radius": radius, "length": length, "axis": axis}


ADDED: dict[str, list[dict]] = {}
for _side, _y in (("left", 1.0), ("right", -1.0)):
    ADDED[f"{_side}_hip_yaw_link"] = [  # the motor, along y, and the flange above it
        _cylinder((0.0, -0.031 * _y, 0.0), 0.065, 0.076, "Y"), _cylinder((0.0, 0.0, 0.04), 0.053, 0.08, "Z")]
    ADDED[f"{_side}_knee_link"] = [  # the knee, the calf, and the shin down to where the foot swings
        _cylinder((0.0, 0.0, 0.0), 0.047, 0.088, "Y"), _box((0.0, 0.0, -0.16), (0.049, 0.044, 0.14)),
        _box((-0.0055, 0.0, -0.3275), (0.0185, 0.033, 0.0275))]
    ADDED[f"{_side}_ankle_pitch_link"] = [_box((-0.004, 0.0, -0.008), (0.015, 0.020, 0.024))]
    ADDED[f"{_side}_wrist_yaw_link"] = [  # the gripper's mount and base plates; the wrist (the MJCF's cylinder)
        _box((0.124, 0.0, 0.004), (0.045, 0.070, 0.022)), _cylinder((0.0665, 0.0, 0.0), 0.032, 0.025, "X")]

# the links whose USD shape goes: the knee's cylinder lies inside the added ones
REPLACED = ("left_knee_link", "right_knee_link")

_PALM = "the palm box overlaps the finger's root with the gripper at rest"
_HIP = "the thigh's top turns inside the hip housing: they overlap in the stance"
_SHOULDER = "their hulls overlap where the meshes do not, over all of the shoulder's pitch and roll"
EXCLUDED: dict[tuple[str, str], str] = {
    ("left_wrist_yaw_link", "lg_left_finger"): _PALM,
    ("left_wrist_yaw_link", "lg_right_finger"): _PALM,
    ("right_wrist_yaw_link", "rg_left_finger"): _PALM,
    ("right_wrist_yaw_link", "rg_right_finger"): _PALM,
    ("left_hip_yaw_link", "left_hip_roll_link"): _HIP,
    ("right_hip_yaw_link", "right_hip_roll_link"): _HIP,
    ("left_hip_yaw_link", "right_hip_yaw_link"): "the cylinders touch where the meshes stay 15 mm apart, over both yaws",
    ("torso_link", "left_shoulder_roll_link"): _SHOULDER,
    ("torso_link", "right_shoulder_roll_link"): _SHOULDER,
}


def prism(c: dict, sides: int = PRISM_SIDES) -> list[tuple[float, float, float]]:
    """The vertices of a cylinder's inscribed prism, both ends' polygons."""
    k = "XYZ".index(c["axis"])
    out = []
    for end in (-0.5, 0.5):
        for i in range(sides):
            a, v = 2.0 * math.pi * i / sides, list(c["center"])
            v[k] += end * c["length"]
            v[(k + 1) % 3] += c["radius"] * math.cos(a)
            v[(k + 2) % 3] += c["radius"] * math.sin(a)
            out.append(tuple(v))
    return out


def add_colliders(robot_prim) -> None:
    """Add ADDED under a USD robot prim's links, drop REPLACED's own shapes and filter EXCLUDED."""
    from pxr import Gf, UsdGeom, UsdPhysics

    stage, root = robot_prim.GetStage(), robot_prim.GetPath()

    def body(link):
        prim = stage.GetPrimAtPath(root.AppendChild(link))
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"{root}/{link} is not a rigid body")
        return prim

    for link in REPLACED:
        body(link).GetChild("collisions").SetActive(False)
    for link, shapes in ADDED.items():
        for i, c in enumerate(shapes):
            path = body(link).GetPath().AppendChild(f"added_collider_{i}")
            if c["type"] == "box":
                shape = UsdGeom.Cube.Define(stage, path)
                shape.CreateSizeAttr(2.0)  # scaled by the half sizes
                shape.AddTranslateOp().Set(Gf.Vec3d(*c["center"]))
                shape.AddScaleOp().Set(Gf.Vec3f(*c["half_sizes"]))
            else:
                n = PRISM_SIDES
                shape = UsdGeom.Mesh.Define(stage, path)
                shape.CreatePointsAttr([Gf.Vec3f(*v) for v in prism(c)])
                shape.CreateFaceVertexCountsAttr([n, n] + [4] * n)
                shape.CreateFaceVertexIndicesAttr([*reversed(range(n)), *range(n, 2 * n)] + [
                    v for i in range(n) for v in (i, (i + 1) % n, n + (i + 1) % n, n + i)])
                shape.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
            shape.CreatePurposeAttr(UsdGeom.Tokens.guide)  # not rendered
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    for a, b in EXCLUDED:
        UsdPhysics.FilteredPairsAPI.Apply(body(a)).CreateFilteredPairsRel().AddTarget(body(b).GetPath())
