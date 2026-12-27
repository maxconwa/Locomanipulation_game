"""What the spawned robot needs in USD so that every engine sees the same shapes."""


def marks_on_meshes(root) -> int:
    """Our USD marks the group above each collision mesh. PhysX takes the meshes below a mark; Newton (3.x's MJWarp and
    Steel) only a mark on the mesh itself, and drops the shape without a word otherwise (38 of 54, the feet too). Moves
    each group's mark, with its approximation, to its one mesh; returns how many. PhysX reads the result the same."""
    from pxr import Usd, UsdGeom, UsdPhysics

    for p in list(Usd.PrimRange(root)):
        if p.IsInstance() and p.GetName() == "collisions":
            p.SetInstanceable(False)
    moved = 0
    for p in list(Usd.PrimRange(root)):
        if p.IsA(UsdGeom.Gprim) or not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        on = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
        how = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()
        meshes = [q for q in Usd.PrimRange(p) if q.IsA(UsdGeom.Mesh)]
        if len(meshes) != 1:
            raise RuntimeError(f"{p.GetPath()}: {len(meshes)} meshes under one collision mark")
        p.RemoveAPI(UsdPhysics.CollisionAPI)
        p.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        UsdPhysics.CollisionAPI.Apply(meshes[0]).CreateCollisionEnabledAttr().Set(on is not False)
        UsdPhysics.MeshCollisionAPI.Apply(meshes[0]).CreateApproximationAttr().Set(how)
        moved += 1
    return moved


def mass_on_frames(root) -> list:
    """Frames without a mass in the URDF (camera, IMU, lidar, logo): PhysX gives each 1 kg and 1e-4 kg m^2, which the event massless_frames
    turns into 0.01 kg; Newton gives them 0, and the event's ratio 0.01 / 0 makes their inertia NaN (Steel's whole state with it).
    Writes PhysX's values; returns the frames' names."""
    from pxr import Gf, Usd, UsdPhysics

    done = []
    for p in Usd.PrimRange(root):
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        has = p.HasAPI(UsdPhysics.MassAPI) and (UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0.0) > 0.0
        if has or any(q.HasAPI(UsdPhysics.CollisionAPI) for q in Usd.PrimRange(p)):
            continue
        mass = UsdPhysics.MassAPI.Apply(p)
        mass.CreateMassAttr().Set(1.0)
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(1e-4))
        mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0))
        done.append(p.GetName())
    return done


# The foot collider's lowest corners and its toe, ankle_roll frame (as locomanipulation_mjx/model.py's SOLE)
SOLE = [(0.1316, 0.038, -0.045), (0.1316, -0.038, -0.045), (-0.0759, 0.038, -0.045), (-0.0759, -0.038, -0.045),
        (0.1708, 0.022, -0.0443), (0.1708, -0.022, -0.0443)]
BAR = 0.01  # m, the bars' radius
FEET = ("mesh", "bars", "box", "long_box")


def simple_feet(root, shape: str) -> int:
    """In place of each foot's mesh, for the ground and for the other links. "bars": two round bars along each edge of the sole, heel to ball
    and ball to toe, through SOLE's points. "box": one box around the sole up to the ball. MJWarp and Steel carry the mesh on 1 to 4 points,
    and its edges catch on the ground's inner edges; PhysX doesn't stand on small balls. Returns how many shapes were added."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage, added, off = root.GetStage(), 0, 0
    for p in list(Usd.PrimRange(root)):
        if not (p.GetName().endswith("ankle_roll_link") and p.HasAPI(UsdPhysics.RigidBodyAPI)):
            continue
        for q in Usd.PrimRange(p):
            if q.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(q).GetCollisionEnabledAttr().Set(False)
                off += 1
        made = []
        if shape in ("box", "long_box"):
            (x1, y, z), x0 = SOLE[0], SOLE[2][0]
            x1 = x1 if shape == "box" else SOLE[4][0]
            box = UsdGeom.Cube.Define(stage, p.GetPath().AppendChild("sole_box"))
            box.CreateSizeAttr(1.0)
            box.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2, 0.0, z + 0.015))
            box.AddScaleOp().Set(Gf.Vec3f(x1 - x0, 2 * y, 0.03))
            made.append(box)
        else:
            up = Gf.Vec3d(0, 0, BAR)
            for i, (a, b) in enumerate(((2, 0), (3, 1), (0, 4), (1, 5))):
                a, b = Gf.Vec3d(*SOLE[a]) + up, Gf.Vec3d(*SOLE[b]) + up
                bar = UsdGeom.Capsule.Define(stage, p.GetPath().AppendChild(f"sole_{i}"))
                bar.CreateAxisAttr("X")
                bar.CreateRadiusAttr(BAR)
                bar.CreateHeightAttr((b - a).GetLength())
                bar.AddTranslateOp().Set((a + b) / 2)
                bar.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(1, 0, 0), b - a).GetQuat()))
                made.append(bar)
        for x in made:
            x.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(x.GetPrim())
        added += len(made)
    if off != 2 or not added:
        raise RuntimeError(f"{root.GetPath()}: {off} foot meshes, {added} new shapes")
    return added
