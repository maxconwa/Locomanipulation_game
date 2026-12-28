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
# The mesh's outline 1 mm above its lowest point: heel to ball at the full width, then the toe narrows
OUTLINE = [(-0.0835, 0.0405), (0.1316, 0.0405), (0.1715, 0.022), (0.1715, -0.022), (0.1316, -0.0405), (-0.0835, -0.0405)]
FEET = ("mesh", "block")


def block_feet(root):
    """A flat block of the sole's outline, 3 cm high, in place of each foot's mesh, for the ground and for the other links. One shape per foot,
    so that each foot has one friction. On the mesh PhysX stands on 3 of SOLE's 6 points and 1.6 mm deep, MJWarp and Steel on 1 to 4 points;
    on the block all three stand on nearly all six."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage, n, z = root.GetStage(), len(OUTLINE), SOLE[0][2]
    points = [Gf.Vec3f(x, y, h) for h in (z, z + 0.03) for x, y in OUTLINE]
    sides = [i for k in range(n) for i in (k, n + k, n + (k + 1) % n, (k + 1) % n)]
    feet = [p for p in Usd.PrimRange(root) if p.GetName().endswith("ankle_roll_link") and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    for p in feet:
        meshes = [q for q in Usd.PrimRange(p) if q.HasAPI(UsdPhysics.CollisionAPI)]
        if len(meshes) != 1:
            raise RuntimeError(f"{p.GetPath()}: {len(meshes)} collision shapes, not the foot's one mesh")
        UsdPhysics.CollisionAPI(meshes[0]).GetCollisionEnabledAttr().Set(False)
        block = UsdGeom.Mesh.Define(stage, p.GetPath().AppendChild("sole_block"))
        block.CreatePointsAttr(points)
        block.CreateFaceVertexIndicesAttr(list(range(n)) + list(range(2 * n - 1, n - 1, -1)) + sides)
        block.CreateFaceVertexCountsAttr([n, n] + [4] * n)
        block.CreateSubdivisionSchemeAttr("none")
        block.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(block.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(block.GetPrim()).CreateApproximationAttr().Set("convexHull")
    if len(feet) != 2:
        raise RuntimeError(f"{root.GetPath()}: {len(feet)} feet")
