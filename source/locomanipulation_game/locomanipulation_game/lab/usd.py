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
SOLE_RADIUS = 0.005


def soles(root) -> int:
    """Newton only: six small spheres under each foot, for the ground; the foot's mesh stays for the other links (newton.soles_meet_ground).
    MJWarp and Steel carry the mesh alone on 1 to 4 points, and on a height field its edges catch on the triangles' inner edges:
    a policy that walks in PhysX fell within seconds. Returns how many spheres were added."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    added = 0
    for p in list(Usd.PrimRange(root)):
        if not (p.GetName().endswith("ankle_roll_link") and p.HasAPI(UsdPhysics.RigidBodyAPI)):
            continue
        for i, (x, y, z) in enumerate(SOLE):
            ball = UsdGeom.Sphere.Define(root.GetStage(), p.GetPath().AppendChild(f"sole_{i}"))
            ball.CreateRadiusAttr(SOLE_RADIUS)
            ball.AddTranslateOp().Set(Gf.Vec3d(x, y, z + SOLE_RADIUS))
            ball.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
            added += 1
    if added != 2 * len(SOLE):
        raise RuntimeError(f"{root.GetPath()}: {added} sole points, not {2 * len(SOLE)}")
    return added
