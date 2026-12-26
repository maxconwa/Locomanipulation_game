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
