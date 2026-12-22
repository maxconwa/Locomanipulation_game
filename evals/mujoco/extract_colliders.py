"""Write evals/mujoco/colliders_isaac.json: the colliders Isaac trains with, from CL_Assets' h1_2_magpie.usd, in each link's
frame. Convex hulls are cut to 64 vertices, PhysX's default limit (its cooking picks its own 64: the reported gap is
this file's hull against the full one). Needs pxr only, no simulator: Isaac Sim ships it (extscache/omni.usd.libs-*, on PYTHONPATH; its bin/ and the env lib/ on LD_LIBRARY_PATH)."""
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull

REPO = Path(__file__).resolve().parents[2]
USD = REPO / "third_party/CL_Assets/isaac_assets/robots/h1_2_magpie/h1_2_magpie.usd"
OUT = REPO / "evals/mujoco/colliders_isaac.json"
LIMIT = 64


def body_of(prim):
    while prim and not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        prim = prim.GetParent()
    return prim


def rigid(m):  # row-vector convention -> column matrix, scale kept
    return np.array(m).T


def cut(points):
    """At most LIMIT hull vertices: greedily the hull vertex farthest outside the hull so far. -> vertices, gap (m)."""
    pts = points[ConvexHull(points).vertices]
    if len(pts) <= LIMIT:
        return pts, 0.0
    keep = sorted({int(f(pts[:, i])) for i in range(3) for f in (np.argmin, np.argmax)})
    while True:
        try:
            eq = ConvexHull(pts[keep]).equations
            out = (pts @ eq[:, :3].T + eq[:, 3]).max(1)
        except Exception:  # still flat: grow by distance
            out = np.min(np.linalg.norm(pts[:, None] - pts[keep], axis=-1), axis=1)
            out[keep] = 0
        if len(keep) >= LIMIT:
            return pts[keep], float(out.max())
        keep.append(int(out.argmax()))


stage = Usd.Stage.Open(str(USD))
cache = UsdGeom.XformCache()
mpu = UsdGeom.GetStageMetersPerUnit(stage)
bodies, colliders = {}, {}
for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        m = rigid(cache.GetLocalToWorldTransform(prim))
        bodies[prim.GetName()] = {"pos": (m[:3, 3] * mpu).round(6).tolist(),
                                  "rot": (m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)).round(6).tolist()}
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
        continue
    body = body_of(prim)
    if not body:
        continue
    inv = np.linalg.inv(rigid(cache.GetLocalToWorldTransform(body)))
    if prim.IsA(UsdGeom.Cylinder):
        cyl = UsdGeom.Cylinder(prim)
        m = inv @ rigid(cache.GetLocalToWorldTransform(prim))
        axis = np.eye(3)["XYZ".index(cyl.GetAxisAttr().Get())]
        half = 0.5 * cyl.GetHeightAttr().Get()
        a, b = ((m @ np.r_[s * half * axis, 1])[:3] * mpu for s in (-1, 1))
        side = np.eye(3)[("XYZ".index(cyl.GetAxisAttr().Get()) + 1) % 3]
        radius = float(np.linalg.norm(m[:3, :3] @ side) * cyl.GetRadiusAttr().Get() * mpu)
        colliders.setdefault(body.GetName(), []).append(
            {"type": "cylinder", "fromto": np.r_[a, b].round(6).tolist(), "radius": round(radius, 6)})
        continue
    pts = []
    for q in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if q.IsA(UsdGeom.Mesh):
            m = inv @ rigid(cache.GetLocalToWorldTransform(q))
            p = np.array(UsdGeom.Mesh(q).GetPointsAttr().Get(), dtype=float)
            pts.append((p @ m[:3, :3].T + m[:3, 3]) * mpu)
        elif q.IsA(UsdGeom.Gprim):
            raise SystemExit(f"{q.GetPath()}: {q.GetTypeName()} under a hull collider is not handled")
    verts, gap = cut(np.concatenate(pts))
    approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
    assert approx == "convexHull", (prim.GetPath(), approx)
    colliders.setdefault(body.GetName(), []).append({"type": "hull", "gap_m": round(gap, 5), "vertices": verts.round(5).tolist()})
pairs = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.FilteredPairsAPI)]
OUT.write_text(json.dumps({"source": USD.relative_to(REPO).as_posix(), "bodies_zero_pose": bodies, "colliders": colliders}) + "\n")
print(f"{len(colliders)} links, {OUT.stat().st_size / 1024:.0f} kB; filtered pairs: {pairs}")
for n, c in colliders.items():
    print(f"  {n:28s} " + "; ".join(f"hull {len(x['vertices'])} verts, gap {1e3 * x['gap_m']:.1f} mm" if x["type"] == "hull"
                                     else f"cylinder r {x['radius']} {x['fromto']}" for x in c))
