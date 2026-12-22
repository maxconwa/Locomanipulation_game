"""The robot's collision shapes on the goal sampler's kinematics: which upper-body postures touch the body, with the
shapes and the excluded pairs of the collision model the env trains with. Torch only.

A shape is the convex hull of points (link frame) grown by a radius: hulls and boxes with 0, a cylinder as the prism
inscribed in it, a capsule as 2 points and a sphere as 1. The legs stand in the stance, or in the crouch a goal needs
(crouch_angles), and the grippers' joints at 0: their links ride on the pelvis and on the wrist_yaw_link.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import torch

SIDES = 16  # of the prism inscribed in a cylinder, as the env's (its flats lie 2% of the radius inside)


def box(centre, half) -> list:
    return [[c + s * h for c, s, h in zip(centre, signs, half)]
            for signs in ((x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1))]


def cylinder(p0, p1, radius: float) -> list:
    a, b = torch.tensor(p0, dtype=torch.float64), torch.tensor(p1, dtype=torch.float64)
    axis = (b - a) / (b - a).norm()
    u = torch.linalg.cross(axis, torch.eye(3, dtype=torch.float64)[int(axis.abs().argmin())])
    u = u / u.norm()
    w = torch.linalg.cross(axis, u)
    ring = [radius * (math.cos(t) * u + math.sin(t) * w) for t in (2 * math.pi * k / SIDES for k in range(SIDES))]
    return [(e + v).tolist() for e in (a, b) for v in ring]


@torch.jit.script
def _separate(a: torch.Tensor, b: torch.Tensor, radius: torch.Tensor, v: torch.Tensor, iters: int):
    out = torch.zeros(a.shape[0], dtype=torch.bool, device=a.device)
    for _ in range(iters):
        ia = torch.bmm(a, v.unsqueeze(2)).squeeze(2).argmin(1)
        ib = torch.bmm(b, v.unsqueeze(2)).squeeze(2).argmax(1)
        w = (a.gather(1, ia.view(-1, 1, 1).expand(-1, 1, 3)) - b.gather(1, ib.view(-1, 1, 1).expand(-1, 1, 3))).squeeze(1)
        out = out | ((v * w).sum(1) > (radius + 1e-5) * (v * v).sum(1).sqrt() + 1e-9)
        d = v - w
        t = ((v * d).sum(1) / (d * d).sum(1).clamp(min=1e-12)).clamp(0.0, 1.0)
        v = v - t.unsqueeze(1) * d
    return out, v


def separated(a: torch.Tensor, b: torch.Tensor, radius: torch.Tensor, iters: tuple[int, ...] = (6, 42)) -> torch.Tensor:
    """(N,) True where the hulls of a (N, V, 3) and b (N, W, 3) are certainly more than radius (N,) apart: Frank-Wolfe on
    the smallest a - b, whose every step's direction bounds the distance from below. Pairs within about a millimetre
    may stay uncertified and read as touching. In rounds of iters, each on the pairs still open."""
    out = torch.zeros(len(a), dtype=torch.bool, device=a.device)
    rows, v = torch.arange(len(a), device=a.device), a.mean(1) - b.mean(1)
    for n in iters:
        apart, v = _separate(a[rows], b[rows], radius[rows], v, n)
        out[rows[apart]] = True
        rows, v = rows[~apart], v[~apart]
        if len(rows) == 0:
            break
    return out


def _rpy(r, p, y) -> torch.Tensor:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return torch.tensor([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                         [-sp, cp * sr, cp * cr]], dtype=torch.float64)


def _turn(axis: torch.Tensor, q: float) -> torch.Tensor:
    K = torch.tensor([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(q) * K + (1 - math.cos(q)) * K @ K


class BodyShapes:
    """shapes: link -> [(points, radius)]; excluded: link pairs never tested, besides links that share a joint.
    angles: the joints' angles outside the arms and the torso (the stance), 0 where not named; a list of such sets: the
    pose argument of touching and collides picks one per row."""

    def __init__(self, urdf: str, shapes: dict, excluded: list, angles: dict | list[dict], link_names: list[str], device,
                 dtype=torch.float32):
        joints = {j.find("child").get("link"): j for j in ET.parse(urdf).getroot().findall("joint")}
        self.names, self.device, self.dtype = link_names, device, dtype

        sets = angles if isinstance(angles, list) else [angles]

        def ride(link, angles):
            """link -> (the moving link it rides on, its pose there)."""
            p, R = torch.zeros(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64)
            while link not in link_names:
                j = joints[link]
                o, ax = j.find("origin"), j.find("axis")
                num = lambda e, k: [float(x) for x in (e.get(k) or "0 0 0").split()] if e is not None else [0.0] * 3  # noqa: E731
                axis = torch.tensor(num(ax, "xyz"), dtype=torch.float64)
                Rj = _rpy(*num(o, "rpy")) @ _turn(axis, angles.get(j.get("name"), 0.0))
                pj = torch.tensor(num(o, "xyz"), dtype=torch.float64)
                p, R, link = pj + Rj @ p, Rj @ R, j.find("parent").get("link")
            return link, p, R

        def solid_parent(link):
            """The nearest link up the tree that is not welded away: the one it shares a joint with."""
            while joints[link].get("type") == "fixed" and joints[link].find("parent").get("link") not in shapes:
                link = joints[link].find("parent").get("link")
            return joints[link].find("parent").get("link")

        self.pieces, points = [], []
        for link, parts in shapes.items():
            poses = [ride(link, x) for x in sets]
            for pts, radius in parts:
                self.pieces.append((link, link_names.index(poses[0][0]), float(radius)))
                points.append(torch.stack([torch.tensor(pts, dtype=torch.float64) @ R.T + p for _, p, R in poses]))
        most = max(v.shape[1] for v in points)  # padded with their first point, which changes no hull
        self.points = torch.stack([torch.cat([v, v[:, :1].expand(-1, most - v.shape[1], 3)], dim=1) for v in points],
                                  dim=1).to(device, dtype)  # (sets, pieces, points, 3)
        self.link = torch.tensor([k for _, k, _ in self.pieces], device=device)
        self.radius = torch.tensor([r for *_, r in self.pieces], device=device, dtype=dtype)
        self.centre = 0.5 * (self.points.amax(2) + self.points.amin(2))  # (sets, pieces, 3)
        self.reach = (self.points - self.centre.unsqueeze(2)).norm(dim=-1).amax(2).amax(0) + self.radius
        skip = {frozenset(x) for x in excluded}
        skip |= {frozenset((n, solid_parent(n))) for n in shapes if n in joints}
        pairs = [(i, j) for i in range(len(self.pieces)) for j in range(i + 1, len(self.pieces))
                 if self.link[i] != self.link[j] and frozenset((self.pieces[i][0], self.pieces[j][0])) not in skip]
        self.pairs = torch.tensor(pairs, device=device)

    def touching(self, p: torch.Tensor, R: torch.Tensor, pose: torch.Tensor | None = None,
                 chunk: int = 65536) -> tuple[torch.Tensor, torch.Tensor]:
        """Link poses p (N, L, 3), R (N, L, 3, 3) in link_names' order, pose (N,) the row's set of angles (None: the
        first) -> the (row, pair) indices that touch."""
        if pose is None:
            pose = torch.zeros(len(p), dtype=torch.long, device=p.device)
        c = p[:, self.link] + (R[:, self.link] @ self.centre[pose].unsqueeze(-1)).squeeze(-1)
        i, j = self.pairs.T
        near = (c[:, i] - c[:, j]).norm(dim=-1) < self.reach[i] + self.reach[j]
        row, pair = near.nonzero(as_tuple=True)
        hit = []
        for s in range(0, len(row), chunk):
            r, k = row[s:s + chunk], pair[s:s + chunk]
            world = lambda x: p[r, self.link[x]].unsqueeze(1) + self.points[pose[r], x] @ R[r, self.link[x]].transpose(-1, -2)  # noqa: E731
            hit.append(~separated(world(i[k]), world(j[k]), self.radius[i[k]] + self.radius[j[k]]))
        hit = torch.cat(hit) if hit else torch.zeros(0, dtype=torch.bool, device=p.device)
        return row[hit], pair[hit]

    def collides(self, p: torch.Tensor, R: torch.Tensor, pose: torch.Tensor | None = None) -> torch.Tensor:
        out = torch.zeros(len(p), dtype=torch.bool, device=p.device)
        out[self.touching(p, R, pose)[0]] = True
        return out


def table_shapes(usd_shapes: dict, colliders) -> dict:
    """link -> [(points, radius)] for BodyShapes: the USD's own shapes (evals/mujoco/colliders_isaac.json's "colliders")
    and those added to them (colliders: the module assets/h1_2_colliders.py)."""
    def points(c):
        if c["type"] == "hull":
            return c["vertices"]
        if c["type"] == "box":
            return box(c["center"], c["half_sizes"])
        if "fromto" in c:
            return cylinder(c["fromto"][:3], c["fromto"][3:], c["radius"])
        ends = [[x + e * c["length"] * (k == "XYZ".index(c["axis"])) for k, x in enumerate(c["center"])] for e in (-0.5, 0.5)]
        return cylinder(*ends, c["radius"])

    out = {}
    for link in dict.fromkeys([*usd_shapes, *colliders.ADDED]):
        own = [] if link in colliders.REPLACED else usd_shapes.get(link, [])
        out[link] = [(points(c), 0.0) for c in [*own, *colliders.ADDED.get(link, [])]]
    return out


def crouch_angles(urdf: str, stance: dict, drop: float) -> dict:
    """The leg joints' angles with the pelvis drop (m) lower than in the stance (joint name -> angle; hip pitch, knee and
    ankle pitch are read and changed), upright, the ankles where the stance has them below the hips and the feet flat."""
    joints = {j.get("name"): j for j in ET.parse(urdf).getroot().findall("joint")}
    out = dict(stance)
    for side in ("left", "right"):
        hip, knee, ankle = (f"{side}_{n}_joint" for n in ("hip_pitch", "knee", "ankle_pitch"))
        offset = lambda n: [float(x) for x in joints[n].find("origin").get("xyz").split()]  # noqa: E731
        chain = [n for n in (knee, ankle)]  # the thigh's and the shank's vectors, x and z in their own link's frame
        v = [torch.tensor([offset(n)[0], offset(n)[2]], dtype=torch.float64) for n in chain]
        roll = offset(f"{side}_hip_roll_joint")  # between the hip pitch and the knee: it turns with the pitch
        v[0] = v[0] + torch.tensor([roll[0], roll[2]], dtype=torch.float64)

        def foot(a, b):
            """The ankle from the hip-pitch joint in the pelvis's x and z, hip pitch a and knee b (about +y)."""
            turn = lambda x, q: torch.stack([math.cos(q) * x[0] + math.sin(q) * x[1], -math.sin(q) * x[0] + math.cos(q) * x[1]])  # noqa: E731
            return turn(v[0], a) + turn(v[1], a + b)

        a, b = stance[hip], stance[knee]
        goal = foot(a, b) + torch.tensor([0.0, drop], dtype=torch.float64)
        for step in range(1, 21):  # Newton along the way down
            aim = foot(stance[hip], stance[knee]) + (goal - foot(stance[hip], stance[knee])) * step / 20
            for _ in range(20):
                e, h = aim - foot(a, b), 1e-6
                J = torch.stack([(foot(a + h, b) - foot(a, b)) / h, (foot(a, b + h) - foot(a, b)) / h], dim=1)
                d = torch.linalg.solve(J, e)
                a, b = a + float(d[0]), b + float(d[1])
        out.update({hip: a, knee: b, ankle: stance[ankle] + (stance[hip] + stance[knee]) - (a + b)})
    return out
