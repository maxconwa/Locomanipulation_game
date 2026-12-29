"""Where episodes start, and the outside forces: main's reset events (reset_base, reset_joints, mdp/prepose.py's pre-pose
and gantry) and the hands' pushes (mdp/payload.py wrist_contact_forces). Draws are made for every env and used where
needed. Forces are returned as MuJoCo's xfrc_applied wants them: world frame, at the link's centre of mass."""
import math
import re

import jax
import jax.numpy as jp
import numpy as np

from .maths import quat_apply, quat_from_euler
from .shared import literal
from .velocity import yaw_of

SOLE = literal("mdp/prepose", "SOLE_BOX")
GRAVITY = literal("mdp/prepose", "GRAVITY")


def wrench_at(force, point, com):
    """(N, 6): force (N, 3) acting at point, as force and moment about com."""
    return jp.concatenate([force, jp.cross(point - com, force)], -1)


class Resets:
    def __init__(self, cfg: dict, L, soft_limits: np.ndarray, bodies, weight):
        """soft_limits: (J, 2). bodies: a Bodies with both feet and the support body. weight: (N,) N, each env's robot."""
        e = cfg["events"]
        self.L, self.soft, self.bodies, self.weight = L, soft_limits, bodies, weight
        self.p, self.base, self.joints = e["prepose"]["params"], e["reset_base"]["params"], e["reset_joints"]["params"]
        assert set(self.joints["asset_cfg"]["joint_names"]) == set(L.joints)
        self.start = np.array(cfg["scene"]["robot"]["init_state"]["pos"])
        self.low, self.high = np.zeros((2, len(L.joints)))
        for pattern, r in self.p["joint_ranges"].items():
            hit = [re.fullmatch(pattern, n) is not None for n in L.joints]
            self.low[hit], self.high[hit] = r
        assert all(any(re.fullmatch(p, n) for p in self.p["joint_ranges"]) for n in L.joints)
        self.ankle, self.knee, self.hip = (L.j(f".*_{j}_joint") for j in ("ankle_pitch", "knee", "hip_pitch"))
        self.feet = [bodies.names.index(n) for n in self.p["feet_body_names"]]
        self.hook_body = bodies.names.index(self.p["support_body"])

    def hook(self, links):
        """The rope's hook on the torso: position, velocity (world)."""
        b = self.hook_body
        arm = quat_apply(links.quat[:, b], jp.asarray(self.p["support_point"], links.pos.dtype))
        com = quat_apply(links.quat[:, b], jp.asarray(self.bodies.com[b], links.pos.dtype))
        return links.pos[:, b] + arm, links.vel[:, b] + jp.cross(links.omega[:, b], arm - com)

    def lowest_sole(self, links):
        (x0, x1), (y0, y1), z = SOLE
        corners = jp.array([[x, y, z] for x in (x0, x1) for y in (y0, y1)], links.pos.dtype)
        pos, quat = links.pos[:, self.feet], links.quat[:, self.feet]
        return (pos[:, :, None] + quat_apply(quat[:, :, None], corners))[..., 2].min((1, 2))

    def draw(self, key, n):
        """-> qpos, qvel (the pelvis, then L.joints), and the gantry's state with `active`: a pre-pose start."""
        p, k = self.p, iter(jax.random.split(key, 32))
        u = lambda r, *s: jax.random.uniform(next(k), (n, *s), minval=jp.asarray(r[0]), maxval=jp.asarray(r[1]))  # noqa: E731
        coin = lambda prob: jax.random.uniform(next(k), (n,)) < prob  # noqa: E731
        six = lambda r: u(np.array([r.get(a, [0, 0]) for a in ("x", "y", "z", "roll", "pitch", "yaw")]).T, 6)  # noqa: E731
        soft, default = self.soft, self.L.default_q
        # reset_base and reset_joints
        pose, twist = six(self.base["pose_range"]), six(self.base["velocity_range"])
        pos, quat = self.start + pose[:, :3], quat_from_euler(pose[:, 3], pose[:, 4], pose[:, 5])
        J = len(default)
        q = jp.clip(default + u(self.joints["position_range"], J), soft[:, 0], soft[:, 1])
        dq = u(self.joints["velocity_range"], J)
        # the pre-pose: its joints, or a sag with the soles flat; the base's tilt
        active, pitch, roll = coin(p["prob"]), u(p["pitch_range"]), u(p["roll_range"])
        q1, s = default + u((self.low, self.high), J), u((0.0, 1.0))[:, None]
        ankle, knee = -p["sag_ankle"] * s, p["sag_knee"] * s
        sag = q1.at[:, self.ankle].set(default[self.ankle] + ankle).at[:, self.knee].set(default[self.knee] + knee)
        sag = sag.at[:, self.hip].set(default[self.hip] - (ankle + knee) - pitch[:, None])
        q1 = jp.clip(jp.where(coin(p["sag_prob"])[:, None], sag, q1), soft[:, 0], soft[:, 1])
        dq1 = jp.where(coin(p["fast_vel_prob"])[:, None], u((-p["fast_vel"], p["fast_vel"]), J), dq)
        quat1 = quat_from_euler(roll, pitch, yaw_of(quat))
        links = self.bodies(jp.concatenate([pos, quat1, q1], 1), jp.zeros((n, 6 + J)))
        kind = u((0.0, 1.0))
        hung, partial = kind < p["hung_prob"], (kind >= p["hung_prob"]) & (kind < p["hung_prob"] + p["partial_prob"])
        lift = jp.where(hung, u(p["lift_range"]), 0.0)
        up = p["clearance"] + lift - self.lowest_sole(links)
        pos1 = pos.at[:, 2].add(up)
        # the gantry: its share of the weight, when it lets go, and for some of the hung, lowered first
        share = jp.where(hung, 1.0, jp.where(partial, u(p["partial_share_range"]), 0.0))
        lowered = hung & coin(p["lower_prob"])
        start, duration = u(p["lower_start_range"]), u(p["lower_duration_range"])
        release = jp.where(coin(p["release_now_prob"]), 0.0, u(p["keep_range"]))
        release = jp.where(lowered, start + duration + u(p["settle_range"]), release)
        gantry = {"active": active, "share": jp.where(active, share, 0.0), "release_start": release,
                  "release_duration": u(p["release_duration_range"]), "anchor": self.hook(links)[0].at[:, 2].add(up),
                  "lower_start": start, "lower_duration": duration,
                  "lower_drop": jp.where(active & lowered, lift + u(p["lower_slack_range"]), 0.0)}
        a = active[:, None]
        q, dq, quat, pos = jp.where(a, q1, q), jp.where(a, dq1, dq), jp.where(a, quat1, quat), jp.where(a, pos1, pos)
        # Isaac's root velocity is the pelvis's centre of mass's; MuJoCo's its frame's, the angular part in the body
        com = quat_apply(quat, jp.broadcast_to(jp.asarray(self.bodies.com[self.bodies.names.index("pelvis")]), pos.shape))
        v = twist[:, :3] - jp.cross(twist[:, 3:], com)
        return jp.concatenate([pos, quat, q], 1), jp.concatenate([v, quat_apply(quat * jp.array([1.0, -1, -1, -1]), twist[:, 3:]), dq], 1), gantry

    def share(self, g, t):
        """The share of the weight each env's rope carries at episode time t (s)."""
        return g["share"] * (1.0 - jp.clip((t - g["release_start"]) / jp.maximum(g["release_duration"], 1e-6), 0.0, 1.0))

    def rope(self, g, t, links):
        """(N, 6) the rope's wrench on the torso, for this policy step."""
        p, share, (pos, vel) = self.p, self.share(g, t), self.hook(links)
        down = g["lower_drop"] * jp.clip((t - g["lower_start"]) / jp.maximum(g["lower_duration"], 1e-6), 0.0, 1.0)
        lift = share * (self.weight + p["support_stiffness"] * (g["anchor"][:, 2] - down - pos[:, 2]) - p["support_damping"] * vel[:, 2])
        side = share[:, None] * (p["tether_stiffness"] * (g["anchor"][:, :2] - pos[:, :2]) - p["tether_damping"] * vel[:, :2])
        force = jp.concatenate([side, jp.maximum(lift, 0.0)[:, None]], 1) * (share > 0)[:, None]
        b = self.hook_body
        return wrench_at(force, pos, links.pos[:, b] + quat_apply(links.quat[:, b], jp.asarray(self.bodies.com[b], pos.dtype)))


class Pushes:
    """A constant world force on one wrist's pinch point now and then, while an arm goal is held."""

    def __init__(self, cfg: dict, step_dt: float):
        self.p, self.dt = cfg["events"]["wrist_contact"]["params"], step_dt

    def init(self, n):
        return {"left": jp.zeros(n), "on": jp.zeros(n, bool), "arm": jp.zeros(n, jp.int32), "force": jp.zeros((n, 3))}

    def step(self, s, key, holding):
        """holding: an arm goal, not the rest pose."""
        p, n, k = self.p, holding.shape[0], jax.random.split(key, 7)
        u = lambda i, lo=0.0, hi=1.0: jax.random.uniform(k[i], (n,), minval=lo, maxval=hi)  # noqa: E731
        left = s["left"] - self.dt
        on = s["on"] & holding & (left > 0.0)
        start = ~on & holding & (u(0) < p["rate_per_min"] / 60.0 * self.dt)
        down, edge = u(1) < p["down_prob"], math.cos(math.radians(p["down_cone_deg"]))
        z = jp.where(down, -(edge + (1.0 - edge) * u(2)), 2.0 * u(2) - 1.0)
        phi, side = 2.0 * jp.pi * u(3), jp.sqrt(jp.maximum(1.0 - z * z, 0.0))
        force = jp.stack([side * jp.cos(phi), side * jp.sin(phi), z], 1) * u(4, *p["force_range"])[:, None]
        return {"left": jp.where(start, u(5, *p["duration_range"]), left), "on": on | start,
                "arm": jp.where(start, jax.random.randint(k[6], (n,), 0, 2), s["arm"]),
                "force": jp.where(start[:, None], force, s["force"])}

    def wrench(self, s, wrist_pos, wrist_quat, com):
        """(N, 2, 6) on the wrists' links: poses (N, 2, ·) world, com (N, 2, 3) their centres of mass in the link."""
        hit = s["on"][:, None] & (jp.arange(2) == s["arm"][:, None])
        force = s["force"][:, None] * hit[..., None]
        at = lambda r: wrist_pos + quat_apply(wrist_quat, jp.broadcast_to(jp.asarray(r, wrist_pos.dtype), wrist_pos.shape))  # noqa: E731
        return wrench_at(force, at(jp.asarray(self.p["offset"])), at(com))


class Shoves:
    """steady.py's level pushes on the pelvis, from any side, in every episode past the pre-pose's rope."""

    def __init__(self, own: dict, step_dt: float):
        self.p, self.dt = own, step_dt

    def init(self, n):
        return {"left": jp.zeros(n), "force": jp.zeros((n, 2))}

    def step(self, s, key, free, yaw=None):
        """free: not on the rope. yaw: (N,) the pelvis's, for the share `back` of the shoves that push the robot backwards, within 30 deg."""
        n, k = free.shape[0], jax.random.split(key, 4)
        u = lambda i, lo=0.0, hi=1.0: jax.random.uniform(k[i], (n,), minval=lo, maxval=hi)  # noqa: E731
        left = jp.where(free, jp.maximum(s["left"] - self.dt, 0.0), 0.0)
        start = free & (left <= 0.0) & (u(0) < self.p["per_min"] / 60.0 * self.dt)
        phi, size = u(1, 0.0, 2.0 * math.pi), u(2, *self.p["force"])
        if self.p.get("back"):
            pick, off = jax.random.uniform(jax.random.fold_in(key, 9), (2, n))
            phi = jp.where(pick < self.p["back"], yaw + math.pi + (2.0 * off - 1.0) * math.pi / 6.0, phi)
        return {"left": jp.where(start, u(3, *self.p["seconds"]), left),
                "force": jp.where(start[:, None], jp.stack([jp.cos(phi), jp.sin(phi)], 1) * size[:, None], s["force"])}

    def on_pelvis(self, s):
        """(N, 2) N, world, for this policy step."""
        return s["force"] * (s["left"] > 0.0)[:, None]
