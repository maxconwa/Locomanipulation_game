"""The reward-sample buffers computed exactly in the world model (Max 2026-12-15, option b).

Each gait-cycle buffer is stored oldest -> newest (env_hooks rolls the task's ring), so at t+1 it is the buffer at t
shifted by one slot plus one new sample, and its _count is min(count + 1, window):

  @track_lin_vel_xy._samples        the pelvis's body-frame linear velocity xy at t+1 (track_velocity_cycle_exp,
                                    data.root_lin_vel_b)
  @track_ang_vel_z._samples         the pelvis's body-frame yaw rate at t+1 (data.root_ang_vel_b z)
  @feet_pass._samples               the feet's fore-aft offset, left - right ankle_roll_link, in the pelvis's
                                    heading frame at t+1 (feet_pass_cycle); the foot positions from leg forward
                                    kinematics on the URDF chain (pelvis -> hip yaw/pitch/roll -> knee -> ankle
                                    pitch/roll), the same Rodrigues pattern as mdp/arm_kinematics.py (no leg chain
                                    exists in the repo; the task reads PhysX body poses)
  base_velocity]._vel_samples       the pelvis's body-frame (vx, vy, wz) at t+1 (ModalVelocityCommand)

all from the predicted s_{t+1} (root quaternion, root velocities, joint positions), differentiably (sin / cos and
quaternion products only). The task zeroes the buffers and counts at an env reset only (not at command draws); the
model's windows never cross a reset, so a step's update is always the shift.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import torch

from .schema import Schema

_ASSETS = os.environ.get("CL_ASSETS_DIR", "/home/max/Locomanipulation_game/third_party/CL_Assets")
URDF = os.path.join(_ASSETS, "ros_assets", "h1_2_magpie.urdf")
LEG_JOINTS = ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")
# physics/joint_pos's first 27 columns: Isaac's breadth-first joint order of the H1-2 (checked against the arms' targets
# (correlation >= 0.99), feet_pass's samples (3e-5 m) and the arm action's torque bound (exact) on v3 / v2b)
ISAAC_JOINTS = ["left_hip_yaw_joint", "right_hip_yaw_joint", "torso_joint", "left_hip_pitch_joint",
                "right_hip_pitch_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_hip_roll_joint",
                "right_hip_roll_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_knee_joint",
                "right_knee_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint", "left_ankle_pitch_joint",
                "right_ankle_pitch_joint", "left_elbow_joint", "right_elbow_joint", "left_ankle_roll_joint",
                "right_ankle_roll_joint", "left_wrist_roll_joint", "right_wrist_roll_joint", "left_wrist_pitch_joint",
                "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint"]
LEG_COLS = {s: tuple(ISAAC_JOINTS.index(f"{s}_{j}_joint") for j in LEG_JOINTS) for s in ("left", "right")}


def joint_names(schema: Schema) -> list[str]:
    """physics/joint_pos's joint order: the robot's own (schema.meta["joint_names"], which the collector records from
    the articulation), else ISAAC_JOINTS (datasets collected before it did: the same robot, checked as above)."""
    names = schema.meta.get("joint_names") if isinstance(schema.meta, dict) else None
    return list(names) if names else list(ISAAC_JOINTS)


def leg_cols(schema: Schema) -> dict[str, tuple[int, ...]]:
    """Per side, the 6 leg joints' columns in physics/joint_pos (LEG_JOINTS order)."""
    names = joint_names(schema)
    return {s: tuple(names.index(f"{s}_{j}_joint") for j in LEG_JOINTS) for s in ("left", "right")}


def _qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _rot_inv(q, v):
    """q^-1 v q for (w, x, y, z) quaternions (isaaclab quat_apply_inverse)."""
    qc = q * q.new_tensor([1.0, -1.0, -1.0, -1.0])
    return _qmul(_qmul(qc, torch.cat([torch.zeros_like(v[..., :1]), v], -1)), q)[..., 1:]


def _rot(q, v):
    qc = q * q.new_tensor([1.0, -1.0, -1.0, -1.0])
    return _qmul(_qmul(q, torch.cat([torch.zeros_like(v[..., :1]), v], -1)), qc)[..., 1:]


def _yaw(q):
    w, x, y, z = q.unbind(-1)
    half = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) / 2
    return torch.stack([half.cos(), torch.zeros_like(half), torch.zeros_like(half), half.sin()], -1)


class LegKinematics:
    """Both legs' ankle_roll_link origins in the pelvis frame from the 12 leg joint angles (URDF chain)."""

    def __init__(self, urdf: str = URDF, device="cpu"):
        joints = {j.get("name"): j for j in ET.parse(urdf).getroot().findall("joint")}
        offs, axes = [], []
        for side in ("left", "right"):
            o_s, a_s = [], []
            for name in LEG_JOINTS:
                j = joints[f"{side}_{name}_joint"]
                o = j.find("origin")
                if o is not None and any(float(v) != 0.0 for v in o.get("rpy", "0 0 0").split()):
                    raise ValueError(f"{side}_{name}_joint has a fixed rotation: not handled")
                o_s.append([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
                a_s.append([float(v) for v in j.find("axis").get("xyz").split()])
            offs.append(o_s)
            axes.append(a_s)
        self.offsets = torch.tensor(offs, device=device)  # (2, 6, 3)
        axes = torch.tensor(axes, device=device)
        axes = axes / axes.norm(dim=-1, keepdim=True)
        K = torch.zeros(2, 6, 3, 3, device=device)
        K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -axes[..., 2], axes[..., 1], -axes[..., 0]
        K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = axes[..., 2], -axes[..., 1], axes[..., 0]
        self.K, self.KK = K, K @ K

    def feet(self, q_legs):
        """q_legs (..., 2, 6) -> the ankle_roll_link origins (..., 2, 3) in the pelvis frame."""
        s, c = torch.sin(q_legs)[..., None, None], torch.cos(q_legs)[..., None, None]
        eye = torch.eye(3, device=q_legs.device, dtype=q_legs.dtype)
        local = eye + s * self.K + (1.0 - c) * self.KK  # (..., 2, 6, 3, 3)
        p = torch.zeros(*q_legs.shape[:-1], 3, device=q_legs.device, dtype=q_legs.dtype)
        R = eye.expand(*q_legs.shape[:-1], 3, 3)
        for k in range(6):
            p = p + (R @ self.offsets[:, k].unsqueeze(-1)).squeeze(-1)
            R = R @ local[..., k, :, :]
        return p


class ExactBuffers:
    """The buffers' exact next values: next(s, s_next) -> (B, len(cols)) for the state columns self.cols."""

    KINDS = {"@track_lin_vel_xy._samples": 2, "@track_ang_vel_z._samples": 1, "@feet_pass._samples": 1,
             "base_velocity]._vel_samples": 3}

    def __init__(self, schema: Schema, device="cpu", urdf: str = URDF):
        G = {g.name: g for g in schema.state_groups}
        self.items = []  # (kind, samples group, count group or None)
        for g in schema.state_groups:
            kind = next((k for k in self.KINDS if g.name.endswith(k)), None)
            if kind is None:
                continue
            base = g.name[:-len("_vel_samples")] if kind.endswith("_vel_samples") else g.name[:-len("_samples")]
            count = G.get(base + "_count")
            self.items.append((kind, g, count))
        self.groups = [g.name for _, g, c in self.items] + [c.name for _, _, c in self.items if c is not None]
        self.cols = torch.cat([torch.arange(g.start, g.start + g.size) for _, g, _ in self.items]
                              + [torch.arange(c.start, c.start + c.size) for _, _, c in self.items if c is not None])
        S = lambda n: G[n].start  # noqa: E731
        self.quat, self.lin, self.ang, self.jp = (S("physics/root_quat_w"), S("physics/root_lin_vel_w"),
                                                  S("physics/root_ang_vel_w"), S("physics/joint_pos"))
        cols = leg_cols(schema)
        self.leg_cols = torch.tensor([cols["left"], cols["right"]], device=device) + self.jp
        self.legs = LegKinematics(urdf, device)

    def to(self, device):
        self.leg_cols, self.cols = self.leg_cols.to(device), self.cols.to(device)
        self.legs.offsets, self.legs.K, self.legs.KK = (t.to(device) for t in (self.legs.offsets, self.legs.K,
                                                                               self.legs.KK))
        return self

    def samples(self, kind: str, s_next):
        """The new sample each buffer takes at t+1, (B, dims)."""
        q = s_next[..., self.quat:self.quat + 4]
        if kind == "@feet_pass._samples":
            feet = self.legs.feet(s_next[..., self.leg_cols])  # (B, 2, 3) pelvis frame
            offset_w = _rot(q, feet[..., 0, :] - feet[..., 1, :])
            return _rot_inv(_yaw(q), offset_w)[..., 0:1]
        lin_b = _rot_inv(q, s_next[..., self.lin:self.lin + 3])
        ang_b = _rot_inv(q, s_next[..., self.ang:self.ang + 3])
        if kind == "@track_lin_vel_xy._samples":
            return lin_b[..., :2]
        if kind == "@track_ang_vel_z._samples":
            return ang_b[..., 2:3]
        return torch.cat([lin_b[..., :2], ang_b[..., 2:3]], -1)

    def next(self, s, s_next):
        """(B, len(self.cols)): every buffer shifted by one slot with its new sample appended, then every count."""
        outs, counts = [], []
        for kind, g, c in self.items:
            d = self.KINDS[kind]
            buf = s[..., g.start:g.start + g.size]
            outs.append(torch.cat([buf[..., d:], self.samples(kind, s_next)], -1))
            if c is not None:
                counts.append((s[..., c.start:c.start + 1] + 1.0).clamp(max=g.size // d))
        return torch.cat(outs + counts, -1)
