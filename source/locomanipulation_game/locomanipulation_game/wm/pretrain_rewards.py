"""XSoma-style analytic, differentiable Stage-1 motion-tracking rewards for `WorldModel`.

Computes the Stage-1 motion-imitation tracking rewards directly from the world model's predicted
physics state `s_next` (root pos/quat/vel + 27 joint angles) and the reference frame index stored
in `s`, using differentiable `H12Kinematics` + `MotionLibrary` — eliminating reward-head error and
reward hacking during Stage-1 SuperMimic WM-SHAC imagination!
"""

from __future__ import annotations

import torch

from locomanipulation_game.motion.kinematics import (
    ALL_JOINT_NAMES,
    LEG_TRACKED_BODIES,
    H12Kinematics,
    matrix_from_quat_wxyz,
    quat_xyzw_to_wxyz,
    rot_angle_error,
)
from locomanipulation_game.motion.library import MotionLibrary


def _quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector `v` (..., 3) by conjugate of unit quaternion `q` (..., 4) wxyz."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v - w * t + torch.cross(u, t, dim=-1)


def _yaw_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    """Extract yaw-only unit quaternion (..., 4) wxyz from `q` (..., 4) wxyz."""
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


class ExactPretrainRewards(torch.nn.Module):
    """Analytic differentiable overrides for Stage-1 tracking reward terms inside `WorldModel`."""

    # Map from schema reward-term name -> default weight per second
    TERM_WEIGHTS: dict[str, float] = {
        "legs/ref_root_vel": 4.0,
        "legs/ref_pelvis_pose": 1.5,
        "legs/ref_leg_joints": 2.0,
        "legs/ref_leg_bodies_pos": 2.0,
        "arms/ee_pos_coarse": 2.0,
        "arms/ee_pos_fine": 3.0,
        "arms/ee_quat": 1.5,
        "arms/ref_upper_joints": 1.0,
    }

    def __init__(
        self,
        schema,
        motion_file: str,
        weights: dict[str, float] | None = None,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        dev = torch.device(device)
        lib = MotionLibrary(motion_file, device=dev)
        self.total_frames = int(lib.total_frames)
        self.kin = H12Kinematics(device=dev, dtype=torch.float32)

        # Register motion tensors as non-persistent buffers so `model.to(device)` moves them cleanly
        # without bloating world-model checkpoints or breaking `torch.compile`.
        self.register_buffer("_cmd_vel", lib.cmd_vel, persistent=False)
        self.register_buffer("_root_pos_z", lib.root_pos_w[:, 2].contiguous(), persistent=False)
        self.register_buffer("_root_quat_wxyz", lib.root_quat_wxyz, persistent=False)
        self.register_buffer("_joint_pos", lib.joint_pos, persistent=False)
        self.register_buffer("_leg_body_pos_b", lib.body_pos_b[:, : len(LEG_TRACKED_BODIES), :].contiguous(), persistent=False)
        self.register_buffer("_g_w", torch.tensor([0.0, 0.0, -1.0], device=dev, dtype=torch.float32), persistent=False)
        meta = getattr(schema, "meta", None) or {}
        usd_names = list(meta.get("joint_names", ALL_JOINT_NAMES))
        j_idx = [usd_names.index(n) for n in ALL_JOINT_NAMES]
        self.register_buffer("_joint_idx", torch.tensor(j_idx, dtype=torch.long, device=dev), persistent=False)

        G = {g.name: g for g in schema.state_groups}
        req = [
            "physics/root_pos_env",
            "physics/root_quat_w",
            "physics/root_lin_vel_w",
            "physics/root_ang_vel_w",
            "physics/joint_pos",
            "env.command_manager._terms[motion_ref].frame_id",
            "env.command_manager._terms[motion_ref].mode_b",
            "env.command_manager._terms[arm_targets].believed_b",
        ]
        missing = [k for k in req if k not in G]
        if missing:
            raise ValueError(f"ExactPretrainRewards: missing required state groups in schema: {missing}")

        self._slices = {k: slice(G[k].start, G[k].start + G[k].size) for k in req}
        w_map = dict(self.TERM_WEIGHTS)
        if weights:
            w_map.update(weights)
        self.names: list[str] = [n for n in self.TERM_WEIGHTS if n in schema.reward_terms]
        self.cols: list[int] = [schema.reward_terms.index(n) for n in self.names]
        self.register_buffer("cols_t", torch.tensor(self.cols, dtype=torch.long, device=dev), persistent=False)
        self.weights = {n: float(w_map[n]) for n in self.names}

    def _apply(self, fn):
        super()._apply(fn)
        dev = self.cols_t.device
        if self.kin.device != dev:
            self.kin.to(dev)
        return self

    def forward(self, s: torch.Tensor, s_next: torch.Tensor) -> torch.Tensor:
        """Compute exact Stage-1 tracking rewards `(..., len(self.cols))` per second (weight included)."""
        root_pos = s_next[..., self._slices["physics/root_pos_env"]]        # (..., 3) relative to env origin
        root_quat = s_next[..., self._slices["physics/root_quat_w"]]        # (..., 4) wxyz
        root_quat = root_quat / root_quat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        root_lin_v = s_next[..., self._slices["physics/root_lin_vel_w"]]    # (..., 3)
        root_ang_v = s_next[..., self._slices["physics/root_ang_vel_w"]]    # (..., 3)
        q_all = s_next[..., self._slices["physics/joint_pos"]].index_select(-1, self._joint_idx)  # (..., 27) Unitree order

        # Reference frame index at step t (before command_manager advances at end of step)
        fid = s[..., self._slices["env.command_manager._terms[motion_ref].frame_id"]].squeeze(-1).round().long()
        fid = fid.clamp(0, self.total_frames - 1)
        mode_b = s[..., self._slices["env.command_manager._terms[motion_ref].mode_b"]].squeeze(-1) > 0.5
        believed_b = s[..., self._slices["env.command_manager._terms[arm_targets].believed_b"]].reshape(*s.shape[:-1], 2, 7)

        vals: dict[str, torch.Tensor] = {}

        # 1. ref_root_vel
        cmd = self._cmd_vel[fid]
        v_h = _quat_rotate_inv(_yaw_quat_wxyz(root_quat), root_lin_v)
        lin_sq = (v_h[..., :2] - cmd[..., :2]).square().sum(dim=-1)
        ang_sq = (root_ang_v[..., 2] - cmd[..., 2]).square()
        vals["legs/ref_root_vel"] = 0.6 * torch.exp(-lin_sq / (0.20 * 0.20)) + 0.4 * torch.exp(-ang_sq / (0.30 * 0.30))

        # 2. ref_pelvis_pose
        z_ref = self._root_pos_z[fid]
        z_sq = (root_pos[..., 2] - z_ref).square()
        g_w = self._g_w.to(dtype=s_next.dtype).expand_as(root_pos)
        g_cur = _quat_rotate_inv(root_quat, g_w)
        g_ref = _quat_rotate_inv(self._root_quat_wxyz[fid], g_w)
        ori_sq = (g_cur - g_ref).square().sum(dim=-1)
        vals["legs/ref_pelvis_pose"] = 0.5 * torch.exp(-z_sq / (0.10 * 0.10)) + 0.5 * torch.exp(-ori_sq / (0.25 * 0.25))

        # 3. ref_leg_joints & ref_upper_joints
        q_ref = self._joint_pos[fid]
        vals["legs/ref_leg_joints"] = torch.exp(-(q_all[..., :12] - q_ref[..., :12]).square().mean(dim=-1) / (0.25 * 0.25))
        r_up = torch.exp(-(q_all[..., 12:27] - q_ref[..., 12:27]).square().mean(dim=-1) / (0.35 * 0.35))
        vals["arms/ref_upper_joints"] = r_up * torch.where(mode_b, torch.full_like(r_up, 0.20), torch.ones_like(r_up))

        # 4. Analytic differentiable FK for leg bodies & pelvis-frame wrists
        poses = self.kin.fk_pelvis(q_all)
        leg_pos = torch.stack([poses[b][0] for b in LEG_TRACKED_BODIES], dim=-2)
        leg_ref = self._leg_body_pos_b[fid]
        leg_err_sq = (leg_pos - leg_ref).square().sum(dim=-1).mean(dim=-1)
        vals["legs/ref_leg_bodies_pos"] = torch.exp(-leg_err_sq / (0.15 * 0.15))

        w_pos = torch.stack([poses["left_wrist_yaw_link"][0], poses["right_wrist_yaw_link"][0]], dim=-2)
        w_rot = torch.stack([poses["left_wrist_yaw_link"][1], poses["right_wrist_yaw_link"][1]], dim=-3)
        tgt_pos = believed_b[..., :3]
        tgt_rot = matrix_from_quat_wxyz(believed_b[..., 3:] / believed_b[..., 3:].norm(dim=-1, keepdim=True).clamp(min=1e-8))
        pos_err_sq = (w_pos - tgt_pos).square().sum(dim=-1)  # (..., 2)
        rot_err = rot_angle_error(w_rot, tgt_rot)             # (..., 2)
        vals["arms/ee_pos_coarse"] = torch.exp(-pos_err_sq / (0.15 * 0.15)).mean(dim=-1)
        vals["arms/ee_pos_fine"] = torch.exp(-pos_err_sq / (0.02 * 0.02)).mean(dim=-1)
        vals["arms/ee_quat"] = torch.exp(-rot_err.square() / (0.20 * 0.20)).mean(dim=-1)

        return torch.stack([self.weights[n] * vals[n] for n in self.names], dim=-1)
