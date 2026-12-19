"""Stage-1 command-conditioned motion-imitation MDP terms for `LocoManip-Marl-Pretrain-v0`.

Provides:
  - `MotionReferenceCommand` / `MotionReferenceCommandCfg`: GPU motion-library driver with
    SuperMimic return-based reset sampling, contact-aligned gait phase, and 50/50 hybrid
    Mode-A (continuous short-lookahead) / Mode-B (discrete stance-frame hold) EE commands.
  - `pretrain_reset_to_motion`: Reference-State Initialization (RSI) event.
  - Stage-1 BeyondMimic / SuperMimic two-agent tracking rewards.
  - Stage-1 privileged reference critic observations (kept strictly out of deployed actor obs).
  - Stage-1 terminations (`ref_height_dev`, `motion_end`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul, quat_unique, yaw_quat

from locomanipulation_game.motion.kinematics import (
    ALL_JOINT_NAMES,
    LEG_TRACKED_BODIES,
    TRACKED_BODIES,
    UPPER_TRACKED_BODIES,
    matrix_from_quat_wxyz,
    quat_xyzw_to_wxyz,
    rot_angle_error,
)
from locomanipulation_game.motion.library import MotionLibrary

from ..terrain import ground_height

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _to_stance_frame(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    ee_b_wxyz: torch.Tensor,
    stance_z: torch.Tensor | float,
) -> torch.Tensor:
    """Convert pelvis-frame poses `(N, 2, 7)` wxyz into the upright stance frame at `(pelvis_xy, stance_z, yaw)`."""
    # World pose from current pelvis
    p_w = root_pos[:, None, :] + quat_apply(root_quat[:, None, :].expand(-1, 2, -1), ee_b_wxyz[..., :3])
    q_w = quat_unique(quat_mul(root_quat[:, None, :].expand(-1, 2, -1), ee_b_wxyz[..., 3:]))
    # Stance frame origin & upright yaw-only orientation
    s_pos = root_pos.clone()
    s_pos[:, 2] = stance_z
    s_quat = yaw_quat(root_quat)
    s_q_exp = s_quat[:, None, :].expand(-1, 2, -1)
    p_s = quat_apply_inverse(s_q_exp, p_w - s_pos[:, None, :])
    q_s = quat_unique(quat_mul(quat_conjugate(s_q_exp), q_w))
    return torch.cat([p_s, q_s], dim=-1)


def _from_stance_to_pelvis(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    goal_v_wxyz: torch.Tensor,
    stance_z: torch.Tensor | float,
) -> torch.Tensor:
    """Convert stance-frame poses `(N, 2, 7)` wxyz into the current pelvis frame `(N, 2, 7)` wxyz."""
    s_pos = root_pos.clone()
    s_pos[:, 2] = stance_z
    s_quat = yaw_quat(root_quat)
    s_q_exp = s_quat[:, None, :].expand(-1, 2, -1)
    p_w = s_pos[:, None, :] + quat_apply(s_q_exp, goal_v_wxyz[..., :3])
    q_w = quat_unique(quat_mul(s_q_exp, goal_v_wxyz[..., 3:]))
    r_q_exp = root_quat[:, None, :].expand(-1, 2, -1)
    p_b = quat_apply_inverse(r_q_exp, p_w - root_pos[:, None, :])
    q_b = quat_unique(quat_mul(quat_conjugate(r_q_exp), q_w))
    return torch.cat([p_b, q_b], dim=-1)


class MotionReferenceCommand(CommandTerm):
    """Drives `base_velocity` and `arm_targets` from a GPU-resident `MotionLibrary` every policy step."""

    cfg: "MotionReferenceCommandCfg"

    def __init__(self, cfg: "MotionReferenceCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._robot: Articulation = env.scene[cfg.asset_name]
        self._lib = MotionLibrary(cfg.motion_file, device=self.device)
        self._sampler = self._lib.make_return_sampler(bin_s=cfg.return_bin_s, min_tail_s=cfg.min_tail_s)

        # Map robot articulation joint indices in Unitree motor order (27 body joints)
        self._joint_ids = torch.tensor(
            self._robot.find_joints(list(ALL_JOINT_NAMES), preserve_order=True)[0],
            dtype=torch.long,
            device=self.device,
        )
        self._tracked_body_ids = torch.tensor(
            self._robot.find_bodies(list(TRACKED_BODIES), preserve_order=True)[0],
            dtype=torch.long,
            device=self.device,
        )
        self._leg_body_slice = slice(0, len(LEG_TRACKED_BODIES))
        self._upper_body_slice = slice(len(LEG_TRACKED_BODIES), len(TRACKED_BODIES))
        self._foot_body_ids = torch.tensor(
            self._robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)[0],
            dtype=torch.long,
            device=self.device,
        )
        self._foot_ref_idx = torch.tensor(
            [TRACKED_BODIES.index("left_ankle_roll_link"), TRACKED_BODIES.index("right_ankle_roll_link")],
            dtype=torch.long,
            device=self.device,
        )

        # Per-env motion playback state (recorded cleanly by wm/state_spec.py)
        self.clip_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.frame_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.bin_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.mode_b = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.hold_timer = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.hold_goal_v = torch.zeros(self.num_envs, 2, 7, dtype=torch.float32, device=self.device)
        self.hold_goal_v[..., 3] = 1.0  # unit wxyz
        self.origin_xy_offset = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.ep_return = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._initialized = False

        # Optional canonical lead-foot index for Stage-1b DAgger stand->walk initiation (breaks L/R symmetry at v=0)
        self._left_lead_start_clips = torch.empty(0, dtype=torch.long, device=self.device)
        if cfg.canonical_start_foot:
            left_clips = []
            cmd_cpu = self._lib.cmd_vel.detach().cpu()
            fc_cpu = self._lib.foot_contact.detach().cpu()
            cs = self._lib.clip_starts.detach().cpu().tolist()
            ce = self._lib.clip_ends.detach().cpu().tolist()
            for cid, (s0, e0) in enumerate(zip(cs, ce)):
                if self._lib.clip_sources[cid] == "synthetic":
                    continue
                if e0 - s0 < 150:
                    continue
                if float(cmd_cpu[s0].norm().item()) >= 0.08:
                    continue
                seg_cmd = cmd_cpu[s0 : min(e0, s0 + 400)]
                if float(seg_cmd[:, 0].abs().max().item()) < 0.20:
                    continue
                seg_fc = fc_cpu[s0 : min(e0, s0 + 400)]
                l_air = (seg_fc[:, 0] < 0.5).nonzero(as_tuple=True)[0]
                r_air = (seg_fc[:, 1] < 0.5).nonzero(as_tuple=True)[0]
                l_first = int(l_air[0].item()) if len(l_air) > 0 else 10**9
                r_first = int(r_air[0].item()) if len(r_air) > 0 else 10**9
                if l_first < r_first and l_first < 350:
                    left_clips.append(cid)
            if left_clips:
                self._left_lead_start_clips = torch.tensor(left_clips, dtype=torch.long, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._lib.cmd_vel[self.frame_id]

    @property
    def lib(self) -> MotionLibrary:
        return self._lib

    def sample_reset_frames(self, env_ids: torch.Tensor) -> None:
        """Sample new (clip_id, frame_id, bin_id) for `env_ids` and update ReturnSampler from finished episodes."""
        if self._initialized and len(env_ids) > 0:
            self._sampler.update(self.bin_id[env_ids], self.ep_return[env_ids])
        self.ep_return[env_ids] = 0.0
        n = len(env_ids)
        if n == 0:
            return
        cids, fids, bids = self._sampler.sample(n)
        # Start a fraction of natural clips at frame 0 so stand-to-walk initiation from v=0 is practiced directly
        start_zero = torch.rand(n, device=self.device) < self.cfg.start_zero_prob
        if start_zero.any():
            if self.cfg.canonical_start_foot and len(self._left_lead_start_clips) > 0:
                nz = int(start_zero.sum().item())
                pick = torch.randint(len(self._left_lead_start_clips), (nz,), device=self.device)
                cids[start_zero] = self._left_lead_start_clips[pick]
            fids[start_zero] = self._lib.clip_starts[cids[start_zero]]
        # Optional forced share of synthetic pre-pose/stand clips to keep calm engage well represented
        if self.cfg.synthetic_share > 0.0 and len(self._lib.synthetic_clip_ids) > 0:
            use_syn = torch.rand(n, device=self.device) < self.cfg.synthetic_share
            n_syn = int(use_syn.sum().item())
            if n_syn > 0:
                syn_idx = torch.randint(len(self._lib.synthetic_clip_ids), (n_syn,), device=self.device)
                syn_cids = self._lib.synthetic_clip_ids[syn_idx]
                cids[use_syn] = syn_cids
                # Start pre-pose clips at frame 0 half the time so the exact engage transition is practiced
                s0 = self._lib.clip_starts[syn_cids]
                L = (self._lib.clip_lengths[syn_cids] - self._sampler.min_tail).clamp(min=1)
                rand_off = (torch.rand(n_syn, device=self.device) * L.float()).long()
                at_zero = torch.rand(n_syn, device=self.device) < 0.5
                fids[use_syn] = s0 + torch.where(at_zero, torch.zeros_like(rand_off), rand_off)
        self.clip_id[env_ids] = cids
        self.frame_id[env_ids] = fids
        self.bin_id[env_ids] = bids
        self.mode_b[env_ids] = torch.rand(n, device=self.device) < self.cfg.discrete_hold_prob
        self.hold_timer[env_ids] = 0.0
        self._initialized = True

    def _resample_command(self, env_ids: Sequence[int]):
        # Resets are driven by `pretrain_reset_to_motion` event (so PhysX state & frame_id stay locked);
        # here we only sync command targets for newly reset envs.
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if not self._initialized:
            self.sample_reset_frames(ids)
        self._snapshot_mode_b_goals(ids)
        self._push_commands_to_managers(ids_for_draw=ids)

    def _snapshot_mode_b_goals(self, env_ids: torch.Tensor) -> None:
        """For Mode-B envs whose hold timer expired, sample a future reference wrist pose in stance frame."""
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dur = torch.empty(n, device=self.device).uniform_(*self.cfg.hold_time_range)
        self.hold_timer[env_ids] = dur
        # Target pose is the reference wrist pose halfway to full hold duration ahead (clamped to clip end)
        look_steps = (dur * self._lib.fps * 0.5).long().clamp(min=10)
        lo = self._lib.clip_starts[self.clip_id[env_ids]]
        hi = self._lib.clip_ends[self.clip_id[env_ids]] - 1
        tgt_f = torch.clamp(self.frame_id[env_ids] + look_steps, min=lo, max=hi)
        pos_b = self._lib.ee_pos_b[tgt_f]
        quat_wxyz = quat_xyzw_to_wxyz(self._lib.ee_quat_b_xyzw[tgt_f])
        ee_b_wxyz = torch.cat([pos_b, quat_wxyz], dim=-1)
        root_pos = self._robot.data.root_pos_w[env_ids]
        root_quat = self._robot.data.root_quat_w[env_ids]
        arm_cmd = self._env.command_manager.get_term("arm_targets")
        stance_z = ground_height(self._env)[env_ids] + arm_cmd.cfg.stance_height
        self.hold_goal_v[env_ids] = _to_stance_frame(root_pos, root_quat, ee_b_wxyz, stance_z)

    def _push_commands_to_managers(self, ids_for_draw: torch.Tensor | None = None) -> None:
        """Inject reference velocity, contact-aligned gait phase, and pelvis-frame EE targets into Paper-v0 managers."""
        vel_cmd = self._env.command_manager.get_term("base_velocity")
        arm_cmd = self._env.command_manager.get_term("arm_targets")

        ref_vel = self._lib.cmd_vel[self.frame_id]
        vel_cmd.vel_command_b[:] = ref_vel
        vel_cmd.vel_command_filtered[:] = ref_vel
        vel_cmd.is_standing_env[:] = ref_vel.norm(dim=-1) < self._env.cfg.zero_cmd_eps
        vel_cmd.motion_gait_phase = self._lib.gait_phase[self.frame_id]

        root_pos = self._robot.data.root_pos_w
        root_quat = self._robot.data.root_quat_w
        stance_z = ground_height(self._env) + arm_cmd.cfg.stance_height

        # Mode A: continuous short-lookahead reference wrist pose in pelvis frame
        f_look = self._lib.clamp_future_frame(self.clip_id, self.frame_id, self.cfg.lookahead_steps)
        pos_a = self._lib.ee_pos_b[f_look]
        quat_a_wxyz = quat_xyzw_to_wxyz(self._lib.ee_quat_b_xyzw[f_look])
        ee_a = torch.cat([pos_a, quat_a_wxyz], dim=-1)  # (N, 2, 7) wxyz
        goal_v_a = _to_stance_frame(root_pos, root_quat, ee_a, stance_z)

        # Mode B: discrete stance-frame hold re-expressed into live pelvis frame
        ee_b = _from_stance_to_pelvis(root_pos, root_quat, self.hold_goal_v, stance_z)
        target_b = torch.where(self.mode_b[:, None, None], ee_b, ee_a)
        target_v = torch.where(self.mode_b[:, None, None], self.hold_goal_v, goal_v_a)

        arm_cmd.arm_mode[:] = True
        arm_cmd.rest_goal[:] = False
        arm_cmd.held[:] = False
        arm_cmd.believed_b[:] = target_b
        arm_cmd.goal_v[:] = target_v
        arm_cmd.invalidate_errors()

        # Re-solve coupled 15-DoF IK seed_q cleanly for IKPostureArmAction
        if ids_for_draw is not None and len(ids_for_draw) > 0:
            arm_cmd.seed_q[ids_for_draw] = self._lib.joint_pos[self.frame_id[ids_for_draw], 12:27]
        seed = arm_cmd._solve(arm_cmd.believed_b, arm_cmd.seed_q, arm_cmd.cfg.step_solve_iters)
        arm_cmd.seed_q[:] = seed
        p, _ = arm_cmd._kin._arm_links(seed.to(arm_cmd._kin.dtype))
        arm_cmd.seed_error[:] = (p[:, :, 6].to(arm_cmd.believed_b.dtype) - arm_cmd.believed_b[..., :3]).norm(dim=-1).amax(dim=1)

    def _update_command(self):
        # Advance playback frame by 1 policy step (100 Hz)
        hi = self._lib.clip_ends[self.clip_id] - 1
        self.frame_id = torch.minimum(self.frame_id + 1, hi)

        # Decrement Mode-B hold timers and snapshot new stance-frame holds when expired
        self.hold_timer -= self._env.step_dt
        expired = self.mode_b & (self.hold_timer <= 0.0)
        if expired.any():
            self._snapshot_mode_b_goals(expired.nonzero(as_tuple=True)[0])

        self._push_commands_to_managers()

    def _update_metrics(self):
        # Track approximate undiscounted survival return for ReturnSampler
        q = self._robot.data.joint_pos[:, self._joint_ids]
        q_ref = self._lib.joint_pos[self.frame_id]
        q_err = (q - q_ref).square().mean(dim=-1).sqrt()
        self.ep_return += torch.exp(-q_err / 0.25) * self._env.step_dt
        self.metrics["ref_joint_err_rad"] = q_err


@configclass
class MotionReferenceCommandCfg(CommandTermCfg):
    class_type: type = MotionReferenceCommand
    asset_name: str = "robot"
    motion_file: str = "logs/motion_cache/lafan1_100hz.pt"
    resampling_time_range: tuple[float, float] = (1e6, 1e6)  # resets handled at episode reset
    return_bin_s: float = 1.0
    min_tail_s: float = 1.0
    synthetic_share: float = 0.12          # 12% of resets sample pre-pose / stand-reach clips
    start_zero_prob: float = 0.15          # 15% of natural resets start at frame 0 (stand->walk)
    canonical_start_foot: bool = False     # Stage-1b DAgger only: canonicalize stand->walk starts to left-foot-first
    discrete_hold_prob: float = 0.50       # 50% Mode B (discrete stance-frame holds), 50% Mode A (lookahead)
    lookahead_steps: int = 5               # 0.05 s lookahead in Mode A
    hold_time_range: tuple[float, float] = (1.0, 3.0)
    stance_height: float = 0.9798


# ---------------------------------------------------------------------------
# Reset Event (Reference-State Initialization)
# ---------------------------------------------------------------------------

def pretrain_reset_to_motion(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "motion_ref",
    pos_noise: float = 0.02,
    vel_noise: float = 0.05,
) -> None:
    """Reset `env_ids` to sampled reference motion states (RSI) directly in PhysX."""
    if len(env_ids) == 0:
        return
    robot: Articulation = env.scene[asset_cfg.name]
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    ref.sample_reset_frames(env_ids)

    fids = ref.frame_id[env_ids]
    lib = ref.lib

    # Root pose & velocity (placed on env origins)
    root_pos = lib.root_pos_w[fids].clone()
    ref.origin_xy_offset[env_ids] = env.scene.env_origins[env_ids, :2] - root_pos[:, :2]
    root_pos[:, :2] = env.scene.env_origins[env_ids, :2]
    root_pos[:, 2] += env.scene.env_origins[env_ids, 2]
    root_quat = lib.root_quat_wxyz[fids].clone()
    root_lin_vel = lib.root_lin_vel_w[fids].clone()
    root_ang_vel = lib.root_ang_vel_w[fids].clone()

    if pos_noise > 0.0:
        root_pos[:, 2] += torch.empty(len(env_ids), device=env.device).uniform_(-0.01, 0.01)
    if vel_noise > 0.0:
        root_lin_vel += torch.empty_like(root_lin_vel).uniform_(-vel_noise, vel_noise)

    root_state = torch.cat([root_pos, root_quat, root_lin_vel, root_ang_vel], dim=-1)
    robot.write_root_state_to_sim(root_state, env_ids=env_ids)

    # Joint positions & velocities (27 body joints in Unitree order; grippers stay at default 0)
    q_full = robot.data.default_joint_pos[env_ids].clone()
    qd_full = torch.zeros_like(q_full)
    q_ref = lib.joint_pos[fids]
    qd_ref = lib.joint_vel[fids]
    if pos_noise > 0.0:
        q_ref = q_ref + torch.empty_like(q_ref).uniform_(-pos_noise, pos_noise)
    # Respect measured joint limits
    lim = robot.data.joint_pos_limits[env_ids][:, ref._joint_ids]
    q_ref = torch.clamp(q_ref, lim[..., 0] + 0.01, lim[..., 1] - 0.01)
    q_full[:, ref._joint_ids] = q_ref
    qd_full[:, ref._joint_ids] = qd_ref
    robot.write_joint_state_to_sim(q_full, qd_full, env_ids=env_ids)


# ---------------------------------------------------------------------------
# Stage-1 Tracking Rewards (BeyondMimic / SuperMimic Two-Agent Split)
# ---------------------------------------------------------------------------

def ref_root_vel_exp(env: ManagerBasedRLEnv, command_name: str = "motion_ref", lin_std: float = 0.25, ang_std: float = 0.40) -> torch.Tensor:
    """Heading-frame planar velocity + yaw-rate tracking against reference command (legs shared task term)."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    robot = ref._robot
    cmd = ref.lib.cmd_vel[ref.frame_id]
    v_h = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), robot.data.root_lin_vel_w)
    lin_err_sq = (v_h[:, :2] - cmd[:, :2]).square().sum(dim=-1)
    ang_err_sq = (robot.data.root_ang_vel_w[:, 2] - cmd[:, 2]).square()
    return 0.6 * torch.exp(-lin_err_sq / (lin_std * lin_std)) + 0.4 * torch.exp(-ang_err_sq / (ang_std * ang_std))


def ref_root_xy_exp(env: ManagerBasedRLEnv, command_name: str = "motion_ref", std: float = 0.25) -> torch.Tensor:
    """Anchored world-XY displacement tracking against the reference clip (prevents standing-still collapse)."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    xy_ref = ref.lib.root_pos_w[ref.frame_id, :2] + ref.origin_xy_offset
    err_sq = (ref._robot.data.root_pos_w[:, :2] - xy_ref).square().sum(dim=-1)
    return torch.exp(-err_sq / (std * std))


def ref_pelvis_pose_exp(env: ManagerBasedRLEnv, command_name: str = "motion_ref", z_std: float = 0.10, ori_std: float = 0.25) -> torch.Tensor:
    """Pelvis height + roll/pitch tilt tracking against reference (yaw-invariant)."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    robot = ref._robot
    z_ref = ref.lib.root_pos_w[ref.frame_id, 2]
    z_cur = robot.data.root_pos_w[:, 2] - ground_height(env)
    z_err_sq = (z_cur - z_ref).square()

    g_w = torch.tensor([[0.0, 0.0, -1.0]], device=env.device).expand(env.num_envs, -1)
    g_cur = quat_apply_inverse(robot.data.root_quat_w, g_w)
    g_ref = quat_apply_inverse(ref.lib.root_quat_wxyz[ref.frame_id], g_w)
    ori_err_sq = (g_cur - g_ref).square().sum(dim=-1)
    return 0.5 * torch.exp(-z_err_sq / (z_std * z_std)) + 0.5 * torch.exp(-ori_err_sq / (ori_std * ori_std))


def ref_leg_joints_exp(env: ManagerBasedRLEnv, command_name: str = "motion_ref", std: float = 0.25) -> torch.Tensor:
    """Lower-body 12-joint position tracking kernel."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    q = ref._robot.data.joint_pos[:, ref._joint_ids[:12]]
    q_ref = ref.lib.joint_pos[ref.frame_id, :12]
    return torch.exp(-(q - q_ref).square().mean(dim=-1) / (std * std))


def ref_leg_bodies_pos_exp(env: ManagerBasedRLEnv, command_name: str = "motion_ref", std: float = 0.15) -> torch.Tensor:
    """6 leg bodies pelvis-frame position tracking kernel (BeyondMimic body pos)."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    robot = ref._robot
    bids = ref._tracked_body_ids[ref._leg_body_slice]
    p_w = robot.data.body_pos_w[:, bids] - robot.data.root_pos_w[:, None, :]
    q_inv = robot.data.root_quat_w[:, None, :].expand(-1, len(bids), -1)
    p_b = quat_apply_inverse(q_inv, p_w)
    p_ref = ref.lib.body_pos_b[ref.frame_id][:, ref._leg_body_slice]
    err_sq = (p_b - p_ref).square().sum(dim=-1).mean(dim=-1)
    return torch.exp(-err_sq / (std * std))


def ref_feet_pos_exp(env: ManagerBasedRLEnv, command_name: str = "motion_ref", std: float = 0.04) -> torch.Tensor:
    """Dedicated left+right ankle pelvis-frame 3D position tracking kernel (sharp swing clearance)."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    robot = ref._robot
    bids = ref._foot_body_ids
    p_w = robot.data.body_pos_w[:, bids] - robot.data.root_pos_w[:, None, :]
    q_inv = robot.data.root_quat_w[:, None, :].expand(-1, 2, -1)
    p_b = quat_apply_inverse(q_inv, p_w)
    p_ref = ref.lib.body_pos_b[ref.frame_id][:, ref._foot_ref_idx]
    err_sq = (p_b - p_ref).square().sum(dim=-1).mean(dim=-1)
    return torch.exp(-err_sq / (std * std))


def ref_leg_bodies_vel_exp(env: ManagerBasedRLEnv, command_name: str = "motion_ref", std: float = 0.80) -> torch.Tensor:
    """6 leg bodies heading-frame linear velocity tracking kernel."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    robot = ref._robot
    bids = ref._tracked_body_ids[ref._leg_body_slice]
    # Rotate both actual and ref body velocities into each respective heading frame
    y_cur = yaw_quat(robot.data.root_quat_w)[:, None, :].expand(-1, len(bids), -1)
    y_ref = yaw_quat(ref.lib.root_quat_wxyz[ref.frame_id])[:, None, :].expand(-1, len(bids), -1)
    v_cur = quat_apply_inverse(y_cur, robot.data.body_lin_vel_w[:, bids])
    v_ref = quat_apply_inverse(y_ref, ref.lib.body_lin_vel_w[ref.frame_id][:, ref._leg_body_slice])
    err_sq = (v_cur - v_ref).square().sum(dim=-1).mean(dim=-1)
    return torch.exp(-err_sq / (std * std))


def ref_foot_contact_match(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "motion_ref",
    contact_threshold: float = 5.0,
) -> torch.Tensor:
    """Fraction of feet (0..1) matching the reference clip's ground contact mask."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, 2].amax(dim=1)
    in_contact = (forces > contact_threshold).float()
    ref_contact = ref.lib.foot_contact[ref.frame_id]
    return (1.0 - (in_contact - ref_contact).abs()).mean(dim=-1)


def ref_foot_slip_l2(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "motion_ref",
    contact_threshold: float = 5.0,
) -> torch.Tensor:
    """Stance-foot xy slip velocity squared (when reference foot is in contact)."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, 2].amax(dim=1)
    in_contact = (forces > contact_threshold).float()
    ref_contact = ref.lib.foot_contact[ref.frame_id]
    vel_xy_sq = ref._robot.data.body_lin_vel_w[:, ref._foot_body_ids, :2].square().sum(dim=-1)
    return (vel_xy_sq * torch.maximum(in_contact, ref_contact)).sum(dim=-1)


def ref_upper_joints_exp(
    env: ManagerBasedRLEnv,
    command_name: str = "motion_ref",
    std: float = 0.35,
    mode_b_scale: float = 0.20,
) -> torch.Tensor:
    """Upper-body 15-joint posture tracking (full weight in Mode A, gentle null-space prior in Mode B)."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    q = ref._robot.data.joint_pos[:, ref._joint_ids[12:27]]
    q_ref = ref.lib.joint_pos[ref.frame_id, 12:27]
    r = torch.exp(-(q - q_ref).square().mean(dim=-1) / (std * std))
    scale = torch.where(ref.mode_b, torch.full_like(r, mode_b_scale), torch.ones_like(r))
    return r * scale


# ---------------------------------------------------------------------------
# Stage-1 Privileged Critic Observations (NEVER exposed to deployed actors!)
# ---------------------------------------------------------------------------

def ref_root_vel_err_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref") -> torch.Tensor:
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    cmd = ref.lib.cmd_vel[ref.frame_id]
    v_h = quat_apply_inverse(yaw_quat(ref._robot.data.root_quat_w), ref._robot.data.root_lin_vel_w)
    return torch.stack([cmd[:, 0] - v_h[:, 0], cmd[:, 1] - v_h[:, 1], cmd[:, 2] - ref._robot.data.root_ang_vel_w[:, 2]], dim=-1)


def ref_pelvis_pose_err_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref") -> torch.Tensor:
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    dz = (ref.lib.root_pos_w[ref.frame_id, 2] - (ref._robot.data.root_pos_w[:, 2] - ground_height(env))).unsqueeze(-1)
    g_w = torch.tensor([[0.0, 0.0, -1.0]], device=env.device).expand(env.num_envs, -1)
    dg = quat_apply_inverse(ref.lib.root_quat_wxyz[ref.frame_id], g_w) - quat_apply_inverse(ref._robot.data.root_quat_w, g_w)
    return torch.cat([dz, dg], dim=-1)


def ref_joint_pos_err_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref") -> torch.Tensor:
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    return ref.lib.joint_pos[ref.frame_id] - ref._robot.data.joint_pos[:, ref._joint_ids]


def ref_future_cmd_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref", offsets: tuple[int, ...] = (10, 30)) -> torch.Tensor:
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    parts = [ref.lib.cmd_vel[ref.lib.clamp_future_frame(ref.clip_id, ref.frame_id, off)] for off in offsets]
    return torch.cat(parts, dim=-1)


def ref_future_q_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref", offsets: tuple[int, ...] = (10, 30)) -> torch.Tensor:
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    parts = [ref.lib.joint_pos[ref.lib.clamp_future_frame(ref.clip_id, ref.frame_id, off)] for off in offsets]
    return torch.cat(parts, dim=-1)


# ---------------------------------------------------------------------------
# True SuperMimic Tracker Observations & Clock-Free Student Phase Helpers
# ---------------------------------------------------------------------------

def zero_gait_phase_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Zero placeholder `(N, 2)` for clock-free teacher observations (no gait clock)."""
    return torch.zeros((env.num_envs, 2), device=env.device, dtype=torch.float32)


def _clockfree_rand_phase(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Per-step i.i.d. random gait phase `(N, 2)` when walking (`[0, 0]` when standing) during training.

    During non-training parity checks (`env.cfg.training == False`), returns the standard `leg_phase` so
    `evals/deploy/parity.py` matches `lmg_deploy` observation-by-observation while the policy remains clock-free.
    """
    if not getattr(env.cfg, "training", True):
        from .legs_rewards import leg_phase
        return leg_phase(env, command_name)
    step = getattr(env, "common_step_counter", -1)
    cached = getattr(env, "_clockfree_rand_phase", None)
    if cached is None or getattr(env, "_clockfree_rand_step", -2) != step or cached.shape[0] != env.num_envs:
        cmd = env.command_manager.get_command(command_name)
        standing = torch.norm(cmd[:, :3], dim=1) < env.cfg.zero_cmd_eps
        phi_l = torch.rand(env.num_envs, device=env.device, dtype=torch.float32)
        phi = torch.stack([phi_l, (phi_l + 0.5) % 1.0], dim=-1)
        phi = torch.where(standing.unsqueeze(-1), torch.zeros_like(phi), phi)
        env._clockfree_rand_phase = phi
        env._clockfree_rand_step = step
        cached = phi
    return cached


def random_gait_phase_sin_obs(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    return torch.sin(2.0 * math.pi * _clockfree_rand_phase(env, command_name))


def random_gait_phase_cos_obs(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    return torch.cos(2.0 * math.pi * _clockfree_rand_phase(env, command_name))


def ref_root_xy_err_h_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref", clip: float = 1.0) -> torch.Tensor:
    """Heading-frame `(xy_ref - xy_cur)` `(N, 2)` for the SuperMimic tracking teacher."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    xy_ref = ref.lib.root_pos_w[ref.frame_id, :2] + ref.origin_xy_offset
    dxy_w = xy_ref - ref._robot.data.root_pos_w[:, :2]
    dxyz_w = torch.cat([dxy_w, torch.zeros_like(dxy_w[:, :1])], dim=-1)
    dxyz_h = quat_apply_inverse(yaw_quat(ref._robot.data.root_quat_w), dxyz_w)
    return torch.clamp(dxyz_h[:, :2], -clip, clip)


def ref_leg_joint_err_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref") -> torch.Tensor:
    """Reference minus current 12 leg joint angles `(N, 12)`."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    return ref.lib.joint_pos[ref.frame_id, :12] - ref._robot.data.joint_pos[:, ref._joint_ids[:12]]


def ref_leg_joint_vel_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref") -> torch.Tensor:
    """Reference 12 leg joint velocities `(N, 12)`."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    return ref.lib.joint_vel[ref.frame_id, :12]


def ref_future_leg_q_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref", offset: int = 10) -> torch.Tensor:
    """Future reference 12 leg joint angles at `t + offset` `(N, 12)`."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    f = ref.lib.clamp_future_frame(ref.clip_id, ref.frame_id, offset)
    return ref.lib.joint_pos[f, :12]


def ref_foot_contact_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref") -> torch.Tensor:
    """Reference `[left, right]` foot ground contact mask `(N, 2)`."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    return ref.lib.foot_contact[ref.frame_id]


def ref_future_vel_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref", offset: int = 15) -> torch.Tensor:
    """Future reference heading-frame velocity command `(vx, vy, wz)` at `t + offset` `(N, 3)`."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    f = ref.lib.clamp_future_frame(ref.clip_id, ref.frame_id, offset)
    return ref.lib.cmd_vel[f]


def ref_upper_joint_err_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref") -> torch.Tensor:
    """Reference minus current 15 upper-body joint angles `(N, 15)`."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    return ref.lib.joint_pos[ref.frame_id, 12:27] - ref._robot.data.joint_pos[:, ref._joint_ids[12:27]]


def ref_future_upper_q_obs(env: ManagerBasedRLEnv, command_name: str = "motion_ref", offset: int = 10) -> torch.Tensor:
    """Future reference 15 upper-body joint angles at `t + offset` `(N, 15)`."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    f = ref.lib.clamp_future_frame(ref.clip_id, ref.frame_id, offset)
    return ref.lib.joint_pos[f, 12:27]


def ref_leg_phase_desync(env: ManagerBasedRLEnv, command_name: str = "motion_ref", max_rms: float = 0.65) -> torch.Tensor:
    """Terminate/reset DAgger student rollouts that drift out of gait phase with the reference clip."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    q_err = ref.lib.joint_pos[ref.frame_id, :12] - ref._robot.data.joint_pos[:, ref._joint_ids[:12]]
    rms = q_err.square().mean(dim=-1).sqrt()
    free = env.support_share() <= 0.0
    return free & (rms > max_rms)


# ---------------------------------------------------------------------------
# Stage-1 Terminations
# ---------------------------------------------------------------------------

def ref_height_deviation(env: ManagerBasedRLEnv, command_name: str = "motion_ref", max_dev: float = 0.25) -> torch.Tensor:
    """Terminate when pelvis height deviates from reference beyond `max_dev` (SuperMimic Appendix A)."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    z_cur = ref._robot.data.root_pos_w[:, 2] - ground_height(env)
    z_ref = ref.lib.root_pos_w[ref.frame_id, 2]
    free = env.support_share() <= 0.0
    return free & ((z_cur - z_ref).abs() > max_dev)


def ref_xy_deviation(env: ManagerBasedRLEnv, command_name: str = "motion_ref", max_dev: float = 0.60) -> torch.Tensor:
    """Terminate when horizontal pelvis displacement lags/drifts past `max_dev` from reference (BeyondMimic/SuperMimic)."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    xy_ref = ref.lib.root_pos_w[ref.frame_id, :2] + ref.origin_xy_offset
    free = env.support_share() <= 0.0
    return free & ((ref._robot.data.root_pos_w[:, :2] - xy_ref).norm(dim=-1) > max_dev)


def motion_clip_ended(env: ManagerBasedRLEnv, command_name: str = "motion_ref") -> torch.Tensor:
    """Time-out when reaching the end of the current motion clip."""
    ref: MotionReferenceCommand = env.command_manager.get_term(command_name)
    return ref.frame_id >= (ref.lib.clip_ends[ref.clip_id] - 2)
