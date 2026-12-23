"""Commands for the two-agent task: the legs' velocity command, the arms' wrist-pose goals and the reward-share weights.

The three run side by side on their own timers: the velocity command (ModalVelocityCommand) never waits for an arm
goal, and an arm goal (ArmTargetsCommand) rides along with the pelvis on the stance frame at its height over the
ground whatever the legs do. Every arm command is a pose in the pelvis frame: what the policies see.
"""

from __future__ import annotations

import json
import math
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    combine_frame_transforms,
    quat_error_magnitude,
    quat_mul,
    quat_unique,
    subtract_frame_transforms,
    yaw_quat,
)

from locomanipulation_game.assets import h1_2_colliders
from locomanipulation_game.assets.h1_2 import FOOT_LINK_NAMES, STANCE_PELVIS_HEIGHT

from ..terrain import ground_height
from .heading_hold import heading_error, heading_hold_active
from .arm_hold import ArmHold
from .body_shapes import BodyShapes, crouch_angles, table_shapes
from .arm_kinematics import ArmKinematics, draw_torso_pairs, matrix_from_quat, rotation_error, sort_by_torso
from .goal_widening import GoalWidening
from .legs_rewards import standing_command
from .warm_start_ramp import (filter_rows, goal_angles, goal_ramp as _goal_ramp, goal_select_scale, goal_torso_tol,
                              torso_bounds, torso_window, warm_start_row_mask)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

__all__ = [
    "ArmTargetsCommand",
    "ArmTargetsCommandCfg",
    "ModalVelocityCommand",
    "ModalVelocityCommandCfg",
    "RewardShareCommand",
    "RewardShareCommandCfg",
]


HOLD_LOG = ("goal", "held", "released", "offset", "belief_error", "held_error", "standing", "standing_error")


def _apply(pos_a, quat_a, pose_b):
    """T_a o pose_b for (N, 3) / (N, 4) frames and (N, A, 7) poses."""
    n, a = pose_b.shape[:2]
    pos, rot = combine_frame_transforms(
        pos_a.unsqueeze(1).expand(n, a, 3).reshape(-1, 3),
        quat_a.unsqueeze(1).expand(n, a, 4).reshape(-1, 4),
        pose_b[..., :3].reshape(-1, 3),
        pose_b[..., 3:].reshape(-1, 4),
    )
    return torch.cat([pos, rot], dim=-1).view(n, a, 7)


def _relative(pos_a, quat_a, pose_w):
    """T_a^-1 o pose_w for (N, 3) / (N, 4) frames and (N, A, 7) poses, qw >= 0."""
    n, a = pose_w.shape[:2]
    pos, rot = subtract_frame_transforms(
        pos_a.unsqueeze(1).expand(n, a, 3).reshape(-1, 3),
        quat_a.unsqueeze(1).expand(n, a, 4).reshape(-1, 4),
        pose_w[..., :3].reshape(-1, 3),
        pose_w[..., 3:].reshape(-1, 4),
    )
    return torch.cat([pos, quat_unique(rot)], dim=-1).view(n, a, 7)


def _add_weighted_mean(extras: dict, key: str, total: torch.Tensor, count: torch.Tensor):
    """extras[key] = sum(total) / sum(count) over the logged envs; left out when none had a counted step."""
    steps = count.sum().item()
    if steps > 0:
        extras[key] = total.sum().item() / steps


class ModalVelocityCommand(UniformVelocityCommand):
    """UniformVelocityCommand drawn in the paper's modes, low-passed, with tracking-kernel curriculum, tracking
    metrics, and optional standing pose target.

    **Modes.** A resample is a stand (zero command) with probability rel_standing_envs. A moving command is, with
    probability pure_longitudinal_prob, a walk forward or backward (|vx| in pure_longitudinal_speed), with
    pure_lateral_prob a sideways walk (|vy| in pure_lateral_speed), with pure_turn_prob a turn in place (|yaw rate|
    in pure_turn_speed), each with a random sign, and otherwise uniform over cfg.ranges on all three axes.

    **Stops.** A resample that follows a walk (the ending raw command's norm over vx, vy, wz above
    stop_after_walk_speed) is, with probability stop_after_walk_prob, a stand held for stop_time_range s.

    **Short moves.** Once clean_stops is on (the env sets it), a moving command is, with probability short_move_prob, a
    short walk along x or y or a turn in place (short_move_speed, short_turn_speed, random sign) held for
    short_move_time_range s and always followed by a stand of short_stop_time_range s: the skills' servo moves. The stand's pose target
    (below) pays for stopping where the low-passed command's integral ends. With short_move_keep_target that target starts
    at the move's start, applies through the move and is kept through the stop: the robot is to end where the whole
    command asked it to, not where it happens to be when the stop begins.

    **Filter.** `command`, what the observations, the tracking rewards, the gait clock and the metrics read, is the
    sampled command vel_command_b through a first-order low-pass with time constant command_filter_tau (sport mode's
    response), stepped once per policy step and zeroed at reset; 0: no filter.

    **Window & kernels.** The pelvis velocity (vx, vy, wz) and the command are each averaged over the last gait cycle
    (gait_period). The tracking rewards read lin_vel_std and ang_vel_std, narrowed by _judge_kernels.

    **Pose target.** With pose_target, every stand carries a virtual target for the pelvis's horizontal pose (x, y,
    yaw in world): the pelvis's pose at the command's first step, advanced every step by the low-passed command
    integrated in the target's own heading. pose_target_error() gives the pelvis's distance and yaw error to it.

    **Heading hold.** Every command, walks too, carries that target (reset to the pelvis's pose at the command's first
    step); its yaw is the integral of the low-passed commanded yaw rate. heading_hold_error() gives the pelvis's
    heading less it on walks of pure translation (the sampled command at least heading_hold_min_speed in xy, at most
    heading_hold_max_wz in yaw), for mdp.heading_hold_exp: a straight walk keeps its heading.
    """

    cfg: ModalVelocityCommandCfg

    def __init__(self, cfg: ModalVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        zeros = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        self._nav_steps, self._nav_err_xy, self._nav_err_yaw = zeros(), zeros(), zeros()
        self._walk_steps, self._walk_cos = zeros(), zeros()
        self._knee_ids = self.robot.find_joints(".*_knee_joint")[0]
        self._stand_steps, self._stand_knee, self._move_steps, self._move_knee = zeros(), zeros(), zeros(), zeros()
        # -- the gait-cycle window: velocity (vx, vy, wz) and command, newest at _slot - 1
        self._window = max(int(round(env.cfg.gait_period / env.step_dt)), 1)
        self._vel_samples = torch.zeros(self.num_envs, self._window, 3, device=self.device)
        self._cmd_samples = torch.zeros(self.num_envs, self._window, 3, device=self.device)
        self._count = zeros()
        self._slot = 0
        # -- tracking-kernel curriculum: per-env sums over the current segment
        self._seg_steps, self._seg_err_xy, self._seg_err_yaw = zeros(), zeros(), zeros()
        self._seg_cmd = torch.zeros(self.num_envs, 3, device=self.device)
        self.lin_kernel_stage = 0
        self.ang_kernel_stage = 0
        self._kernel_counts = {k: torch.zeros(2, device=self.device) for k in ("lin", "ang")}  # hits, judged
        self.lin_kernel_window_share = torch.tensor(float("nan"), device=self.device)
        self.ang_kernel_window_share = torch.tensor(float("nan"), device=self.device)
        # -- the command low-pass: one step of tau per policy step
        self.vel_command_filtered = torch.zeros_like(self.vel_command_b)
        self._filter_alpha = 1.0 - math.exp(-env.step_dt / cfg.command_filter_tau) if cfg.command_filter_tau > 0 else 1.0
        # -- sport-mode metrics: steps since the last resample, the sample rings
        self._since_cmd = zeros()
        self._settle_steps = int(round(cfg.sport_settle_s / env.step_dt))
        self._env_ids = torch.arange(self.num_envs, device=self.device)
        self._rings = {key: [torch.zeros(cfg.sport_metric_samples, 2, device=self.device), 0, 0]
                       for key in ("all", "lin", "ang")}
        self.stops_after_walk = 0  # stands drawn after a walk (stop_after_walk_prob), since the start
        # -- modes: 0 walk, 1 stand
        self.mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.after_walk = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # a stand following a walk
        self.clean_stops = False  # the short moves are drawn (set by the env: cfg.late_parts_delay_steps)
        self.short_move = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.after_short = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # a stand following one
        self.drawn = {"walk": 0, "stand": 0}
        # -- the pose target (x, y, yaw, world), the pose at the command's start, set at its first step (fresh)
        self.pose_target = torch.zeros(self.num_envs, 3, device=self.device)
        self.pose_start = torch.zeros(self.num_envs, 3, device=self.device)
        self._pose_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._pose_sums = {key: zeros() for key in ("stand_n", "stand_pos", "stand_yaw",
                                                     "walkstop_n", "walkstop_travel", "walkstop_pos", "walkstop_yaw",
                                                     "shortstop_n", "shortstop_pos", "shortstop_yaw",
                                                     "heading_n", "heading_yaw")}

    @property
    def command(self) -> torch.Tensor:
        """The command the policies and rewards see: the filtered one with command_filter_tau, else the sampled one."""
        return self.vel_command_filtered if self.cfg.command_filter_tau > 0 else self.vel_command_b

    @property
    def lin_vel_std(self) -> float:
        return self.cfg.lin_vel_stds[self.lin_kernel_stage]

    @property
    def ang_vel_std(self) -> float:
        return self.cfg.ang_vel_stds[self.ang_kernel_stage]

    def _end_segments(self, env_ids: torch.Tensor, fell: torch.Tensor | None = None):
        """Judge the segments of env_ids that had steps, then clear their sums."""
        steps = self._seg_steps[env_ids]
        had = steps > 0
        if fell is None:
            fell = torch.zeros_like(had)
        cmd = self._seg_cmd[env_ids]
        min_speed = self.cfg.min_cos_speed
        for key, err, commanded, std in (
            ("lin", self._seg_err_xy, torch.norm(cmd[:, :2], dim=-1) >= min_speed, self.lin_vel_std),
            ("ang", self._seg_err_yaw, torch.abs(cmd[:, 2]) >= min_speed, self.ang_vel_std),
        ):
            judged = had & commanded & ~self.short_move[env_ids]  # too short to tell; standing still could pass
            hit = judged & ~fell & (err[env_ids] / steps.clamp(min=1.0) < std)
            self._kernel_counts[key] += torch.stack([hit.sum(), judged.sum()]).float()
        self._seg_steps[env_ids] = 0.0
        self._seg_err_xy[env_ids] = 0.0
        self._seg_err_yaw[env_ids] = 0.0
        self._judge_kernels()

    def _judge_kernels(self):
        cfg = self.cfg
        for key, stds in (("lin", cfg.lin_vel_stds), ("ang", cfg.ang_vel_stds)):
            counts = self._kernel_counts[key]
            if counts[1].item() < cfg.kernel_window_segments:
                continue
            share = counts[0] / counts[1]
            stage = getattr(self, f"{key}_kernel_stage")
            if share.item() >= cfg.kernel_promote_share and stage < len(stds) - 1:
                stage += 1
            elif share.item() < cfg.kernel_demote_share and stage > 0:
                stage -= 1
            setattr(self, f"{key}_kernel_stage", stage)
            setattr(self, f"{key}_kernel_window_share", share)
            counts.zero_()

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"lin_kernel_stage": torch.tensor(self.lin_kernel_stage), "ang_kernel_stage": torch.tensor(self.ang_kernel_stage)}

    def load_state_dict(self, state: dict[str, torch.Tensor]):
        self.lin_kernel_stage = min(max(int(state["lin_kernel_stage"]), 0), len(self.cfg.lin_vel_stds) - 1)
        self.ang_kernel_stage = min(max(int(state["ang_kernel_stage"]), 0), len(self.cfg.ang_vel_stds) - 1)

    def pelvis_pose(self) -> torch.Tensor:
        """(num_envs, 3): the pelvis's horizontal pose in the world, x, y (m) and yaw (rad)."""
        data = self.robot.data
        q = data.root_quat_w
        yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        return torch.cat([data.root_pos_w[:, :2], yaw.unsqueeze(1)], dim=1)

    def pose_target_error(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per env the pelvis's horizontal distance (m) and absolute yaw error (rad) to the pose target, and whether
        the target applies (pose_target on a stand command, with short_move_keep_target on a short move too)."""
        pose = self.pelvis_pose()
        dist = torch.norm(pose[:, :2] - self.pose_target[:, :2], dim=1)
        yaw = torch.atan2(torch.sin(pose[:, 2] - self.pose_target[:, 2]), torch.cos(pose[:, 2] - self.pose_target[:, 2]))
        applies = self.mode == 1
        if self.cfg.short_move_keep_target:
            applies = applies | self.short_move
        active = applies & ~self._pose_fresh if self.cfg.pose_target else torch.zeros_like(self._pose_fresh)
        return dist, yaw.abs(), active

    def heading_hold_error(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per env the pelvis's heading less the pose target's (rad, wrapped) and whether the heading hold applies
        (the class doc: a walk of pure translation, past its first step)."""
        if not self.cfg.pose_target:
            raise ValueError("heading_hold_error needs pose_target (the integrated target heading)")
        error = heading_error(self.pelvis_pose()[:, 2], self.pose_target[:, 2])
        active = heading_hold_active(self.vel_command_b, self.mode == 0, self._pose_fresh,
                                     self.cfg.heading_hold_max_wz, self.cfg.heading_hold_min_speed)
        return error, active

    def _judge_pose_targets(self, ids: torch.Tensor):
        """At the timer's end of the commands of ids: a stand's drift and a stand-after-walk's travel."""
        if not self.cfg.pose_target or len(ids) == 0:
            return
        dist, yaw, active = self.pose_target_error()
        dist, yaw, active = dist[ids], yaw[ids], active[ids]
        sums = self._pose_sums
        stand = (active & (self.mode[ids] == 1)).float()
        sums["stand_n"][ids] += stand
        sums["stand_pos"][ids] += dist * stand
        sums["stand_yaw"][ids] += yaw * stand
        walkstop = stand * self.after_walk[ids].float()
        travel = torch.norm(self.pelvis_pose()[ids, :2] - self.pose_start[ids, :2], dim=1)
        sums["walkstop_n"][ids] += walkstop
        sums["walkstop_travel"][ids] += travel * walkstop
        short = walkstop * self.after_short[ids].float()
        for key, stops in (("walkstop", walkstop - short), ("shortstop", short)):
            sums[f"{key}_pos"][ids] += dist * stops
            sums[f"{key}_yaw"][ids] += yaw * stops
        sums["shortstop_n"][ids] += short

    def stand(self, env_ids: torch.Tensor):
        """A zero command (and low-pass) for env_ids until their next resample."""
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_filtered[env_ids] = 0.0
        self.is_standing_env[env_ids] = True
        self.mode[env_ids] = 1
        short = self.short_move[env_ids]
        if short.any():  # its timer was the short move's
            ids = env_ids[short]
            self.time_left[ids] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.resampling_time_range)
            self.short_move[ids] = False

    def _resample_command(self, env_ids: Sequence[int]):
        all_ids = torch.as_tensor(env_ids, device=self.device)
        self._judge_pose_targets(all_ids)
        self._end_segments(all_ids)
        self._since_cmd[env_ids] = 0.0
        walked = self.vel_command_b[all_ids].norm(dim=1) > self.cfg.stop_after_walk_speed  # the command ending now
        super()._resample_command(env_ids)  # uniform over the ranges; the standing share
        cfg = self.cfg
        ids = all_ids[~self.is_standing_env[all_ids]]
        u = torch.rand(len(ids), device=self.device)
        edge = 0.0
        for axis, prob, speed in ((0, cfg.pure_longitudinal_prob, cfg.pure_longitudinal_speed),
                                  (1, cfg.pure_lateral_prob, cfg.pure_lateral_speed),
                                  (2, cfg.pure_turn_prob, cfg.pure_turn_speed)):
            sub = ids[(u >= edge) & (u < edge + prob)]
            edge += prob
            if len(sub) == 0:
                continue
            sign = torch.where(torch.rand(len(sub), device=self.device) < 0.5, -1.0, 1.0)
            self.vel_command_b[sub] = 0.0
            self.vel_command_b[sub, axis] = sign * torch.empty(len(sub), device=self.device).uniform_(*speed)
        ended_short = self.short_move[all_ids]
        self.short_move[all_ids] = False
        if cfg.short_move_prob > 0.0 and self.clean_stops:
            short = ids[torch.rand(len(ids), device=self.device) < cfg.short_move_prob]
            n = len(short)
            axis = torch.randint(4 if cfg.short_move_diagonals else 3, (n,), device=self.device)  # 3: a diagonal
            sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
            u = torch.rand(n, device=self.device)
            (v0, v1), (w0, w1) = cfg.short_move_speed, cfg.short_turn_speed
            speed = sign * torch.where(axis == 2, w0 + u * (w1 - w0), v0 + u * (v1 - v0))
            self.vel_command_b[short] = 0.0
            diagonal = axis == 3
            self.vel_command_b[short, torch.where(diagonal, 0, axis)] = torch.where(diagonal, math.sqrt(0.5) * speed, speed)
            if diagonal.any():
                other = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
                self.vel_command_b[short[diagonal], 1] = (math.sqrt(0.5) * speed.abs() * other)[diagonal]
            self.time_left[short] = torch.empty(n, device=self.device).uniform_(*cfg.short_move_time_range)
            self.short_move[short] = True
        if cfg.stop_after_walk_prob > 0.0 or ended_short.any():
            stops = torch.rand(len(all_ids), device=self.device) < cfg.stop_after_walk_prob
            stop = all_ids[walked & (stops | ended_short)]
            self.short_move[stop] = False
            short_stop = ended_short[walked & (stops | ended_short)]
            if len(stop) > 0:
                self.is_standing_env[stop] = True
                self.vel_command_b[stop] = 0.0
                self.time_left[stop] = torch.empty(len(stop), device=self.device).uniform_(*cfg.stop_time_range)
                if short_stop.any():
                    self.time_left[stop[short_stop]] = torch.empty(int(short_stop.sum()), device=self.device).uniform_(
                        *cfg.short_stop_time_range)
                self.stops_after_walk += len(stop)
        is_stand = self.is_standing_env[all_ids]
        self.mode[all_ids] = is_stand.long()
        self.after_walk[all_ids] = walked & is_stand
        self.after_short[all_ids] = ended_short & is_stand
        # a new command's target starts at the pelvis; with short_move_keep_target a short move's stop keeps the move's
        self._pose_fresh[all_ids] = ~(ended_short & is_stand) if cfg.short_move_keep_target else True
        n_stand = int(is_stand.sum())
        self.drawn["stand"] += n_stand
        self.drawn["walk"] += len(all_ids) - n_stand

    def _update_command(self):
        super()._update_command()
        if self.cfg.command_filter_tau > 0:
            self.vel_command_filtered += self._filter_alpha * (self.vel_command_b - self.vel_command_filtered)
        if self.cfg.pose_target:
            self._advance_pose_target()
            error, active = self.heading_hold_error()
            self._pose_sums["heading_n"] += active.float()
            self._pose_sums["heading_yaw"] += error.abs() * active.float()

    def _advance_pose_target(self):
        """Start the fresh pose targets at the pelvis's pose; advance every target by one step of the low-passed
        command, in the target's heading (class doc)."""
        fresh = self._pose_fresh
        if fresh.any():
            pose = self.pelvis_pose()
            self.pose_target[fresh] = pose[fresh]
            self.pose_start[fresh] = pose[fresh]
            self._pose_fresh[:] = False
        dt, c, yaw = self._env.step_dt, self.command, self.pose_target[:, 2]
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        self.pose_target[:, 0] += (cos * c[:, 0] - sin * c[:, 1]) * dt
        self.pose_target[:, 1] += (sin * c[:, 0] + cos * c[:, 1]) * dt
        self.pose_target[:, 2] += c[:, 2] * dt

    def _update_metrics(self):
        super()._update_metrics()
        data = self.robot.data
        command = self.command
        vel = torch.cat([data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]], dim=-1)
        self._nav_steps += 1.0
        self._nav_err_xy += torch.norm(command[:, :2] - vel[:, :2], dim=-1)
        self._nav_err_yaw += torch.abs(command[:, 2] - vel[:, 2])
        walk = (torch.norm(command[:, :2], dim=-1) >= self.cfg.min_cos_speed).float()
        self._walk_steps += walk
        self._walk_cos += torch.nn.functional.cosine_similarity(command[:, :2], vel[:, :2], dim=-1, eps=1e-6) * walk
        knee = data.joint_pos[:, self._knee_ids].mean(dim=1)
        standing = standing_command(self._env, command).float()
        self._stand_steps += standing
        self._stand_knee += knee * standing
        self._move_steps += 1.0 - standing
        self._move_knee += knee * (1.0 - standing)
        # the gait-cycle means; the kernels judge their errors
        self._vel_samples[:, self._slot] = vel
        self._cmd_samples[:, self._slot] = command
        self._slot = (self._slot + 1) % self._window
        self._count = torch.clamp(self._count + 1.0, max=self._window)
        vel_mean = self._vel_samples.sum(dim=1) / self._count.unsqueeze(-1)
        self._seg_steps += 1.0
        self._seg_err_xy += torch.norm(command[:, :2] - vel_mean[:, :2], dim=-1)
        self._seg_err_yaw += torch.abs(command[:, 2] - vel_mean[:, 2])
        self._seg_cmd = command.clone()
        self._since_cmd += 1.0
        self._add_sport_samples(vel_mean)

    def _add_sport_samples(self, vel: torch.Tensor):
        """One step's tracking-metric samples from vel (cycle-mean velocity) and cycle-mean command."""
        cfg, env = self.cfg, self._env
        step = env.common_step_counter
        cmd = self._cmd_samples.sum(dim=1) / self._count.clamp(min=1.0).unsqueeze(-1)
        valid = (self._count >= self._window) & (self._since_cmd >= self._settle_steps)
        valid &= (self._env_ids + step) % cfg.sport_metric_stride == 0
        valid &= (cmd[:, :2].abs().max(dim=1).values > 0.05) | (cmd[:, 2].abs() > 0.05)
        if not valid.any():
            return
        cmd, vel = cmd[valid], vel[valid]
        self._ring_add("all", torch.stack([torch.norm(vel[:, :2] - cmd[:, :2], dim=-1), (vel[:, 2] - cmd[:, 2]).abs()], dim=-1))
        speed = torch.norm(cmd[:, :2], dim=-1)
        lin = speed >= 0.1
        if lin.any():
            cos = torch.nn.functional.cosine_similarity(cmd[lin, :2], vel[lin, :2], dim=-1, eps=1e-6)
            self._ring_add("lin", torch.stack([cos, torch.norm(vel[lin, :2], dim=-1) / speed[lin]], dim=-1))
        ang = cmd[:, 2].abs() >= 0.1
        if ang.any():
            w, yaw = cmd[ang, 2], vel[ang, 2]
            self._ring_add("ang", torch.stack([yaw / w, (torch.sign(yaw) == torch.sign(w)).float()], dim=-1))

    def _ring_add(self, key: str, rows: torch.Tensor):
        ring = self._rings[key]
        buffer, slot, filled = ring
        size = len(buffer)
        rows = rows[-size:]
        buffer[(slot + torch.arange(len(rows), device=self.device)) % size] = rows
        ring[1] = (slot + len(rows)) % size
        ring[2] = min(filled + len(rows), size)

    def sport_metrics(self, min_samples: int = 2000) -> dict[str, float]:
        """The tracking metrics over the kept samples (nan where a kind has fewer than min_samples): turn_sense,
        speed_ratio, turn_ratio, cos, ang_err, lin_err, as the scorecard names them, and each kind's sample count."""
        out = {}
        for key, names in (("all", ("lin_err", "ang_err")), ("lin", ("cos", "speed_ratio")),
                           ("ang", ("turn_ratio", "turn_sense"))):
            buffer, _, filled = self._rings[key]
            out[f"n_{key}"] = float(filled)
            data = buffer[:filled]
            for col, name in enumerate(names):
                if filled < min_samples:
                    out[name] = float("nan")
                elif name in ("speed_ratio", "turn_ratio"):
                    out[name] = data[:, col].median().item()
                else:
                    out[name] = data[:, col].mean().item()
        return out

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = slice(None) if env_ids is None else env_ids
        ended = torch.arange(self.num_envs, device=self.device)[ids]
        terminated = getattr(getattr(self._env, "termination_manager", None), "terminated", None)
        self._end_segments(ended, None if terminated is None else terminated[ended])
        extras = {}
        _add_weighted_mean(extras, "nav_error_vel_xy", self._nav_err_xy[ids], self._nav_steps[ids])
        _add_weighted_mean(extras, "nav_error_vel_yaw", self._nav_err_yaw[ids], self._nav_steps[ids])
        _add_weighted_mean(extras, "nav_cos_vel_xy", self._walk_cos[ids], self._walk_steps[ids])
        _add_weighted_mean(extras, "stand_knee", self._stand_knee[ids], self._stand_steps[ids])
        _add_weighted_mean(extras, "walk_knee", self._move_knee[ids], self._move_steps[ids])
        extras["stops_after_walk"] = float(self.stops_after_walk)  # since the start (stop_after_walk_prob)
        if self.cfg.pose_target:
            sums = {**self._pose_sums, "walkstop_long_n": self._pose_sums["walkstop_n"] - self._pose_sums["shortstop_n"]}
            for key, n in (("stand_pos", "stand_n"), ("stand_yaw", "stand_n"), ("walkstop_travel", "walkstop_n"),
                           ("walkstop_pos", "walkstop_long_n"), ("walkstop_yaw", "walkstop_long_n"),
                           ("shortstop_pos", "shortstop_n"), ("shortstop_yaw", "shortstop_n"),
                           ("heading_yaw", "heading_n")):
                _add_weighted_mean(extras, f"pose_{key}", sums[key][ids], sums[n][ids])
            for total in self._pose_sums.values():
                total[ids] = 0.0
        extras.update({f"drawn_{key}": float(v) for key, v in self.drawn.items()})  # since the start
        self.mode[ended] = 0  # an episode's end judges no pose target
        self.short_move[ended] = False
        for buffer in (self._nav_steps, self._nav_err_xy, self._nav_err_yaw, self._walk_steps, self._walk_cos,
                       self._stand_steps, self._stand_knee, self._move_steps, self._move_knee, self._since_cmd,
                       self._count):
            buffer[ids] = 0.0
        self._vel_samples[ended] = 0.0
        self._cmd_samples[ended] = 0.0
        self.vel_command_b[ended] = 0.0  # a new episode's first command follows no walk (no stop drawn)
        extras.update(super().reset(env_ids))
        self.vel_command_filtered[ended] = 0.0
        return extras


@configclass
class ModalVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = ModalVelocityCommand
    pure_longitudinal_prob: float = 0.0
    pure_longitudinal_speed: tuple[float, float] = (0.1, 0.3)  # m/s
    pure_lateral_prob: float = 0.0
    pure_lateral_speed: tuple[float, float] = (0.1, 0.2)       # m/s
    pure_turn_prob: float = 0.0
    pure_turn_speed: tuple[float, float] = (0.2, 0.5)          # rad/s
    """Shares of the moving commands that are a walk along x, a walk along y or a turn in place, and each one's
    speed range (random sign); the rest are uniform over the ranges."""
    stop_after_walk_prob: float = 0.0
    """Probability that a resample following a walk is a stand held for stop_time_range (the class doc)."""
    stop_after_walk_speed: float = 0.03
    """The norm over (vx, vy, wz) of the ending command above which it was a walk (the env's stand/walk gate)."""
    stop_time_range: tuple[float, float] = (5.0, 10.0)
    """s a stop after a walk is held."""
    short_move_prob: float = 0.0
    """Share of the moving commands that are short moves, each followed by a stop (the class doc); 0: none."""
    short_move_time_range: tuple[float, float] = (1.0, 3.0)
    short_move_diagonals: bool = False
    """A quarter of the short moves along a diagonal (the speed split over x and y, independent signs)."""
    short_move_keep_target: bool = False
    """The pose target of a short move applies through the move and its stop (the class doc)."""
    short_stop_time_range: tuple[float, float] = (3.0, 5.0)
    short_move_speed: tuple[float, float] = (0.15, 0.3)
    short_turn_speed: tuple[float, float] = (0.2, 0.4)
    """s, s, m/s, rad/s: a short move's length, its stop's, and its speeds."""
    min_cos_speed: float = 0.1
    """The commanded |v_xy| (m/s) from which a step counts for nav_cos_vel_xy and a segment is judged for the linear
    kernel, and the commanded |w_z| (rad/s) from which a segment is judged for the yaw kernel."""
    command_filter_tau: float = 0.5
    """s: the first-order low-pass on the command the policies and rewards see (`command`); 0: none."""
    # -- tracking-kernel curriculum (ModalVelocityCommand._judge_kernels): the tracking terms' stds per stage,
    # narrowest last
    lin_vel_stds: tuple[float, ...] = MISSING
    """m/s: the xy velocity kernel."""
    ang_vel_stds: tuple[float, ...] = MISSING
    """rad/s: the yaw-rate kernel."""
    kernel_window_segments: int = 20000
    """Judged segments (all envs) per window, each kernel apart."""
    kernel_promote_share: float = 0.5
    kernel_demote_share: float = 0.25
    # -- tracking metrics
    sport_metric_samples: int = 2**18
    """Samples kept per kind (ModalVelocityCommand.sport_metrics)."""
    sport_metric_stride: int = 8
    """A sample from each env every this many steps (staggered over the envs)."""
    sport_settle_s: float = 1.0
    """s: left out after a resample or reset."""
    pose_target: bool = True
    """The integrated horizontal pose target of stand commands (mdp.pose_target_exp / pose_target_linear)."""
    heading_hold_max_wz: float = 0.05
    heading_hold_min_speed: float = 0.1
    """rad/s, m/s: the heading hold applies on walks whose sampled command turns at most and moves at least these
    (heading_hold_error, mdp.heading_hold_exp)."""


class ArmTargetsCommand(CommandTerm):
    """Per env, a wrist pose per arm in the pelvis frame: an arm goal riding on the stance frame, or each wrist's rest
    pose.

    **Events.** Reset or the timer running out. Once goals are drawn (goals_drawn: from the start with
    warm_start_goals, else once goals_enabled, which the env sets when its warm start ends), the next command is an
    arm goal with probability arm_goal_prob, lasting resampling_time_range; otherwise each wrist's rest pose (the
    wrist pose at the default joint angles) for rest_time_range. The velocity command runs on its own timer: the
    robot may be asked to reach while it walks.

    **Goals (paper rejection sampling on the expanded unified pose & orientation range).** Each arm's goal is drawn by
    rejection sampling (ArmKinematics.sample_reachable with ArmKinematics.propose_unified): the pinch point uniform in
    (unified_pinch_x, unified_pinch_y, unified_pinch_z) (stance frame, y mirrored for the right arm) with its lower z
    bound curriculum_drop lower, approach pitch in unified_pitch_deg, heading in [-unified_heading_deg,
    +unified_heading_deg], and roll in [-unified_roll_deg, +unified_roll_deg], kept when 15-DoF damped least squares
    from the rest pose or one of reach_random_starts random configurations reaches it, with the pelvis lowered by one
    of the drops 0, drop_step, ... curriculum_drop, within reach_check_pos_tol / reach_check_rot_tol inside the joint
    limits (the soft limits less joint_range_margin) without self-collision; each row keeps the mask of the drops it
    is reached at. The kept poses are a pool of pool_size per arm, built once per run and saved to
    <log_dir>/<pool_file>; a goal is one pool row per arm among the level's (the goal curriculum), the two rows' torso
    angles within pair_torso_tol of each other (draw_torso_pairs: each row reaches its goal with its own torso angle,
    and the arms share one torso), drawn again (pair_retries times) while the two arms' solutions collide with each
    other or the two share no drop the level allows. The pair's smallest common drop is the crouch it needs (needs_legs, z_offset = minus it). With
    rest_goal_prob, that share of arm goals is the rest pose.

    **Segment moves.** At a resample of an env holding a drawn arm goal (not the rest pose, not the first draw of an
    episode), each arm independently with segment_prob moves its goal by a short segment instead: the pinch point by up
    to segment_max_dist in a uniform direction and the wrist turned by up to segment_max_angle about a uniform axis
    (stance frame), as GOLEM's skills send their moves (80% of their real commands are such one-arm moves). The other
    arm keeps its goal exactly. The pair is kept when, at the goal's own pelvis drop, it lies in the pinch box and
    orientation ranges and a 15-DoF solve from the current solution reaches both wrists within reach_check_pos_tol /
    reach_check_rot_tol without self-collision (segment_tries candidates; none: a fresh draw). It keeps the goal's
    crouch (needs_legs, z_offset) and lasts resampling_time_range. With neither arm moving, the resample is a fresh
    draw. The rest pose is drawn first (rest_goal_prob of the resamples, never a segment), and segment goals are left
    out of the goal curriculum's judgement (they start next to a goal already reached; logged apart). goal_age is the time since the command last changed (a draw or a segment).

    **Goal heights.** Every non-rest arm goal rides on the stance frame: the pelvis's horizontal position at
    stance_height over the ground, upright, with its x axis along the pelvis's heading. The legs lowering the pelvis
    bring a low goal within reach, and the pelvis's roll and pitch do not move it. Rest poses ride on the pelvis
    itself. Each step believed_b is the goal re-expressed in the current pelvis frame.

    **Held goals.** With hold_prob, that share of the fresh arm goals (hold_goal, their segments included) stays put in
    the world while the robot stands and rides along while it walks (arm_hold.ArmHold), once hold_on is set by the env.
    goal_v is then the goal as the robot believes it, with the planted-foot estimate's error (believed_b, the joint
    solution and the actors follow it), and targets_w the true one (rewards, critic, metrics).

    **Joint solution.** seed_q holds, per env, the 15-DoF upper-body joint angles the arms' base controller steers to
    (mdp.IKPostureArmAction): coupled damped least squares on the URDF's kinematics toward the command in the current
    pelvis frame, draw_solve_iters iterations when a goal is drawn (from the rejection sampling's solution of its pool
    rows and, with draw_from_last, also from the last solution and from the default angles, keeping the best:
    ArmKinematics.solve_best) and
    step_solve_iters at every step after (from the last step's). seed_error is the solution's wrist position
    error (m, the worse arm). Rest poses' solution is the default angles.
    """

    cfg: ArmTargetsCommandCfg

    def __init__(self, cfg: ArmTargetsCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.num_arms = len(cfg.body_names)
        self.body_ids = [self.robot.find_bodies(name)[0][0] for name in cfg.body_names]
        shape = (self.num_envs, self.num_arms, 7)
        zeros = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        flags = lambda: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # noqa: E731

        # -- goal state
        self.goals_enabled = False  # set by the env
        self.goals_enabled_at: int | None = None  # the env step the warm start ended (training only): the ramp's start
        self.arm_mode = flags()
        self.believed_b = torch.zeros(shape, device=self.device)  # the command, pelvis frame
        self.believed_b[..., 3] = 1.0
        self.goal_v = self.believed_b.clone()  # the arm goal, in the stance frame (_stance_frame)
        self.seed_error = zeros()  # the joint solution's wrist position error (m, the worse arm)
        self.held = flags()  # wait_for_release: the rest pose held until the gantry lets go
        self.rest_goal = flags()  # this arm goal is the rest pose
        self.needs_legs = flags()  # this goal needs the pelvis lowered (a crouch)
        self.z_offset = zeros()  # minus that drop (m): the goal's height relative to a standing reach
        self.hold5 = zeros()  # the curriculum's own reach: time held within its tolerance, and reached once
        self.reached5 = flags()
        self.walked = flags()  # the velocity command walked at some step of this goal (the curriculum's standing goals)
        self.hold_time = zeros()
        self.just_reached = flags()
        self.goal_reached = flags()  # this goal, once
        self.goal_age = zeros()  # s since the command last changed (a draw or a segment move)
        self.segment_ok = flags()  # the goal is a drawn arm goal a segment may move (not rest, held, or a reset's)
        self.segment_goal = flags()  # this goal is a segment move (left out of the goal curriculum's judgement)
        self._seg_n = torch.zeros(1, device=self.device)  # finished segment goals, and those reached (5 cm / 20 deg)
        self._seg_hit = torch.zeros(1, device=self.device)
        self.drawn_counts = {"fresh": 0, "segment": 0, "segment_both": 0, "segment_failed": 0, "pool": 0, "held": 0,
                             "checked": 0, "blocked": 0, "blocked_again": 0, "blocked_kept": 0}
        self._errors_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._errors_step = -1
        # -- the goal curriculum
        self.level = cfg.curriculum_fixed_level or 1
        # the goal set's performance-gated widening (cfg.goal_widen; fed by the env each step). Its scale starts at 0;
        # outside training the env sets it to 1 unless a saved state says otherwise
        self.widening = GoalWidening(cfg.goal_widen)
        self._cur_n = torch.zeros(4, device=self.device)  # finished goals: all, needs_legs, the rest, standing
        self._cur_hit = torch.zeros(4, device=self.device)
        self._cur_log: dict[str, float] = {}

        # each arm goal's closest approach (mean of both wrists' position error, m)
        self.goal_best_error = torch.full((self.num_envs,), float("inf"), device=self.device)

        # -- metrics. CommandTerm.reset logs their mean over the reset envs, then zeroes them.
        for name in ("goals_reached", "goals_missed"):
            self.metrics[name] = zeros()
        # per-episode sums for the mode-split metrics, logged as weighted means by reset()
        self._goal_steps, self._goal_pos_err, self._goal_rot_err = zeros(), zeros(), zeros()
        self._rest_steps, self._rest_pos_err = zeros(), zeros()
        self._legs_n, self._legs_height = zeros(), zeros()
        self._best_err_sum, self._best_err_n = zeros(), zeros()
        self._crouch_n, self._crouch_height, self._crouch_target = zeros(), zeros(), zeros()
        self._stand_n, self._stand_height = zeros(), zeros()
        # over all envs since the last log: the pelvis's horizontal shift (sum, m), its lean (sum, rad), steps
        self._crouch_shift = torch.zeros(3, device=self.device)
        # over all envs since the last window: how far the pelvis is above the height a goal at least 10 cm down
        # needs, over the goal's second half and the command still (sum, m; steps); crouch_gap: the last windows' means, newest last
        self._crouch_gap = torch.zeros(2, device=self.device)
        self.crouch_gap: list[float] = []

        # -- the URDF's upper body from the pelvis (15-DoF with torso_joint unlocked)
        for arm, names in zip(ArmKinematics.ARMS, cfg.joint_names):
            if list(names) != [f"{arm}_{j}_joint" for j in ArmKinematics.JOINTS]:
                raise ValueError(f"joint_names {names} are not ArmKinematics' order")
        torso_id = self.robot.find_joints([cfg.torso_joint_name], preserve_order=True)[0][0]
        torso = self.robot.data.default_joint_pos[0, torso_id].item()
        self._kin = ArmKinematics(cfg.kinematics_urdf, cfg.kinematics_spheres, device=self.device, torso_q=torso)
        self._arm_joint_ids = [self.robot.find_joints(names, preserve_order=True)[0] for names in cfg.joint_names]
        self._use_torso = bool(cfg.use_torso)
        if not self._use_torso:
            raise ValueError("ArmTargetsCommand requires use_torso=True (15-DoF upper body)")
        self._upper_joint_ids = [torso_id] + [j for ids in self._arm_joint_ids for j in ids]
        self._default_arm_q = self.robot.data.default_joint_pos[0, self._upper_joint_ids]  # (15,)
        limits = self.robot.data.soft_joint_pos_limits[0, self._upper_joint_ids]  # (15, 2)
        self._solve_low = limits[:, 0] + cfg.joint_range_margin
        self._solve_high = limits[:, 1] - cfg.joint_range_margin
        upper_names = [cfg.torso_joint_name] + [name for names in cfg.joint_names for name in names]
        for name, (low, high) in (cfg.solve_limit_overrides or {}).items():
            i = upper_names.index(name)
            self._solve_low[i], self._solve_high[i] = float(low), float(high)
        # never past where the joint's targets are clipped (cfg.solve_clip: the action terms' joint_limits)
        for i, name in enumerate(upper_names):
            if cfg.solve_clip and name in cfg.solve_clip:
                low, high = cfg.solve_clip[name]
                self._solve_low[i] = max(float(self._solve_low[i]), float(low))
                self._solve_high[i] = min(float(self._solve_high[i]), float(high))
        if bool((self._solve_low >= self._solve_high).any()):
            raise ValueError(f"empty solve range: {dict(zip(upper_names, zip(self._solve_low.tolist(), self._solve_high.tolist())))}")
        self.seed_q = self._default_arm_q.unsqueeze(0).repeat(self.num_envs, 1)  # (N, 15)

        pool = self._load_or_build_pool(env)
        self._pool_poses: list[torch.Tensor] = pool["poses"]  # per arm (pool_size, 7), stance frame
        self._pool_joints: list[torch.Tensor] = pool["joints"]  # per arm (pool_size, 8): [torso, 7 arm joints]
        self.rest_pose_b: torch.Tensor = pool["rest_pose"].to(self.believed_b.dtype)  # (num_arms, 7)
        self._pool_masks: list[torch.Tensor] = pool["masks"]  # per arm (pool_size,): bit i, reached at drops[i]
        self._pool_pinch_z: list[torch.Tensor] = [
            self._kin.pinch_points(p.to(self._kin.dtype), a)[:, 2] for a, p in enumerate(self._pool_poses)
        ]
        self._drops = torch.as_tensor(pool["drops"], dtype=torch.float32, device=self.device)
        # (level, rows per arm sorted by their torso angle, those angles, allowed drop bits)
        self._eligible: tuple[int, list[torch.Tensor], list[torch.Tensor], int] | None = None
        # per arm: the rows' approach and wrist-up angles (deg) and wrist positions (right arm's y mirrored), for the
        # warm start's cone and box (warm_start_goal_cone_deg, warm_start_goal_box)
        self._pool_angles = [goal_angles(matrix_from_quat(p[:, 3:])) for p in self._pool_poses]
        self._pool_pos_mirrored = [p[:, :3] * p.new_tensor([1.0, 1.0 if a == 0 else -1.0, 1.0])
                                   for a, p in enumerate(self._pool_poses)]
        self._ws_masks: tuple[int, list[torch.Tensor | None]] | None = None
        self._bodies = self._load_bodies() if cfg.goal_body_check else None
        self.hold: ArmHold | None = None
        if cfg.hold_prob > 0.0:
            self.hold = ArmHold(self.num_envs, self.num_arms, env.step_dt, self.device)
            self.hold_on = False
            self.hold_goal = flags()  # this goal is one to hold
            self.world_fixed = torch.zeros(self.num_envs, self.num_arms, dtype=torch.bool, device=self.device)
            self._sensor = env.scene.sensors["contact_forces"]
            self._feet_contact = self._sensor.find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]
            self._feet = self.robot.find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]
            self._hold_sums = torch.zeros(len(HOLD_LOG), device=self.device)

    def __str__(self) -> str:
        cfg = self.cfg
        msg = "ArmTargetsCommand (stance frame, rejection-sampled pool):\n"
        msg += f"\tBodies: {cfg.body_names}\n"
        msg += f"\tArm goal probability once enabled: {cfg.arm_goal_prob}, rest poses {cfg.rest_time_range} s\n"
        msg += (f"\tPinch box (stance frame): x={cfg.unified_pinch_x}, y={cfg.unified_pinch_y}, "
                f"z={cfg.unified_pinch_z} (drop up to {cfg.curriculum_drop} m), pitch={cfg.unified_pitch_deg} deg, "
                f"heading=+-{cfg.unified_heading_deg} deg, roll=+-{cfg.unified_roll_deg} deg\n")
        msg += (f"\tPool: {[len(p) for p in self._pool_poses]} reachable poses per arm, pelvis drops "
                f"{[round(d, 3) for d in self._drops.tolist()]} m\n")
        return msg

    @property
    def command(self) -> torch.Tensor:
        """The pelvis-frame command the policies see, (num_envs, num_arms * 7), quaternion w-first."""
        return self.believed_b.view(self.num_envs, -1)

    """
    Frames and errors.
    """

    def targets_w(self) -> torch.Tensor:
        """The targets in world, (num_envs, num_arms, 7): an arm goal riding on the stance frame; rest poses on the
        pelvis."""
        root_pos, root_quat = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        on_pelvis = _apply(root_pos, root_quat, self.believed_b)
        goal_v = self.goal_v if self.hold is None else self.hold.true_goal_v(self._planar_pose())
        riding = _apply(self._stance_frame(), yaw_quat(root_quat), goal_v)
        pinned = (self.arm_mode & ~self.rest_goal).view(-1, 1, 1)
        return torch.where(pinned, riding, on_pelvis)

    def _stance_frame(self, ids: torch.Tensor | slice = slice(None)) -> torch.Tensor:
        """(n, 3): the stance frame's origin, the pelvis's position with its height at the stance's over the ground
        (STANCE_PELVIS_HEIGHT). Its orientation is the pelvis's heading alone (yaw_quat of the root's)."""
        pos = self.robot.data.root_pos_w[ids].clone()
        pos[:, 2] = ground_height(self._env)[ids] + self.cfg.stance_height
        return pos

    def _planar_pose(self) -> torch.Tensor:
        """(num_envs, 3): the pelvis's x, y (m, from the env's origin) and heading (rad)."""
        q = yaw_quat(self.robot.data.root_quat_w)
        xy = self.robot.data.root_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
        return torch.cat([xy, 2.0 * torch.atan2(q[:, 3:4], q[:, 0:1])], dim=1)

    def _step_hold(self):
        """One step of the held goals: goal_v becomes the goals as the robot believes them."""
        hold = self.hold
        hold.enabled = self.hold_on
        still = self.still() & ~self.held  # hanging on the gantry is no standing
        active = self.arm_mode & ~self.rest_goal & ~self.held & self.hold_goal
        hold.step(self._planar_pose(), still, active, self._sensor.data.net_forces_w[:, self._feet_contact, 2],
                  self.robot.data.body_pos_w[:, self._feet, 2])
        self.goal_v = hold.believed_goal_v().to(self.goal_v.dtype)
        self.world_fixed = hold.held.unsqueeze(1).expand(-1, self.num_arms)
        self.invalidate_errors()
        goal = self.arm_mode & ~self.rest_goal
        # the riding goals to compare with: standing as long as a goal has to before it is held
        stats, standing = hold.stats(), goal & still & (hold.still_steps >= hold.wait) & ~self.hold_goal
        error = self.errors()[0].amax(dim=1)
        self._hold_sums += torch.stack([x.float().sum() for x in (
            goal, hold.held, hold.released, stats["offset"] * hold.held, stats["belief_error"] * hold.held,
            error * hold.held, standing, error * standing)])

    def still(self) -> torch.Tensor:
        """(num_envs,): the velocity command is still (its norm over vx, vy, wz under the env's stand/walk gate)."""
        command = self._env.command_manager.get_term(self.cfg.velocity_command_name).command
        return torch.norm(command[:, :3], dim=1) < self._env.cfg.zero_cmd_eps

    @property
    def level_frac(self) -> float:
        """The goal curriculum's progress, 0 at level 1, 1 at the last."""
        return (self.level - 1) / max(self.cfg.curriculum_levels - 1, 1)

    def state_dict(self) -> dict:
        return {"curriculum_level": torch.tensor(self.level), "goal_widen": self.widening.state_dict()}

    def load_state_dict(self, state: dict):
        if "curriculum_level" in state and not self.cfg.curriculum_fixed_level:
            self.level = min(max(int(state["curriculum_level"]), 1), self.cfg.curriculum_levels)
        # a state without the widening's (saved before it, or with it off) keeps its scale: 0 while training
        self.widening.load_state_dict(state.get("goal_widen"))

    def true_targets_in_root(self) -> torch.Tensor:
        """True targets in the pelvis frame, (num_envs, num_arms, 7), qw >= 0. Privileged: the critic's."""
        return _relative(self.robot.data.root_pos_w, self.robot.data.root_quat_w, self.targets_w())

    def errors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(position error in m, rotation error in rad) per arm against the true targets, each (num_envs, num_arms).

        Cached per physics step; invalidate_errors() drops the cache when targets or the robot are written outside
        a physics step (goal events, resets).
        """
        step = self._env._sim_step_counter
        if self._errors_cache is None or self._errors_step != step:
            targets_w = self.targets_w()
            body_pos = self.robot.data.body_pos_w[:, self.body_ids]
            body_quat = self.robot.data.body_quat_w[:, self.body_ids]
            pos_error = torch.norm(body_pos - targets_w[..., :3], dim=-1)
            rot_error = quat_error_magnitude(body_quat.reshape(-1, 4), targets_w[..., 3:].reshape(-1, 4))
            self._errors_cache = (pos_error, rot_error.view(self.num_envs, self.num_arms))
            self._errors_step = step
        return self._errors_cache

    def invalidate_errors(self):
        self._errors_cache = None

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = slice(None) if env_ids is None else env_ids
        extras = {}
        _add_weighted_mean(extras, "goal_position_error", self._goal_pos_err[ids], self._goal_steps[ids])
        _add_weighted_mean(extras, "goal_orientation_error", self._goal_rot_err[ids], self._goal_steps[ids])
        _add_weighted_mean(extras, "rest_position_error", self._rest_pos_err[ids], self._rest_steps[ids])
        _add_weighted_mean(extras, "needs_legs_pelvis_height", self._legs_height[ids], self._legs_n[ids])
        _add_weighted_mean(extras, "goal_best_error", self._best_err_sum[ids], self._best_err_n[ids])
        _add_weighted_mean(extras, "crouch_goal_pelvis_height", self._crouch_height[ids], self._crouch_n[ids])
        _add_weighted_mean(extras, "crouch_goal_target_height", self._crouch_target[ids], self._crouch_n[ids])
        _add_weighted_mean(extras, "stance_goal_pelvis_height", self._stand_height[ids], self._stand_n[ids])
        for buffer in (self._goal_steps, self._goal_pos_err, self._goal_rot_err, self._rest_steps, self._rest_pos_err,
                       self._legs_n, self._legs_height, self._best_err_sum, self._best_err_n, self._crouch_n,
                       self._crouch_height, self._crouch_target, self._stand_n, self._stand_height):
            buffer[ids] = 0.0
        shift, lean, steps = self._crouch_shift.tolist()
        if steps > 0:
            extras["crouch_goal_pelvis_shift"], extras["crouch_goal_pelvis_lean"] = shift / steps, lean / steps
            self._crouch_shift.zero_()
        total = max(self.drawn_counts["fresh"] + self.drawn_counts["segment"], 1)
        extras["drawn_segment_share"] = self.drawn_counts["segment"] / total
        extras["drawn_held_share"] = self.drawn_counts["held"] / max(self.drawn_counts["pool"], 1)
        if self.hold is not None and self._hold_sums[0] > 0:  # over all envs since the last log
            goal, held, released, offset, belief, error, standing, riding_error = self._hold_sums.tolist()
            seconds = max(held * self._env.step_dt, 1e-6)
            extras.update({"hold_share": held / goal, "hold_releases_per_min": 60.0 * released / seconds if held else 0.0,
                           "hold_offset": offset / max(held, 1.0), "hold_belief_error": belief / max(held, 1.0),
                           "hold_wrist_error": error / max(held, 1.0),
                           "ride_standing_wrist_error": riding_error / max(standing, 1.0)})
            self._hold_sums.zero_()
        if self._bodies is not None:  # since the start: goals found on the body at the draw, and those kept so
            for key in ("blocked", "blocked_kept"):
                extras[f"drawn_{key}_share"] = self.drawn_counts[key] / max(self.drawn_counts["checked"], 1)
        tol = self._goal_torso_tol()
        extras["goal_torso_tol"] = math.pi if tol is None else tol
        extras["goal_cone_box_share"] = self.goal_cone_box_share()
        self.segment_ok[ids] = False  # an episode's first goal is a fresh draw
        if self.hold is not None:
            self.hold.reset(ids)
        self.invalidate_errors()
        extras.update(super().reset(env_ids))
        return extras

    """
    The goal pool.
    """

    def _pool_settings(self) -> dict:
        """The cfg fields a saved pool depends on; a file saved with others is rebuilt, not loaded."""
        cfg = self.cfg
        return {
            "body_names": list(cfg.body_names),
            "use_torso": self._use_torso,
            "pool_size": cfg.pool_size,
            "joint_range_margin": cfg.joint_range_margin,
            "reach_random_starts": cfg.reach_random_starts,
            "reach_check_pos_tol": cfg.reach_check_pos_tol,
            "reach_check_rot_tol": cfg.reach_check_rot_tol,
            "curriculum_drop": cfg.curriculum_drop,
            "drop_step": cfg.drop_step,
            "low": [round(v, 6) for v in self._solve_low.flatten().tolist()],
            "high": [round(v, 6) for v in self._solve_high.flatten().tolist()],
            "unified": {
                "pinch_x": list(cfg.unified_pinch_x),
                "pinch_y": list(cfg.unified_pinch_y),
                "pinch_z": list(cfg.unified_pinch_z),
                "pitch_deg": list(cfg.unified_pitch_deg),
                "heading_deg": cfg.unified_heading_deg,
                "roll_deg": cfg.unified_roll_deg,
            },
        }

    def _load_or_build_pool(self, env: ManagerBasedEnv) -> dict:
        """{"poses", "joints", "masks", "drops", "rest_pose"}: loaded from <log_dir>/<pool_file> if built with the
        same settings."""
        cfg = self.cfg
        log_dir = getattr(env.cfg, "log_dir", None)
        path = os.path.join(log_dir, cfg.pool_file) if log_dir else None
        settings = self._pool_settings()
        if path and os.path.isfile(path):
            saved = torch.load(path, map_location=self.device, weights_only=False)
            if saved.get("settings") == settings:
                print(f"[INFO] ArmTargetsCommand: loaded the goal pool from {path}")
                return saved
            print(f"[INFO] ArmTargetsCommand: {path} was built with other settings; rebuilding.")
        generator = torch.Generator(device=self.device).manual_seed(0)
        steps = int(round(cfg.curriculum_drop / cfg.drop_step)) if cfg.curriculum_drop > 0 else 0
        drops = [round(i * cfg.drop_step, 6) for i in range(steps + 1)]
        if len(drops) > 62:
            raise ValueError(f"{len(drops)} pelvis drops: the masks hold 62")
        z_range = (cfg.unified_pinch_z[0] - cfg.curriculum_drop, cfg.unified_pinch_z[1])

        def proposer(batch):
            return self._kin.propose_unified(
                batch, cfg.unified_pinch_x, cfg.unified_pinch_y, z_range, cfg.unified_pitch_deg,
                cfg.unified_heading_deg, cfg.unified_roll_deg, generator)

        poses, joints, masks, share = self._kin.sample_reachable(
            cfg.pool_size, None, 0.0, self._default_arm_q, self._solve_low, self._solve_high, generator,
            random_starts=cfg.reach_random_starts, pos_tol=cfg.reach_check_pos_tol,
            rot_tol=cfg.reach_check_rot_tol, damping=cfg.solve_damping, rot_weight=cfg.solve_rot_weight,
            drops=drops, proposer=proposer)
        print(f"[INFO] ArmTargetsCommand: {cfg.pool_size} reachable goals per arm, {100.0 * share:.1f}% of the"
              f" proposals kept; rows per smallest drop {drops}:")
        for arm, m in enumerate(masks):
            low = torch.stack([(m >> i) & 1 for i in range(len(drops))]).float().argmax(dim=0)
            print(f"\t\tarm {arm}: {torch.bincount(low, minlength=len(drops)).tolist()}")
        data = {"settings": settings, "body_names": list(cfg.body_names), "poses": poses, "joints": joints,
                "masks": masks, "drops": drops, "rest_pose": self._kin.rest_pose(self._default_arm_q)}
        if path:
            os.makedirs(log_dir, exist_ok=True)
            torch.save(data, path)
        return data

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        pos_error, rot_error = self.errors()
        arm = self.arm_mode.float()
        self._goal_steps += arm
        self._goal_pos_err += pos_error.mean(dim=1) * arm
        self._goal_rot_err += rot_error.mean(dim=1) * arm
        rest = 1.0 - arm
        self._rest_steps += rest
        self._rest_pos_err += pos_error.mean(dim=1) * rest
        # the pelvis height during the goals that need a crouch; and, the command still, split by need, with the
        # height they need
        legs = (self.needs_legs & self.arm_mode).float()
        height = self.robot.data.root_pos_w[:, 2] - ground_height(self._env)
        self._legs_n += legs
        self._legs_height += height * legs
        still_goal = self.arm_mode & ~self.rest_goal & self.still()
        crouch, stand = (still_goal & self.needs_legs).float(), (still_goal & ~self.needs_legs).float()
        self._crouch_n += crouch
        self._crouch_height += height * crouch
        self._crouch_target += (self.cfg.stance_height + self.z_offset) * crouch
        self._stand_n += stand
        settled = crouch * ((self.goal_age > self.time_left) & (self.z_offset < -0.099)).float()
        gap = height - (self.cfg.stance_height + self.z_offset)
        self._crouch_gap += torch.stack([(gap * settled).sum(), settled.sum()])
        velocity = self._env.command_manager.get_term(self.cfg.velocity_command_name)
        if velocity.cfg.pose_target:  # how far a crouch takes the pelvis from where it should stand
            shift, _, standing = velocity.pose_target_error()
            crouched = crouch * standing.float()
            lean = torch.acos((-self.robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
            self._crouch_shift += torch.stack([(shift * crouched).sum(), (lean * crouched).sum(), crouched.sum()])
        self._stand_height += height * stand

        within = (pos_error < self.cfg.reach_pos_tol).all(dim=1) & (rot_error < self.cfg.reach_rot_tol).all(dim=1)
        step_dt = self._env.step_dt
        self.hold_time = torch.where(within & self.arm_mode, self.hold_time + step_dt, torch.zeros_like(self.hold_time))
        # reached once, when first held; judged when the goal's timer runs out
        self.just_reached = (self.hold_time >= self.cfg.reach_hold_s) & ~self.goal_reached & self.arm_mode
        self.goal_reached |= self.just_reached
        ended = (self.time_left - step_dt <= 0.0) & self.arm_mode
        timed_out = ended & ~self.goal_reached
        self.metrics["goals_reached"] += self.just_reached.float()
        self.metrics["goals_missed"] += timed_out.float()
        # the goal curriculum's own reach, judged as each finished non-rest goal ends
        cfg = self.cfg
        within5 = (pos_error < cfg.curriculum_reach_pos_tol).all(dim=1) & (rot_error < cfg.curriculum_reach_rot_tol).all(dim=1)
        self.hold5 = torch.where(within5 & self.arm_mode, self.hold5 + step_dt, torch.zeros_like(self.hold5))
        self.reached5 |= (self.hold5 >= cfg.curriculum_reach_hold_s) & self.arm_mode
        self.walked |= self.arm_mode & ~self.still()
        seg_ended = ended & self.segment_goal
        self._seg_n += seg_ended.sum()
        self._seg_hit += (seg_ended & self.reached5).sum()
        counted = ended & ~self.rest_goal & ~self.segment_goal  # segments start next to a reached goal: not judged
        if counted.any():
            hit = self.reached5 & counted
            for i, sel in enumerate((counted, counted & self.needs_legs, counted & ~self.needs_legs,
                                     counted & ~self.walked)):
                self._cur_n[i] += sel.sum()
                self._cur_hit[i] += (hit & sel).sum()
            self._step_curriculum()
        best = torch.minimum(self.goal_best_error, pos_error.mean(dim=1))
        self.goal_best_error = torch.where(self.arm_mode, best, self.goal_best_error)
        self._best_err_sum += torch.where(ended, self.goal_best_error.clamp(max=10.0), 0.0)
        self._best_err_n += ended.float()
        self.goal_age += step_dt

    def _resample_command(self, env_ids: Sequence[int]):
        self.invalidate_errors()
        env_ids = torch.as_tensor(env_ids, device=self.device)
        self.goal_age[env_ids] = 0.0
        # -- segment moves (class doc): per arm, from the goal held; the others are fresh draws. The rest pose is drawn
        # first (rest_goal_prob of every arm-goal resample, segments or not), so the rest share stays rest_goal_prob
        rest_first = None
        if self.cfg.segment_prob > 0.0 and self.goals_drawn:
            rest_first = torch.rand(len(env_ids), device=self.device) < self.cfg.rest_goal_prob
            arms = torch.rand(len(env_ids), self.num_arms, device=self.device) < self.cfg.segment_prob
            arms &= (self._segment_eligible(env_ids) & ~rest_first).unsqueeze(1)
            seg = arms.any(dim=1)
            if seg.any():
                moved = self._segment_moves(env_ids[seg], arms[seg])
                keep = ~seg
                keep[seg] = ~moved
                env_ids, rest_first = env_ids[keep], rest_first[keep]
            if len(env_ids) == 0:
                return
        self.drawn_counts["fresh"] += len(env_ids)
        self.segment_goal[env_ids] = False
        n = len(env_ids)
        arm_goal = (torch.rand(n, device=self.device) < self.arm_goal_prob) & self.goals_drawn
        self.arm_mode[env_ids] = arm_goal
        self.goal_best_error[env_ids] = float("inf")
        self.goal_reached[env_ids] = False
        self.hold_time[env_ids] = 0.0
        for flag in (self.held, self.rest_goal, self.needs_legs, self.reached5, self.walked):
            flag[env_ids] = False
        self.hold5[env_ids] = 0.0
        self.z_offset[env_ids] = 0.0
        self.seed_error[env_ids] = 0.0
        if self.cfg.wait_for_release and hasattr(self._env, "support_share"):
            # the gantry still carrying weight: the rest pose until it lets go (_update_command draws the goal then)
            hung = self._env.support_share()[env_ids] > 0.0
            arm_goal = arm_goal & ~hung
            self.arm_mode[env_ids] = arm_goal
            hold_ids = env_ids[hung]
            self.held[hold_ids] = True
            if self.hold is not None:
                self.hold.restart(hold_ids, self.rest_pose_b.expand(len(hold_ids), -1, -1))
            self.believed_b[hold_ids] = self.rest_pose_b
            self.goal_v[hold_ids] = self.rest_pose_b
            self.seed_q[hold_ids] = self._default_arm_q
            self.segment_ok[hold_ids] = False
            self.time_left[hold_ids] = 1.0e6
            env_ids, arm_goal = env_ids[~hung], arm_goal[~hung]
            rest_first = None if rest_first is None else rest_first[~hung]

        # -- no goal: each wrist's rest pose
        rest_ids = env_ids[~arm_goal]
        if len(rest_ids) > 0:
            self.believed_b[rest_ids] = self.rest_pose_b
            self.goal_v[rest_ids] = self.rest_pose_b
            if self.hold is not None:
                self.hold.restart(rest_ids, self.goal_v[rest_ids])
            self.seed_q[rest_ids] = self._default_arm_q
            self.segment_ok[rest_ids] = False
            self.time_left[rest_ids] = torch.empty(len(rest_ids), device=self.device).uniform_(*self.cfg.rest_time_range)

        arm_ids = env_ids[arm_goal]
        if len(arm_ids) > 0:
            rest = None if rest_first is None else rest_first[arm_goal]
            goals = self._draw_arm_goals(arm_ids, rest)
            if self._bodies is not None:
                self._redraw_blocked(arm_ids, goals, self._drawn_pool_q)
            for key, value in goals.items():
                getattr(self, key)[arm_ids] = value
            self.segment_ok[arm_ids] = ~self.rest_goal[arm_ids]
            if self.hold is not None:
                self.hold_goal[arm_ids] = torch.rand(len(arm_ids), device=self.device) < self.cfg.hold_prob
                self.hold.restart(arm_ids, self.goal_v[arm_ids])

    def _segment_eligible(self, env_ids: torch.Tensor) -> torch.Tensor:
        """(len(env_ids),): the envs whose goal a segment may move (the class doc)."""
        return self.segment_ok[env_ids] & self.arm_mode[env_ids] & ~self.rest_goal[env_ids] & ~self.held[env_ids]

    def _segment_moves(self, ids: torch.Tensor, arms: torch.Tensor) -> torch.Tensor:
        """Move the goals of ids by a segment on the arms in arms (m, num_arms) (the class doc); (m,) True where
        moved. The others are left as they were, for a fresh draw."""
        cfg, kin, dev = self.cfg, self._kin, self.device
        m, k, dt = len(ids), cfg.segment_tries, kin.dtype
        cur = self.goal_v[ids].to(dt)  # (m, arms, 7) stance frame
        drop = (-self.z_offset[ids]).to(dt)
        # k candidates per env: the pinch point moved, the wrist turned about it
        rot = matrix_from_quat(cur[..., 3:]).expand(k, -1, -1, -1, -1)
        offset = torch.stack([kin.grasp_offset[a] for a in range(self.num_arms)]).to(dt)  # (arms, 3)
        pinch = cur[..., :3] + (rot @ offset.unsqueeze(-1)).squeeze(-1)  # (k, m, arms, 3)
        step = torch.nn.functional.normalize(torch.randn(k, m, self.num_arms, 3, device=dev, dtype=dt), dim=-1)
        pinch = pinch + step * cfg.segment_max_dist * torch.rand(k, m, self.num_arms, 1, device=dev, dtype=dt)
        axis = torch.nn.functional.normalize(torch.randn(k, m, self.num_arms, 3, device=dev, dtype=dt), dim=-1)
        half = 0.5 * cfg.segment_max_angle * torch.rand(k, m, self.num_arms, 1, device=dev, dtype=dt)
        dq = torch.cat([torch.cos(half), axis * torch.sin(half)], dim=-1)
        quat = quat_unique(quat_mul(dq.reshape(-1, 4), cur[..., 3:].expand(k, -1, -1, -1).reshape(-1, 4)))
        quat = quat.view(k, m, self.num_arms, 4)
        rot_new = matrix_from_quat(quat)
        wrist = pinch - (rot_new @ offset.unsqueeze(-1)).squeeze(-1)
        cand = torch.where(arms.view(1, m, -1, 1), torch.cat([wrist, quat], dim=-1), cur.expand(k, -1, -1, -1))
        # in the box (y mirrored for the right arm, z down to the goal's own drop) and the orientation ranges
        sign = torch.tensor([1.0, -1.0], device=dev, dtype=dt)[: self.num_arms]
        x, y, z = pinch[..., 0], pinch[..., 1] * sign, pinch[..., 2]
        a = rot_new[..., :, 0]  # the approach axis
        pitch = torch.rad2deg(torch.asin((-a[..., 2]).clamp(-1.0, 1.0)))
        heading = torch.rad2deg(torch.atan2(a[..., 1], a[..., 0])).abs()
        inside = ((x >= cfg.unified_pinch_x[0]) & (x <= cfg.unified_pinch_x[1]) & (y >= cfg.unified_pinch_y[0])
                  & (y <= cfg.unified_pinch_y[1]) & (z >= cfg.unified_pinch_z[0] - drop.view(1, m, 1) - 1e-6)
                  & (z <= cfg.unified_pinch_z[1]) & (pitch >= cfg.unified_pitch_deg[0])
                  & (pitch <= cfg.unified_pitch_deg[1]) & (heading <= cfg.unified_heading_deg))
        if cfg.unified_roll_deg < 180.0:
            up = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=dt).expand_as(a)
            y0 = torch.nn.functional.normalize(torch.cross(up, a, dim=-1), dim=-1)
            roll = torch.atan2((rot_new[..., :, 1] * torch.cross(a, y0, dim=-1)).sum(-1),
                               (rot_new[..., :, 1] * y0).sum(-1))
            inside &= torch.rad2deg(roll).abs() <= cfg.unified_roll_deg
        inside = (inside | ~arms.unsqueeze(0)).all(dim=-1)  # (k, m)
        # reached at the goal's drop (the pelvis lowered by it, upright) from the current solution
        raised = cand.clone()
        raised[..., 2] += drop.view(1, m, 1)
        flat = raised.reshape(k * m, self.num_arms, 7)
        low, high = self._step_bounds()
        q = kin.solve(flat, self.seed_q[ids].to(dt).repeat(k, 1), low, high,
                      iters=cfg.draw_solve_iters, damping=cfg.solve_damping, rot_weight=cfg.solve_rot_weight)
        p, R = kin._arm_links(q)
        pos_err = (p[:, :, 6] - flat[..., :3]).norm(dim=-1)
        rot_err = rotation_error(matrix_from_quat(flat[..., 3:]), R[:, :, 6]).norm(dim=-1)
        ok = (pos_err < cfg.reach_check_pos_tol) & (rot_err < cfg.reach_check_rot_tol)
        good = inside & (ok.all(dim=1) & ~kin.collides(q)).view(k, m)
        if self._bodies is not None:
            rows = good.flatten().nonzero(as_tuple=True)[0]
            good.view(-1)[rows] = ~self._on_body(q[rows], drop.repeat(k)[rows])
        moved = good.any(dim=0)
        self.drawn_counts["segment_failed"] += int((~moved).sum())
        if not moved.any():
            return moved
        pick = good.float().argmax(dim=0)[moved]
        sel = ids[moved]
        cols = torch.nonzero(moved).flatten()
        goal_v = cand[pick, cols].to(self.goal_v.dtype)
        q_check = q.view(k, m, -1)[pick, cols]
        self.drawn_counts["segment"] += len(sel)
        self.segment_goal[sel] = True
        self.drawn_counts["segment_both"] += int(arms[moved].all(dim=1).sum())
        # the new goals on the stance frame; the crouch (needs_legs, z_offset) the goal's own
        self.goal_v[sel] = goal_v
        if self.hold is not None:  # a held goal's segment stays one to hold
            self.hold.move(sel, arms[moved], goal_v)
        root_pos, root_quat = self.robot.data.root_pos_w[sel], self.robot.data.root_quat_w[sel]
        world = _apply(self._stance_frame(sel), yaw_quat(root_quat), goal_v)
        self.believed_b[sel] = _relative(root_pos, root_quat, world)
        # the joint solution as a draw's (draw_from_last): from the check's solution, the last one and the default
        if cfg.draw_from_last:
            starts = torch.stack([q_check, self.seed_q[sel].to(dt), self._default_arm_q.to(dt).expand_as(q_check)])
            seed, _ = kin.solve_best(self.believed_b[sel].to(dt), starts, low, high,
                                     iters=cfg.draw_solve_iters, damping=cfg.solve_damping,
                                     rot_weight=cfg.solve_rot_weight)
            self.seed_q[sel] = seed.to(self.seed_q.dtype)
        else:
            self.seed_q[sel] = self._solve(self.believed_b[sel], q_check, cfg.draw_solve_iters)
        self.time_left[sel] = torch.empty(len(sel), device=dev).uniform_(*cfg.resampling_time_range)
        self.goal_best_error[sel] = float("inf")
        self.goal_reached[sel] = False
        self.hold_time[sel] = 0.0
        self.hold5[sel] = 0.0
        self.reached5[sel] = False
        self.walked[sel] = False
        self.seed_error[sel] = 0.0
        self.invalidate_errors()
        return moved

    def _load_bodies(self) -> BodyShapes:
        """The robot's colliders (assets/h1_2_colliders.py "full") on the kinematics, the legs in the crouch each pelvis
        drop of the pool's grid takes."""
        with open(self.cfg.goal_body_shapes) as f:
            shapes = table_shapes(json.load(f)["colliders"], h1_2_colliders)
        default = self.robot.data.default_joint_pos[0].tolist()
        stance = {n: q for n, q in zip(self.robot.joint_names, default) if any(k in n for k in ("hip", "knee", "ankle"))}
        urdf = self.cfg.kinematics_urdf
        return BodyShapes(urdf, shapes, list(h1_2_colliders.EXCLUDED),
                          [crouch_angles(urdf, stance, d) for d in self._drops.tolist()], self._kin.link_names(), self.device)

    def _on_body(self, q: torch.Tensor, drop: torch.Tensor) -> torch.Tensor:
        """(n,) True where the posture q (n, 15), the pelvis lowered by drop (n,), touches the robot's own body."""
        if len(q) == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)
        nearest = (drop.unsqueeze(1).to(self._drops.dtype) - self._drops).abs().argmin(dim=1)
        p, R = self._kin.links(q.to(self._kin.dtype))
        return self._bodies.collides(p.to(self._bodies.dtype), R.to(self._bodies.dtype), nearest)

    def _redraw_blocked(self, ids: torch.Tensor, goals: dict[str, torch.Tensor], pool_q: torch.Tensor):
        """Draw the goals (_draw_arm_goals' output for ids, changed in place) whose posture touches the robot's own body
        again, up to goal_body_tries times. The posture is solved for the robot upright at the goal's drop, from the joint
        solution, or for a goal that needs a crouch from its pool rows' (pool_q)."""
        rows = (~goals["rest_goal"]).nonzero(as_tuple=True)[0]
        self.drawn_counts["checked"] += len(rows)
        for attempt in range(self.cfg.goal_body_tries + 1):
            drop = -goals["z_offset"][rows]
            start = torch.where(goals["needs_legs"][rows].unsqueeze(1), pool_q[rows], goals["seed_q"][rows])
            raised = goals["goal_v"][rows].clone()
            raised[..., 2] += drop.unsqueeze(1)
            if len(rows) > 0:  # upright at the drop, whatever the pelvis does now
                start = self._solve(raised, start, self.cfg.draw_solve_iters)
            rows = rows[self._on_body(start, drop)]
            self.drawn_counts["blocked" if attempt == 0 else "blocked_again"] += len(rows)
            if len(rows) == 0:
                return
            if attempt == self.cfg.goal_body_tries:
                self.drawn_counts["blocked_kept"] += len(rows)
                return
            again = self._draw_arm_goals(ids[rows], torch.zeros(len(rows), dtype=torch.bool, device=self.device))
            pool_q[rows] = self._drawn_pool_q
            for key, value in again.items():
                goals[key][rows] = value

    def _combine_pool_q(self, q_left: torch.Tensor, q_right: torch.Tensor) -> torch.Tensor:
        """Combine left and right 15-DoF pool joint rows (..., 8) into (..., 15): the torso at the rows' mean, which
        draw_torso_pairs keeps within pair_torso_tol of each row's own."""
        q_torso = 0.5 * (q_left[..., 0:1] + q_right[..., 0:1])
        return torch.cat([q_torso, q_left[..., 1:], q_right[..., 1:]], dim=-1)

    def _draw_arm_goals(self, arm_ids: torch.Tensor, rest: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Arm goals for arm_ids, not yet set: a pool row per arm open at the curriculum's level, placed on the
        stance frame, the rest pose for the rest goals (rest; None: drawn with rest_goal_prob), and each goal's 15-DoF
        joint solution."""
        m = len(arm_ids)
        cfg = self.cfg
        if rest is None:
            rest = torch.rand(m, device=self.device) < cfg.rest_goal_prob
        # a pool row per arm among the level's, their torso angles within pair_torso_tol: pair_retries more
        # candidates per env, the first whose arms don't collide with each other and share a pelvis drop the level
        # allows
        eligible, torso, allowed = self._eligible_rows()
        # with the torso held (or its range still ramping in), only rows reached with the torso near its default
        center = float(self._default_arm_q[0])
        eligible, torso = torso_window(eligible, torso, center, self._goal_torso_tol())
        # ... and, through the warm start, only rows inside P14's orientation cones and position box (widening alike)
        eligible, torso = filter_rows(eligible, torso, self._warm_start_masks())
        k = cfg.pair_retries + 1
        rows = draw_torso_pairs(eligible, torso, cfg.pair_torso_tol, (k, m))
        q_pair = self._combine_pool_q(self._pool_joints[0][rows[0]], self._pool_joints[1][rows[1]])
        q_flat = q_pair.reshape(k * m, *q_pair.shape[2:]).to(self._kin.dtype)
        common = self._pool_masks[0][rows[0]] & self._pool_masks[1][rows[1]] & allowed  # (k, m)
        bad = self._kin.collides(q_flat).view(k, m) | (common == 0)
        pick = torch.where(bad.all(dim=0), k - 1, (~bad).float().argmax(dim=0))
        cols = torch.arange(m, device=self.device)
        targets_b = torch.stack([pool[r[pick, cols]] for pool, r in zip(self._pool_poses, rows)], dim=1)
        start_q = self._combine_pool_q(self._pool_joints[0][rows[0][pick, cols]],
                                       self._pool_joints[1][rows[1][pick, cols]]).to(self.seed_q.dtype)
        if self._bodies is not None:
            self._drawn_pool_q = start_q  # _redraw_blocked reads it
        # the pair's pelvis drop: the smallest both arms reach at (no common one: the larger of the two smallest)
        picked = [self._pool_masks[a][rows[a][pick, cols]] for a in range(self.num_arms)]
        # drawn_held_share: the pool draws (not rest goals) whose rows both lie within warm_start_goal_torso_tol of
        # the default torso angle
        held = torch.ones(m, dtype=torch.bool, device=self.device)
        for a in range(self.num_arms):
            held &= (self._pool_joints[a][rows[a][pick, cols], 0] - center).abs() <= cfg.warm_start_goal_torso_tol
        self.drawn_counts["pool"] += int((~rest).sum())
        self.drawn_counts["held"] += int((held & ~rest).sum())
        both = common[pick, cols]
        drop = torch.where(both > 0, self._lowest_drop(both),
                           torch.maximum(self._lowest_drop(picked[0]), self._lowest_drop(picked[1])))
        drop = torch.where(rest, torch.zeros_like(drop), drop)

        # placed on the stance frame, then re-expressed in the current pelvis frame (believed_b)
        root_pos, root_quat = self.robot.data.root_pos_w[arm_ids], self.robot.data.root_quat_w[arm_ids]
        stance = self._stance_frame(arm_ids)
        targets_b = targets_b.to(self.believed_b.dtype)
        world = _apply(stance, yaw_quat(root_quat), targets_b)
        goal_v = targets_b.clone()
        if rest.any():
            goal_v[rest] = self.rest_pose_b
            world[rest] = _apply(root_pos[rest], root_quat[rest], goal_v[rest])
        believed = _relative(root_pos, root_quat, world)
        if cfg.draw_from_last:  # also from the last solution and the default angles; the best (ArmKinematics.solve_best)
            default = self._default_arm_q.expand_as(start_q)
            starts = torch.stack([start_q, self.seed_q[arm_ids], default]).to(self._kin.dtype)
            seed, _ = self._kin.solve_best(believed.to(self._kin.dtype), starts, *self._step_bounds(),
                                           iters=cfg.draw_solve_iters, damping=cfg.solve_damping,
                                           rot_weight=cfg.solve_rot_weight)
            seed = seed.to(self.seed_q.dtype)
        else:
            seed = self._solve(believed, start_q, cfg.draw_solve_iters)
        seed[rest] = self._default_arm_q
        return {"believed_b": believed, "goal_v": goal_v, "rest_goal": rest, "needs_legs": drop > 1e-6,
                "z_offset": -drop, "seed_q": seed}

    def _lowest_drop(self, masks: torch.Tensor) -> torch.Tensor:
        """The smallest pelvis drop (m) set in each mask (0 where none is)."""
        bits = torch.stack([(masks >> i) & 1 for i in range(len(self._drops))], dim=-1)
        return torch.where(bits.any(dim=-1), self._drops[bits.float().argmax(dim=-1)], 0.0)

    def _eligible_rows(self) -> tuple[list[torch.Tensor], list[torch.Tensor], int]:
        """The level's pool rows per arm (pinch z at least unified_pinch_z[0] - f * curriculum_drop, and reached at a
        drop no larger) sorted by their torso angle, those angles (draw_torso_pairs' input) and the mask of the drops
        it allows; f = level_frac with the curriculum or a fixed level, else 0."""
        level = self.level if (self.cfg.curriculum or self.cfg.curriculum_fixed_level) else 1
        if self._eligible is None or self._eligible[0] != level:
            cfg = self.cfg
            max_drop = (level - 1) / max(cfg.curriculum_levels - 1, 1) * cfg.curriculum_drop
            allowed = sum(1 << i for i, d in enumerate(self._drops.tolist()) if d <= max_drop + 1e-6)
            z_low = cfg.unified_pinch_z[0] - max_drop - 1e-6
            rows = [torch.nonzero((pinch_z >= z_low) & ((masks & allowed) != 0)).flatten()
                    for pinch_z, masks in zip(self._pool_pinch_z, self._pool_masks)]
            if min(len(r) for r in rows) == 0:
                raise RuntimeError(f"no pool rows at level {level}")
            by_torso = [sort_by_torso(r, joints[r, 0]) for r, joints in zip(rows, self._pool_joints)]
            self._eligible = (level, [r for r, _ in by_torso], [t for _, t in by_torso], allowed)
        return self._eligible[1], self._eligible[2], self._eligible[3]

    def _solve(self, command_b: torch.Tensor, start_q: torch.Tensor, iters: int) -> torch.Tensor:
        """(n, 15): iters coupled damped-least-squares iterations from start_q toward command_b, inside the joint
        limits (_step_bounds)."""
        cfg, kin = self.cfg, self._kin
        q = kin.solve(command_b.to(kin.dtype), start_q.to(kin.dtype), *self._step_bounds(), iters=iters,
                      damping=cfg.solve_damping, rot_weight=cfg.solve_rot_weight, torso_weight=cfg.solve_torso_weight,
                      torso_center_gain=cfg.solve_torso_center_gain)
        return q.to(self.seed_q.dtype)

    def _step_bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(15,), (15,): the joint bounds of every solve of a drawn goal, a segment move or a step (not the pools',
        built once at the start with the full ranges): the solve limits, the torso's range scaled about its default
        angle by torso_range_scale (0: held at its default)."""
        return torso_bounds(self._solve_low, self._solve_high, self._default_arm_q[0], self.torso_range_scale)

    def _warm_start_masks(self) -> list[torch.Tensor | None]:
        """Per arm, the pool rows inside the warm start's orientation cone and position box at goal_select_scale
        (None: every row); recomputed when the scale moves by 1 %."""
        cfg = self.cfg
        scale = self.goal_select_scale
        key = min(int(scale * 100), 100)
        if self._ws_masks is None or self._ws_masks[0] != key:
            masks = [warm_start_row_mask(appr, up, pos, key / 100, cfg.warm_start_goal_cone_deg,
                                         cfg.warm_start_goal_box)
                     for (appr, up), pos in zip(self._pool_angles, self._pool_pos_mirrored)]
            self._ws_masks = (key, masks)
        return self._ws_masks[1]

    def goal_cone_box_share(self) -> float:
        """The share of the pool's rows (mean over the arms) inside the cones and box at goal_select_scale now."""
        masks = self._warm_start_masks()
        return (sum(float(m.float().mean()) for m in masks) / len(masks)
                if all(m is not None for m in masks) else 1.0)

    def _goal_torso_tol(self) -> float | None:
        """The largest stored torso angle (from the default) of the pool rows a goal is drawn from now
        (cfg.warm_start_goal_torso_tol, widening with goal_select_scale); None: every row."""
        return goal_torso_tol(self.cfg.warm_start_goal_torso_tol, self.goal_select_scale, float(self._solve_low[0]),
                              float(self._solve_high[0]), float(self._default_arm_q[0]))

    @property
    def torso_range_scale(self) -> float:
        """The share of the torso's range the arms' base controller may use now (_step_bounds; the arm action's
        pose-error integral on the torso alike): goal_ramp with cfg.warm_start_torso_hold (0 through the warm start,
        then 0 -> 1 over arm_goal_ramp_steps; 1 outside training and after a resume past the ramp), else 1."""
        return self.goal_ramp if self.cfg.warm_start_torso_hold else 1.0

    @property
    def goal_select_scale(self) -> float:
        """The scale the warm start's goal window, cone and box are at (_goal_torso_tol, _warm_start_masks):
        torso_range_scale, or 0 for good with cfg.warm_start_goals_frozen; with cfg.goal_widen on, the smaller of
        torso_range_scale and the widening's scale (never rows that need the torso swung while it is held)."""
        widen = self.widening.scale if self.cfg.goal_widen.enabled else None
        return goal_select_scale(self.torso_range_scale, self.cfg.warm_start_goals_frozen, widen)

    @property
    def goals_drawn(self) -> bool:
        """Arm goals are drawn: from the start with cfg.warm_start_goals, else once the warm start ends."""
        return self.goals_enabled or self.cfg.warm_start_goals

    @property
    def arm_goal_prob(self) -> float:
        """The share of commands that are arm goals: cfg.arm_goal_prob, from the start with cfg.warm_start_goals; else
        ramped linearly from cfg.arm_goal_ramp_start (or arm_goal_prob, if lower) over cfg.arm_goal_ramp_steps env steps
        after the warm start ends (outside training, or resumed: no ramp)."""
        cfg = self.cfg
        if cfg.warm_start_goals:  # arm goals from the first step: nothing to ramp
            return cfg.arm_goal_prob
        start = min(cfg.arm_goal_ramp_start, cfg.arm_goal_prob)
        return start + self.goal_ramp * (cfg.arm_goal_prob - start)

    @property
    def goal_ramp(self) -> float:
        """0 through the warm start (goals_enabled False), then 0 -> 1 linearly over cfg.arm_goal_ramp_steps env steps
        (1 at once outside training, resumed, or with no ramp): the ramp of the arms' residual and of the legs' share
        of the arms' reward, and without cfg.warm_start_goals of the arm-goal share."""
        return _goal_ramp(self.goals_enabled, self.goals_enabled_at, self._env.common_step_counter,
                          self.cfg.arm_goal_ramp_steps)

    def _update_command(self):
        """The release of held envs (wait_for_release); every arm goal re-expressed from the stance frame into the
        current pelvis frame; then its joint solution a few iterations on, toward it."""
        if self.held.any():
            released = self.held & (self._env.support_share() <= 0.0)
            if released.any():
                ids = released.nonzero(as_tuple=True)[0]
                self.held[ids] = False
                self._resample(ids)
        if self.hold is not None:
            self._step_hold()
        root_pos, root_quat = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        ids = (self.arm_mode & ~self.rest_goal).nonzero(as_tuple=True)[0]
        if len(ids) > 0:
            world = self.targets_w()
            if self.hold is not None:  # what the robot believes, not the true goal
                world = _apply(self._stance_frame(), yaw_quat(root_quat), self.goal_v)
            self.believed_b[ids] = _relative(root_pos[ids], root_quat[ids], world[ids])
        self.seed_error.zero_()
        if len(ids) == 0:
            return
        seed = self._solve(self.believed_b[ids], self.seed_q[ids], self.cfg.step_solve_iters)
        self.seed_q[ids] = seed
        p, _ = self._kin._arm_links(seed.to(self._kin.dtype))
        self.seed_error[ids] = (p[:, :, 6].to(self.believed_b.dtype) - self.believed_b[ids][..., :3]).norm(dim=-1).amax(dim=1)

    def _step_curriculum(self):
        """Move the level on the last curriculum_window finished goals' reach; log the window's shares."""
        cfg = self.cfg
        n, hit = self._cur_n, self._cur_hit
        judged = 3 if cfg.curriculum_standing_only else 0  # the goals the level moves on
        if n[judged] < cfg.curriculum_window:
            return
        share = (hit / n.clamp(min=1.0)).tolist()
        self._cur_log = {"Curriculum/arm_reach_share": share[0],
                         "Curriculum/arm_reach_share_standing": share[3] if n[3] > 0 else float("nan"),
                         "Curriculum/arm_reach_share_needs_legs": share[1] if n[1] > 0 else float("nan"),
                         "Curriculum/arm_reach_share_in_reach": share[2],
                         "Curriculum/arm_needs_legs_goal_share": float(n[1] / n[0]),
                         "Curriculum/arm_reach_share_segment": (float(self._seg_hit / self._seg_n) if self._seg_n > 0
                                                                else float("nan"))}
        gap, steps = self._crouch_gap.tolist()
        self._crouch_gap.zero_()
        self.crouch_gap = [*self.crouch_gap, gap / steps if steps > 0 else float("nan")][-5:]
        self._cur_log["Curriculum/arm_crouch_gap"] = self.crouch_gap[-1]
        self._seg_n.zero_()
        self._seg_hit.zero_()
        if cfg.curriculum and not cfg.curriculum_fixed_level and self.goals_enabled:  # level 1 through the warm start
            if share[judged] >= cfg.curriculum_up and self.level < cfg.curriculum_levels:
                self.level += 1
            elif share[judged] < cfg.curriculum_down and self.level > 1:
                self.level -= 1
        self._cur_log["Curriculum/arm_goal_level"] = float(self.level)
        n.zero_()
        hit.zero_()

    def _set_debug_vis_impl(self, debug_vis: bool):
        # one marker set per arm and kind: with both arms' poses in one point instancer, Isaac rendered the second
        # instance as stray lines ("FabricManager::initializePointInstancer mismatched prototypes")
        if debug_vis and not hasattr(self, "pose_visualizers"):
            self.pose_visualizers = [
                [VisualizationMarkers(cfg.replace(prim_path=f"{cfg.prim_path}_{arm}")) for arm in range(len(self.cfg.body_names))]
                for cfg in (self.cfg.goal_pose_visualizer_cfg, self.cfg.current_pose_visualizer_cfg)
            ]
        if hasattr(self, "pose_visualizers"):
            for markers in self.pose_visualizers:
                for marker in markers:
                    marker.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        # the robot can be de-initialized while the callback is still subscribed
        if not self.robot.is_initialized:
            return
        poses = (self.targets_w(), self.robot.data.body_link_pose_w[:, self.body_ids])
        for markers, pose in zip(self.pose_visualizers, poses):
            for arm, marker in enumerate(markers):
                marker.visualize(pose[:, arm, :3], pose[:, arm, 3:])


def _frame_marker(prim_path: str, scale: float = 0.1) -> VisualizationMarkersCfg:
    marker = FRAME_MARKER_CFG.replace(prim_path=prim_path)
    # replace() is shallow: copy the markers dict before rescaling, or every FRAME_MARKER_CFG user gets the new scale
    marker.markers = dict(marker.markers)
    marker.markers["frame"] = marker.markers["frame"].replace(scale=(scale, scale, scale))
    return marker


@configclass
class GoalWidenCfg:
    """The warm start's goal set widened on the legs' record instead of a clock (goal_widening.py): every window_steps
    env steps the window's falls and new leg e-stop trips per env step, and the tracking cos, against a baseline
    measured at the starting scale; up by step while they stay near it, down by back_step once they degrade. While
    training, <log_dir>/goal_widen.yaml overrides any of these fields it names, read at each window's end, and its
    set_scale: <s> / rebaseline: <n> set the scale or drop the baseline once per new value."""

    enabled: bool = False
    """Off: the set widens with torso_range_scale (or stays frozen with warm_start_goals_frozen, which wins)."""
    window_steps: int = 1500
    """Env steps per window (15 s at 100 Hz; with 4096 envs ~200 falls at PaperV2d's gate-level fall rate)."""
    step: float = 0.05
    """Scale added on a window that passes: the cones open 6.75 deg, the torso window ~0.1 rad (prep enters at 0.04,
    staging's raised arm at 0.26). Full scale takes at least (1 / step) x (1 + skip_windows) windows: 60k steps."""
    back_step: float = 0.05
    skip_windows: int = 1
    """Windows not judged after a move, at the start and after a resume (the goals drawn before turn over first)."""
    baseline_windows: int = 2
    """Judged windows at the starting scale whose mean is the baseline (kept for the run, saved with the state)."""
    trip_ratio: float = 1.5
    fall_ratio: float = 1.25
    """Widen only while new leg trips and falls per env step are within these multiples of the baseline's."""
    back_trip_ratio: float = 2.0
    back_fall_ratio: float = 1.5
    """Narrow once either exceeds these multiples (between the two pairs: hold)."""
    cos_margin: float = 0.03
    back_cos_margin: float = 0.06
    """The tracking cos (ModalVelocityCommand.sport_metrics) may sit this far below the baseline's to widen / before
    it narrows. cos_margin < 0: not judged on cos."""
    rate_floor: float = 1e-6
    """Per env step: the least baseline rate the ratios apply to (a baseline of 0 falls)."""
    max_scale: float = 1.0
    warmup_age_tol: float = 0.05
    """After the start and after a resume no window counts (none for the baseline, none judged) until the envs' mean
    episode age has changed by at most this share of itself between warmup_stable_windows consecutive windows: a
    resume restarts every env at once, and the windows of young episodes alone are not the legs' steady record.
    < 0: no warm-up."""
    warmup_stable_windows: int = 2
    warmup_max_steps: int = 30000
    """Env steps after which the warm-up ends whatever the age does."""
    young_age_s: float = 30.0
    """s: the episode age splitting the logged fall rates (Curriculum/goal_widen_fall_rate_young / _old: whether the
    fall hazard depends on the episode's age); logged only."""


@configclass
class ArmTargetsCommandCfg(CommandTermCfg):
    """resampling_time_range is an arm goal's duration."""

    class_type: type = ArmTargetsCommand

    asset_name: str = MISSING
    velocity_command_name: str = MISSING
    """The velocity command (used for standing/walking metrics and curriculum logging)."""
    body_names: list[str] = MISSING
    """One body per arm whose pose is commanded."""
    joint_names: list[list[str]] = MISSING
    """Per arm, its joints in ArmKinematics' order."""
    use_torso: bool = True
    """Include torso_joint as joint 0 of the 15-DoF upper body IK and goal pool."""
    torso_joint_name: str = "torso_joint"
    """Shared torso joint name when use_torso is True."""
    kinematics_urdf: str = MISSING
    """The robot's URDF (mdp.arm_kinematics)."""
    kinematics_spheres: str = MISSING
    """cuRobo's robot yml with the self-collision spheres."""

    # -- commands
    arm_goal_prob: float = 1.0
    """Once goals are enabled, the share of commands that are arm goals; the others are the rest pose."""
    warm_start_goals: bool = True
    """Arm goals from the first step, through the env's warm start too: the arms follow them on their base controller
    alone (the residual's gain is goal_ramp: 0 until the warm start ends), at the goal curriculum's first level."""
    warm_start_torso_hold: bool = True
    """Through the env's warm start the base controller holds the torso at its default angle (the arms reach the goals
    alone); after it the torso's range widens to the full one over arm_goal_ramp_steps (torso_range_scale). The legs
    learn to walk under the arms' motion without the torso's yaw swings between goals (up to ~2 rad), which slowed
    every tracking metric and the warm-start gate several-fold (15-DoF runs: the gate at 245k or never, vs ~45k).
    Training only: the full range outside training and after a resume past the ramp."""
    warm_start_goal_torso_tol: float = 0.02
    """While the torso's range is reduced (warm_start_torso_hold: through the warm start and its ramp), goals are drawn
    only from pool rows whose stored torso angle is within max(this, torso_range_scale x the torso's range) of its
    default (rad): the goals the arms reach with the torso where the base controller holds it. The pool is solved with
    the torso free, and about half of its rows need it swung (a quarter by more than 0.78 rad): with the torso held the
    base controller missed those by up to ~0.3 m, reaching far and low through the warm start. Rows within 0.02 rad are
    about half of the pool, all reached within 1 cm / 5 deg with the torso held. <= 0: every row. Logged:
    Metrics/arm_targets/drawn_held_share (pool draws within this), goal_torso_tol (rad; pi: every row)."""
    warm_start_goal_cone_deg: float = 45.0
    """While the torso's range is reduced (as warm_start_goal_torso_tol), goals are drawn only from pool rows whose
    approach axis (wrist +x) is within this of forward and whose wrist +z is within it of up (deg): P14's
    approach_cone_deg / wrist_up_cone_deg, the paper recipe that left the warm start at 46.5k. Widens to 180 with
    torso_range_scale. The unified pool's orientations (pitch -45..89, heading +-90, roll +-180 deg) swing the arms
    through ~3x P14's goal orientation error between goals; within 45 deg are ~8 % of the rows held at the torso's
    default (~2.3k per arm). <= 0: no cone. Logged: Metrics/arm_targets/goal_cone_box_share (share of the pool open)."""
    warm_start_goal_box: tuple | None = ((0.10, 0.55), (0.0, 0.65), (0.05, 0.85))
    """Like warm_start_goal_cone_deg, on its own: the wrist positions ((x0, x1), (y0, y1), (z0, z1), m, stance frame,
    left arm; the right arm's y mirrored) a warm-start goal may have: P14's goal_box at its first curriculum level. Each
    bound widens toward +-2 m with torso_range_scale. None: no box."""
    warm_start_goals_frozen: bool = False
    """Keep the warm start's goal set after it: goals only from the rows inside warm_start_goal_torso_tol,
    warm_start_goal_cone_deg and warm_start_goal_box at their warm-start size, for the whole run (and in evals rebuilt
    from it). The torso's range, the arms' residual, the legs' share and action_accel still ramp in. A discriminator:
    whether the goals' widening after the gate is what the legs fail under (PaperV2d's post-gate collapse)."""
    goal_widen: GoalWidenCfg = GoalWidenCfg()
    """The warm start's goal set widened on the legs' record (GoalWidenCfg.enabled): the set's scale is
    min(torso_range_scale, the widening's own), which moves only while the legs stay as stable as at its start.
    Logged: Curriculum/goal_widen_* (scale, the last window's rates per env second and decision, the baseline's)."""
    arm_goal_ramp_start: float = 0.1
    arm_goal_ramp_steps: int = 20000
    """Policy steps (200 s at 100 Hz): after the warm start the arms' residual ramps from 0 to its full gain over
    these, and without warm_start_goals the arm-goal share from arm_goal_ramp_start to arm_goal_prob; 0: at once."""
    rest_time_range: tuple[float, float] = (4.0, 8.0)
    """s: how long a rest pose that is not an arm goal lasts."""
    rest_goal_prob: float = 0.1
    """Share of arm goals that are each wrist's rest pose (the default joint angles)."""
    segment_prob: float = 0.0
    """Per arm, the probability that a resample from a drawn arm goal moves that arm's goal by a short segment (the
    class doc's segment moves); 0: every resample a fresh draw."""
    segment_max_dist: float = 0.10
    segment_max_angle: float = 0.35
    """m, rad: a segment move's largest pinch-point step and wrist turn (golem_skills' servo segments)."""
    hold_prob: float = 0.0
    """Share of the fresh arm goals held in the world while the robot stands (the class doc); 0: every goal rides."""
    goal_body_check: bool = False
    """Draw a goal again whose posture, the robot upright at the goal's pelvis drop, touches the robot's own body
    (its colliders "full", mdp/body_shapes.py), and refuse such segments."""
    goal_body_tries: int = 5
    goal_body_shapes: str = ""
    """The USD's own shapes per link (evals/mujoco/colliders_isaac.json)."""
    segment_tries: int = 8
    """Candidate segments per env; none kept: a fresh draw."""
    reach_pos_tol: float = 0.002
    reach_rot_tol: float = math.radians(5.0)
    reach_hold_s: float = 1.0
    """Reached (the bonus, the reached flag and metric): both wrists held within reach_pos_tol (m) and reach_rot_tol
    (rad) of the goal for reach_hold_s."""

    # -- rejection-sampled goal pool (paper algorithm over the expanded pose & orientation range)
    unified_pinch_x: tuple[float, float] = (0.05, 0.65)
    """m, stance frame: pinch point x range covering close prep/staging through extended reaches."""
    unified_pinch_y: tuple[float, float] = (-0.20, 0.65)
    """m, stance frame (left arm, mirrored for right): 20 cm across midline out to full lateral reach."""
    unified_pinch_z: tuple[float, float] = (-0.28, 0.85)
    """m, stance frame: table surface (~0.70 m above floor) through overhead reach (curriculum opens curriculum_drop lower)."""
    unified_pitch_deg: tuple[float, float] = (-45.0, 89.0)
    """deg below horizontal: upward reaches (-45), horizontal (0), angled (15-45), and top-down grasps (45-89)."""
    unified_heading_deg: float = 90.0
    """deg: approach heading about vertical in [-heading_deg, +heading_deg]."""
    unified_roll_deg: float = 180.0
    """deg: continuous roll about approach axis in [-roll_deg, +roll_deg] (full circle)."""
    joint_range_margin: float = 0.1
    """rad: a goal's joint solutions stay this far inside each soft joint limit."""
    solve_limit_overrides: dict = {}
    """Joint name -> (low, high) rad: the solve's bounds for that joint in place of the soft limit less
    joint_range_margin (the pool's and every per-step solve's; exported as arm_ik.solve.low/high)."""
    solve_clip: dict | None = None
    """joint name -> (low, high) the solve's bounds never pass (after joint_range_margin and solve_limit_overrides):
    the target clip (the action terms' joint_limits; LocoManipMarlEnvCfg.sync_derived sets it). None: none."""
    reach_random_starts: int = 3
    """Random start configurations, besides the rest pose, from which a proposal is tried."""
    reach_check_pos_tol: float = 0.01
    reach_check_rot_tol: float = math.radians(5.0)
    """A proposal is kept when a solve ends within these of it (m, rad)."""
    pool_size: int = 100_000
    """Kept goals per arm."""
    pool_file: str = "arm_goal_pool.pt"
    """Loaded when present and built with the same settings (a relative path: under the env's log_dir); otherwise
    built and saved there."""
    pair_retries: int = 8
    """Draws after the first while the two arms' solutions collide with each other or share no drop; the last is kept."""
    pair_torso_tol: float = 0.2
    """rad: a goal's two pool rows have torso angles at most this far apart (draw_torso_pairs; the draw's seed takes
    their mean). Drawn independently, 38% of level-1 pairs were over 0.6 rad apart, and 61% of those stayed over 5 cm
    off after 4 s of the solve (the arms share one torso); within 0.2 rad, 0.2% do. 0: independent draws, as before."""

    # -- the joint solution
    draw_solve_iters: int = 20
    """Damped-least-squares iterations when a goal is drawn, from the rejection sampling's solution of its row."""
    draw_from_last: bool = True
    """A drawn goal's solve runs from three starts, its pool rows' solution, the last solution (the previous goal's)
    and the default angles, and keeps the one of least cost (ArmKinematics.solve_best: pose error, then the smaller
    |torso|; the earlier start on a tie). lmg_deploy seeds a goal from the pool rows nearest it, which can leave a goal
    off the pool far off (c6's retreat: 4/8 over 5 cm, torso 58 deg); the last solution alone can swing the torso
    (staging_left at joint_range_margin 0.03: 45 mm off, torso 75 deg); from the default angles both reach."""
    step_solve_iters: int = 3
    """... and at every policy step after, toward the command in the current pelvis frame."""
    solve_damping: float = 0.05
    solve_rot_weight: float = 0.5
    """m per rad of rotation in the solve's pose error."""
    solve_torso_weight: float = 0.1
    solve_torso_center_gain: float = 0.3
    """The per-step solve's torso column weight and torso-centring null-space gain (ArmKinematics.solve); exported as
    arm_ik.solve.torso_weight / torso_center_gain for lmg_deploy and the MuJoCo sim. The pool's rejection sampling
    keeps ArmKinematics.solve's defaults."""

    # -- the gantry, the curriculum
    wait_for_release: bool = True
    """No arm goal while a pre-pose gantry carries weight (env.support_share() > 0): the rest pose until it lets go."""
    curriculum: bool = True
    """The goal curriculum: levels 1 to curriculum_levels open unified_pinch_z's lower bound down by up to
    curriculum_drop, to the goals only a crouch reaches."""
    curriculum_levels: int = 10
    curriculum_drop: float = 0.3
    """m: the deepest pelvis drop a goal may need (the last level's), and how far below unified_pinch_z the pool reaches."""
    drop_step: float = 0.05
    """m: the pool's grid of pelvis drops, 0 to curriculum_drop."""
    stance_height: float = STANCE_PELVIS_HEIGHT
    """m: the pelvis's height over the ground in the stance: the stance frame's."""
    curriculum_window: int = 2000
    """Finished non-rest goals per judgement."""
    curriculum_standing_only: bool = False
    """False: the level moves on every finished non-rest goal. True: on the goals during which the velocity command
    stood throughout (and the window counts those)."""
    curriculum_up: float = 0.8
    curriculum_down: float = 0.4
    curriculum_reach_pos_tol: float = 0.05
    curriculum_reach_rot_tol: float = math.radians(20.0)
    curriculum_reach_hold_s: float = 0.25
    """The curriculum's own reach test: both wrists held within curriculum_reach_pos_tol (m) and _rot_tol (rad) for
    curriculum_reach_hold_s."""
    curriculum_fixed_level: int = 0
    """Pin the level (evals; 0: the curriculum's own, from the saved state)."""

    goal_pose_visualizer_cfg: VisualizationMarkersCfg = _frame_marker("/Visuals/Command/arm_goal_pose", 0.1)
    current_pose_visualizer_cfg: VisualizationMarkersCfg = _frame_marker("/Visuals/Command/arm_body_pose", 0.1)


class RewardShareCommand(CommandTerm):
    """Per env and agent, the share lambda of the other agent's command-following reward that the agent's reward
    includes: drawn uniform from the agent's range at each episode
    reset and held for the episode. command is (num_envs, len(cfg.agents)), in cfg.agents order.

    The draws use the term's own generator (seeded from cfg.seed and the env's seed), and nothing else here draws
    random numbers: the env's other random draws are the same with the term as without it (a run pinned at 0 is step
    for step the env without a share)."""

    cfg: RewardShareCommandCfg

    def __init__(self, cfg: RewardShareCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._ranges = []
        for agent in cfg.agents:
            low, high = (float(v) for v in getattr(cfg, f"lambda_{agent}_range"))
            if not 0.0 <= low <= high:
                # a negative share could take the legs' reward below 0 (it is never negative before penalties)
                raise ValueError(f"lambda_{agent}_range ({low}, {high}): need 0 <= low <= high")
            self._ranges.append((low, high))
        self._low = torch.tensor([r[0] for r in self._ranges], device=self.device)
        self._span = torch.tensor([r[1] - r[0] for r in self._ranges], device=self.device)
        self.lambdas = self._low.repeat(self.num_envs, 1)
        seed = int(cfg.seed) + int(getattr(env.cfg, "seed", None) or 0)
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(seed)
        self.time_left[:] = float("inf")

    def __str__(self) -> str:
        ranges = ", ".join(f"{a} {r}" for a, r in zip(self.cfg.agents, self._ranges))
        return f"RewardShareCommand: lambda per episode, uniform: {ranges}"

    @property
    def command(self) -> torch.Tensor:
        return self.lambdas

    def lambda_of(self, agent: str) -> torch.Tensor:
        """(num_envs,): the agent's lambda."""
        return self.lambdas[:, self.cfg.agents.index(agent)]

    def compute(self, dt: float):
        """Nothing between resets: the draws are per episode."""

    def _resample(self, env_ids: Sequence[int]):
        # CommandTerm._resample would also draw a resampling time (from the env's generator): only the lambdas here
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids or slice(None)]
        if len(env_ids) == 0:
            return
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        u = torch.rand(len(ids), len(self.cfg.agents), device=self.device, generator=self._generator)
        self.lambdas[ids] = self._low + u * self._span
        self.command_counter[ids] += 1

    def _resample_command(self, env_ids: Sequence[int]):
        self._resample(env_ids)

    def _update_command(self):
        pass

    def _update_metrics(self):
        pass


@configclass
class RewardShareCommandCfg(CommandTermCfg):
    """RewardShareCommand. A range (v, v) pins the agent's lambda at v."""

    class_type: type = RewardShareCommand
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    """Unused: the lambdas are drawn at episode resets only."""
    agents: list[str] = ["legs", "arms"]
    lambda_legs_range: tuple[float, float] = (0.0, 1.0)
    """The legs' share of the arms' command-following reward."""
    lambda_arms_range: tuple[float, float] = (0.0, 1.0)
    """The arms' share of the legs' command-following reward."""
    seed: int = 0
    """Added to the env's seed for the term's own generator."""
