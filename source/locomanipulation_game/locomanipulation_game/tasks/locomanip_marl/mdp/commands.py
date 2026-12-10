"""Commands for the two-agent task: the legs' velocity command, the arms' wrist-pose goals and the reward-share weights.

The three run side by side on their own timers: the velocity command (ModalVelocityCommand) never waits for an arm
goal, and an arm goal (ArmTargetsCommand) rides along with the pelvis at its height over the ground whatever the legs
do, or stays fixed in the world while the velocity command is still. Every arm command is a pose in the pelvis frame:
what the policies see.
"""

from __future__ import annotations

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
    quat_unique,
    subtract_frame_transforms,
    yaw_quat,
)

from locomanipulation_game.assets.h1_2 import STANCE_PELVIS_HEIGHT

from ..terrain import ground_height
from .arm_kinematics import ArmKinematics
from .legs_rewards import standing_command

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
    """UniformVelocityCommand drawn in modes, low-passed, with the tracking-kernel curriculum and the tracking metrics.

    **Modes.** A resample is a stand (zero command) with probability rel_standing_envs. A moving command is, with
    probability pure_longitudinal_prob, a walk forward or backward (|vx| in pure_longitudinal_speed), with
    pure_lateral_prob a sideways walk (|vy| in pure_lateral_speed), with pure_turn_prob a turn in place (|yaw rate|
    in pure_turn_speed), each with a random sign, and otherwise uniform over cfg.ranges on all three axes.

    **Stops.** A resample that follows a walk (the ending raw command's norm over vx, vy, wz above
    stop_after_walk_speed) is, with probability stop_after_walk_prob, a stand held for stop_time_range s.

    **Filter.** `command`, what the observations, the tracking rewards, the gait clock and the metrics read, is the
    sampled command vel_command_b through a first-order low-pass with time constant command_filter_tau (sport mode's
    response), stepped once per policy step and zeroed at reset; 0: no filter.

    **Window.** The pelvis velocity (vx, vy, wz) and the command are each averaged over the last gait cycle (the env's
    gait_period): within a stride the pelvis sways, surges and twists about as much as a small command asks for.

    **Kernels.** The tracking rewards read lin_vel_std and ang_vel_std, each one stage of cfg.lin_vel_stds /
    cfg.ang_vel_stds for all envs, judged apart (_judge_kernels). A segment, one velocity command held, ends at the
    next resample or reset; it hits the linear kernel when its mean xy error (cycle-mean velocity) is under lin_vel_std, judged only if it commanded a walk (|v_xy| >= min_cos_speed), and the
    yaw kernel when its mean cycle-mean yaw-rate error is under ang_vel_std, judged only if it commanded a turn
    (|w_z| >= min_cos_speed). A segment ended by a fall misses. After every kernel_window_segments judged segments the
    stage narrows when at least kernel_promote_share hit and widens below kernel_demote_share: the kernels follow the
    error down, so standing still against a walk command stops paying.

    **Tracking metrics.** The legs scorecard's tracking numbers (evals/common/legs_metrics.py), measured on
    training's own commands from the cycle means of the velocity and of the (low-passed) command: a sample every
    sport_metric_stride steps per env once the window is full, sport_settle_s after a resample or reset, while a
    command is given (|vx| or |vy| or |wz| over 0.05). The last sport_metric_samples samples of each kind are kept
    (sport_metrics): linear and angular error over all of them; cos and the speed ratio (median) where
    |v_cmd| >= 0.1; turn sense and the turn ratio (median) where |w_cmd| >= 0.1. The scorecard fits each controller's
    lag instead of leaving the transients out, and runs without pushes or randomization.

    **Logs.** Per episode: the tracking error, the walking cos-sim of the commanded and the true xy
    velocity (|v_cmd| >= min_cos_speed), and the mean knee angle while standing and while walking.

    **After the warm start** (the env's warm_start_over; always outside training), the late_* fields, where set,
    replace the stand share and the pure modes' shares, and two more modes start (with wait_for_warm_start; else from
    the first step):
    - long stands: a stand is held for long_stand_time_range with long_stand_prob;
    - pulses (pulse_prob of the moving commands): a hidden displacement (x, y or yaw alone with
      pulse_single_axis_prob, else two or three of them), each axis's magnitude log-uniform in pulse_lin_range (m) or
      pulse_yaw_range (rad), so the small end dominates, realised as a constant command at a speed drawn from
      pulse_lin_speed / pulse_yaw_speed for the time that gives it (the axes together: the slowest axis's time, the
      others slower), then zero for at least pulse_settle_range s more. The policies see only the low-passed command.
    Pulses are left out of the tracking metrics (the warm-start gate's) and of the kernel curriculum's segments.

    **Pose target.** With pose_target, a stand or pulse command carries a virtual target for the pelvis's horizontal
    pose (x, y, yaw in the world): the pelvis's pose at the command's first step, advanced every step by the
    low-passed command (what the policies and tracking rewards see) integrated in the target's own heading, as a base
    would. A stand that follows a walk so allows the low-pass's stopping distance and no more. pose_target_error()
    gives the pelvis's distance and yaw error to it (mdp.pose_target_exp / pose_target_linear). Logged when each
    command ends on its timer: a pulse's final position and yaw error (and the displacement it asked for), a stand's
    drift, and for a stand after a walk the pelvis's travel over it.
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
        # -- modes: 0 walk, 1 stand, 2 pulse; the pulse's velocity, duration and time so far, its displacement
        self.mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.pulse_vel = torch.zeros(self.num_envs, 3, device=self.device)
        self.pulse_time, self.pulse_elapsed = zeros(), zeros()
        self.pulse_disp = torch.zeros(self.num_envs, 3, device=self.device)
        self.after_walk = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # a stand that follows a walk
        self._cmd_duration = zeros()  # s: sampled duration of the current command (for unified pose-target gating)
        # draws since the start: walk, stand, long stand, pulse (before and after the warm start)
        self.drawn = {key: 0 for key in ("walk", "stand", "long_stand", "pulse", "late_walk", "late_stand",
                                         "late_long_stand", "late_pulse")}
        # -- the pose target (x, y, yaw, world), the pose at the command's start, set at its first step (fresh)
        self.pose_target = torch.zeros(self.num_envs, 3, device=self.device)
        self.pose_start = torch.zeros(self.num_envs, 3, device=self.device)
        self._pose_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._pose_sums = {key: zeros() for key in ("pulse_n", "pulse_pos", "pulse_yaw", "pulse_disp", "stand_n",
                                                     "stand_pos", "stand_yaw", "walkstop_n", "walkstop_travel")}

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
            judged = had & commanded & (self.mode[env_ids] != 2)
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

    @property
    def late(self) -> bool:
        """The warm start is over (the env's warm_start_over; True for an env without one)."""
        return bool(getattr(self._env, "warm_start_over", True))

    def _extra_modes(self) -> bool:
        """Long stands and pulses may be drawn now (wait_for_warm_start: once the warm start is over)."""
        return self.late or not self.cfg.wait_for_warm_start

    def pelvis_pose(self) -> torch.Tensor:
        """(num_envs, 3): the pelvis's horizontal pose in the world, x, y (m) and yaw (rad)."""
        data = self.robot.data
        q = data.root_quat_w
        yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        return torch.cat([data.root_pos_w[:, :2], yaw.unsqueeze(1)], dim=1)

    def pose_target_error(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per env the pelvis's horizontal distance (m) and absolute yaw error (rad) to the pose target, and whether
        the target applies (pose_target, a stand/pulse command or short unified move, set)."""
        pose = self.pelvis_pose()
        dist = torch.norm(pose[:, :2] - self.pose_target[:, :2], dim=1)
        yaw = torch.atan2(torch.sin(pose[:, 2] - self.pose_target[:, 2]), torch.cos(pose[:, 2] - self.pose_target[:, 2]))
        if not self.cfg.pose_target:
            active = torch.zeros_like(self._pose_fresh)
        elif self.cfg.unified_velocity:
            short_move = (self.mode == 0) & (self._cmd_duration <= self.cfg.unified_pose_target_max_s)
            active = ((self.mode > 0) | short_move) & ~self._pose_fresh
        else:
            active = (self.mode > 0) & ~self._pose_fresh
        return dist, yaw.abs(), active

    def _judge_pose_targets(self, ids: torch.Tensor):
        """At the timer's end of the commands of ids: a pulse's final error, a stand's drift, a stand-after-walk's
        travel (the class doc's pose target), added to the episode sums."""
        if not self.cfg.pose_target or len(ids) == 0:
            return
        dist, yaw, active = self.pose_target_error()
        dist, yaw, active = dist[ids], yaw[ids], active[ids]
        mode, sums = self.mode[ids], self._pose_sums
        pulse, stand = (active & (mode == 2)).float(), (active & (mode == 1)).float()
        sums["pulse_n"][ids] += pulse
        sums["pulse_pos"][ids] += dist * pulse
        sums["pulse_yaw"][ids] += yaw * pulse
        sums["pulse_disp"][ids] += torch.norm(self.pulse_disp[ids, :2], dim=1) * pulse
        sums["stand_n"][ids] += stand
        sums["stand_pos"][ids] += dist * stand
        sums["stand_yaw"][ids] += yaw * stand
        walkstop = stand * self.after_walk[ids].float()
        travel = torch.norm(self.pelvis_pose()[ids, :2] - self.pose_start[ids, :2], dim=1)
        sums["walkstop_n"][ids] += walkstop
        sums["walkstop_travel"][ids] += travel * walkstop

    def stand(self, env_ids: torch.Tensor):
        """A zero command (and low-pass) for env_ids until their next resample: a stand, any pulse dropped."""
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_filtered[env_ids] = 0.0
        self.is_standing_env[env_ids] = True
        self.mode[env_ids] = 1

    def _draw_pulses(self, ids: torch.Tensor):
        """Pulse commands for ids (the class doc): their velocity, duration, displacement and timer."""
        cfg, n, dev = self.cfg, len(ids), self.device
        single = torch.rand(n, device=dev) < cfg.pulse_single_axis_prob
        one = torch.nn.functional.one_hot(torch.randint(3, (n,), device=dev), 3).bool()
        combos = torch.tensor([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=torch.bool, device=dev)
        axes = torch.where(single.unsqueeze(1), one, combos[torch.randint(4, (n,), device=dev)])
        lo = torch.tensor([cfg.pulse_lin_range[0]] * 2 + [cfg.pulse_yaw_range[0]], device=dev)
        hi = torch.tensor([cfg.pulse_lin_range[1]] * 2 + [cfg.pulse_yaw_range[1]], device=dev)
        magnitude = lo * (hi / lo) ** torch.rand(n, 3, device=dev)  # log-uniform: the small end dominates
        sign = torch.where(torch.rand(n, 3, device=dev) < 0.5, -1.0, 1.0)
        disp = magnitude * sign * axes.float()
        slo = torch.tensor([cfg.pulse_lin_speed[0]] * 2 + [cfg.pulse_yaw_speed[0]], device=dev)
        shi = torch.tensor([cfg.pulse_lin_speed[1]] * 2 + [cfg.pulse_yaw_speed[1]], device=dev)
        speed = slo + (shi - slo) * torch.rand(n, 3, device=dev)
        duration = torch.where(axes, disp.abs() / speed, 0.0).amax(dim=1)
        self.pulse_disp[ids] = disp
        self.pulse_vel[ids] = disp / duration.unsqueeze(1)
        self.pulse_time[ids] = duration
        self.pulse_elapsed[ids] = 0.0
        self.vel_command_b[ids] = self.pulse_vel[ids]
        settle = torch.empty(n, device=dev).uniform_(*cfg.pulse_settle_range)
        self.time_left[ids] = torch.maximum(self.time_left[ids], duration + settle)
        self.mode[ids] = 2

    def _log_uniform(self, n: int, lo: float, hi: float) -> torch.Tensor:
        """Return n log-uniform samples in [lo, hi] (or constant lo if lo == hi)."""
        if hi <= lo:
            return torch.full((n,), float(lo), device=self.device)
        return lo * (hi / lo) ** torch.rand(n, device=self.device)

    def _resample_unified(self, all_ids: torch.Tensor, walked: torch.Tensor):
        """Draw from one unified non-branching velocity distribution covering /skill/step, Nav2, and paper ranges:
        stands with log-uniform duration, and moving commands over all 7 non-empty subsets of {vx, vy, wz} with
        log-uniform speeds from unified_min_speed to cfg.ranges and log-uniform durations."""
        cfg, n, dev = self.cfg, len(all_ids), self.device
        stand = torch.rand(n, device=dev) < cfg.rel_standing_envs
        stop_after = walked & (torch.rand(n, device=dev) < cfg.stop_after_walk_prob)
        is_stand = stand | stop_after
        self.is_standing_env[all_ids] = is_stand
        self.mode[all_ids] = is_stand.long()
        self.after_walk[all_ids] = walked & is_stand
        self.stops_after_walk += int(stop_after.sum())

        stand_ids = all_ids[is_stand]
        if len(stand_ids) > 0:
            self.vel_command_b[stand_ids] = 0.0
            dur_s = self._log_uniform(len(stand_ids), *cfg.unified_stand_time_range)
            self.time_left[stand_ids] = dur_s
            self._cmd_duration[stand_ids] = dur_s

        move_ids = all_ids[~is_stand]
        m = len(move_ids)
        if m > 0:
            # uniform over all 7 non-empty subsets of {vx, vy, wz}: 1-axis (step), 2-axis (Nav2 curves), 3-axis (omni)
            bits = torch.randint(1, 8, (m, 1), device=dev)
            axes = ((bits >> torch.arange(3, device=dev)) & 1).bool()
            r = cfg.ranges
            r_lo = torch.tensor([r.lin_vel_x[0], r.lin_vel_y[0], r.ang_vel_z[0]], device=dev)
            r_hi = torch.tensor([r.lin_vel_x[1], r.lin_vel_y[1], r.ang_vel_z[1]], device=dev)
            hi = torch.maximum(r_lo.abs(), r_hi.abs())
            lo = torch.minimum(torch.tensor(cfg.unified_min_speed, device=dev), hi)
            mag = lo * (hi / lo.clamp(min=1e-6)) ** torch.rand(m, 3, device=dev)
            sign = torch.where(torch.rand(m, 3, device=dev) < 0.5, -1.0, 1.0)
            vel = torch.maximum(torch.minimum(mag * sign, r_hi), r_lo) * axes.float()
            self.vel_command_b[move_ids] = vel
            dur_m = self._log_uniform(m, *cfg.unified_move_time_range)
            self.time_left[move_ids] = dur_m
            self._cmd_duration[move_ids] = dur_m

        self._pose_fresh[all_ids] = True
        prefix = "late_" if self.late else ""
        self.drawn[prefix + "stand"] += len(stand_ids)
        self.drawn[prefix + "walk"] += m

    def _resample_command(self, env_ids: Sequence[int]):
        all_ids = torch.as_tensor(env_ids, device=self.device)
        self._judge_pose_targets(all_ids)
        self._end_segments(all_ids)
        self._since_cmd[env_ids] = 0.0
        walked = self.vel_command_b[all_ids].norm(dim=1) > self.cfg.stop_after_walk_speed  # the command ending now
        if self.cfg.unified_velocity:
            self._resample_unified(all_ids, walked)
            return
        super()._resample_command(env_ids)  # uniform over the ranges; the standing share
        cfg = self.cfg
        late = self.late
        if late and cfg.late_rel_standing_envs is not None:
            self.is_standing_env[all_ids] = torch.rand(len(all_ids), device=self.device) < cfg.late_rel_standing_envs
        probs = (cfg.pure_longitudinal_prob, cfg.pure_lateral_prob, cfg.pure_turn_prob)
        if late and cfg.late_pure_probs is not None:
            probs = cfg.late_pure_probs
        ids = all_ids[~self.is_standing_env[all_ids]]
        u = torch.rand(len(ids), device=self.device)
        edge = 0.0
        for axis, prob, speed in ((0, probs[0], cfg.pure_longitudinal_speed),
                                  (1, probs[1], cfg.pure_lateral_speed),
                                  (2, probs[2], cfg.pure_turn_speed)):
            sub = ids[(u >= edge) & (u < edge + prob)]
            edge += prob
            if len(sub) == 0:
                continue
            sign = torch.where(torch.rand(len(sub), device=self.device) < 0.5, -1.0, 1.0)
            self.vel_command_b[sub] = 0.0
            self.vel_command_b[sub, axis] = sign * torch.empty(len(sub), device=self.device).uniform_(*speed)
        stop = all_ids[walked & (torch.rand(len(all_ids), device=self.device) < cfg.stop_after_walk_prob)]
        if len(stop) > 0:
            self.is_standing_env[stop] = True
            self.vel_command_b[stop] = 0.0
            self.time_left[stop] = torch.empty(len(stop), device=self.device).uniform_(*cfg.stop_time_range)
            self.stops_after_walk += len(stop)
        if not self._modal_extras():
            return
        # the modes (class doc), pulses from the moving commands' next band, long stands, the pose target's start
        self.mode[all_ids] = self.is_standing_env[all_ids].long()
        extra = self._extra_modes()
        pulse = ids[(u >= edge) & (u < edge + cfg.pulse_prob)] if extra and cfg.pulse_prob > 0 else ids[:0]
        pulse = pulse[~self.is_standing_env[pulse]]
        if len(pulse) > 0:
            self._draw_pulses(pulse)
        standing = all_ids[self.is_standing_env[all_ids]]
        long = standing[:0]
        if extra and cfg.long_stand_prob > 0 and len(standing) > 0:
            long = standing[torch.rand(len(standing), device=self.device) < cfg.long_stand_prob]
            self.time_left[long] = torch.empty(len(long), device=self.device).uniform_(*cfg.long_stand_time_range)
        self.after_walk[all_ids] = walked & self.is_standing_env[all_ids]
        self._pose_fresh[all_ids] = True
        prefix = "late_" if late else ""
        self.drawn[prefix + "pulse"] += len(pulse)
        self.drawn[prefix + "long_stand"] += len(long)
        self.drawn[prefix + "stand"] += len(standing)
        self.drawn[prefix + "walk"] += len(all_ids) - len(standing) - len(pulse)

    def _modal_extras(self) -> bool:
        """Any of the modes and the pose target beyond the paper's (unified, pulses, long stands, a late mixture)."""
        cfg = self.cfg
        return bool(cfg.unified_velocity or cfg.pulse_prob > 0 or cfg.long_stand_prob > 0 or cfg.pose_target
                    or cfg.late_rel_standing_envs is not None or cfg.late_pure_probs is not None)

    def _update_command(self):
        super()._update_command()
        pulsing = self.mode == 2
        if self.cfg.pulse_prob > 0 and pulsing.any():
            # the pulse's velocity for its duration, the last step's share of it, then zero
            dt = self._env.step_dt
            share = ((self.pulse_time - self.pulse_elapsed) / dt).clamp(0.0, 1.0)
            self.vel_command_b[pulsing] = (self.pulse_vel * share.unsqueeze(1))[pulsing]
            self.pulse_elapsed[pulsing] += dt
        if self.cfg.command_filter_tau > 0:
            self.vel_command_filtered += self._filter_alpha * (self.vel_command_b - self.vel_command_filtered)
        if self.cfg.pose_target:
            self._advance_pose_target()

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
        """One step's tracking-metric samples (the class docstring's Tracking metrics) from vel, the cycle-mean
        velocity, and the cycle-mean command."""
        cfg, env = self.cfg, self._env
        step = env.common_step_counter
        cmd = self._cmd_samples.sum(dim=1) / self._count.clamp(min=1.0).unsqueeze(-1)
        valid = (self._count >= self._window) & (self._since_cmd >= self._settle_steps)
        valid &= (self._env_ids + step) % cfg.sport_metric_stride == 0
        valid &= (cmd[:, :2].abs().max(dim=1).values > 0.05) | (cmd[:, 2].abs() > 0.05)
        valid &= self.mode != 2  # pulses: not the tracking the gate measures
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
        if self._modal_extras():
            sums = self._pose_sums
            for key, n in (("pulse_pos", "pulse_n"), ("pulse_yaw", "pulse_n"), ("pulse_disp", "pulse_n"),
                           ("stand_pos", "stand_n"), ("stand_yaw", "stand_n"), ("walkstop_travel", "walkstop_n")):
                _add_weighted_mean(extras, f"pose_{key}", sums[key][ids], sums[n][ids])
            for total in sums.values():
                total[ids] = 0.0
            extras.update({f"drawn_{key}": float(v) for key, v in self.drawn.items()})  # since the start
            self.mode[ended] = 0  # an episode's end judges no pose target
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
    # -- the modes after the warm start (the class doc); the defaults are the paper task's: none
    wait_for_warm_start: bool = True
    """Long stands and pulses only once the warm start is over (its gate measures the paper task's commands)."""
    late_rel_standing_envs: float | None = None
    """The stand share after the warm start; None: rel_standing_envs throughout."""
    late_pure_probs: tuple[float, float, float] | None = None
    """The shares of the moving commands that are a walk along x, along y and a turn in place after the warm start;
    None: pure_longitudinal_prob, pure_lateral_prob, pure_turn_prob throughout."""
    long_stand_prob: float = 0.0
    """Share of the stands held for long_stand_time_range instead of the resampling time."""
    long_stand_time_range: tuple[float, float] = (20.0, 90.0)
    """s."""
    pulse_prob: float = 0.0
    """Share of the moving commands that are pulses (the band after the pure modes')."""
    pulse_single_axis_prob: float = 0.7
    """Share of the pulses along one axis (x, y or yaw, uniform); the others two or three axes, uniform over the four
    combinations."""
    pulse_lin_range: tuple[float, float] = (0.03, 0.30)
    """m: a pulse's displacement along x or y, log-uniform."""
    pulse_yaw_range: tuple[float, float] = (0.09, 0.45)
    """rad: a pulse's turn, log-uniform."""
    pulse_lin_speed: tuple[float, float] = (0.08, 0.30)
    """m/s: the commanded speed of a pulse along x or y (the slowest axis's sets the duration)."""
    pulse_yaw_speed: tuple[float, float] = (0.2, 0.6)
    """rad/s."""
    pulse_settle_range: tuple[float, float] = (2.0, 4.0)
    """s of zero command at least after a pulse's motion (the command lasts at least its motion plus this)."""
    pose_target: bool = False
    """The pose target of stand and pulse commands (the class doc), for mdp.pose_target_exp / pose_target_linear."""
    # -- unified non-branching velocity distribution (covers /skill/step, Nav2, and paper ranges continuously)
    unified_velocity: bool = False
    """True: replace all discrete velocity branches (pure_*, pulse_*, long_stand_*, late_*) with one continuous
    distribution over all 7 non-empty subsets of {vx, vy, wz}, log-uniform speeds and durations."""
    unified_min_speed: tuple[float, float, float] = (0.05, 0.05, 0.08)
    """Smallest active-axis speed (m/s, m/s, rad/s) of the unified log-uniform velocity draw."""
    unified_move_time_range: tuple[float, float] = (0.3, 10.0)
    """s: moving command duration drawn log-uniformly (0.3-1 s step pulses through 3-10 s Nav2 walks)."""
    unified_stand_time_range: tuple[float, float] = (1.5, 60.0)
    """s: stand duration drawn log-uniformly (1.5-4 s post-step settles through 20-60 s tabletop stands)."""
    unified_pose_target_max_s: float = 3.0
    """s: moving commands at or below this duration also carry the integrated pose target (alongside all stands)."""


class ArmTargetsCommand(CommandTerm):
    """Per env, a wrist pose per arm in the pelvis frame: an arm goal, or each wrist's rest pose.

    **Events.** Reset or the timer running out. Once goals are drawn (goals_drawn: from the start with
    warm_start_goals, else once goals_enabled, which the env sets when its warm start ends), the next command is an
    arm goal with probability arm_goal_prob, lasting resampling_time_range; otherwise each wrist's rest pose (the
    wrist pose at the default joint angles) for rest_time_range. The velocity command runs on its own timer: the
    robot may be asked to reach while it walks.

    **Warm start.** With warm_start_goals the arm goals run through the warm start too, tracked by the arms' base
    controller alone (mdp.IKPostureArmAction's residual ramps on goal_ramp, 0 until the warm start ends), at level 1
    of the goal curriculum: goals_enabled, which the env sets when its warm start ends, releases the residual,
    the legs' share and the curriculum. So the actors' observation scalers see the wrist goals and the arm
    joints move before the residual starts: fit on the arms at rest, the legs' scaler had a spread of 0.1 mm for the
    wrist goals and ~0.01 rad for the arm joints, and when the goals started those inputs saturated and the legs
    fell.

    **Goals.** Each arm's goal is drawn by rejection sampling (ArmKinematics.sample_reachable): the wrist position
    uniform in goal_box (the standing pelvis's frame, y mirrored for the right arm) with its lower z bound
    curriculum_drop lower, the gripper's approach axis uniform within approach_cone_deg of forward and a roll about
    it uniform over those keeping the wrist's z axis within wrist_up_cone_deg of up, kept when damped least squares
    from the rest pose or one of reach_random_starts random configurations reaches it, with the pelvis lowered by
    one of the drops 0, drop_step, ... curriculum_drop, within reach_check_pos_tol / reach_check_rot_tol inside the
    joint limits (the soft limits less joint_range_margin) without self-collision; each row keeps the mask of the
    drops it is reached at. The kept poses are a pool of pool_size per arm, built once per run and saved to
    <log_dir>/<pool_file>; a goal is one pool row per arm among the level's (the goal curriculum), drawn again (pair_retries times) while the two arms' solutions collide with
    each other or the two share no drop the level allows. The pair's smallest common drop is the crouch it needs
    (needs_legs, z_offset = minus it). With rest_goal_prob, that share of arm goals is the rest pose.

    **Goal heights.** An arm goal holds its height over the ground: it is placed on the stance frame, the pelvis's
    position with its height set to the stance's (stance_height over the ground), upright, its x axis along the
    pelvis's heading: the legs lowering the pelvis bring a low goal within reach, and the pelvis's roll and pitch do
    not move it. A riding goal (goal_v) follows the stance frame; a world-fixed one is placed on it when drawn. Rest
    poses ride on the pelvis itself.

    **World-fixed goals.** With world_frame_prob, that share of arm goals (not the rest goals) carries a hidden world
    flag (no policy or critic observes it). While the velocity command is still (its norm under the env's stand/walk
    gate, zero_cmd_eps) a flagged goal is held fixed in the world (world_fixed, goal_w). While the command walks, the
    goal rides on the stance frame from wherever it is. Each switch re-anchors: the command never jumps. Unflagged
    goals always ride. Each step believed_b is the goal re-expressed on the pelvis where it is now.

    **Joint solution.** seed_q holds, per env and arm, the joint angles the arms' base controller steers to
    (mdp.IKPostureArmAction): damped least squares on the URDF's kinematics toward the command in the current pelvis
    frame, draw_solve_iters iterations when a goal is drawn, from the solution the rejection sampling found for its
    pool row, and step_solve_iters at every step after, from the last step's, so it follows a world-fixed goal as
    the pelvis moves. seed_error is the solution's wrist
    position error (m, the worse arm). Rest poses' solution is the default angles.

    **Reach.** A goal lasts its timer. It is reached once, when both wrists are first held inside reach_pos_tol /
    reach_rot_tol for reach_hold_s (the bonus is paid then); the tracking terms keep paying for staying on target.

    **Waiting for the release.** With wait_for_release, an env whose pre-pose gantry still carries weight
    (env.support_share() > 0) holds each wrist's rest pose until the rope has let go; its first arm goal is drawn
    then, with its full duration.

    **Goal curriculum.** With curriculum, a global level from 1 to curriculum_levels, f = (level - 1) / (levels - 1):
    goals are drawn from the pool rows with z at least goal_box's lower bound less f x curriculum_drop, reached with a
    pelvis drop of at most f x curriculum_drop: level 1 is the standing reach, and each level opens the box further
    down to goals only a crouch reaches (needs_legs), standing or walking. The level moves on the share of finished
    non-rest goals reached at the curriculum's own test (both wrists within curriculum_reach_pos_tol / _rot_tol for
    curriculum_reach_hold_s), every curriculum_window goals: up at curriculum_up or more, down under
    curriculum_down. The test's hold is its own, shorter than the bonus's reach_hold_s: three quarters of all goals
    are walked through, and held for 1 s the share on all goals never came near curriculum_up (Paper200kWarmGoals:
    0.17-0.47 over 130k steps, the level at 1). With curriculum_standing_only the goals judged (and counted in the
    window) are only those during which the velocity command stood throughout (walked False); the share over those
    is logged either way. curriculum_fixed_level pins the level (evals).

    **Tabletop goals, sequences, one-arm moves, long holds** (all off at the defaults, the paper task's; any of them
    on: _extended). With tabletop_prob the pool holds a second family of tabletop_pool_size rows per arm,
    ArmKinematics.propose_tabletop's top-down grasps at a table (the pinch point in the tabletop_* box, the approach
    pitched down, the fingers closing level), checked as the first family's (reach at the pelvis drops, joint margins,
    self-collision); the pool stores each row's family. A fresh goal is of that family with tabletop_prob, both arms.
    The goal curriculum's z bound applies to the first family only: a tabletop row is open at a level when it is
    reached at a pelvis drop the level allows. With sequence_prob, each row has up to sequence_neighbours rows of its
    family whose pinch point is within sequence_dist_range and orientation within sequence_max_angle (built with the
    pool). A goal that follows an arm goal (not the rest pose, not after a reset) is, with sequence_prob and fewer
    than sequence_max_chain steps so far, a sequence step: each arm that moves goes to a neighbour of its row open at
    the level (an arm with none, or whose candidates all collide, draws a fresh row), lasting sequence_time_range.
    Independently, with one_arm_prob such a goal moves one arm (either, at random) and the other keeps its goal; the
    pair is checked for collision and its common pelvis drop as any. A goal that continues (a sequence step or a
    one-arm move) keeps the last goal's world flag and frame: a world-fixed one places the moved arm on the stance
    frame the goal was anchored on, a riding one on the stance frame. Other goals, sequence steps aside, last
    long_hold_time_range with long_hold_prob. The reach test, the bonus and the curriculum's test stay on both wrists:
    a one-arm goal is reached when the moved arm reaches its goal with the other still on its own.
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
        self.goal_w = self.believed_b.clone()  # the world-fixed goal in world
        self.goal_v = self.believed_b.clone()  # a riding goal, in the stance frame (_stance_frame)
        self.world_flag = flags()  # this goal is world-fixed while the velocity command is still (hidden)
        self.world_fixed = flags()  # this env's command is goal_w now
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
        self._errors_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._errors_step = -1
        # -- the goal curriculum
        self.level = cfg.curriculum_fixed_level or 1
        self._cur_n = torch.zeros(4, device=self.device)  # finished goals: all, needs_legs, the rest, standing
        self._cur_hit = torch.zeros(4, device=self.device)
        self._cur_log: dict[str, float] = {}
        # -- the extended goals (class doc): each arm's pool row (-1: none), the sequence's steps so far, the stance
        # frame a world-fixed goal was anchored on, and the draws since the start
        self.goal_rows = torch.full((self.num_envs, self.num_arms), -1, dtype=torch.long, device=self.device)
        self.chain = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.anchor_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.anchor_quat = torch.zeros(self.num_envs, 4, device=self.device)
        self.anchor_quat[:, 0] = 1.0
        self.drawn = {key: 0 for key in ("goals", "rest", "tabletop_arms", "moved_arms", "sequence", "one_arm",
                                         "long_hold", "world_flag")}
        self._fixed_steps, self._goal_steps_all = zeros(), zeros()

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

        # -- the URDF's upper body from the pelvis (15-DoF with torso_joint unlocked, or legacy 14-DoF)
        for arm, names in zip(ArmKinematics.ARMS, cfg.joint_names):
            if list(names) != [f"{arm}_{j}_joint" for j in ArmKinematics.JOINTS]:
                raise ValueError(f"joint_names {names} are not ArmKinematics' order")
        torso_id = self.robot.find_joints([cfg.torso_joint_name], preserve_order=True)[0][0]
        torso = self.robot.data.default_joint_pos[0, torso_id].item()
        self._kin = ArmKinematics(cfg.kinematics_urdf, cfg.kinematics_spheres, device=self.device, torso_q=torso)
        self._arm_joint_ids = [self.robot.find_joints(names, preserve_order=True)[0] for names in cfg.joint_names]
        self._use_torso = bool(cfg.use_torso)
        if self._use_torso:
            self._upper_joint_ids = [torso_id] + [j for ids in self._arm_joint_ids for j in ids]
            self._default_arm_q = self.robot.data.default_joint_pos[0, self._upper_joint_ids]  # (15,)
            limits = self.robot.data.soft_joint_pos_limits[0, self._upper_joint_ids]  # (15, 2)
            self._solve_low = limits[:, 0] + cfg.joint_range_margin
            self._solve_high = limits[:, 1] - cfg.joint_range_margin
            self.seed_q = self._default_arm_q.unsqueeze(0).repeat(self.num_envs, 1)  # (N, 15)
        else:
            self._default_arm_q = torch.stack([self.robot.data.default_joint_pos[0, ids] for ids in self._arm_joint_ids])
            limits = torch.stack([self.robot.data.soft_joint_pos_limits[0, ids] for ids in self._arm_joint_ids])
            self._solve_low = limits[..., 0] + cfg.joint_range_margin
            self._solve_high = limits[..., 1] - cfg.joint_range_margin
            self.seed_q = self._default_arm_q.unsqueeze(0).repeat(self.num_envs, 1, 1)

        pool = self._load_or_build_pool(env)
        self._pool_poses: list[torch.Tensor] = pool["poses"]  # per arm (pool_size, 7), pelvis frame
        self._pool_joints: list[torch.Tensor] = pool["joints"]  # per arm (pool_size, 7): a solution of each row
        self.rest_pose_b: torch.Tensor = pool["rest_pose"]  # (num_arms, 7): the wrists at the default joint angles
        self._pool_masks: list[torch.Tensor] = pool["masks"]  # per arm (pool_size,): bit i, reached at drops[i]
        self._drops = torch.as_tensor(pool["drops"], dtype=torch.float32, device=self.device)
        self._eligible: tuple[int, list[torch.Tensor], int] | None = None  # (level, rows per arm, allowed drop bits)
        # per arm (rows,): each row's family (0 the paper's goals, 1 tabletop) and (rows, k) its sequence neighbours;
        # None without them
        self._pool_families: list[torch.Tensor] | None = pool.get("families")
        self._pool_neighbours: list[torch.Tensor] | None = pool.get("neighbours")
        self._eligible_ext: tuple | None = None

    def __str__(self) -> str:
        cfg = self.cfg
        msg = "ArmTargetsCommand:\n"
        msg += f"\tBodies: {cfg.body_names}\n"
        msg += f"\tArm goal probability once enabled: {cfg.arm_goal_prob}, rest poses {cfg.rest_time_range} s\n"
        msg += f"\tGoal box (pelvis frame): {cfg.goal_box} m, approach within {cfg.approach_cone_deg} deg of forward,"
        msg += f" wrist z within {cfg.wrist_up_cone_deg} deg of up\n"
        msg += f"\tPool: {[len(p) for p in self._pool_poses]} reachable poses per arm, pelvis drops"
        msg += f" {[round(d, 3) for d in self._drops.tolist()]} m\n"
        if self._extended:
            msg += f"\tTabletop goals {cfg.tabletop_prob}, sequence steps {cfg.sequence_prob}, one-arm moves"
            msg += f" {cfg.one_arm_prob}, long holds {cfg.long_hold_prob} ({cfg.long_hold_time_range} s)\n"
        return msg

    @property
    def _extended(self) -> bool:
        """Any of the unified/tabletop pool, sequences, one-arm moves or long holds is on (class doc)."""
        cfg = self.cfg
        return (cfg.unified_arm_dist or cfg.tabletop_prob > 0 or cfg.sequence_prob > 0 or cfg.one_arm_prob > 0
                or cfg.long_hold_prob > 0 or cfg.unified_goal_time_range is not None)

    @property
    def command(self) -> torch.Tensor:
        """The pelvis-frame command the policies see, (num_envs, num_arms * 7), quaternion w-first."""
        return self.believed_b.view(self.num_envs, -1)

    """
    Frames and errors.
    """

    def targets_w(self) -> torch.Tensor:
        """The targets in world, (num_envs, num_arms, 7): a world-fixed goal's world pose; a riding arm goal on the
        stance frame; rest poses on the pelvis."""
        root_pos, root_quat = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        on_pelvis = _apply(root_pos, root_quat, self.believed_b)
        riding = _apply(self._stance_frame(), yaw_quat(root_quat), self.goal_v)
        pinned = (self.arm_mode & ~self.rest_goal).view(-1, 1, 1)
        return torch.where(self.world_fixed.view(-1, 1, 1), self.goal_w, torch.where(pinned, riding, on_pelvis))

    def _stance_frame(self, ids: torch.Tensor | slice = slice(None)) -> torch.Tensor:
        """(n, 3): the stance frame's origin, the pelvis's position with its height at the stance's over the ground
        (STANCE_PELVIS_HEIGHT). Its orientation is the pelvis's heading alone (yaw_quat of the root's)."""
        pos = self.robot.data.root_pos_w[ids].clone()
        pos[:, 2] = ground_height(self._env)[ids] + self.cfg.stance_height
        return pos

    def still(self) -> torch.Tensor:
        """(num_envs,): the velocity command is still (its norm over vx, vy, wz under the env's stand/walk gate)."""
        command = self._env.command_manager.get_term(self.cfg.velocity_command_name).command
        return torch.norm(command[:, :3], dim=1) < self._env.cfg.zero_cmd_eps

    @property
    def level_frac(self) -> float:
        """The goal curriculum's progress, 0 at level 1, 1 at the last."""
        return (self.level - 1) / max(self.cfg.curriculum_levels - 1, 1)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"curriculum_level": torch.tensor(self.level)}

    def load_state_dict(self, state: dict):
        if "curriculum_level" in state and not self.cfg.curriculum_fixed_level:
            self.level = min(max(int(state["curriculum_level"]), 1), self.cfg.curriculum_levels)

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
        if self._extended:
            _add_weighted_mean(extras, "world_fixed_share", self._fixed_steps[ids], self._goal_steps_all[ids])
            self._fixed_steps[ids] = 0.0
            self._goal_steps_all[ids] = 0.0
            extras.update({f"drawn_{key}": float(v) for key, v in self.drawn.items()})  # since the start
        self.goal_rows[ids] = -1  # a new episode's first goal continues none
        self.chain[ids] = 0
        self.invalidate_errors()
        extras.update(super().reset(env_ids))
        return extras

    """
    The goal pool.
    """

    def _pool_settings(self) -> dict:
        """The cfg fields a saved pool depends on; a file saved with others is rebuilt, not loaded."""
        cfg = self.cfg
        base = {"body_names": list(cfg.body_names), "use_torso": self._use_torso,
                "pool_size": cfg.pool_size,
                "joint_range_margin": cfg.joint_range_margin, "reach_random_starts": cfg.reach_random_starts,
                "reach_check_pos_tol": cfg.reach_check_pos_tol, "reach_check_rot_tol": cfg.reach_check_rot_tol,
                "curriculum_drop": cfg.curriculum_drop, "drop_step": cfg.drop_step,
                "low": [round(v, 6) for v in self._solve_low.flatten().tolist()],
                "high": [round(v, 6) for v in self._solve_high.flatten().tolist()]}
        if cfg.unified_arm_dist:
            base["unified"] = {"pinch_x": list(cfg.unified_pinch_x), "pinch_y": list(cfg.unified_pinch_y),
                               "pinch_z": list(cfg.unified_pinch_z), "pitch_deg": list(cfg.unified_pitch_deg),
                               "heading_deg": cfg.unified_heading_deg, "roll_deg": cfg.unified_roll_deg}
        else:
            base.update({"goal_box": [list(b) for b in cfg.goal_box],
                         "approach_cone_deg": cfg.approach_cone_deg, "wrist_up_cone_deg": cfg.wrist_up_cone_deg})
        return {**base, **self._extended_pool_settings()}

    def _extended_pool_settings(self) -> dict:
        """The tabletop family's and the neighbour table's settings, when they are on (none for the paper task)."""
        cfg, out = self.cfg, {}
        if not cfg.unified_arm_dist and cfg.tabletop_prob > 0:
            out["tabletop"] = {"pool_size": cfg.tabletop_pool_size, "pinch_x": list(cfg.tabletop_pinch_x),
                               "pinch_y": list(cfg.tabletop_pinch_y), "table": list(cfg.tabletop_table_height),
                               "clearance": list(cfg.tabletop_clearance), "pitch_deg": list(cfg.tabletop_pitch_deg),
                               "heading_deg": cfg.tabletop_heading_deg, "roll_deg": cfg.tabletop_roll_deg,
                               "roll_flip_prob": cfg.tabletop_roll_flip_prob, "stance_height": cfg.stance_height}
        if cfg.sequence_prob > 0:
            out["neighbours"] = {"dist": list(cfg.sequence_dist_range), "angle": cfg.sequence_max_angle,
                                 "k": cfg.sequence_neighbours}
        return out

    def _load_or_build_pool(self, env: ManagerBasedEnv) -> dict:
        """{"poses", "joints", "masks", "drops", "rest_pose"}: loaded from <log_dir>/<pool_file> if built with the
        same settings."""
        cfg = self.cfg
        log_dir = getattr(env.cfg, "log_dir", None)
        path = os.path.join(log_dir, cfg.pool_file) if log_dir else None
        settings = self._pool_settings()
        if path and os.path.isfile(path):
            saved = torch.load(path, map_location=self.device)
            if saved.get("settings") == settings:
                print(f"[INFO] ArmTargetsCommand: loaded the goal pool from {path}")
                return saved
            print(f"[INFO] ArmTargetsCommand: {path} was built with other settings; rebuilding.")
        generator = torch.Generator(device=self.device).manual_seed(0)
        steps = int(round(cfg.curriculum_drop / cfg.drop_step)) if cfg.curriculum_drop > 0 else 0
        drops = [round(i * cfg.drop_step, 6) for i in range(steps + 1)]
        if len(drops) > 62:
            raise ValueError(f"{len(drops)} pelvis drops: the masks hold 62")
        if cfg.unified_arm_dist:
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
        else:
            (x, y, (z0, z1)) = cfg.goal_box
            box = (x, y, (z0 - cfg.curriculum_drop, z1))
            poses, joints, masks, share = self._kin.sample_reachable(
                cfg.pool_size, box, cfg.approach_cone_deg, self._default_arm_q, self._solve_low,
                self._solve_high, generator, random_starts=cfg.reach_random_starts, pos_tol=cfg.reach_check_pos_tol,
                rot_tol=cfg.reach_check_rot_tol, damping=cfg.solve_damping, rot_weight=cfg.solve_rot_weight,
                drops=drops, up_cone_deg=cfg.wrist_up_cone_deg)
        print(f"[INFO] ArmTargetsCommand: {cfg.pool_size} reachable goals per arm, {100.0 * share:.1f}% of the"
              f" proposals kept; rows per smallest drop {drops}:")
        for arm, m in enumerate(masks):
            low = torch.stack([(m >> i) & 1 for i in range(len(drops))]).float().argmax(dim=0)
            print(f"\t\tarm {arm}: {torch.bincount(low, minlength=len(drops)).tolist()}")
        data = {"settings": settings, "body_names": list(cfg.body_names), "poses": poses, "joints": joints,
                "masks": masks, "drops": drops, "rest_pose": self._kin.rest_pose(self._default_arm_q)}
        if self._extended:
            self._extend_pool(data, generator)
        if path:
            os.makedirs(log_dir, exist_ok=True)
            torch.save(data, path)
        return data

    def _extend_pool(self, data: dict, generator: torch.Generator):
        """Add the tabletop family (when not unified_arm_dist) and the neighbour table (sequence_prob) to a pool just
        built, in place."""
        cfg, kin = self.cfg, self._kin
        data["families"] = [torch.zeros(len(p), dtype=torch.long, device=self.device) for p in data["poses"]]
        if not cfg.unified_arm_dist and cfg.tabletop_prob > 0:

            def proposer(batch):
                return kin.propose_tabletop(
                    batch, cfg.tabletop_pinch_x, cfg.tabletop_pinch_y, cfg.tabletop_table_height,
                    cfg.tabletop_clearance, cfg.stance_height, cfg.tabletop_pitch_deg, cfg.tabletop_heading_deg,
                    cfg.tabletop_roll_deg, cfg.tabletop_roll_flip_prob, generator)

            poses, joints, masks, share = kin.sample_reachable(
                cfg.tabletop_pool_size, None, 0.0, self._default_arm_q, self._solve_low, self._solve_high, generator,
                random_starts=cfg.reach_random_starts, pos_tol=cfg.reach_check_pos_tol,
                rot_tol=cfg.reach_check_rot_tol, damping=cfg.solve_damping, rot_weight=cfg.solve_rot_weight,
                drops=data["drops"], proposer=proposer)
            print(f"[INFO] ArmTargetsCommand: {cfg.tabletop_pool_size} tabletop goals per arm, {100.0 * share:.2f}% of"
                  f" the proposals kept; rows per smallest drop {data['drops']}:")
            for arm in range(self.num_arms):
                low = torch.stack([(masks[arm] >> i) & 1 for i in range(len(data["drops"]))]).float().argmax(dim=0)
                print(f"\t\tarm {arm}: {torch.bincount(low, minlength=len(data['drops'])).tolist()}")
                data["poses"][arm] = torch.cat([data["poses"][arm], poses[arm]])
                data["joints"][arm] = torch.cat([data["joints"][arm], joints[arm]])
                data["masks"][arm] = torch.cat([data["masks"][arm], masks[arm]])
                data["families"][arm] = torch.cat([data["families"][arm], torch.ones(len(poses[arm]), dtype=torch.long,
                                                                                     device=self.device)])
            data["tabletop_share"] = share
        if cfg.sequence_prob > 0:
            data["neighbours"] = []
            for arm in range(self.num_arms):
                poses = data["poses"][arm]
                table = kin.neighbour_table(kin.pinch_points(poses, arm), poses[:, 3:], data["families"][arm],
                                            cfg.sequence_dist_range, cfg.sequence_max_angle, cfg.sequence_neighbours,
                                            generator)
                count = (table >= 0).sum(dim=1)
                print(f"[INFO] ArmTargetsCommand: arm {arm} sequence neighbours per row: mean {count.float().mean():.1f},"
                      f" none for {(count == 0).float().mean() * 100:.1f}% of the rows")
                data["neighbours"].append(table)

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
        counted = ended & ~self.rest_goal
        if counted.any():
            hit = self.reached5 & counted
            for i, sel in enumerate((counted, counted & self.needs_legs, counted & ~self.needs_legs,
                                     counted & ~self.walked)):
                self._cur_n[i] += sel.sum()
                self._cur_hit[i] += (hit & sel).sum()
            self._step_curriculum()
        if self._extended:
            goal = (self.arm_mode & ~self.rest_goal).float()
            self._goal_steps_all += goal
            self._fixed_steps += goal * self.world_fixed.float()
        best = torch.minimum(self.goal_best_error, pos_error.mean(dim=1))
        self.goal_best_error = torch.where(self.arm_mode, best, self.goal_best_error)
        self._best_err_sum += torch.where(ended, self.goal_best_error.clamp(max=10.0), 0.0)
        self._best_err_n += ended.float()

    def _resample_command(self, env_ids: Sequence[int]):
        self.invalidate_errors()
        env_ids = torch.as_tensor(env_ids, device=self.device)
        n = len(env_ids)
        if self._extended:
            # what a continuing goal keeps (class doc), read before the flags clear
            prev = {"cont": self.arm_mode & ~self.rest_goal & ~self.held & (self.goal_rows >= 0).all(dim=1),
                    "flag": self.world_flag.clone(), "fixed": self.world_fixed.clone()}
        arm_goal = (torch.rand(n, device=self.device) < self.arm_goal_prob) & self.goals_drawn
        self.arm_mode[env_ids] = arm_goal
        self.goal_best_error[env_ids] = float("inf")
        self.goal_reached[env_ids] = False
        self.hold_time[env_ids] = 0.0
        for flag in (self.world_flag, self.world_fixed, self.held, self.rest_goal, self.needs_legs, self.reached5,
                     self.walked):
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
            self.believed_b[hold_ids] = self.rest_pose_b
            self.goal_v[hold_ids] = self.rest_pose_b
            self.seed_q[hold_ids] = self._default_arm_q
            self.goal_rows[hold_ids] = -1
            self.time_left[hold_ids] = 1.0e6
            env_ids, arm_goal = env_ids[~hung], arm_goal[~hung]

        # -- no goal: each wrist's rest pose
        rest_ids = env_ids[~arm_goal]
        if len(rest_ids) > 0:
            self.believed_b[rest_ids] = self.rest_pose_b
            self.goal_v[rest_ids] = self.rest_pose_b
            self.seed_q[rest_ids] = self._default_arm_q
            self.goal_rows[rest_ids] = -1
            self.time_left[rest_ids] = torch.empty(len(rest_ids), device=self.device).uniform_(*self.cfg.rest_time_range)

        arm_ids = env_ids[arm_goal]
        if len(arm_ids) > 0:
            if self._extended:
                self._draw_extended(arm_ids, prev["cont"][arm_ids], prev["flag"][arm_ids], prev["fixed"][arm_ids])
                return
            for key, value in self._draw_arm_goals(arm_ids).items():
                getattr(self, key)[arm_ids] = value

    def _combine_pool_q(self, q_left: torch.Tensor, q_right: torch.Tensor) -> torch.Tensor:
        """Combine left and right pool joint rows into (..., 15) when use_torso else (..., 2, 7)."""
        if self._use_torso:
            q_torso = 0.5 * (q_left[..., 0:1] + q_right[..., 0:1])
            return torch.cat([q_torso, q_left[..., 1:], q_right[..., 1:]], dim=-1)
        return torch.stack([q_left, q_right], dim=-2)

    def _draw_extended(self, ids: torch.Tensor, cont: torch.Tensor, prev_flag: torch.Tensor, prev_fixed: torch.Tensor):
        """Arm goals for ids with the unified/tabletop pool, sequences, one-arm moves and durations, set in place."""
        cfg, dev, m = self.cfg, self.device, len(ids)
        cols = torch.arange(m, device=dev)
        rest = torch.rand(m, device=dev) < cfg.rest_goal_prob
        cont = cont & ~rest  # a rest pose continues nothing
        tab = (torch.rand(m, device=dev) < cfg.tabletop_prob) if not cfg.unified_arm_dist else torch.zeros(
            m, dtype=torch.bool, device=dev)
        one = cont & (torch.rand(m, device=dev) < cfg.one_arm_prob)
        moving_arm = torch.randint(self.num_arms, (m,), device=dev)
        move = torch.ones(m, self.num_arms, dtype=torch.bool, device=dev)
        move[one] = torch.nn.functional.one_hot(moving_arm[one], self.num_arms).bool()
        seq_want = cont & (torch.rand(m, device=dev) < cfg.sequence_prob) & (self.chain[ids] < cfg.sequence_max_chain)
        long = (torch.rand(m, device=dev) < cfg.long_hold_prob) if cfg.unified_goal_time_range is None else torch.zeros(
            m, dtype=torch.bool, device=dev)
        flag_new = (torch.rand(m, device=dev) < cfg.world_frame_prob) & ~rest

        # candidates per arm, pair_retries more per env: the kept arm's row, a neighbour of the moved arm's row
        # (a sequence step) or a fresh row; the first pair that doesn't collide and shares a pelvis drop the level allows
        families, open_rows, allowed = self._eligible_extended()
        k = cfg.pair_retries + 1
        cur = self.goal_rows[ids]
        rows, stepped = [], []
        for a in range(self.num_arms):
            fam = families[a]
            fresh = fam[0][torch.randint(len(fam[0]), (k, m), device=dev)]
            if len(fam) > 1:
                fresh = torch.where(tab, fam[1][torch.randint(len(fam[1]), (k, m), device=dev)], fresh)
            step = torch.zeros(k, m, dtype=torch.bool, device=dev)
            if self._pool_neighbours is not None:
                table = self._pool_neighbours[a][cur[:, a].clamp(min=0)]  # (m, K)
                pick = torch.randint(table.shape[1], (m, k), device=dev)
                cand = table.gather(1, pick).T  # (k, m)
                step = (cand >= 0) & seq_want & move[:, a]
                step &= open_rows[a][cand.clamp(min=0)]
                fresh = torch.where(step, cand, fresh)
            rows.append(torch.where(move[:, a], fresh, cur[:, a].clamp(min=0)))
            stepped.append(step)
        q_pair = self._combine_pool_q(self._pool_joints[0][rows[0]], self._pool_joints[1][rows[1]])
        q_flat = q_pair.reshape(k * m, *q_pair.shape[2:]).to(self._kin.dtype)
        common = self._pool_masks[0][rows[0]] & self._pool_masks[1][rows[1]] & allowed
        bad = self._kin.collides(q_flat).view(k, m) | (common == 0)
        pick = torch.where(bad.all(dim=0), k - 1, (~bad).float().argmax(dim=0))
        sel = torch.stack([r[pick, cols] for r in rows], dim=1)  # (m, arms)
        seq = torch.stack([st[pick, cols] for st in stepped], dim=1).any(dim=1) & ~rest
        picked = [self._pool_masks[a][sel[:, a]] for a in range(self.num_arms)]
        both = common[pick, cols]
        drop = torch.where(both > 0, self._lowest_drop(both),
                           torch.maximum(self._lowest_drop(picked[0]), self._lowest_drop(picked[1])))
        drop = torch.where(rest, torch.zeros_like(drop), drop)

        # the frames: a continuing goal keeps its flag, state and anchor; a fresh one draws them (the paper's)
        flag = torch.where(cont, prev_flag, flag_new)
        fixed = torch.where(cont, prev_fixed, flag_new & self.still()[ids])
        root_pos, root_quat = self.robot.data.root_pos_w[ids], self.robot.data.root_quat_w[ids]
        keep_anchor = (cont & prev_fixed).unsqueeze(1)
        anchor_pos = torch.where(keep_anchor, self.anchor_pos[ids], self._stance_frame(ids))
        anchor_quat = torch.where(keep_anchor, self.anchor_quat[ids], yaw_quat(root_quat))
        targets_b = torch.stack([pool[sel[:, a]] for a, pool in enumerate(self._pool_poses)], dim=1)
        targets_b = targets_b.to(self.believed_b.dtype)
        new = (move | ~cont.unsqueeze(1)).unsqueeze(-1)  # the arms that take the drawn row
        goal_v = torch.where(new, targets_b, self.goal_v[ids])
        goal_w = torch.where(new, _apply(anchor_pos, anchor_quat, targets_b), self.goal_w[ids])
        if rest.any():
            goal_v[rest] = self.rest_pose_b
            goal_w[rest] = _apply(root_pos[rest], root_quat[rest], goal_v[rest])
        self.goal_v[ids], self.goal_w[ids] = goal_v, goal_w
        self.anchor_pos[ids], self.anchor_quat[ids] = anchor_pos, anchor_quat
        self.world_flag[ids], self.world_fixed[ids] = flag, fixed
        self.rest_goal[ids] = rest
        self.needs_legs[ids] = drop > 1e-6
        self.z_offset[ids] = -drop
        self.goal_rows[ids] = torch.where(rest.unsqueeze(1), -1, sel)
        self.chain[ids] = torch.where(seq, self.chain[ids] + 1, 0)
        # durations: unified continuous log-uniform when configured, else sequence/long_hold/resampling
        if cfg.unified_goal_time_range is not None:
            lo_t, hi_t = cfg.unified_goal_time_range
            dur = lo_t * (hi_t / lo_t) ** torch.rand(m, device=dev)
            self.time_left[ids] = torch.where(rest, self.time_left[ids], dur)
        else:
            time_left = self.time_left[ids]
            time_left = torch.where(seq, torch.empty(m, device=dev).uniform_(*cfg.sequence_time_range), time_left)
            long &= ~seq & ~rest
            time_left = torch.where(long, torch.empty(m, device=dev).uniform_(*cfg.long_hold_time_range), time_left)
            self.time_left[ids] = time_left
        # the command in the pelvis frame; the joint solution from the pool row's (the moved arms) or the last one
        self.believed_b[ids[rest]] = self.rest_pose_b
        believed = _relative(root_pos, root_quat, self.targets_w()[ids])
        self.believed_b[ids] = believed
        if self._use_torso:
            pool_q = self._combine_pool_q(self._pool_joints[0][sel[:, 0]], self._pool_joints[1][sel[:, 1]]).to(
                self.seed_q.dtype)
            cur_seed = self.seed_q[ids]
            new_l, new_r = new[:, 0], new[:, 1]
            q_torso = torch.where(new_l & new_r, pool_q[:, 0:1], cur_seed[:, 0:1])
            q_l = torch.where(new_l, pool_q[:, 1:8], cur_seed[:, 1:8])
            q_r = torch.where(new_r, pool_q[:, 8:15], cur_seed[:, 8:15])
            start_q = torch.cat([q_torso, q_l, q_r], dim=1)
        else:
            start_q = torch.stack([joints[sel[:, a]] for a, joints in enumerate(self._pool_joints)], dim=1)
            start_q = torch.where(new, start_q.to(self.seed_q.dtype), self.seed_q[ids])
        seed = self._solve(believed, start_q, cfg.draw_solve_iters)
        seed[rest] = self._default_arm_q
        self.seed_q[ids] = seed
        # the draws since the start
        goal = ~rest
        drawn = self.drawn
        drawn["goals"] += m
        drawn["rest"] += int(rest.sum())
        moved = new.squeeze(-1) & goal.unsqueeze(1)
        drawn["moved_arms"] += int(moved.sum())
        if self._pool_families is not None:
            fam = torch.stack([f[sel[:, a]] for a, f in enumerate(self._pool_families)], dim=1)
            drawn["tabletop_arms"] += int((moved & (fam == 1)).sum())
        drawn["sequence"] += int(seq.sum())
        drawn["one_arm"] += int((one & goal).sum())
        drawn["long_hold"] += int(long.sum())
        drawn["world_flag"] += int(flag.sum())

    def _eligible_extended(self) -> tuple[list[list[torch.Tensor]], list[torch.Tensor], int]:
        """Per arm the level's open rows per family, and a (rows,) mask of them; the drops the level allows. As
        _eligible_rows, with goal_box's z bound on the first family only (class doc)."""
        level = self.level if (self.cfg.curriculum or self.cfg.curriculum_fixed_level) else 1
        if self._eligible_ext is None or self._eligible_ext[0] != level:
            cfg = self.cfg
            max_drop = (level - 1) / max(cfg.curriculum_levels - 1, 1) * cfg.curriculum_drop
            allowed = sum(1 << i for i, d in enumerate(self._drops.tolist()) if d <= max_drop + 1e-6)
            z_low = cfg.goal_box[2][0] - max_drop - 1e-6
            families, masks = [], []
            for arm, (poses, drops) in enumerate(zip(self._pool_poses, self._pool_masks)):
                fam = (self._pool_families[arm] if self._pool_families is not None
                       else torch.zeros(len(poses), dtype=torch.long, device=self.device))
                if cfg.unified_arm_dist:
                    mask = (drops & allowed) != 0
                else:
                    mask = ((poses[:, 2] >= z_low) | (fam == 1)) & ((drops & allowed) != 0)
                per = [torch.nonzero(mask & (fam == f)).flatten() for f in range(int(fam.max()) + 1)]
                if min(len(r) for r in per) == 0:
                    raise RuntimeError(f"no pool rows of some family at level {level}")
                families.append(per)
                masks.append(mask)
            self._eligible_ext = (level, families, masks, allowed)
        return self._eligible_ext[1], self._eligible_ext[2], self._eligible_ext[3]

    def _draw_arm_goals(self, arm_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Arm goals for arm_ids, not yet set: a pool row per arm open at the curriculum's level, placed on the
        stance frame, the rest pose for the rest goals, and each goal's joint solution. {attribute: its values for
        arm_ids}."""
        m = len(arm_ids)
        cfg = self.cfg
        rest = torch.rand(m, device=self.device) < cfg.rest_goal_prob
        # the hidden world flag; a flagged goal drawn while the command is still is world-fixed from the start
        flag = (torch.rand(m, device=self.device) < cfg.world_frame_prob) & ~rest
        fixed = flag & self.still()[arm_ids]
        # a pool row per arm among the level's: pair_retries more candidates per env, the first whose arms don't
        # collide with each other and share a pelvis drop the level allows
        eligible, allowed = self._eligible_rows()
        k = cfg.pair_retries + 1
        rows = [rows_a[torch.randint(len(rows_a), (k, m), device=self.device)] for rows_a in eligible]
        q_pair = self._combine_pool_q(self._pool_joints[0][rows[0]], self._pool_joints[1][rows[1]])
        q_flat = q_pair.reshape(k * m, *q_pair.shape[2:]).to(self._kin.dtype)
        common = self._pool_masks[0][rows[0]] & self._pool_masks[1][rows[1]] & allowed  # (k, m)
        bad = self._kin.collides(q_flat).view(k, m) | (common == 0)
        pick = torch.where(bad.all(dim=0), k - 1, (~bad).float().argmax(dim=0))
        cols = torch.arange(m, device=self.device)
        targets_b = torch.stack([pool[r[pick, cols]] for pool, r in zip(self._pool_poses, rows)], dim=1)
        start_q = self._combine_pool_q(self._pool_joints[0][rows[0][pick, cols]],
                                       self._pool_joints[1][rows[1][pick, cols]]).to(self.seed_q.dtype)
        # the pair's pelvis drop: the smallest both arms reach at (no common one: the larger of the two smallest)
        picked = [self._pool_masks[a][rows[a][pick, cols]] for a in range(self.num_arms)]
        both = common[pick, cols]
        drop = torch.where(both > 0, self._lowest_drop(both),
                           torch.maximum(self._lowest_drop(picked[0]), self._lowest_drop(picked[1])))
        drop = torch.where(rest, torch.zeros_like(drop), drop)

        # placed on the stance frame (the pelvis's position at the stance height over the ground, upright, on the
        # pelvis's heading), world-fixed or riding (targets_w); then in the pelvis frame (believed_b)
        root_pos, root_quat = self.robot.data.root_pos_w[arm_ids], self.robot.data.root_quat_w[arm_ids]
        stance = self._stance_frame(arm_ids)
        targets_b = targets_b.to(self.believed_b.dtype)
        anchor = _apply(stance, yaw_quat(root_quat), targets_b)
        goal_v = targets_b.clone()
        if rest.any():
            goal_v[rest] = self.rest_pose_b
            anchor[rest] = _apply(root_pos[rest], root_quat[rest], goal_v[rest])
        believed = _relative(root_pos, root_quat, anchor)
        # from the solution the rejection sampling found for the pool row (damped least squares from the last
        # goal's solution stalls on a growing share of goals: 21% of the first, 63% of the fifth)
        seed = self._solve(believed, start_q, cfg.draw_solve_iters)
        seed[rest] = self._default_arm_q
        return {"believed_b": believed, "goal_w": anchor, "goal_v": goal_v, "world_flag": flag, "world_fixed": fixed,
                "rest_goal": rest, "needs_legs": drop > 1e-6, "z_offset": -drop, "seed_q": seed}

    def _lowest_drop(self, masks: torch.Tensor) -> torch.Tensor:
        """The smallest pelvis drop (m) set in each mask (0 where none is)."""
        bits = torch.stack([(masks >> i) & 1 for i in range(len(self._drops))], dim=-1)
        return torch.where(bits.any(dim=-1), self._drops[bits.float().argmax(dim=-1)], 0.0)

    def _eligible_rows(self) -> tuple[list[torch.Tensor], int]:
        """The level's pool rows per arm (goal_box's lower bound opened by f x curriculum_drop, and reached at a drop
        no larger) and the mask of the drops it allows; f = level_frac with the curriculum or a fixed level, else 0."""
        level = self.level if (self.cfg.curriculum or self.cfg.curriculum_fixed_level) else 1
        if self._eligible is None or self._eligible[0] != level:
            cfg = self.cfg
            max_drop = (level - 1) / max(cfg.curriculum_levels - 1, 1) * cfg.curriculum_drop
            allowed = sum(1 << i for i, d in enumerate(self._drops.tolist()) if d <= max_drop + 1e-6)
            z_low = cfg.goal_box[2][0] - max_drop - 1e-6
            rows = [torch.nonzero((poses[:, 2] >= z_low) & ((masks & allowed) != 0)).flatten()
                    for poses, masks in zip(self._pool_poses, self._pool_masks)]
            if min(len(r) for r in rows) == 0:
                raise RuntimeError(f"no pool rows at level {level}")
            self._eligible = (level, rows, allowed)
        return self._eligible[1], self._eligible[2]

    def _solve(self, command_b: torch.Tensor, start_q: torch.Tensor, iters: int) -> torch.Tensor:
        """(n, num_arms, 7): iters damped-least-squares iterations from start_q toward command_b, inside the joint
        limits."""
        cfg, kin = self.cfg, self._kin
        q = kin.solve(command_b.to(kin.dtype), start_q.to(kin.dtype), self._solve_low, self._solve_high, iters=iters,
                      damping=cfg.solve_damping, rot_weight=cfg.solve_rot_weight)
        return q.to(self.seed_q.dtype)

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
        if not self.goals_enabled:
            return 0.0
        if self.goals_enabled_at is None or self.cfg.arm_goal_ramp_steps <= 0:
            return 1.0
        return min(1.0, (self._env.common_step_counter - self.goals_enabled_at) / self.cfg.arm_goal_ramp_steps)

    def _update_command(self):
        """The release of held envs (wait_for_release); the world flag's frame (world-fixed while the command is
        still, riding on the stance frame while it walks, re-anchored at each switch); every arm goal re-expressed in
        the pelvis frame as it is now; then its joint solution a few iterations on, toward it."""
        if self.held.any():
            released = self.held & (self._env.support_share() <= 0.0)
            if released.any():
                ids = released.nonzero(as_tuple=True)[0]
                self.held[ids] = False
                self._resample(ids)
        root_pos, root_quat = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        if self.world_flag.any() or self.world_fixed.any():
            want = self.world_flag & self.arm_mode & self.still()
            entering = want & ~self.world_fixed
            if entering.any():  # anchored in the world where the riding goal is now
                ids = entering.nonzero(as_tuple=True)[0]
                self.anchor_pos[ids], self.anchor_quat[ids] = self._stance_frame(ids), yaw_quat(root_quat[ids])
                self.goal_w[ids] = _apply(self.anchor_pos[ids], self.anchor_quat[ids], self.goal_v[ids])
            leaving = self.world_fixed & ~want
            if leaving.any():  # riding on from where the world-fixed goal is now
                ids = leaving.nonzero(as_tuple=True)[0]
                self.goal_v[ids] = _relative(self._stance_frame(ids), yaw_quat(root_quat[ids]), self.goal_w[ids])
            self.world_fixed = want
        # every arm goal in the pelvis frame as it is now: world-fixed ones from the world, riding ones from the
        # stance frame (rest poses stay on the pelvis)
        ids = (self.arm_mode & ~self.rest_goal).nonzero(as_tuple=True)[0]
        if len(ids) > 0:
            self.believed_b[ids] = _relative(root_pos[ids], root_quat[ids], self.targets_w()[ids])
        self.seed_error.zero_()
        ids = (self.arm_mode & ~self.rest_goal).nonzero(as_tuple=True)[0]
        if len(ids) == 0:
            return
        seed = self._solve(self.believed_b[ids], self.seed_q[ids], self.cfg.step_solve_iters)
        self.seed_q[ids] = seed
        p, _ = self._kin._arm_links(seed.to(self._kin.dtype))
        self.seed_error[ids] = (p[:, :, 6].to(self.believed_b.dtype) - self.believed_b[ids][..., :3]).norm(dim=-1).amax(dim=1)

    def _step_curriculum(self):
        """Move the level on the last curriculum_window finished goals' reach (class doc); log the window's shares."""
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
                         "Curriculum/arm_needs_legs_goal_share": float(n[1] / n[0])}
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
class ArmTargetsCommandCfg(CommandTermCfg):
    """resampling_time_range is an arm goal's duration."""

    class_type: type = ArmTargetsCommand

    asset_name: str = MISSING
    velocity_command_name: str = MISSING
    """The velocity command whose stillness holds a flagged goal fixed in the world."""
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
    alone (the residual's gain is goal_ramp: 0 until the warm start ends), at the goal curriculum's first level. The
    legs so learn to walk with the arms moving, and both actors' goal and arm-joint inputs vary from the start: with
    the arms at rest through the warm start those inputs were constant, their scalers' spread near zero, and the legs
    fell when the first goals came (Paper200kScratch, Paper200kNoKneeScratch). False: no arm goal until the warm start
    ends, then their share ramps in (arm_goal_ramp_start)."""
    arm_goal_ramp_start: float = 0.1
    arm_goal_ramp_steps: int = 20000
    """Policy steps (200 s at 100 Hz): after the warm start the arms' residual ramps from 0 to its full gain over
    these, and without warm_start_goals the arm-goal share from arm_goal_ramp_start to arm_goal_prob; 0: at once."""
    rest_time_range: tuple[float, float] = (4.0, 8.0)
    """s: how long a rest pose that is not an arm goal lasts."""
    rest_goal_prob: float = 0.1
    """Share of arm goals that are each wrist's rest pose (the default joint angles)."""
    reach_pos_tol: float = 0.002
    reach_rot_tol: float = math.radians(5.0)
    reach_hold_s: float = 1.0
    """Reached (the bonus, the reached flag and metric): both wrists held within reach_pos_tol (m) and reach_rot_tol
    (rad) of the goal for reach_hold_s. The goal curriculum's test has its own tolerances and hold
    (curriculum_reach_*)."""

    # -- the goals' rejection sampling (the class doc)
    goal_box: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (0.10, 0.55), (0.00, 0.65), (0.05, 0.85))
    """m, pelvis frame: the left wrist position's (x, y, z) ranges; the right arm's y is mirrored."""
    approach_cone_deg: float = 45.0
    """The gripper's approach axis (the wrist's x) is drawn within this of forward."""
    wrist_up_cone_deg: float = 45.0
    """The roll about it keeps the wrist's z axis within this of up (pelvis frame; 180: any roll)."""
    joint_range_margin: float = 0.1
    """rad: a goal's joint solutions stay this far inside each soft joint limit."""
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
    """Draws after the first while the two arms' solutions collide with each other; the last is kept."""

    # -- the joint solution (the class doc)
    draw_solve_iters: int = 20
    """Damped-least-squares iterations when a goal is drawn, from the rejection sampling's solution of its row."""
    step_solve_iters: int = 3
    """... and at every policy step after, toward the command in the current pelvis frame."""
    solve_damping: float = 0.05
    solve_rot_weight: float = 0.5
    """m per rad of rotation in the solve's pose error."""

    # -- world-fixed goals, the gantry, the curriculum
    world_frame_prob: float = 0.0
    """Share of arm goals with the hidden world flag: world-fixed while the command is still (the class doc). 0 (the
    paper task): every goal rides on the stance frame."""
    wait_for_release: bool = True
    """No arm goal while a pre-pose gantry carries weight (env.support_share() > 0): the rest pose until it lets go."""
    curriculum: bool = True
    """The goal curriculum (the class doc): levels 1 to curriculum_levels open goal_box's lower bound down by up to
    curriculum_drop, to the goals only a crouch reaches."""
    curriculum_levels: int = 10
    curriculum_drop: float = 0.3
    """m: the deepest pelvis drop a goal may need (the last level's), and how far below goal_box the pool reaches."""
    drop_step: float = 0.05
    """m: the pool's grid of pelvis drops, 0 to curriculum_drop."""
    stance_height: float = STANCE_PELVIS_HEIGHT
    """m: the pelvis's height over the ground in the stance: the stance frame's (the class doc's goal heights)."""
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
    curriculum_reach_hold_s (its own hold: reach_hold_s is the bonus's). Wide and short enough to be met under
    training's exploration noise and while walking."""
    curriculum_fixed_level: int = 0
    """Pin the level (evals; 0: the curriculum's own, from the saved state)."""

    # -- the tabletop goals, sequences, one-arm moves and long holds (the class doc); 0: off, the paper task
    tabletop_prob: float = 0.0
    """Share of the fresh arm goals drawn from the tabletop family (both arms); 0: no tabletop family in the pool."""
    tabletop_pool_size: int = 100_000
    """Tabletop rows per arm."""
    tabletop_pinch_x: tuple[float, float] = (0.25, 0.60)
    tabletop_pinch_y: tuple[float, float] = (-0.10, 0.45)
    """m, pelvis frame: the pinch point's (the URDF's grasp frame) x and y ranges, the left arm's (the right's y
    mirrored): from 10 cm across the midline outward."""
    tabletop_table_height: tuple[float, float] = (0.70, 1.00)
    """m over the ground: the virtual table's top."""
    tabletop_clearance: tuple[float, float] = (0.02, 0.30)
    """m: the pinch point's height over the table's top."""
    tabletop_pitch_deg: tuple[float, float] = (45.0, 85.0)
    """deg: the approach axis below horizontal."""
    tabletop_heading_deg: float = 45.0
    """deg: the approach axis's turn about the vertical from forward, either way."""
    tabletop_roll_deg: float = 10.0
    """deg: the fingers' closing axis (the wrist's y) within this of horizontal."""
    tabletop_roll_flip_prob: float = 0.5
    """Share of the proposals with the gripper turned over about its approach axis (the closing axis level too)."""
    sequence_prob: float = 0.0
    """Share of the goals following an arm goal that are a sequence step (0: no neighbour table)."""
    sequence_dist_range: tuple[float, float] = (0.02, 0.15)
    """m: a neighbour's pinch point from the row's."""
    sequence_max_angle: float = math.radians(20.0)
    """rad: a neighbour's orientation from the row's."""
    sequence_neighbours: int = 16
    """Neighbours kept per row, drawn among all that qualify."""
    sequence_time_range: tuple[float, float] = (1.0, 4.0)
    """s: a sequence step's duration."""
    sequence_max_chain: int = 8
    """Sequence steps in a row at most."""
    one_arm_prob: float = 0.0
    """Share of the goals following an arm goal that move one arm only."""
    long_hold_prob: float = 0.0
    """Share of the arm goals that are not sequence steps held for long_hold_time_range."""
    long_hold_time_range: tuple[float, float] = (20.0, 60.0)
    """s."""
    # -- unified non-branching arm distribution (covers OMPL, tabletop, and paper poses continuously)
    unified_arm_dist: bool = False
    """True: build one single unified pool via ArmKinematics.propose_unified instead of branching paper vs tabletop."""
    unified_pinch_x: tuple[float, float] = (0.05, 0.65)
    """m, stance frame: pinch point x range covering close prep/staging through extended tabletop and paper reaches."""
    unified_pinch_y: tuple[float, float] = (-0.20, 0.65)
    """m, stance frame (left arm, mirrored for right): 20 cm across midline (handovers) out to full lateral reach."""
    unified_pinch_z: tuple[float, float] = (-0.28, 0.85)
    """m, stance frame: table surface (~0.70 m above floor) through overhead reach (curriculum opens curriculum_drop lower)."""
    unified_pitch_deg: tuple[float, float] = (-45.0, 89.0)
    """deg below horizontal: upward reaches (-45), horizontal (0), angled (15-45), and top-down grasps (45-89)."""
    unified_heading_deg: float = 90.0
    """deg: approach heading about vertical in [-heading_deg, +heading_deg]."""
    unified_roll_deg: float = 180.0
    """deg: continuous roll about approach axis in [-roll_deg, +roll_deg] (full circle: upright, staging, flipped)."""
    unified_goal_time_range: tuple[float, float] | None = None
    """s: when set, all non-rest goal durations are drawn log-uniformly from this range (no discrete hold branches)."""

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
