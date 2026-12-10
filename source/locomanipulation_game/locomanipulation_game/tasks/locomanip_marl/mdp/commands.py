"""Commands for the two-agent task: the legs' velocity command, the arms' wrist-pose goals and the reward-share weights.

The three run side by side on their own timers: the velocity command (ModalVelocityCommand) never waits for an arm
goal, and an arm goal (ArmTargetsCommand) rides along with the pelvis at its height over the ground whatever the legs
do, or stays fixed in the world while the velocity command is still. Every arm command is a pose in the pelvis frame:
what the policies see.
"""

from __future__ import annotations

import math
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
from .arm_kinematics import ArmKinematics, matrix_from_quat, rotation_error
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
    """Unified continuous velocity command, low-passed, with tracking-kernel curriculum, tracking metrics, and pose target.

    **Unified sampler.** A resample is a stand (zero command) with probability rel_standing_envs, or with probability
    stop_after_walk_prob when following a walk (ending norm > stop_after_walk_speed), held for a log-uniform duration
    in unified_stand_time_range. Otherwise it is a moving command over a uniformly chosen non-empty subset of
    {vx, vy, wz} (1-, 2-, or 3-axis), with each active axis's magnitude drawn log-uniformly from unified_min_speed to
    cfg.ranges (random sign) and held for a log-uniform duration in unified_move_time_range.

    **Filter.** `command`, what the observations, the tracking rewards, the gait clock and the metrics read, is the
    sampled command vel_command_b through a first-order low-pass with time constant command_filter_tau (sport mode's
    response), stepped once per policy step and zeroed at reset; 0: no filter.

    **Window & kernels.** The pelvis velocity (vx, vy, wz) and the command are each averaged over the last gait cycle
    (gait_period). The tracking rewards read lin_vel_std and ang_vel_std, narrowed by _judge_kernels.

    **Pose target.** With pose_target, every stand and every short moving command (duration <=
    unified_pose_target_max_s) carries a virtual target for the pelvis's horizontal pose (x, y, yaw in world): the
    pelvis's pose at the command's first step, advanced every step by the low-passed command integrated in the target's
    own heading. pose_target_error() gives the pelvis's distance and yaw error to it.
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
        self._cmd_duration = zeros()  # s: sampled duration of the current command (for short-move pose-target gating)
        self.drawn = {"walk": 0, "stand": 0}
        # -- the pose target (x, y, yaw, world), the pose at the command's start, set at its first step (fresh)
        self.pose_target = torch.zeros(self.num_envs, 3, device=self.device)
        self.pose_start = torch.zeros(self.num_envs, 3, device=self.device)
        self._pose_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._pose_sums = {key: zeros() for key in ("short_n", "short_pos", "short_yaw", "stand_n",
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
            judged = had & commanded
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
        the target applies (pose_target on a stand or short move <= unified_pose_target_max_s)."""
        pose = self.pelvis_pose()
        dist = torch.norm(pose[:, :2] - self.pose_target[:, :2], dim=1)
        yaw = torch.atan2(torch.sin(pose[:, 2] - self.pose_target[:, 2]), torch.cos(pose[:, 2] - self.pose_target[:, 2]))
        if not self.cfg.pose_target:
            active = torch.zeros_like(self._pose_fresh)
        else:
            short_move = (self.mode == 0) & (self._cmd_duration <= self.cfg.unified_pose_target_max_s)
            active = ((self.mode == 1) | short_move) & ~self._pose_fresh
        return dist, yaw.abs(), active

    def _judge_pose_targets(self, ids: torch.Tensor):
        """At the timer's end of the commands of ids: a short move's final error, a stand's drift, and a
        stand-after-walk's travel, added to the episode sums."""
        if not self.cfg.pose_target or len(ids) == 0:
            return
        dist, yaw, active = self.pose_target_error()
        dist, yaw, active = dist[ids], yaw[ids], active[ids]
        mode, sums = self.mode[ids], self._pose_sums
        short = (active & (mode == 0)).float()
        stand = (active & (mode == 1)).float()
        sums["short_n"][ids] += short
        sums["short_pos"][ids] += dist * short
        sums["short_yaw"][ids] += yaw * short
        sums["stand_n"][ids] += stand
        sums["stand_pos"][ids] += dist * stand
        sums["stand_yaw"][ids] += yaw * stand
        walkstop = stand * self.after_walk[ids].float()
        travel = torch.norm(self.pelvis_pose()[ids, :2] - self.pose_start[ids, :2], dim=1)
        sums["walkstop_n"][ids] += walkstop
        sums["walkstop_travel"][ids] += travel * walkstop

    def stand(self, env_ids: torch.Tensor):
        """A zero command (and low-pass) for env_ids until their next resample."""
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_filtered[env_ids] = 0.0
        self.is_standing_env[env_ids] = True
        self.mode[env_ids] = 1

    def _log_uniform(self, n: int, lo: float, hi: float) -> torch.Tensor:
        """Return n log-uniform samples in [lo, hi] (or constant lo if lo == hi)."""
        if hi <= lo:
            return torch.full((n,), float(lo), device=self.device)
        return lo * (hi / lo) ** torch.rand(n, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        all_ids = torch.as_tensor(env_ids, device=self.device)
        self._judge_pose_targets(all_ids)
        self._end_segments(all_ids)
        self._since_cmd[env_ids] = 0.0
        walked = self.vel_command_b[all_ids].norm(dim=1) > self.cfg.stop_after_walk_speed  # the command ending now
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
        self.drawn["stand"] += len(stand_ids)
        self.drawn["walk"] += m

    def _update_command(self):
        super()._update_command()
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
            sums = self._pose_sums
            for key, n in (("short_pos", "short_n"), ("short_yaw", "short_n"),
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
    stop_after_walk_prob: float = 0.5
    """Probability that a resample following a walk is a stand."""
    stop_after_walk_speed: float = 0.03
    """The norm over (vx, vy, wz) of the ending command above which it was a walk (the env's stand/walk gate)."""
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
    # -- unified non-branching velocity distribution (covers /skill/step, Nav2, and paper ranges continuously)
    unified_min_speed: tuple[float, float, float] = (0.05, 0.05, 0.08)
    """Smallest active-axis speed (m/s, m/s, rad/s) of the unified log-uniform velocity draw."""
    unified_move_time_range: tuple[float, float] = (0.3, 10.0)
    """s: moving command duration drawn log-uniformly (0.3-1 s step moves through 3-10 s Nav2 walks)."""
    unified_stand_time_range: tuple[float, float] = (1.5, 60.0)
    """s: stand duration drawn log-uniformly (1.5-4 s post-step settles through 20-60 s stands)."""
    unified_pose_target_max_s: float = 3.0
    """s: moving commands at or below this duration also carry the integrated pose target (alongside all stands)."""
    pose_target: bool = True
    """The integrated horizontal pose target of stands and short moves (mdp.pose_target_exp / pose_target_linear)."""


class ArmTargetsCommand(CommandTerm):
    """Per env, a wrist pose per arm in the pelvis frame: an arm goal sampled online with live IK, or each wrist's rest pose.

    **Events.** Reset or the timer running out. Once goals are drawn (goals_drawn: from the start with
    warm_start_goals, else once goals_enabled, which the env sets when its warm start ends), the next command is an
    arm goal with probability arm_goal_prob, lasting a log-uniform duration in unified_goal_time_range; otherwise each
    wrist's rest pose (the wrist pose at the default joint angles) for rest_time_range.

    **Online goals (no pose table).** Goals are drawn directly on the fly in the unified continuous workspace
    (unified_pinch_x/y/z, unified_pitch_deg, unified_heading_deg, full roll) via batched FK + collision filtering
    (ArmKinematics.sample_fresh_online / sample_one_arm_online) and local Cartesian perturbations for sequence steps
    (ArmKinematics.propose_sequence_step). With curriculum, levels 1 to curriculum_levels open crouch pelvis drops up
    to curriculum_drop. Every drawn goal solves 15-DoF torso-centered IK (draw_solve_iters), and every policy step
    re-solves IK into the current pelvis frame (step_solve_iters).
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
        # -- continuing goals (sequences, one-arm moves, world-fixed anchor) and draw counters
        self.has_goal = flags()
        self.chain = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.anchor_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.anchor_quat = torch.zeros(self.num_envs, 4, device=self.device)
        self.anchor_quat[:, 0] = 1.0
        self.drawn = {key: 0 for key in ("goals", "rest", "moved_arms", "sequence", "one_arm", "world_flag")}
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
        self.seed_q = self._default_arm_q.unsqueeze(0).repeat(self.num_envs, 1)  # (N, 15)
        if bool(self._kin.collides(self._default_arm_q.to(self._kin.dtype).unsqueeze(0))[0]):
            raise RuntimeError("the rest pose reads as a self-collision: the collision spheres are wrong")
        self.rest_pose_b: torch.Tensor = self._kin.rest_pose(self._default_arm_q).to(self.believed_b.dtype)
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(int(getattr(env.cfg, "seed", None) or 0))

    def __str__(self) -> str:
        cfg = self.cfg
        msg = "ArmTargetsCommand (online IK, no pose table):\n"
        msg += f"\tBodies: {cfg.body_names}\n"
        msg += f"\tArm goal probability once enabled: {cfg.arm_goal_prob}, rest poses {cfg.rest_time_range} s\n"
        msg += (f"\tUnified pinch box (stance frame): x={cfg.unified_pinch_x}, y={cfg.unified_pinch_y}, "
                f"z={cfg.unified_pinch_z} (drop up to {cfg.curriculum_drop} m), pitch={cfg.unified_pitch_deg} deg, "
                f"heading=+-{cfg.unified_heading_deg} deg\n")
        msg += (f"\tDurations {cfg.unified_goal_time_range} s, sequence {cfg.sequence_prob}, "
                f"one-arm {cfg.one_arm_prob}, world-fixed {cfg.world_frame_prob}\n")
        return msg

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
        _add_weighted_mean(extras, "world_fixed_share", self._fixed_steps[ids], self._goal_steps_all[ids])
        self._fixed_steps[ids] = 0.0
        self._goal_steps_all[ids] = 0.0
        extras.update({f"drawn_{key}": float(v) for key, v in self.drawn.items()})  # since the start
        self.has_goal[ids] = False  # a new episode's first goal continues none
        self.chain[ids] = 0
        self.invalidate_errors()
        extras.update(super().reset(env_ids))
        return extras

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
        # what a continuing goal keeps, read before the flags clear
        prev = {"cont": self.arm_mode & ~self.rest_goal & ~self.held & self.has_goal,
                "flag": self.world_flag.clone(), "fixed": self.world_fixed.clone(),
                "drop": (-self.z_offset).clamp(min=0.0)}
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
            self.has_goal[hold_ids] = False
            self.time_left[hold_ids] = 1.0e6
            env_ids, arm_goal = env_ids[~hung], arm_goal[~hung]

        # -- no goal: each wrist's rest pose
        rest_ids = env_ids[~arm_goal]
        if len(rest_ids) > 0:
            self.believed_b[rest_ids] = self.rest_pose_b
            self.goal_v[rest_ids] = self.rest_pose_b
            self.seed_q[rest_ids] = self._default_arm_q
            self.has_goal[rest_ids] = False
            self.time_left[rest_ids] = torch.empty(len(rest_ids), device=self.device).uniform_(*self.cfg.rest_time_range)

        arm_ids = env_ids[arm_goal]
        if len(arm_ids) > 0:
            self._draw_online(arm_ids, prev["cont"][arm_ids], prev["flag"][arm_ids],
                              prev["fixed"][arm_ids], prev["drop"][arm_ids])

    def _draw_online(self, ids: torch.Tensor, cont: torch.Tensor, prev_flag: torch.Tensor,
                     prev_fixed: torch.Tensor, prev_drop: torch.Tensor):
        """Draw arm goals for ids on the fly (no pose table) and resolve 15-DoF torso-centered IK."""
        cfg, dev, m = self.cfg, self.device, len(ids)
        kin = self._kin
        rest = torch.rand(m, device=dev) < cfg.rest_goal_prob
        cont = cont & ~rest
        one = cont & (torch.rand(m, device=dev) < cfg.one_arm_prob)
        moving_arm = torch.randint(self.num_arms, (m,), device=dev)
        move = torch.ones(m, self.num_arms, dtype=torch.bool, device=dev)
        move[one] = torch.nn.functional.one_hot(moving_arm[one], self.num_arms).bool()
        seq_want = cont & (torch.rand(m, device=dev) < cfg.sequence_prob) & (self.chain[ids] < cfg.sequence_max_chain)
        flag_new = (torch.rand(m, device=dev) < cfg.world_frame_prob) & ~rest

        max_drop = (self.level_frac * cfg.curriculum_drop
                    if (cfg.curriculum or cfg.curriculum_fixed_level) else 0.0)
        z_box_full = (cfg.unified_pinch_z[0] - max_drop, cfg.unified_pinch_z[1])

        targets_b = self.rest_pose_b.unsqueeze(0).repeat(m, 1, 1)
        start_q = self._default_arm_q.unsqueeze(0).repeat(m, 1)
        drop = torch.zeros(m, device=dev, dtype=self.z_offset.dtype)
        seq = torch.zeros(m, dtype=torch.bool, device=dev)
        resolved = rest.clone()

        # 1. Sequence steps: local Cartesian perturbation + live coupled 15-DoF IK check
        seq_idx = torch.nonzero(seq_want & ~resolved).flatten()
        if len(seq_idx) > 0:
            s_ids = ids[seq_idx]
            prev_v = self.goal_v[s_ids].to(kin.dtype)
            prev_q = self.seed_q[s_ids].to(kin.dtype)
            d_seq = prev_drop[seq_idx].clamp(max=max_drop).to(kin.dtype)
            cand = kin.propose_sequence_step(
                prev_v, move[seq_idx], cfg.sequence_dist_range, cfg.sequence_max_angle,
                cfg.unified_pinch_x, cfg.unified_pinch_y, z_box_full, self._generator)
            raised = cand.clone()
            raised[..., 2] += d_seq.unsqueeze(1)
            q_seq = kin.solve(raised, prev_q, self._solve_low, self._solve_high, iters=cfg.draw_solve_iters,
                              damping=cfg.solve_damping, rot_weight=cfg.solve_rot_weight)
            p, R = kin._arm_links(q_seq)
            Rg = matrix_from_quat(raised[..., 3:])
            ok = ((p[:, :, 6] - raised[..., :3]).norm(dim=-1) < cfg.reach_check_pos_tol).all(dim=1)
            ok &= (rotation_error(Rg, R[:, :, 6]).norm(dim=-1) < cfg.reach_check_rot_tol).all(dim=1)
            ok &= ~kin.collides(q_seq)
            if ok.any():
                hit = seq_idx[ok]
                targets_b[hit] = cand[ok].to(targets_b.dtype)
                start_q[hit] = q_seq[ok].to(start_q.dtype)
                drop[hit] = d_seq[ok].to(drop.dtype)
                seq[hit] = True
                resolved[hit] = True

        # 2. One-arm moves (non-sequence, or sequence fallback when keeping one arm): sample moving arm at current torso
        one_idx = torch.nonzero(one & ~resolved).flatten()
        if len(one_idx) > 0:
            o_ids = ids[one_idx]
            d_one = prev_drop[one_idx].clamp(max=max_drop).to(kin.dtype)
            prev_raised = self.goal_v[o_ids].to(kin.dtype).clone()
            prev_raised[..., 2] += d_one.unsqueeze(1)
            poses_one, q_one, ok_one = kin.sample_one_arm_online(
                prev_raised, self.seed_q[o_ids].to(kin.dtype), moving_arm[one_idx],
                self._solve_low, self._solve_high, cfg.unified_pinch_x, cfg.unified_pinch_y, cfg.unified_pinch_z,
                cfg.unified_pitch_deg, cfg.unified_heading_deg, self._generator)
            if ok_one.any():
                poses_one[..., 2] -= d_one.unsqueeze(1)
                hit = one_idx[ok_one]
                targets_b[hit] = poses_one[ok_one].to(targets_b.dtype)
                start_q[hit] = q_one[ok_one].to(start_q.dtype)
                drop[hit] = d_one[ok_one].to(drop.dtype)
                resolved[hit] = True

        # 3. Fresh two-arm online goals for everything remaining
        fresh_idx = torch.nonzero(~resolved).flatten()
        if len(fresh_idx) > 0:
            poses_f, q_f, drop_f = kin.sample_fresh_online(
                len(fresh_idx), self._default_arm_q, self._solve_low, self._solve_high,
                cfg.unified_pinch_x, cfg.unified_pinch_y, cfg.unified_pinch_z,
                cfg.unified_pitch_deg, cfg.unified_heading_deg, max_drop, cfg.drop_step, self._generator)
            targets_b[fresh_idx] = poses_f.to(targets_b.dtype)
            start_q[fresh_idx] = q_f.to(start_q.dtype)
            drop[fresh_idx] = drop_f.to(drop.dtype)
            move[fresh_idx] = True

        # Frames: a continuing goal keeps its flag, state and anchor; a fresh one draws them
        keep_cont = cont & (seq | (one & resolved))
        flag = torch.where(keep_cont, prev_flag, flag_new)
        fixed = torch.where(keep_cont, prev_fixed, flag_new & self.still()[ids])
        root_pos, root_quat = self.robot.data.root_pos_w[ids], self.robot.data.root_quat_w[ids]
        keep_anchor = (keep_cont & prev_fixed).unsqueeze(1)
        anchor_pos = torch.where(keep_anchor, self.anchor_pos[ids], self._stance_frame(ids))
        anchor_quat = torch.where(keep_anchor, self.anchor_quat[ids], yaw_quat(root_quat))
        new = (move | ~keep_cont.unsqueeze(1)).unsqueeze(-1)
        goal_v = torch.where(new, targets_b, self.goal_v[ids])
        goal_w = torch.where(new, _apply(anchor_pos, anchor_quat, targets_b), self.goal_w[ids])
        if rest.any():
            goal_v[rest] = self.rest_pose_b
            goal_w[rest] = _apply(root_pos[rest], root_quat[rest], goal_v[rest])
            drop[rest] = 0.0
        self.goal_v[ids], self.goal_w[ids] = goal_v, goal_w
        self.anchor_pos[ids], self.anchor_quat[ids] = anchor_pos, anchor_quat
        self.world_flag[ids], self.world_fixed[ids] = flag, fixed
        self.rest_goal[ids] = rest
        self.needs_legs[ids] = drop > 1.0e-6
        self.z_offset[ids] = -drop
        self.has_goal[ids] = ~rest
        self.chain[ids] = torch.where(seq, self.chain[ids] + 1, 0)

        # Log-uniform continuous goal duration
        lo_t, hi_t = cfg.unified_goal_time_range
        dur = lo_t * (hi_t / lo_t) ** torch.rand(m, device=dev)
        self.time_left[ids] = torch.where(rest, self.time_left[ids], dur)

        # Re-express in current pelvis frame and resolve 15-DoF torso-centered IK
        self.believed_b[ids[rest]] = self.rest_pose_b
        believed = _relative(root_pos, root_quat, self.targets_w()[ids])
        self.believed_b[ids] = believed
        seed = self._solve(believed, start_q, cfg.draw_solve_iters)
        seed[rest] = self._default_arm_q
        self.seed_q[ids] = seed

        goal = ~rest
        drawn = self.drawn
        drawn["goals"] += m
        drawn["rest"] += int(rest.sum())
        moved = new.squeeze(-1) & goal.unsqueeze(1)
        drawn["moved_arms"] += int(moved.sum())
        drawn["sequence"] += int(seq.sum())
        drawn["one_arm"] += int((one & goal & ~move.all(dim=1)).sum())
        drawn["world_flag"] += int(flag.sum())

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

    # -- online goal sampling & IK limits (no pose table)
    joint_range_margin: float = 0.1
    """rad: a goal's joint solutions stay this far inside each soft joint limit."""
    reach_random_starts: int = 3
    """Random start configurations for multi-start IK solves."""
    reach_check_pos_tol: float = 0.01
    reach_check_rot_tol: float = math.radians(5.0)
    """A sequence-step candidate is kept when IK converges within these of it (m, rad)."""

    # -- the joint solution
    draw_solve_iters: int = 20
    """Damped-least-squares iterations when a goal is drawn."""
    step_solve_iters: int = 3
    """... and at every policy step after, toward the command in the current pelvis frame."""
    solve_damping: float = 0.05
    solve_rot_weight: float = 0.5
    """m per rad of rotation in the solve's pose error."""

    # -- world-fixed goals, the gantry, the curriculum
    world_frame_prob: float = 0.8
    """Share of arm goals with the hidden world flag: world-fixed while the velocity command is still."""
    wait_for_release: bool = True
    """No arm goal while a pre-pose gantry carries weight (env.support_share() > 0): the rest pose until it lets go."""
    curriculum: bool = True
    """The goal curriculum: levels 1 to curriculum_levels open crouch pelvis drops up to curriculum_drop."""
    curriculum_levels: int = 10
    curriculum_drop: float = 0.3
    """m: the deepest pelvis drop a goal may need (the last level's)."""
    drop_step: float = 0.05
    """m: quantization step of pelvis drops from 0 to curriculum_drop."""
    stance_height: float = STANCE_PELVIS_HEIGHT
    """m: the pelvis's height over the ground in the stance."""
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

    # -- unified non-branching arm distribution (sampled online, no pose table)
    unified_pinch_x: tuple[float, float] = (0.05, 0.65)
    """m, stance frame: pinch point x range covering close prep/staging through extended reaches."""
    unified_pinch_y: tuple[float, float] = (-0.20, 0.65)
    """m, stance frame (left arm, mirrored for right): 20 cm across midline (handovers) out to full lateral reach."""
    unified_pinch_z: tuple[float, float] = (-0.28, 0.85)
    """m, stance frame: table surface (~0.70 m above floor) through overhead reach (curriculum opens curriculum_drop lower)."""
    unified_pitch_deg: tuple[float, float] = (-45.0, 89.0)
    """deg below horizontal: upward reaches (-45), horizontal (0), angled (15-45), and top-down grasps (45-89)."""
    unified_heading_deg: float = 90.0
    """deg: approach heading about vertical in [-heading_deg, +heading_deg]."""
    unified_roll_deg: float = 180.0
    """deg: continuous roll about approach axis in [-roll_deg, +roll_deg] (full circle)."""
    unified_goal_time_range: tuple[float, float] = (1.0, 60.0)
    """s: all non-rest goal durations are drawn log-uniformly from this range."""
    sequence_prob: float = 0.5
    """Share of goals following an arm goal that are a local Cartesian sequence step."""
    sequence_dist_range: tuple[float, float] = (0.02, 0.15)
    """m: pinch-point displacement of a sequence step."""
    sequence_max_angle: float = math.radians(20.0)
    """rad: orientation perturbation of a sequence step."""
    sequence_max_chain: int = 8
    """Sequence steps in a row at most."""
    one_arm_prob: float = 0.5
    """Share of goals following an arm goal that move one arm only."""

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
