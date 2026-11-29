"""Commands for the two-agent task: navigation OR an arm goal, never both.

At every command event ArmTargetsCommand gives an env either navigation (the velocity command is live, each wrist
holds its rest pose, fixed in the pelvis frame) or, once the env's warm start is over, an arm goal (zero velocity, a
wrist pose per arm from a table of standing-reachable poses, lowered by the depth curriculum). Every arm command is a
pose in the pelvis frame, held for the task whatever the pelvis does: what the policies see, and what the rewards and
reach detection score.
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
from isaaclab.sensors import ContactSensor
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    axis_angle_from_quat,
    combine_frame_transforms,
    quat_error_magnitude,
    quat_from_angle_axis,
    quat_inv,
    quat_mul,
    quat_unique,
    subtract_frame_transforms,
)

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


def _balance_cells(table: torch.Tensor, cell: float, size: int, min_rows: int, generator: torch.Generator) -> torch.Tensor:
    """table resampled so every occupied cell (a cube of side cell, by position) holds size // cells rows.

    Random joint angles crowd the wrist onto the outstretched shell of the workspace. Each cell is drawn without
    replacement where it has enough rows, with random repeats where it has fewer; cells with fewer than min_rows
    rows (slivers at the workspace edge) are dropped.
    """
    keys = torch.floor(table[:, :3] / cell).long()
    _, cell_of, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
    kept = counts >= min_rows
    quota = max(size // max(int(kept.sum()), 1), 1)
    # rows grouped by cell, in random order within it; rank = position inside its cell
    noise = torch.rand(len(table), generator=generator, device=table.device, dtype=torch.float64)
    order = torch.argsort(cell_of.double() + noise)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(len(table), device=table.device) - starts[cell_of[order]]
    rows = order[(rank < quota) & kept[cell_of[order]]]
    short = torch.nonzero(kept & (counts < quota)).flatten()
    if len(short) > 0:
        cells = torch.repeat_interleave(short, quota - counts[short])
        pick = (torch.rand(len(cells), generator=generator, device=table.device) * counts[cells]).long()
        rows = torch.cat([rows, order[starts[cells] + pick]])
    return table[rows]


def _add_weighted_mean(extras: dict, key: str, total: torch.Tensor, count: torch.Tensor):
    """extras[key] = sum(total) / sum(count) over the logged envs; left out when none had a counted step."""
    steps = count.sum().item()
    if steps > 0:
        extras[key] = total.sum().item() / steps


class ModalVelocityCommand(UniformVelocityCommand):
    """UniformVelocityCommand that is zero during arm goals.

    A resampled moving command is replaced, with probability pure_turn_prob, by a turn in place (|yaw rate| in
    pure_turn_speed, either sign) and with probability pure_lateral_prob by a sideways walk (|vy| in
    pure_lateral_speed): uniform sampling almost never draws either; with probability nav2_walk_prob by a command in
    Nav2's box (nav2_limits: each axis uniform within +-its limit, then at the limit with probability 1/2, as the
    planner's saturated commands). In training the command changes at every navigation event (ArmTargetsCommand's
    nav_time_range); its own resampling_time_range only runs out inside arm goals, where it is zero anyway.

    **Stops.** A resample that follows a walk (the raw command's norm over vx, vy, wz above stop_after_walk_speed) is,
    with probability stop_after_walk_prob, a stand (zero command) held for stop_time_range s: the stop after a walk,
    which the standing terms then cover.

    **Filter.** `command`, what the observations, the tracking rewards, the gait clock and the metrics read, is the
    sampled command vel_command_b through a first-order low-pass with time constant command_filter_tau (sport mode's
    response), stepped once per policy step and zeroed at reset and during arm goals; 0: no filter.

    **Window.** The pelvis velocity (vx, vy, wz) and the command are each averaged over the last gait cycle (the env's
    gait_period): within a stride the pelvis sways, surges and twists about as much as a small command asks for.

    **Kernels.** The tracking rewards read lin_vel_std and ang_vel_std, each one stage of cfg.lin_vel_stds /
    cfg.ang_vel_stds for all envs, judged apart (_judge_kernels). A navigation segment, one velocity command held
    outside arm goals, ends at the next resample, arm goal or reset; it hits the linear kernel when its mean xy error
    (cycle-mean velocity) is under lin_vel_std, judged only if it commanded a walk (|v_xy| >= min_cos_speed), and the
    yaw kernel when its mean cycle-mean yaw-rate error is under ang_vel_std, judged only if it commanded a turn
    (|w_z| >= min_cos_speed). A segment ended by a fall misses. After every kernel_window_segments judged segments the
    stage narrows when at least kernel_promote_share hit and widens below kernel_demote_share: the kernels follow the
    error down, so standing still against a walk command stops paying.

    **Sport-mode metrics.** The sport-mode scorecard's tracking numbers (evals/common/legs_metrics.py), measured
    on training's own navigation from the cycle means: a sample every sport_metric_stride steps per env once the
    window is full, sport_settle_s after a resample or reset, while a
    command is given (|vx| or |vy| or |wz| over 0.05). The last sport_metric_samples samples of each kind are kept
    (sport_metrics): linear and angular error over all of them; cos and the speed ratio (median) where
    |v_cmd| >= 0.1; turn sense and the turn ratio (median) where |w_cmd| >= 0.1. The scorecard fits each controller's
    lag instead of leaving the transients out, and runs without pushes or randomization.

    **Logs.** Per episode: the navigation tracking error, the walking cos-sim of the commanded and the true xy
    velocity (|v_cmd| >= min_cos_speed), and the mean knee angle while standing and while walking.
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
        # -- tracking-kernel curriculum: per-env sums over the current navigation segment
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
        """Judge the navigation segments of env_ids that had steps, then clear their sums."""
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

    def _arm_mode(self) -> torch.Tensor:
        return self._env.command_manager.get_term(self.cfg.arm_command_name).legs_arm_mode

    def _resample_command(self, env_ids: Sequence[int]):
        all_ids = torch.as_tensor(env_ids, device=self.device)
        self._end_segments(all_ids)
        self._since_cmd[env_ids] = 0.0
        walked = self.vel_command_b[all_ids].norm(dim=1) > self.cfg.stop_after_walk_speed  # the command ending now
        super()._resample_command(env_ids)
        ids = all_ids[~self.is_standing_env[all_ids]]
        u = torch.rand(len(ids), device=self.device)
        p_turn, p_lateral, p_nav2 = self.cfg.pure_turn_prob, self.cfg.pure_lateral_prob, self.cfg.nav2_walk_prob
        turn = ids[u < p_turn]
        lateral = ids[(u >= p_turn) & (u < p_turn + p_lateral)]
        for sub, axis, speed in ((turn, 2, self.cfg.pure_turn_speed), (lateral, 1, self.cfg.pure_lateral_speed)):
            if len(sub) == 0:
                continue
            sign = torch.where(torch.rand(len(sub), device=self.device) < 0.5, -1.0, 1.0)
            self.vel_command_b[sub] = 0.0
            self.vel_command_b[sub, axis] = sign * torch.empty(len(sub), device=self.device).uniform_(*speed)
        nav2 = ids[(u >= p_turn + p_lateral) & (u < p_turn + p_lateral + p_nav2)]
        if len(nav2) > 0:
            limit = torch.tensor(self.cfg.nav2_limits, device=self.device)
            cmd = (2.0 * torch.rand(len(nav2), 3, device=self.device) - 1.0) * limit
            saturate = torch.rand(len(nav2), 3, device=self.device) < 0.5
            self.vel_command_b[nav2] = torch.where(saturate, torch.sign(cmd) * limit, cmd)
        stop = all_ids[walked & (torch.rand(len(all_ids), device=self.device) < self.cfg.stop_after_walk_prob)]
        if len(stop) > 0:
            self.is_standing_env[stop] = True
            self.vel_command_b[stop] = 0.0
            self.time_left[stop] = torch.empty(len(stop), device=self.device).uniform_(*self.cfg.stop_time_range)
            self.stops_after_walk += len(stop)

    def _update_command(self):
        super()._update_command()
        arm = self._arm_mode()
        self.vel_command_b[arm] = 0.0
        if self.cfg.command_filter_tau > 0:
            self.vel_command_filtered += self._filter_alpha * (self.vel_command_b - self.vel_command_filtered)
            self.vel_command_filtered[arm] = 0.0

    def _update_metrics(self):
        super()._update_metrics()
        nav = 1.0 - self._arm_mode().float()
        data = self.robot.data
        command = self.command
        vel = torch.cat([data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]], dim=-1)
        self._nav_steps += nav
        self._nav_err_xy += torch.norm(command[:, :2] - vel[:, :2], dim=-1) * nav
        self._nav_err_yaw += torch.abs(command[:, 2] - vel[:, 2]) * nav
        walk = nav * (torch.norm(command[:, :2], dim=-1) >= self.cfg.min_cos_speed).float()
        self._walk_steps += walk
        self._walk_cos += torch.nn.functional.cosine_similarity(command[:, :2], vel[:, :2], dim=-1, eps=1e-6) * walk
        knee = data.joint_pos[:, self._knee_ids].mean(dim=1)
        standing = standing_command(self._env, command).float() * nav
        self._stand_steps += standing
        self._stand_knee += knee * standing
        self._move_steps += nav - standing
        self._move_knee += knee * (nav - standing)
        # a navigation segment ends when an arm goal starts
        started = torch.nonzero((nav < 0.5) & (self._seg_steps > 0)).flatten()
        if len(started) > 0:
            self._end_segments(started)
        # the gait-cycle means; the kernels judge their errors
        self._vel_samples[:, self._slot] = vel
        self._cmd_samples[:, self._slot] = command
        self._slot = (self._slot + 1) % self._window
        self._count = torch.clamp(self._count + 1.0, max=self._window)
        vel_mean = self._vel_samples.sum(dim=1) / self._count.unsqueeze(-1)
        self._seg_steps += nav
        self._seg_err_xy += torch.norm(command[:, :2] - vel_mean[:, :2], dim=-1) * nav
        self._seg_err_yaw += torch.abs(command[:, 2] - vel_mean[:, 2]) * nav
        self._seg_cmd = torch.where(nav.unsqueeze(-1) > 0.5, command, self._seg_cmd)
        self._since_cmd += 1.0
        self._add_sport_samples(nav > 0.5, vel_mean)

    def _add_sport_samples(self, nav: torch.Tensor, vel: torch.Tensor):
        """One step's sport-mode metric samples (the class docstring's Sport-mode metrics) from vel, the cycle-mean
        velocity, and the cycle-mean command."""
        cfg, env = self.cfg, self._env
        step = env.common_step_counter
        cmd = self._cmd_samples.sum(dim=1) / self._count.clamp(min=1.0).unsqueeze(-1)
        valid = nav & (self._count >= self._window) & (self._since_cmd >= self._settle_steps)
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
        """The sport-mode metrics over the kept samples (nan where a kind has fewer than min_samples): turn_sense,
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
    arm_command_name: str = MISSING
    pure_turn_prob: float = 0.0
    pure_turn_speed: tuple[float, float] = (0.2, 0.97)       # rad/s
    pure_lateral_prob: float = 0.0
    pure_lateral_speed: tuple[float, float] = (0.15, 0.54)   # m/s
    nav2_walk_prob: float = 0.0
    """Share of the moving commands drawn in Nav2's box (nav2_limits), each axis at its limit half the time."""
    nav2_limits: tuple[float, float, float] = (0.3, 0.2, 0.5)
    """vx, vy (m/s), wz (rad/s): the limits GOLEM's Nav2 sends the H1-2 (its bags, 2026-11-24)."""
    stop_after_walk_prob: float = 0.0
    """Probability that a resample following a walk is a stand held for stop_time_range (the class doc)."""
    stop_after_walk_speed: float = 0.2
    """The norm over (vx, vy, wz) of the ending command above which it was a walk."""
    stop_time_range: tuple[float, float] = (10.0, 20.0)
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
    """Judged navigation segments (all envs) per window, each kernel apart."""
    kernel_promote_share: float = 0.5
    kernel_demote_share: float = 0.25
    # -- sport-mode metrics
    sport_metric_samples: int = 2**18
    """Samples kept per kind (ModalVelocityCommand.sport_metrics)."""
    sport_metric_stride: int = 8
    """A sample from each env every this many steps (staggered over the envs)."""
    sport_settle_s: float = 1.0
    """s: left out after a resample or reset."""


class ArmTargetsCommand(CommandTerm):
    """Per env, either navigation (each wrist holds its rest pose) or an arm goal (one wrist pose per arm), each a pose
    in the pelvis frame.

    **Events.** Reset or the timer running out. Once goals_enabled (the env sets it when its warm start ends), the
    next task is an arm goal with probability arm_goal_prob, lasting resampling_time_range; otherwise navigation for
    nav_time_range, with a fresh velocity command. During navigation each wrist holds its rest pose, the wrist pose
    at the default joint angles, fixed in the pelvis frame. During an arm goal the velocity command is zero
    (ModalVelocityCommand).

    **Goals.** The tables hold collision-free wrist poses at random arm joint angles with the robot standing, in the
    pelvis frame, those less than min_target_x ahead of the pelvis dropped, balanced over balance_cell cubes. They
    are built once per run and saved to <log_dir>/<table_file>. A goal's height h above the ground is drawn
    uniformly from [z_min, z_max]. Each arm's pose is drawn uniformly from its table rows within arm_height_spread
    of h, so the wrists sit at h +- arm_height_spread with their table's reach at that height. Below what the
    standing table reaches, the rows come from its lowest band and both are lowered together by the difference
    (target_drop): the robot has to crouch. The poses, drawn in the frame of the stance the tables were built at
    (assets.h1_2.TABLE_PELVIS_HEIGHT), are the pelvis-frame command for the whole goal: the goal rides on the pelvis.

    **Off-table goals.** With offtable_prob, an arm goal's poses are moved from each wrist's rest pose a random
    U[offtable_scale_range] of the way to the drawn ones (position linearly, orientation along the shortest rotation)
    with that probability, and kept as drawn otherwise: poses off the table rows, whose joint seeds (below) are only
    the nearest rows'.

    **Joint seeds.** With table_joints, the tables keep each row's arm joint angles, and seed_q holds, per env and arm,
    the joint angles of the table row nearest the command (position, and rotation at seed_rot_weight m per rad; the
    default angles while navigating): a solution on the right branch for an IK to aim its posture at
    (mdp.IKPostureArmAction with posture_from_command). On the robot the same lookup runs on the commanded pose. With
    seed_solve, the nearest row's angles start a damped-least-squares solve for the commanded pose itself (an off-table
    goal's own solution). With collision_check, an arm goal whose seed, or the straight joint-space path to it from the
    arms' measured angles, overlaps cuRobo's self-collision spheres is drawn again. With rest_goal_prob, that share of
    arm goals is the rest pose, its seed the default angles.

    **Reach.** A goal lasts its timer. It is reached once, when both wrists are first held inside the tolerances
    for reach_hold_s (the bonus is paid then); the tracking terms keep paying for staying on target.

    **World-frame goals.** With world_frame_prob, that share of arm goals (not the rest goals) carries a hidden world
    flag (world_flag: no policy observes it). While the velocity command is still (its norm under the env's stand/walk
    gate, zero_cmd_eps) a flagged goal is held fixed in the world (world_fixed, goal_w): each step believed_b is that
    world pose re-expressed on the pelvis where it is now, and the rewards and errors score the world pose; with
    seed_solve, seed_q is re-solved every step for it, world_solve_iters damped-least-squares iterations from the last
    step's solution (never from the measured angles), and seed_error is the solution's wrist position error. While the
    command walks, the goal rides on the pelvis from wherever it is (believed_b frozen). Each switch re-anchors: the
    command never jumps. Unflagged goals, rest goals and navigation's rest pose always ride on the pelvis.

    **Waiting for the release.** With wait_for_release, an env whose pre-pose gantry still carries weight
    (env.support_share() > 0) holds each wrist's rest pose (no arm goal, arm_mode False) until the rope has let go;
    its first arm goal is drawn then, with its full duration.

    **Goal curriculum.** With curriculum, a global level from 1 to curriculum_levels (frac = (level - 1) / (levels -
    1)): every non-rest arm goal is moved from the wrists' rest pose curriculum_rest_scale + (1 - it) x frac of the way
    to its draw (on top of the off-table move), and a flagged goal drawn while the command is still takes its height
    from z_min / z_max widened by frac toward curriculum_z_range (below the standing tables' reach the rows are lowered,
    above it raised: needs_legs). The level moves on the share of finished non-rest goals reached at the curriculum's
    own tolerance (curriculum_reach_pos_tol / _rot_tol held reach_hold_s), every curriculum_window goals: up at
    curriculum_up or more, down under curriculum_down. curriculum_fixed_level pins it (evals).

    **What the policies see.** believed_b, the targets in the pelvis frame, the same the rewards score (targets_w).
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
        self.world_flag = flags()  # world_frame_prob: this goal is world-fixed while the command is still (hidden)
        self.world_fixed = flags()  # this env's command is goal_w now
        self.seed_error = zeros()  # world-fixed: the re-solved seed's wrist position error (m, the worse arm)
        self.held = flags()  # wait_for_release: the rest pose held until the gantry lets go
        self.rest_goal = flags()  # this arm goal is the rest pose (rest_goal_prob)
        self.needs_legs = flags()  # this goal's height is past the standing tables' (lowered or raised)
        self.hold5 = zeros()  # the curriculum's own reach: time held within its tolerance, and reached once
        self.reached5 = flags()
        # -- the goal curriculum
        self.level = cfg.curriculum_fixed_level or (1 if cfg.curriculum else cfg.curriculum_levels)
        self._cur_n = torch.zeros(3, device=self.device)  # finished goals: all, needs_legs, in reach
        self._cur_hit = torch.zeros(3, device=self.device)
        self._cur_log: dict[str, float] = {}
        self.target_drop = zeros()  # how far both poses were lowered below the standing table (m)
        self.needs_crouch = flags()  # a target below anything the table reaches standing
        self.hold_time = zeros()
        self.just_reached = flags()
        self.goal_reached = flags()  # this goal, once
        self._errors_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._errors_step = -1

        # each arm goal's closest approach (mean of both wrists' position error, m) and least rotation error (rad)
        self.goal_best_error = torch.full((self.num_envs,), float("inf"), device=self.device)
        self.goal_best_rot_error = torch.full((self.num_envs,), float("inf"), device=self.device)

        # -- metrics. CommandTerm.reset logs their mean over the reset envs, then zeroes them.
        for name in ("goals_reached", "goals_missed", "crouch_goals_reached", "crouch_goals_missed"):
            self.metrics[name] = zeros()
        # per-episode sums for the mode-split metrics, logged as weighted means by reset()
        self._goal_steps, self._goal_pos_err, self._goal_rot_err = zeros(), zeros(), zeros()
        self._rest_steps, self._rest_pos_err = zeros(), zeros()
        self._crouch_n, self._crouch_t, self._crouch_p = zeros(), zeros(), zeros()
        self._nav_n, self._nav_p = zeros(), zeros()
        self._best_err_sum, self._best_err_n = zeros(), zeros()

        data = self._load_or_build_tables(env)
        self._tables: list[torch.Tensor] = data["tables"]
        # (num_arms,): the lowest wrist height each arm reaches standing, pelvis frame
        self._standing_min_z = torch.stack([table[:, 2].min() for table in self._tables])
        # each table sorted by height, for drawing rows within arm_height_spread of a goal height
        order = [table[:, 2].argsort() for table in self._tables]
        self._sorted_tables = [table[o] for table, o in zip(self._tables, order)]
        self._sorted_z = [table[:, 2].contiguous() for table in self._sorted_tables]
        spread = cfg.arm_height_spread
        # the lowest band every arm's table fills (its 0.5th percentile up), and the highest goal it can hold
        floor = max(torch.quantile(z, 0.005).item() for z in self._sorted_z)
        top = min(torch.quantile(z, 0.995).item() for z in self._sorted_z)
        self._lowest_source = floor + spread
        self._highest_source = top - spread  # the highest goal height (standing frame) the rows hold within the spread
        if cfg.z_max - cfg.standing_height + spread > top:
            raise ValueError(f"z_max {cfg.z_max} m: the standing tables reach {top + cfg.standing_height:.2f} m;"
                             f" z_max + arm_height_spread must stay below it")
        if cfg.z_min >= cfg.z_max:
            raise ValueError("z_min must stay below z_max")
        # (num_arms, 7): the wrist poses at the default joint angles, the navigation rest pose
        self.rest_pose_b = torch.stack(data["default_poses"])
        # joint seeds: each table row's arm joint angles, and per env and arm the nearest row's to the command
        self._arm_joint_ids = [self.robot.find_joints(names, preserve_order=True)[0] for names in cfg.joint_names]
        self._default_arm_q = torch.stack([self.robot.data.default_joint_pos[0, ids] for ids in self._arm_joint_ids])
        self._table_joints = None
        if cfg.table_joints:
            if "joints" not in data:
                raise ValueError("table_joints: the tables were built without their joint angles")
            self._table_joints = data["joints"]
        self.seed_q = self._default_arm_q.unsqueeze(0).repeat(self.num_envs, 1, 1)
        # the seeds' solve and the goals' collision check: the URDF's arms from the pelvis, the torso at its default
        self._kin = None
        if cfg.world_frame_prob > 0.0 and cfg.table_joints and not cfg.seed_solve:
            raise ValueError("world_frame_prob with table_joints needs seed_solve: the seed is re-solved as the pelvis moves")
        if (cfg.seed_solve or cfg.collision_check) and not cfg.table_joints:
            raise ValueError("seed_solve and collision_check work on the seeds: they need table_joints")
        if cfg.seed_solve or cfg.collision_check:
            for arm, names in zip(ArmKinematics.ARMS, cfg.joint_names):
                if list(names) != [f"{arm}_{j}_joint" for j in ArmKinematics.JOINTS]:
                    raise ValueError(f"seed_solve / collision_check: joint_names {names} are not ArmKinematics' order")
            torso = self.robot.data.default_joint_pos[0, self.robot.find_joints("torso_joint")[0][0]].item()
            self._kin = ArmKinematics(cfg.kinematics_urdf, cfg.kinematics_spheres, device=self.device, torso_q=torso)
            limits = torch.stack([self.robot.data.soft_joint_pos_limits[0, ids] for ids in self._arm_joint_ids])
            self._solve_low = limits[..., 0] + cfg.joint_range_margin
            self._solve_high = limits[..., 1] - cfg.joint_range_margin

    def __str__(self) -> str:
        cfg = self.cfg
        msg = "ArmTargetsCommand:\n"
        msg += f"\tBodies: {cfg.body_names}\n"
        msg += f"\tArm goal probability once enabled: {cfg.arm_goal_prob}, navigation {cfg.nav_time_range} s\n"
        msg += f"\tGoal heights: U[{cfg.z_min}, {cfg.z_max}] m\n"
        for arm, table in enumerate(self._tables):
            msg += f"\tTargets ({cfg.body_names[arm]}): {len(table)}\n"
        return msg

    @property
    def command(self) -> torch.Tensor:
        """The pelvis-frame command the policies see, (num_envs, num_arms * 7), quaternion w-first."""
        return self.believed_b.view(self.num_envs, -1)

    """
    Frames and errors.
    """

    @property
    def legs_arm_mode(self) -> torch.Tensor:
        """arm_mode as the legs' task sees it (the velocity command, the legs' reward terms): all False with
        cfg.independent_of_legs."""
        return torch.zeros_like(self.arm_mode) if self.cfg.independent_of_legs else self.arm_mode

    def targets_w(self) -> torch.Tensor:
        """The targets in world, (num_envs, num_arms, 7): the command (the rest pose while navigating) on the pelvis;
        a world-fixed goal's world pose."""
        on_pelvis = _apply(self.robot.data.root_pos_w, self.robot.data.root_quat_w, self.believed_b)
        return torch.where(self.world_fixed.view(-1, 1, 1), self.goal_w, on_pelvis)

    def still(self) -> torch.Tensor:
        """(num_envs,): the velocity command is still (its norm over vx, vy, wz under the env's stand/walk gate)."""
        command = self._env.command_manager.get_term(self.cfg.velocity_command_name).command
        return torch.norm(command[:, :3], dim=1) < getattr(self._env.cfg, "zero_cmd_eps", 0.03)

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
        _add_weighted_mean(extras, "target_drop", self._crouch_t[ids], self._crouch_n[ids])
        _add_weighted_mean(extras, "pelvis_drop", self._crouch_p[ids], self._crouch_n[ids])
        _add_weighted_mean(extras, "nav_pelvis_drop", self._nav_p[ids], self._nav_n[ids])
        _add_weighted_mean(extras, "goal_best_error", self._best_err_sum[ids], self._best_err_n[ids])
        for buffer in (self._goal_steps, self._goal_pos_err, self._goal_rot_err, self._rest_steps, self._rest_pos_err,
                       self._crouch_n, self._crouch_t, self._crouch_p, self._nav_n, self._nav_p, self._best_err_sum,
                       self._best_err_n):
            buffer[ids] = 0.0
        self.invalidate_errors()
        extras.update(super().reset(env_ids))
        return extras

    """
    Table construction.
    """

    def _table_settings(self) -> dict:
        """The cfg fields a saved table depends on; a file saved with others is rebuilt, not loaded."""
        cfg = self.cfg
        return {
            "body_names": list(cfg.body_names), "min_target_x": cfg.min_target_x, "balance_cell": cfg.balance_cell,
            "balance_min_rows": cfg.balance_min_rows, "table_size": cfg.table_size, "build_size": cfg.build_size,
            # only when set: the tables built before they existed keep loading
            **({"joint_range_margin": cfg.joint_range_margin} if cfg.joint_range_margin else {}),
            **({"table_joints": True} if cfg.table_joints else {}),
        }

    def _load_or_build_tables(self, env: ManagerBasedEnv) -> dict:
        """{"tables", "default_poses"}: loaded from <log_dir>/<table_file> if built with the same settings."""
        log_dir = getattr(env.cfg, "log_dir", None)
        path = os.path.join(log_dir, self.cfg.table_file) if log_dir else None
        settings = self._table_settings()
        if path and os.path.isfile(path):
            saved = torch.load(path, map_location=self.device)
            if saved.get("settings") == settings:
                print(f"[INFO] ArmTargetsCommand: loaded the target tables from {path}")
                return saved
            print(f"[INFO] ArmTargetsCommand: {path} was built with other settings; rebuilding.")
        generator = torch.Generator(device=self.device).manual_seed(0)
        root_state = self.robot.data.default_root_state.clone()
        root_state[:, :3] += env.scene.env_origins
        default_q = self.robot.data.default_joint_pos.clone()
        tables, default_poses, joints = [], [], []
        for arm in range(self.num_arms):
            table, default_pose, q = self._build_table(env, arm, default_q, root_state, self.cfg.build_size)
            keep = table[:, 0] >= self.cfg.min_target_x
            # the rows balanced with their joint angles beside them
            wide = _balance_cells(torch.cat([table[keep], q[keep]], dim=1), self.cfg.balance_cell, self.cfg.table_size,
                                  self.cfg.balance_min_rows, generator)
            table = wide[:, :7]
            joints.append(wide[:, 7:])
            print(
                f"[INFO] ArmTargetsCommand({self.cfg.body_names[arm]}): {len(table)} targets after filtering and"
                f" balancing. Default pose (pelvis frame): {[round(v, 3) for v in default_pose.tolist()]}"
            )
            tables.append(table)
            default_poses.append(default_pose)
        data = {"settings": settings, "body_names": list(self.cfg.body_names), "tables": tables,
                "default_poses": default_poses}
        if self.cfg.table_joints:
            data["joints"] = joints
        # leave the robot where the env's reset expects it
        self._step_state(env, default_q, root_state)
        if path:
            os.makedirs(log_dir, exist_ok=True)
            torch.save(data, path)
        return data

    def _build_table(
        self, env: ManagerBasedEnv, arm: int, base_q: torch.Tensor, root_state: torch.Tensor, size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """size collision-free wrist poses of one arm at random joint angles within its soft limits (narrowed by
        joint_range_margin at each end), the rest of the robot at base_q, in the pelvis frame. Returns (table, the
        pose at the arm's default angles, which must read collision-free: the check that the contact test works, and
        each row's arm joint angles)."""
        robot = self.robot
        body_idx = self.body_ids[arm]
        joint_ids, _ = robot.find_joints(self.cfg.joint_names[arm], preserve_order=True)
        sensor: ContactSensor = env.scene.sensors[self.cfg.contact_sensor_name]
        check_ids, _ = sensor.find_bodies(self.cfg.collision_body_names[arm], preserve_order=True)
        limits = robot.data.soft_joint_pos_limits[0, joint_ids]
        low, high = limits[:, 0] + self.cfg.joint_range_margin, limits[:, 1] - self.cfg.joint_range_margin

        default_pose, default_ok = self._reach(env, body_idx, base_q, root_state, sensor, check_ids)
        if not default_ok.all():
            raise RuntimeError(
                f"{self.cfg.body_names[arm]}: the default pose reads as a collision in "
                f"{int((~default_ok).sum())} envs; the contact test is broken."
            )

        poses, angles, total, tried = [], [], 0, 0
        for _ in range(self.cfg.max_build_batches):
            q = base_q.clone()
            q[:, joint_ids] = low + (high - low) * torch.rand(self.num_envs, len(joint_ids), device=self.device)
            pose, ok = self._reach(env, body_idx, q, root_state, sensor, check_ids)
            poses.append(pose[ok])
            angles.append(q[ok][:, joint_ids])
            total += int(ok.sum())
            tried += self.num_envs
            if total >= size:
                break
        table, joints = torch.cat(poses)[:size], torch.cat(angles)[:size]
        print(
            f"[INFO] ArmTargetsCommand({self.cfg.body_names[arm]}): {len(table)} targets kept,"
            f" {100.0 * total / tried:.1f}% of {tried} random arm poses collision-free."
        )
        return table, default_pose[0].clone(), joints

    def _step_state(self, env: ManagerBasedEnv, q: torch.Tensor, root_state: torch.Tensor):
        """Every env at rest in joint state q with its root at root_state, then one physics step."""
        robot = self.robot
        robot.write_root_pose_to_sim(root_state[:, :7])
        robot.write_root_velocity_to_sim(torch.zeros_like(root_state[:, 7:]))
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        robot.set_joint_position_target(q)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)

    def _reach(self, env, body_idx, q, root_state, sensor, check_ids) -> tuple[torch.Tensor, torch.Tensor]:
        """Every env in joint state q, one step: (body pose in the pelvis frame, and collision-free)."""
        self._step_state(env, q, root_state)
        robot = self.robot
        pos_b, quat_b = subtract_frame_transforms(
            robot.data.root_pos_w, robot.data.root_quat_w, robot.data.body_pos_w[:, body_idx], robot.data.body_quat_w[:, body_idx]
        )
        peak_force = sensor.data.net_forces_w[:, check_ids].norm(dim=-1).max(dim=1)[0]
        ok = peak_force < self.cfg.collision_force_threshold
        return torch.cat([pos_b, quat_unique(quat_b)], dim=-1), ok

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
        pelvis_drop = self.cfg.standing_height - (self.robot.data.root_pos_w[:, 2] - ground_height(self._env))
        self._crouch_n += arm
        self._crouch_t += self.target_drop * arm
        self._crouch_p += pelvis_drop * arm
        # the pelvis below the table stance while navigating (the sport stance stands 2.3 cm lower)
        walking = 1.0 - arm
        self._nav_n += walking
        self._nav_p += pelvis_drop * walking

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
        self.metrics["crouch_goals_reached"] += (self.just_reached & self.needs_crouch).float()
        self.metrics["crouch_goals_missed"] += (timed_out & self.needs_crouch).float()
        # the goal curriculum's own reach, judged as each finished non-rest goal ends
        cfg = self.cfg
        within5 = (pos_error < cfg.curriculum_reach_pos_tol).all(dim=1) & (rot_error < cfg.curriculum_reach_rot_tol).all(dim=1)
        self.hold5 = torch.where(within5 & self.arm_mode, self.hold5 + step_dt, torch.zeros_like(self.hold5))
        self.reached5 |= (self.hold5 >= cfg.reach_hold_s) & self.arm_mode
        counted = ended & ~self.rest_goal
        if counted.any():
            hit = self.reached5 & counted
            for i, sel in enumerate((counted, counted & self.needs_legs, counted & ~self.needs_legs)):
                self._cur_n[i] += sel.sum()
                self._cur_hit[i] += (hit & sel).sum()
            self._step_curriculum()
        best = torch.minimum(self.goal_best_error, pos_error.mean(dim=1))
        self.goal_best_error = torch.where(self.arm_mode, best, self.goal_best_error)
        best_rot = torch.minimum(self.goal_best_rot_error, rot_error.mean(dim=1))
        self.goal_best_rot_error = torch.where(self.arm_mode, best_rot, self.goal_best_rot_error)
        self._best_err_sum += torch.where(ended, self.goal_best_error.clamp(max=10.0), 0.0)
        self._best_err_n += ended.float()

    def _resample_command(self, env_ids: Sequence[int]):
        self.invalidate_errors()
        env_ids = torch.as_tensor(env_ids, device=self.device)
        n = len(env_ids)
        velocity = self._env.command_manager.get_term(self.cfg.velocity_command_name)
        arm_goal = (torch.rand(n, device=self.device) < self.arm_goal_prob) & self.goals_enabled
        self.arm_mode[env_ids] = arm_goal
        self.goal_best_error[env_ids] = float("inf")
        self.goal_best_rot_error[env_ids] = float("inf")
        self.goal_reached[env_ids] = False
        self.hold_time[env_ids] = 0.0
        self.target_drop[env_ids] = 0.0
        self.needs_crouch[env_ids] = False
        for flag in (self.world_flag, self.world_fixed, self.held, self.rest_goal, self.needs_legs, self.reached5):
            flag[env_ids] = False
        self.hold5[env_ids] = 0.0
        self.seed_error[env_ids] = 0.0
        if self.cfg.wait_for_release and hasattr(self._env, "support_share"):
            # the gantry still carrying weight: the rest pose until it lets go (_update_command draws the goal then)
            hung = self._env.support_share()[env_ids] > 0.0
            arm_goal = arm_goal & ~hung
            self.arm_mode[env_ids] = arm_goal
            hold_ids = env_ids[hung]
            self.held[hold_ids] = True
            self.believed_b[hold_ids] = self.rest_pose_b
            self.seed_q[hold_ids] = self._default_arm_q
            self.time_left[hold_ids] = 1.0e6
            env_ids, arm_goal = env_ids[~hung], arm_goal[~hung]

        # -- navigation: the rest pose in the pelvis frame, a fresh velocity command
        nav_ids = env_ids[~arm_goal]
        if len(nav_ids) > 0:
            self.believed_b[nav_ids] = self.rest_pose_b
            self.seed_q[nav_ids] = self._default_arm_q
            self.time_left[nav_ids] = torch.empty(len(nav_ids), device=self.device).uniform_(*self.cfg.nav_time_range)
            if not self.cfg.independent_of_legs:
                velocity._resample(nav_ids)

        # -- arm goal: _draw_arm_goals's; with collision_check, collision_retries more candidates per env, the first
        # whose seed, and the straight joint-space path to it from the arms' measured angles, are clear of collisions
        arm_ids = env_ids[arm_goal]
        m = len(arm_ids)
        if m == 0:
            return
        cfg = self.cfg
        if not cfg.independent_of_legs:
            velocity.vel_command_b[arm_ids] = 0.0
            velocity.vel_command_filtered[arm_ids] = 0.0
        if not cfg.collision_check:
            goal = self._draw_arm_goals(arm_ids)
        else:
            k = cfg.collision_retries + 1
            goal = self._draw_arm_goals(arm_ids.repeat(k))  # candidate-major: (k * m)
            start_q = torch.stack([self.robot.data.joint_pos[arm_ids][:, ids] for ids in self._arm_joint_ids], dim=1)
            bad = self._kin.path_collides(start_q.repeat(k, 1, 1), goal["seed_q"]).view(k, m)
            # the first clear candidate, or the last
            pick = torch.where(bad.all(dim=0), k - 1, (~bad).float().argmax(dim=0))
            sel = pick * m + torch.arange(m, device=self.device)
            goal = {key: value[sel] for key, value in goal.items()}
        for key, value in goal.items():
            getattr(self, key)[arm_ids] = value

    def _draw_arm_goals(self, arm_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Arm goals for arm_ids (repeats allowed), not yet set: a height in [z_min, z_max], table poses near it
        (lowered below the table) placed on the pelvis, moved toward the rest pose (offtable_prob) or the rest pose
        itself (rest_goal_prob), and their seeds. {attribute: its values for arm_ids}."""
        m = len(arm_ids)
        cfg = self.cfg
        rest = torch.rand(m, device=self.device) < cfg.rest_goal_prob
        # the hidden world flag; a flagged goal drawn while the command is still is world-fixed from the start and
        # (with the curriculum) takes its height from the widened range
        flag = (torch.rand(m, device=self.device) < cfg.world_frame_prob) & ~rest
        fixed = flag & self.still()[arm_ids]
        z_lo = torch.full((m,), cfg.z_min, device=self.device)
        z_hi = torch.full((m,), cfg.z_max, device=self.device)
        if cfg.curriculum or cfg.curriculum_fixed_level:
            frac = self.level_frac
            wide_lo = cfg.z_min + frac * (cfg.curriculum_z_range[0] - cfg.z_min)
            wide_hi = cfg.z_max + frac * (cfg.curriculum_z_range[1] - cfg.z_max)
            z_lo = torch.where(fixed, wide_lo, z_lo)
            z_hi = torch.where(fixed, wide_hi, z_hi)
        height = z_lo + torch.rand(m, device=self.device) * (z_hi - z_lo)
        height_s = height - cfg.standing_height  # in the standing frame
        source = height_s.clamp(min=self._lowest_source, max=max(self._highest_source, self._lowest_source))
        targets_s = self._draw_rows(source)
        drop = source - height_s  # > 0: lowered below the tables' reach, < 0: raised above it
        targets_s[..., 2] -= drop.unsqueeze(1)
        needs_crouch = (targets_s[..., 2] < self._standing_min_z).any(dim=1)
        needs_legs = (drop.abs() > 1e-6) & ~rest

        # the standing-frame poses are the pelvis-frame command: placed on the pelvis as it is, in world for the
        # off-table and rest moves, then back in the pelvis frame (believed_b)
        origin, quat = self.robot.data.root_pos_w.clone(), self.robot.data.root_quat_w
        anchor = _apply(origin[arm_ids], quat[arm_ids], targets_s)
        if cfg.offtable_prob > 0.0:
            low, high = cfg.offtable_scale_range
            scale = low + (high - low) * torch.rand(m, 1, 1, device=self.device)
            off = torch.rand(m, device=self.device) < cfg.offtable_prob
            anchor = torch.where(off.view(-1, 1, 1), self._toward_rest(arm_ids, anchor, scale), anchor)
        if cfg.curriculum or cfg.curriculum_fixed_level:
            near = cfg.curriculum_rest_scale + (1.0 - cfg.curriculum_rest_scale) * self.level_frac
            if near < 1.0:
                anchor = self._toward_rest(arm_ids, anchor, near)
        root_pos, root_quat = self.robot.data.root_pos_w[arm_ids], self.robot.data.root_quat_w[arm_ids]
        if rest.any():
            anchor[rest] = _apply(root_pos[rest], root_quat[rest], self.rest_pose_b.expand(int(rest.sum()), -1, -1))
            drop = torch.where(rest, 0.0, drop)
            needs_crouch = needs_crouch & ~rest
        goal = {"target_drop": drop, "needs_crouch": needs_crouch, "believed_b": _relative(root_pos, root_quat, anchor)}
        goal.update(goal_w=anchor, world_flag=flag, world_fixed=fixed, rest_goal=rest, needs_legs=needs_legs)
        if self._table_joints is not None:
            seed = self.nearest_joints(goal["believed_b"])
            if cfg.seed_solve:
                seed = self._kin.solve(goal["believed_b"], seed, self._solve_low, self._solve_high,
                                       iters=cfg.seed_solve_iters, damping=cfg.seed_solve_damping,
                                       rot_weight=cfg.seed_solve_rot_weight)
            seed[rest] = self._default_arm_q
            goal["seed_q"] = seed
        return goal

    def _toward_rest(self, env_ids: torch.Tensor, goal_w: torch.Tensor, scale: float | torch.Tensor) -> torch.Tensor:
        """(len(env_ids), num_arms, 7): goal_w moved from each wrist's rest pose (on the pelvis now) scale (a number, or
        (len(env_ids), 1, 1)) of the way: position linearly, orientation along the shortest rotation."""
        rest = self.rest_pose_b.unsqueeze(0).expand(len(env_ids), -1, -1)
        rest_w = _apply(self.robot.data.root_pos_w[env_ids], self.robot.data.root_quat_w[env_ids], rest)
        pos = rest_w[..., :3] + scale * (goal_w[..., :3] - rest_w[..., :3])
        q_rest, q_goal = rest_w[..., 3:].reshape(-1, 4), goal_w[..., 3:].reshape(-1, 4)
        rotvec = axis_angle_from_quat(quat_mul(quat_inv(q_rest), q_goal))
        rotvec = rotvec * (scale.expand(-1, pos.shape[1], 1).reshape(-1, 1) if torch.is_tensor(scale) else scale)
        angle = rotvec.norm(dim=-1)
        axis = torch.where(angle.unsqueeze(-1) > 1e-9, rotvec / angle.clamp(min=1e-9).unsqueeze(-1),
                           torch.tensor([1.0, 0.0, 0.0], device=self.device))
        quat = quat_unique(quat_mul(q_rest, quat_from_angle_axis(angle, axis)))
        return torch.cat([pos, quat.view(pos.shape[0], pos.shape[1], 4)], dim=-1)

    def nearest_joints(self, poses_b: torch.Tensor, chunk: int = 256) -> torch.Tensor:
        """(n, num_arms, joints): per arm, the joint angles of the table row nearest each pose of poses_b (n, num_arms,
        7, pelvis frame): squared position distance plus (seed_rot_weight x rotation angle)^2, the angle from
        8 (1 - |q . q_row|)."""
        out = []
        w2 = self.cfg.seed_rot_weight ** 2
        for arm, (table, joints) in enumerate(zip(self._tables, self._table_joints)):
            picks = []
            for start in range(0, len(poses_b), chunk):
                pose = poses_b[start:start + chunk, arm]
                d = torch.cdist(pose[:, :3], table[:, :3]).square()
                d = d + w2 * 8.0 * (1.0 - (pose[:, 3:] @ table[:, 3:].T).abs())
                picks.append(d.argmin(dim=1))
            out.append(joints[torch.cat(picks)])
        return torch.stack(out, dim=1)

    def _draw_rows(self, source: torch.Tensor) -> torch.Tensor:
        """(len(source), num_arms, 7): per arm a table row within arm_height_spread of source (pelvis-frame height)."""
        rows = []
        for table, z in zip(self._sorted_tables, self._sorted_z):
            lo = torch.searchsorted(z, source - self.cfg.arm_height_spread)
            hi = torch.searchsorted(z, source + self.cfg.arm_height_spread, right=True)
            pick = lo + (torch.rand(len(source), device=self.device) * (hi - lo)).long().clamp(max=(hi - lo - 1).clamp(min=0))
            rows.append(table[pick.clamp(max=len(table) - 1)])
        return torch.stack(rows, dim=1)

    @property
    def arm_goal_prob(self) -> float:
        """The share of tasks that are arm goals: cfg.arm_goal_prob, ramped linearly from cfg.arm_goal_ramp_start (or
        arm_goal_prob, if lower) over cfg.arm_goal_ramp_steps env steps after the warm start ends (outside training, or
        resumed: no ramp)."""
        cfg = self.cfg
        start = min(cfg.arm_goal_ramp_start, cfg.arm_goal_prob)
        return start + self.goal_ramp * (cfg.arm_goal_prob - start)

    @property
    def goal_ramp(self) -> float:
        """0 before the goals are enabled, then 0 -> 1 linearly over cfg.arm_goal_ramp_steps env steps (1 at once
        outside training, resumed, or with no ramp): the arm-goal share's and the arms' residual's ramp."""
        if not self.goals_enabled:
            return 0.0
        if self.goals_enabled_at is None or self.cfg.arm_goal_ramp_steps <= 0:
            return 1.0
        return min(1.0, (self._env.common_step_counter - self.goals_enabled_at) / self.cfg.arm_goal_ramp_steps)

    def _update_command(self):
        """The release of held envs (wait_for_release), then the world flag's frame: world-fixed while the command
        is still, riding on the pelvis while it walks, re-anchored at each switch (class doc)."""
        if self.held.any():
            released = self.held & (self._env.support_share() <= 0.0)
            if released.any():
                ids = released.nonzero(as_tuple=True)[0]
                self.held[ids] = False
                self._resample(ids)
        if not self.world_flag.any() and not self.world_fixed.any():
            return
        root_pos, root_quat = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        want = self.world_flag & self.arm_mode & self.still()
        entering = want & ~self.world_fixed
        if entering.any():  # anchored in the world where the pelvis-frame goal is now
            ids = entering.nonzero(as_tuple=True)[0]
            self.goal_w[ids] = _apply(root_pos[ids], root_quat[ids], self.believed_b[ids])
        self.world_fixed = want
        self.seed_error.zero_()
        ids = want.nonzero(as_tuple=True)[0]
        if len(ids) == 0:
            return
        self.believed_b[ids] = _relative(root_pos[ids], root_quat[ids], self.goal_w[ids])
        if self.cfg.seed_solve:
            cfg = self.cfg
            seed = self._kin.solve(self.believed_b[ids], self.seed_q[ids], self._solve_low, self._solve_high,
                                   iters=cfg.world_solve_iters, damping=cfg.seed_solve_damping,
                                   rot_weight=cfg.seed_solve_rot_weight)
            self.seed_q[ids] = seed.to(self.seed_q.dtype)
            p, _ = self._kin._arm_links(seed.to(self._kin.dtype))
            err = (p[:, :, 6].to(self.believed_b.dtype) - self.believed_b[ids][..., :3]).norm(dim=-1).amax(dim=1)
            self.seed_error[ids] = err

    def _step_curriculum(self):
        """Move the level on the last curriculum_window finished goals' reach (class doc); log the window's shares."""
        cfg = self.cfg
        n, hit = self._cur_n, self._cur_hit
        if n[0] < cfg.curriculum_window:
            return
        share = (hit / n.clamp(min=1.0)).tolist()
        self._cur_log = {"Curriculum/arm_goal_level": float(self.level), "Curriculum/arm_reach_share": share[0],
                         "Curriculum/arm_reach_share_needs_legs": share[1] if n[1] > 0 else float("nan"),
                         "Curriculum/arm_reach_share_in_reach": share[2],
                         "Curriculum/arm_needs_legs_goal_share": float(n[1] / n[0])}
        if cfg.curriculum and not cfg.curriculum_fixed_level:
            if share[0] >= cfg.curriculum_up and self.level < cfg.curriculum_levels:
                self.level += 1
            elif share[0] < cfg.curriculum_down and self.level > 1:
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
                for cfg in (self.cfg.goal_pose_visualizer_cfg, self.cfg.believed_pose_visualizer_cfg,
                            self.cfg.current_pose_visualizer_cfg)
            ]
        if hasattr(self, "pose_visualizers"):
            for markers in self.pose_visualizers:
                for marker in markers:
                    marker.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        # the robot can be de-initialized while the callback is still subscribed
        if not self.robot.is_initialized:
            return
        root_pos, root_quat = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        poses = (self.targets_w(), _apply(root_pos, root_quat, self.believed_b),
                 self.robot.data.body_link_pose_w[:, self.body_ids])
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
    """The ModalVelocityCommand this term zeroes during arm goals and resamples for navigation."""
    body_names: list[str] = MISSING
    """One body per arm whose pose is commanded."""
    joint_names: list[list[str]] = MISSING
    """Per arm, the joints randomized to build its table."""
    collision_body_names: list[list[str]] = MISSING
    """Per arm, bodies that must have no contact for a table sample to count."""
    contact_sensor_name: str = "contact_forces"
    collision_force_threshold: float = 1.0
    standing_height: float = MISSING
    """Pelvis height above the ground of the stance the tables were built at: the standing frame's origin."""

    # -- tasks
    arm_goal_prob: float = 0.5
    """Once goals are enabled, the share of tasks that are arm goals."""
    arm_goal_ramp_start: float = 0.1
    arm_goal_ramp_steps: int = 20000
    """Policy steps (200 s at 100 Hz): after the warm start the arm-goal share ramps from arm_goal_ramp_start to
    arm_goal_prob over these; 0: at once (the falls then spike to 85-99%)."""
    nav_time_range: tuple[float, float] = (4.0, 8.0)
    """s: a navigation task's duration."""
    independent_of_legs: bool = False
    """The arm goals leave the legs' task alone: no event zeroes or resamples the velocity command (it resamples on
    its own timer), and the legs' terms never see an arm goal (legs_arm_mode is all False)."""
    reach_pos_tol: float = 0.05
    reach_rot_tol: float = 0.35
    reach_hold_s: float = 1.0

    # -- goal heights above the ground ~ U[z_min, z_max]
    z_max: float = 1.7
    """m: the highest goal height; the standing tables still reach it with arm_height_spread to spare."""
    z_min: float = 1.0
    """m: the lowest goal height (about the lowest the standing arms reach)."""
    arm_height_spread: float = 0.15
    """m: each wrist sits within this of the goal height."""

    offtable_prob: float = 0.0
    """Share of arm goals moved toward the rest pose by a random U[offtable_scale_range] (the class doc)."""
    offtable_scale_range: tuple[float, float] = (0.25, 1.0)

    # -- tables
    table_file: str = "arm_target_tables_v3.pt"
    """Loaded when present and built with the same settings (a relative path: under the env's log_dir); otherwise
    built and saved there."""
    table_size: int = 100_000
    build_size: int = 300_000
    """Collision-free targets collected per arm before filtering and balancing."""
    max_build_batches: int = 4000
    joint_range_margin: float = 0.0
    """rad: the tables' random joint angles stay this far inside each soft joint limit."""
    table_joints: bool = False
    """Keep each table row's arm joint angles and look up seed_q (the class doc's joint seeds)."""
    seed_rot_weight: float = 0.3
    """m per rad of rotation in the seed lookup's distance."""
    seed_solve: bool = False
    """Solve each arm goal's seed_q from the nearest row's angles (table_joints) for the commanded pose itself: damped
    least squares on the URDF's kinematics (mdp.arm_kinematics), inside the tables' joint ranges."""
    seed_solve_iters: int = 20
    """Each about 0.6 ms on the GPU whatever the batch (kernel launches). Off-table goals within 5 cm / 0.35 rad: 93.8%
    at 20, 94.1% at 60."""
    seed_solve_damping: float = 0.05
    seed_solve_rot_weight: float = 0.5
    """m per rad of rotation in the solve's pose error."""
    collision_check: bool = False
    """Draw an arm goal again when its seed_q, or the straight joint-space path to it from the arms' measured angles,
    overlaps the cuRobo spheres of kinematics_spheres (table_joints)."""
    collision_retries: int = 8
    """Draws after the first; a goal still colliding after them is kept."""
    rest_goal_prob: float = 0.0
    """Share of arm goals that are each wrist's rest pose (the default joint angles)."""
    world_frame_prob: float = 0.0
    """Share of arm goals with the hidden world flag: world-fixed while the command is still (the class doc)."""
    world_solve_iters: int = 3
    """A world-fixed goal with seed_solve: damped-least-squares iterations per step re-solving seed_q, from the last
    step's."""
    wait_for_release: bool = False
    """No arm goal while a pre-pose gantry carries weight (env.support_share() > 0): the rest pose until it lets go."""
    curriculum: bool = False
    """The goal curriculum (the class doc): levels 1 to curriculum_levels, from goals near the rest pose to the full
    draw and, for flagged goals drawn still, heights out to curriculum_z_range."""
    curriculum_levels: int = 10
    curriculum_rest_scale: float = 0.1
    """Level 1's goals: this share of the way from the rest pose to their draw."""
    curriculum_z_range: tuple[float, float] = (0.6, 1.8)
    """m above the ground: the last level's height range for flagged goals drawn while still (z_min / z_max at
    level 1)."""
    curriculum_window: int = 2000
    """Finished non-rest goals per judgement."""
    curriculum_up: float = 0.8
    curriculum_down: float = 0.4
    curriculum_reach_pos_tol: float = 0.05
    curriculum_reach_rot_tol: float = 0.349
    """rad (20 deg)."""
    curriculum_fixed_level: int = 0
    """Pin the level (evals; 0: the curriculum's own, from the saved state)."""
    kinematics_urdf: str = ""
    """The robot's URDF, for seed_solve and collision_check."""
    kinematics_spheres: str = ""
    """cuRobo's robot yml with the collision spheres, for collision_check (and seed_solve: the class loads both)."""
    min_target_x: float = 0.1
    """m: targets less than this far forward of the pelvis are dropped."""
    balance_cell: float = 0.1
    balance_min_rows: int = 4

    goal_pose_visualizer_cfg: VisualizationMarkersCfg = _frame_marker("/Visuals/Command/arm_goal_pose", 0.1)
    believed_pose_visualizer_cfg: VisualizationMarkersCfg = _frame_marker("/Visuals/Command/arm_believed_pose", 0.06)
    current_pose_visualizer_cfg: VisualizationMarkersCfg = _frame_marker("/Visuals/Command/arm_body_pose", 0.1)


class RewardShareCommand(CommandTerm):
    """Per env and agent, the share lambda of the other agent's command-following reward that the agent's reward
    includes (LocoManip-Marl-Direct-v0, marl_direct_env_cfg.py): drawn uniform from the agent's range at each episode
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
