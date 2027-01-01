"""The legs' waypoint command: a pose (x, y, yaw) for the pelvis to go to, in place of a velocity.

The legs see what is left of the way, updated every policy step as the robot moves: x and y to the waypoint in the
pelvis's heading frame and the turn left, up to pi. A step ends at a place, not after a time.

The rewards, the gait clock and the metrics keep reading a velocity (`command`): a reference that closes the true
distance left, zero once the robot has arrived. The arms' policy sees that velocity too, as in the velocity task, from the
same measured pose as the legs' waypoint.
"""

from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.utils import configclass
from locomanipulation_game.lab.view import data as lab_data

from .commands import ModalVelocityCommand, ModalVelocityCommandCfg
from .heading_hold import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

__all__ = ["WaypointCommand", "WaypointCommandCfg", "waypoint_in_heading", "waypoint_state", "waypoint_velocity"]


def remaining(goal: torch.Tensor, pose: torch.Tensor, cap: float) -> tuple[torch.Tensor, torch.Tensor]:
    """((n, 3), (n,)): the way left from pose to goal, both (n, 3) x, y (m) and unwrapped yaw (rad) in the world: x, y in
    pose's heading frame, at most cap (m) long, and the turn left in [-pi, pi]; and the whole distance left (m)."""
    d = goal[:, :2] - pose[:, :2]
    cos, sin = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
    local = torch.stack([cos * d[:, 0] + sin * d[:, 1], cos * d[:, 1] - sin * d[:, 0]], dim=1)
    dist = torch.norm(local, dim=1)
    local = local * (cap / dist.clamp(min=1e-6)).clamp(max=1.0).unsqueeze(1)
    turn = (goal[:, 2] - pose[:, 2]).clamp(-math.pi, math.pi)
    return torch.cat([local, turn.unsqueeze(1)], dim=1), dist


class WaypointCommand(ModalVelocityCommand):
    """A goal pose for the pelvis, drawn relative to its pose at the command's first step.

    **Goals.** A resample is a hold (the pose it has now) with probability hold_prob. Of the others, small_prob are small
    ones: up to small_distance m away in any direction, up to small_turn rad of turn, a third each only the distance, only
    the turn and both, held until the way is done and small_rest_range s more. The rest are walks of walk_distance m:
    along x or along y keeping the heading (walk_x_prob, walk_y_prob), otherwise in any direction to any heading, kept
    walk_time_range s, so some give way to the next goal before they are done.

    **What the policies see** (`observed`) comes from a measured pose: the pelvis's pose pose_lag_s late (drawn per
    episode) with pose_noise on it, as an odometry gives it. The yaw is unwrapped, so a half turn keeps its direction.

    **Arrival.** The robot has arrived once the measured pose is within arrive_pos and arrive_yaw of the goal; it walks
    again past restart_pos or restart_yaw. Arrived, `command` is zero: the gait clock stands.

    **Reference velocity** (`command`): speed_gain x the true way left, up to max_speed, and turn_gain x the turn left, up
    to max_turn_rate; low-passed (command_filter_tau) while it grows, never while it shrinks.

    The pose target of mdp.pose_target_exp / pose_target_linear is, at every step, where a robot at the reference velocity
    would be by now: it leaves with the command and ends at the goal. Paid for the goal itself, a robot earns more the
    sooner it is there, and learns to turn faster than max_turn_rate. The heading hold applies on walks that keep the
    heading.
    """

    cfg: WaypointCommandCfg

    def __init__(self, cfg: WaypointCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        zeros = lambda *shape: torch.zeros(self.num_envs, *shape, device=self.device)  # noqa: E731
        self.goal_offset = zeros(3)  # the goal from the pose at the command's first step: x, y (its heading frame), yaw
        self.goal = zeros(3)  # the same in the world: x, y, unwrapped yaw
        self._target_vel = zeros(3)  # the pose target's velocity, in its own heading frame
        self.keeps_heading = zeros().bool()
        self.arrived = zeros().bool() | True
        self.observed = zeros(3)
        self.true_left = zeros(3)
        self.distance_left = zeros()
        self.free = zeros().bool()  # holds without a place, and drives (the way left is driven ahead, not measured)
        self.drive = zeros(3)  # the way left of a drive; zero on a free hold
        self._yaw = zeros()  # unwrapped
        low, high = (int(round(s / env.step_dt)) for s in cfg.pose_lag_s)
        self._lag_range = (low, high)
        self._lag = torch.randint(low, high + 1, (self.num_envs,), device=self.device)
        self._past = zeros(high + 1, 3)  # the last poses, newest at _past_slot
        self._past_slot = 0
        self._past_fresh = zeros().bool() | True

    """
    Drawing goals.
    """

    def _uniform(self, count: int, low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(count, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        ids = torch.as_tensor(env_ids, device=self.device)
        self._judge_pose_targets(ids)
        self._end_segments(ids)
        self._since_cmd[ids] = 0.0
        cfg, n = self.cfg, len(ids)
        self.after_walk[ids] = self.vel_command_b[ids].norm(dim=1) > cfg.stop_after_walk_speed
        kind = torch.rand(n, device=self.device)
        hold = kind < cfg.hold_prob
        small = ~hold & (torch.rand(n, device=self.device) < cfg.small_prob)
        walk = ~hold & ~small

        bearing = self._uniform(n, -math.pi, math.pi)
        # half the turns are drawn from the small ones, which a uniform draw up to a half turn seldom gives
        turn_max = torch.where(torch.rand(n, device=self.device) < 0.5, cfg.small_turn, min(0.5, cfg.small_turn))
        turn = self._uniform(n, -1.0, 1.0) * turn_max
        # -- small goals: a third each only the distance, only the turn, both
        part = torch.rand(n, device=self.device)
        small_dist = torch.where((part >= 1 / 3) & (part < 2 / 3), 0.0, self._uniform(n, *cfg.small_distance))
        small_turn = torch.where(part < 1 / 3, 0.0, turn)
        # -- walks: along x, along y, or anywhere
        way = torch.rand(n, device=self.device)
        along_x, along_y = way < cfg.walk_x_prob, (way >= cfg.walk_x_prob) & (way < cfg.walk_x_prob + cfg.walk_y_prob)
        back = torch.rand(n, device=self.device) < 0.5
        bearing = torch.where(walk & along_x, torch.where(back, math.pi, 0.0), bearing)
        bearing = torch.where(walk & along_y, torch.where(back, -0.5 * math.pi, 0.5 * math.pi), bearing)
        straight = walk & (along_x | along_y)

        dist = torch.where(walk, self._uniform(n, *cfg.walk_distance), torch.where(small, small_dist, 0.0))
        turn = torch.where(straight | hold, 0.0, torch.where(small, small_turn, self._uniform(n, -math.pi, math.pi)))
        self.goal_offset[ids] = torch.stack([dist * torch.cos(bearing), dist * torch.sin(bearing), turn], dim=1)
        self.keeps_heading[ids] = straight
        self.time_left[ids] = torch.where(
            small, 1.0 + turn.abs() / (0.75 * cfg.max_turn_rate) + self._uniform(n, *cfg.small_rest_range),
            torch.where(walk, self._uniform(n, *cfg.walk_time_range), self.time_left[ids]))

        self._draw_free(ids, hold, walk)
        self.is_standing_env[ids] = hold
        self.mode[ids] = torch.where(hold, 1, torch.where(small, 2, 0))
        self.after_walk[ids] &= hold
        self.arrived[ids] = hold
        self._pose_fresh[ids] = True
        for key, mask in (("walk", walk), ("stand", hold), ("short", small)):
            self.drawn[key] += int(mask.sum())

    def _draw_free(self, ids: torch.Tensor, hold: torch.Tensor, walk: torch.Tensor):
        """Of the commands just drawn for ids: the holds without a place, the long holds, the drives."""
        cfg, n = self.cfg, len(ids)
        self.free[ids], self.drive[ids] = False, 0.0
        if cfg.free_hold_share > 0.0:
            self.free[ids] = hold & (torch.rand(n, device=self.device) < cfg.free_hold_share)
        if cfg.long_hold_share > 0.0:
            long = hold & (torch.rand(n, device=self.device) < cfg.long_hold_share)
            self.time_left[ids] = torch.where(long, self._uniform(n, *cfg.long_hold_range), self.time_left[ids])
        if cfg.drive_share > 0.0:
            drive = walk & (torch.rand(n, device=self.device) < cfg.drive_share)
            speed = self._uniform(n, *cfg.drive_speed) / cfg.speed_gain
            bearing = torch.atan2(self.goal_offset[ids, 1], self.goal_offset[ids, 0])
            turn = self._uniform(n, *cfg.drive_turn) * torch.sign(torch.rand(n, device=self.device) - 0.5) / cfg.turn_gain
            kind = torch.rand(n, device=self.device)  # half only go, a quarter only turn, a quarter both
            speed = torch.where((kind >= 0.5) & (kind < 0.75), 0.0, speed)
            turn = torch.where(kind < 0.5, 0.0, turn)
            way = torch.stack([speed * torch.cos(bearing), speed * torch.sin(bearing), turn], dim=1)
            self.drive[ids] = way * drive.unsqueeze(1)
            self.free[ids] |= drive
            self.keeps_heading[ids] &= ~drive  # its heading is held by the turn rate alone
            self.time_left[ids] = torch.where(drive, self._uniform(n, *cfg.drive_time_range), self.time_left[ids])

    def _end_drives(self):
        """A drive ends in a free hold of small_rest_range s: the way left drops to zero."""
        done = self.free & (self.drive != 0.0).any(dim=1) & (self.time_left <= self._env.step_dt)
        if done.any():
            ids = done.nonzero(as_tuple=True)[0]
            self._judge_pose_targets(ids)
            self.stand(ids)
            self.free[ids] = True
            self.time_left[ids] = self._uniform(len(ids), *self.cfg.small_rest_range)

    def stand(self, env_ids: torch.Tensor):
        """Hold the pose of the next step for env_ids until their next resample."""
        super().stand(env_ids)
        self.free[env_ids], self.drive[env_ids] = False, 0.0
        self.goal_offset[env_ids] = 0.0
        self.keeps_heading[env_ids] = False
        self.arrived[env_ids] = True
        self._pose_fresh[env_ids] = True

    def go_to(self, env_ids: torch.Tensor, offset: torch.Tensor, seconds: float = 1.0e6):
        """A goal offset (n, 3) (x, y in m in the pelvis's heading frame, yaw in rad) from the pose of the next step, kept
        for seconds: for tests that order their own goals."""
        self.stand(env_ids)
        self.goal_offset[env_ids] = offset
        self.arrived[env_ids] = False
        self.mode[env_ids] = 2
        self.time_left[env_ids] = seconds

    """
    Every policy step.
    """

    def _update_command(self):
        cfg, pose = self.cfg, self.pelvis_pose()
        if cfg.drive_share > 0.0:
            self._end_drives()
        self._yaw += wrap_to_pi(pose[:, 2] - self._yaw)
        pose[:, 2] = self._yaw
        self._start_goals(pose)
        if self.free.any():
            self._lead_free(pose)
        self._move_pose_target()
        measured = torch.where(self.free.unsqueeze(1), pose, self._measure(pose))

        self.observed, dist = remaining(self.goal, measured, cfg.waypoint_cap)
        turn = self.observed[:, 2].abs()
        self.arrived = torch.where(self.arrived, (dist < cfg.restart_pos) & (turn < cfg.restart_yaw),
                                   (dist < cfg.arrive_pos) & (turn < cfg.arrive_yaw))
        if self.free.any():  # a free hold stands, a drive goes, however short its way left
            self.arrived = torch.where(self.free, (self.drive == 0.0).all(dim=1), self.arrived)

        self.true_left, self.distance_left = remaining(self.goal, pose, cfg.waypoint_cap)
        reference = self._reference(self.true_left)
        self.vel_command_b[:] = reference

        self.vel_command_filtered[:] = self._low_passed(self.vel_command_filtered, reference)

        error, active = self.heading_hold_error()
        self._pose_sums["heading_n"] += active.float()
        self._pose_sums["heading_yaw"] += error.abs() * active.float()

    def _lead_free(self, pose: torch.Tensor):
        """The goals of the free commands, drive ahead of the pelvis. The pose target comes along with the robot: the policy
        could not see how far it is from a place of its own."""
        c, s = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
        d = self.drive
        ahead = pose + torch.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1], d[:, 2]], dim=1)
        self.goal[:] = torch.where(self.free.unsqueeze(1), ahead, self.goal)
        self.pose_target[:] = torch.where(self.free.unsqueeze(1), pose, self.pose_target)

    def _low_passed(self, slow: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """slow one step closer to reference (command_filter_tau), and never over it in speed or turn rate."""
        slow = slow + self._filter_alpha * (reference - slow)
        speed, most = slow[:, :2].norm(dim=1), reference[:, :2].norm(dim=1)
        slow[:, :2] *= (most / speed.clamp(min=1e-6)).clamp(max=1.0).unsqueeze(1)
        slow[:, 2] = torch.minimum(torch.maximum(slow[:, 2], -reference[:, 2].abs()), reference[:, 2].abs())
        return slow

    def _move_pose_target(self):
        """Move the pose target (world x, y, unwrapped yaw) one step along its way to the goal."""
        left, _ = remaining(self.goal, self.pose_target, self.cfg.waypoint_cap)
        self._target_vel[:] = self._low_passed(self._target_vel, self._closing_velocity(left))
        if self.free.any():
            self._target_vel[self.free] = 0.0
        v, yaw = self._target_vel, self.pose_target[:, 2]
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        step = torch.stack([cos * v[:, 0] - sin * v[:, 1], sin * v[:, 0] + cos * v[:, 1], v[:, 2]], dim=1)
        self.pose_target[:] = self.pose_target + step * self._env.step_dt

    def _closing_velocity(self, left: torch.Tensor) -> torch.Tensor:
        """(num_envs, 3): speed_gain and turn_gain x the way left (num_envs, 3), up to max_speed and max_turn_rate."""
        cfg = self.cfg
        xy = left[:, :2] * cfg.speed_gain
        xy = xy * (cfg.max_speed / xy.norm(dim=1).clamp(min=1e-6)).clamp(max=1.0).unsqueeze(1)
        turn = (left[:, 2] * cfg.turn_gain).clamp(-cfg.max_turn_rate, cfg.max_turn_rate)
        return torch.cat([xy, turn.unsqueeze(1)], dim=1)

    def pelvis_pose_unwrapped(self) -> torch.Tensor:
        """(num_envs, 3): the pelvis's x, y and yaw in the world, the yaw unwrapped up to the last command update."""
        pose = self.pelvis_pose()
        pose[:, 2] = self._yaw + wrap_to_pi(pose[:, 2] - self._yaw)
        return pose

    def _reference(self, left: torch.Tensor) -> torch.Tensor:
        """(num_envs, 3): the velocity (x, y in m/s, yaw rate in rad/s) that closes the way left (num_envs, 3); zero once
        arrived, and over the stand/walk gate until then, however little is left."""
        least = 2.0 * self._env.cfg.zero_cmd_eps
        xy, turn = self._closing_velocity(left).split((2, 1), dim=1)
        turn = turn.squeeze(1)
        creep = torch.sqrt(xy.square().sum(dim=1) + turn.square()) < least
        turn = torch.where(creep, torch.where(left[:, 2] < 0.0, -least, least), turn)
        reference = torch.cat([xy, turn.unsqueeze(1)], dim=1) * (~self.arrived).float().unsqueeze(1)
        return torch.where(self.free.unsqueeze(1), self._closing_velocity(left), reference) if self.free.any() else reference

    def measured_velocity(self) -> torch.Tensor:
        """(num_envs, 3): the reference velocity from the measured pose."""
        return self._reference(self.observed)

    def _start_goals(self, pose: torch.Tensor):
        """Place the goals drawn since the last step, from the pelvis's pose now."""
        fresh = self._pose_fresh
        if not fresh.any():
            return
        at, offset = pose[fresh], self.goal_offset[fresh]
        cos, sin = torch.cos(at[:, 2]), torch.sin(at[:, 2])
        self.goal[fresh] = at + torch.stack(
            [cos * offset[:, 0] - sin * offset[:, 1], sin * offset[:, 0] + cos * offset[:, 1], offset[:, 2]], dim=1)
        self.pose_target[fresh] = at
        self._target_vel[fresh] = self.vel_command_filtered[fresh]
        self.pose_start[fresh] = at
        self._pose_fresh[:] = False

    def _measure(self, pose: torch.Tensor) -> torch.Tensor:
        """(num_envs, 3): the pose as the odometry gives it: late, with noise."""
        size = self._past.shape[1]
        self._past_slot = (self._past_slot + 1) % size
        self._past[:, self._past_slot] = pose
        fresh = self._past_fresh
        if fresh.any():
            self._past[fresh] = pose[fresh].unsqueeze(1)
            self._past_fresh[:] = False
        late = self._past[self._env_ids, (self._past_slot - self._lag) % size]
        noise = 2.0 * torch.rand_like(late) - 1.0
        return late + noise * late.new_tensor([self.cfg.pose_noise[0], self.cfg.pose_noise[0], self.cfg.pose_noise[1]])

    def pose_target_error(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, yaw, _ = super().pose_target_error()
        return dist, yaw, ~self._pose_fresh

    def heading_hold_error(self) -> tuple[torch.Tensor, torch.Tensor]:
        error = wrap_to_pi(self.pelvis_pose()[:, 2] - self.pose_target[:, 2])
        return error, self.keeps_heading & ~self.arrived & ~self._pose_fresh

    """
    Metrics: the base class's, over the steps on the way.
    """

    def _update_metrics(self):
        kept = [x.clone() for x in (self._seg_steps, self._seg_err_xy, self._seg_err_yaw)]
        most = self._seg_cmd.clone()
        new = self._seg_steps == 0.0
        super()._update_metrics()
        for now, before in zip((self._seg_steps, self._seg_err_xy, self._seg_err_yaw), kept):
            now[:] = torch.where(self.arrived, before, now)
        # a segment is judged by the fastest it was asked to move, not by its last step: that one has mostly arrived
        command = torch.stack([self.command[:, :2].norm(dim=1), torch.zeros_like(new, dtype=torch.float),
                               self.command[:, 2].abs()], dim=1)
        self._seg_cmd = torch.where(new.unsqueeze(1), command, torch.maximum(most, command))

    def _add_sport_samples(self, vel: torch.Tensor):
        """The tracking metrics' samples, only on the way: walks with little turn and over 0.15 m left, and turns with over
        0.4 rad left."""
        cfg = self.cfg
        cmd = self._cmd_samples.sum(dim=1) / self._count.clamp(min=1.0).unsqueeze(-1)
        valid = (self._count >= self._window) & (self._since_cmd >= self._settle_steps)
        valid &= (self._env_ids + self._env.common_step_counter) % cfg.sport_metric_stride == 0
        walks = valid & (self.distance_left > 0.15) & (self.true_left[:, 2].abs() < 0.2)
        turns = valid & (self.true_left[:, 2].abs() > 0.4)
        both = walks | turns
        if not both.any():
            return
        self._ring_add("all", torch.stack([torch.norm(vel[both, :2] - cmd[both, :2], dim=-1),
                                           (vel[both, 2] - cmd[both, 2]).abs()], dim=-1))
        if walks.any():
            c, v = cmd[walks, :2], vel[walks, :2]
            cos = torch.nn.functional.cosine_similarity(c, v, dim=-1, eps=1e-6)
            self._ring_add("lin", torch.stack([cos, v.norm(dim=-1) / c.norm(dim=-1).clamp(min=0.05)], dim=-1))
        if turns.any():
            w, yaw = cmd[turns, 2], vel[turns, 2]
            w = torch.where(w.abs() < 0.05, 0.05 * torch.where(w < 0.0, -1.0, 1.0), w)
            self._ring_add("ang", torch.stack([yaw / w, (torch.sign(yaw) == torch.sign(w)).float()], dim=-1))

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = torch.arange(self.num_envs, device=self.device)[slice(None) if env_ids is None else env_ids]
        self._past_fresh[ids] = True
        self._lag[ids] = torch.randint(self._lag_range[0], self._lag_range[1] + 1, (len(ids),), device=self.device)
        return super().reset(env_ids)


def waypoint_in_heading(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Observation term: the waypoint as the policies see it (WaypointCommand.observed): x, y (m) in the pelvis's heading
    frame and the turn left (rad). Shape (num_envs, 3)."""
    return env.command_manager.get_term(command_name).observed


def waypoint_state(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Observation term for the critics: the true waypoint (x, y, turn left), whether the robot has arrived, and the pose
    target in the pelvis's heading frame (x, y, turn). Shape (num_envs, 7)."""
    term = env.command_manager.get_term(command_name)
    target, _ = remaining(term.pose_target, term.pelvis_pose_unwrapped(), term.cfg.waypoint_cap)
    return torch.cat([term.true_left, term.arrived.float().unsqueeze(1), target], dim=1)


def waypoint_velocity(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Observation term for the arms: the velocity the waypoint asks for, from the measured pose
    (WaypointCommand.measured_velocity). Shape (num_envs, 3)."""
    return env.command_manager.get_term(command_name).measured_velocity()


@configclass
class WaypointCommandCfg(ModalVelocityCommandCfg):
    class_type: type = WaypointCommand
    free_hold_share: float = 0.0
    """Share of the holds without a place: the way left is exactly zero and the pose target comes along with the robot, so
    nothing pulls it back (GOLEM's order to stand)."""
    long_hold_share: float = 0.0
    long_hold_range: tuple[float, float] = (20.0, 40.0)
    """Share of the holds that last this long (s)."""
    drive_share: float = 0.0
    drive_speed: tuple[float, float] = (0.05, 0.5)
    drive_turn: tuple[float, float] = (0.1, 0.8)
    drive_time_range: tuple[float, float] = (2.0, 6.0)
    """Share of the walks that are drives: the way left stays what closes at a speed (m/s) and turn rate (rad/s) drawn from
    these, for these s, then a free hold (GOLEM's way to give a velocity)."""
    waypoint_cap: float = 1.0
    """m: a waypoint farther away is shown this far, on the line to it."""
    hold_prob: float = 0.2
    small_prob: float = 0.5
    """Share of all commands that hold the pose; share of the others that are small goals (the rest are walks)."""
    small_distance: tuple[float, float] = (0.0, 0.1)  # m
    small_turn: float = math.pi  # rad, either way
    small_rest_range: tuple[float, float] = (2.5, 5.0)
    """s a small goal is kept after the time its way takes."""
    walk_distance: tuple[float, float] = (0.1, 1.0)  # m
    walk_time_range: tuple[float, float] = (1.5, 9.0)  # s
    walk_x_prob: float = 0.45
    walk_y_prob: float = 0.25
    """Shares of the walks along x and along y, either sign, that keep the heading; the rest go anywhere, to any heading."""
    speed_gain: float = 2.0
    turn_gain: float = 2.0
    """1/s: the reference velocity per m and per rad left."""
    max_speed: float = 0.5  # m/s
    max_turn_rate: float = 0.8  # rad/s
    arrive_pos: float = 0.015
    arrive_yaw: float = 0.04
    restart_pos: float = 0.05
    restart_yaw: float = 0.12
    """m, rad: arrived within the first two, walking again past the last two."""
    pose_lag_s: tuple[float, float] = (0.03, 0.12)
    pose_noise: tuple[float, float] = (0.005, 0.01)
    """s, and +- m and rad per step: the lag (drawn per episode) and the noise of the measured pose."""
    command_filter_tau: float = 0.25
    # fewer samples than the velocity task's: walks of 1 m give few, and old ones would hide that the robot has learnt
    sport_metric_samples: int = 2**16
    sport_settle_s: float = 0.7
