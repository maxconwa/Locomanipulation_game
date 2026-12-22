"""Arm goals held in the world while the robot stands and riding on the stance frame while it walks (HOLD/RIDE), batched.

Plain torch, no simulator. A goal's place is `ride` (its pose in the stance frame, as today) moved by a planar offset
D = (dx, dy, dyaw) in that frame: D = 0 is today's riding goal. While the low-passed velocity command has been still for
relatch_s, an anchor (x, y, yaw in the world) holds the goal and D follows it; otherwise D glides back to 0. D never moves
faster than the slew limits, so a goal never jumps.

Two copies run side by side: the TRUE one from the pelvis's true pose (rewards, critic, metrics) and the BELIEVED one
from that pose plus the planted-foot estimator's error (the actors' goal and the joint solution). Latch and release are
decided on the believed one, as the robot decides, and applied to both.

    reset(ids)                     an env's reset: also forgets how long the robot has stood
    restart(ids, goal_v)           a fresh goal for both arms
    move(ids, arms, goal_v)        a new goal for some arms (a segment); the others stay where the robot believes them
    step(pose, still, active, ..)  once per env step, after physics and after the calls above
    believed_goal_v(), true_goal_v(pose)   the goals in the stance frame, to use in place of goal_v

While `enabled` is False every goal is exactly its riding one and no random number is drawn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class ArmHoldParams:
    relatch_s: float = 1.0
    """s the low-passed command must have been still, and s since the last release, before a goal is held."""
    release_dist: float = 0.15
    """m: a goal carried farther than this, horizontally, from its riding place is let go."""
    slew: float = 0.3
    """m/s: the fastest D moves."""
    slew_yaw: float = 1.0
    """rad/s: the fastest D turns."""
    step_error: tuple[float, float] = (0.005, 0.020)
    """m: the estimator's position error added at each touchdown while held, uniform, in a random direction. (0, 0): none."""
    step_error_yaw: float = math.radians(0.3)
    """rad: the std of the heading error added at each touchdown while held."""
    drift_rms: tuple[float, float] = (0.001, 0.003)
    """m: the rms of the slow position error while held, uniform per hold. (0, 0): none."""
    drift_tau: float = 3.0
    """s: how slowly it wanders."""
    lift_load: float = 20.0
    """N: a foot carrying less has left the ground..."""
    lift_height: float = 0.012
    """m: ...if its sole is also this far above the other's."""
    touch_load: float = 100.0
    """N: a lifted foot carrying more has touched down."""


def rotate(yaw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """v (..., 2) turned by yaw (...)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], dim=-1)


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def compose(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a o b for planar poses (..., 3): x, y, yaw."""
    return torch.cat([a[..., :2] + rotate(a[..., 2], b[..., :2]), wrap(a[..., 2:] + b[..., 2:])], dim=-1)


def between(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a^-1 o b."""
    return torch.cat([rotate(-a[..., 2], b[..., :2] - a[..., :2]), wrap(b[..., 2:] - a[..., 2:])], dim=-1)


def move_goals(d: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
    """The planar offset d (n, 3) applied to goals (n, arms, 7: x y z qw qx qy qz) in the frame d is in."""
    yaw = d[:, None, 2].expand(goals.shape[:2])
    xy = d[:, None, :2] + rotate(yaw, goals[..., :2])
    c, s = torch.cos(yaw / 2), torch.sin(yaw / 2)
    w, x, y, z = goals[..., 3:].unbind(-1)
    quat = torch.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], dim=-1)
    return torch.cat([xy, goals[..., 2:3], quat], dim=-1)


class ArmHold:
    """The HOLD/RIDE state of num_envs robots (the module doc). Poses are (x, y, yaw) of the pelvis; pass x, y relative
    to the env's origin, or float32 loses precision far from the world's."""

    def __init__(self, num_envs: int, num_arms: int, dt: float, device="cpu", params: ArmHoldParams | None = None,
                 seed: int = 0, dtype=torch.float32):
        self.p, self.dt, self.n, self.device, self.dtype = params or ArmHoldParams(), dt, num_envs, device, dtype
        self.wait = int(round(self.p.relatch_s / dt))  # steps
        zeros = lambda *s, t=dtype: torch.zeros(num_envs, *s, device=device, dtype=t)  # noqa: E731
        self.ride = zeros(num_arms, 7)
        self.ride[..., 3] = 1.0
        self.held = zeros(t=torch.bool)
        self.released = zeros(t=torch.bool)  # let go by distance at this step
        self.d_true, self.d_believed = zeros(3), zeros(3)
        self.anchor_true, self.anchor_believed = zeros(3), zeros(3)
        self.world_true = zeros(3)  # the true goal offset's place in the world at the last step
        self.still_steps = zeros(t=torch.long)
        self.release_steps = zeros(t=torch.long) + self.wait  # steps since a release
        self.hold_steps = zeros(t=torch.long)  # steps since the latch, 0 while riding
        self.error, self.drift, self.drift_scale = zeros(3), zeros(2), zeros()
        self.lifted = zeros(2, t=torch.bool)
        self.enabled = True
        # its own generator: the env's random stream is the same with the hold on or off
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def reset(self, ids: torch.Tensor):
        """An env's reset: riding, and the robot has to stand still for relatch_s before anything is held."""
        self._ride_from_here(ids)
        self.still_steps[ids] = 0
        self.lifted[ids] = False

    def restart(self, ids: torch.Tensor, goal_v: torch.Tensor):
        """Fresh goals for both arms of ids: goal_v (m, arms, 7) in the stance frame now, both copies. Held from the next
        step on if the robot has already stood still long enough."""
        self._ride_from_here(ids)
        self.ride[ids] = goal_v.to(self.dtype)

    def move(self, ids: torch.Tensor, arms: torch.Tensor, goal_v: torch.Tensor):
        """New goals for the arms in arms (m, arms) of ids: goal_v (m, arms, 7) in the stance frame now, read for those
        arms only. Another arm keeps its command, as on the robot: the place it is BELIEVED at becomes its goal, so its
        true goal takes over the error gathered so far (a cm or two)."""
        kept = self.believed_goal_v()[ids]
        self.restart(ids, torch.where(arms[..., None], goal_v.to(self.dtype), kept))

    def _ride_from_here(self, ids: torch.Tensor):
        for x in (self.d_true, self.d_believed, self.error, self.drift, self.hold_steps):
            x[ids] = 0
        self.held[ids] = False
        self.released[ids] = False
        self.release_steps[ids] = self.wait

    def step(self, pose: torch.Tensor, still: torch.Tensor, active: torch.Tensor, foot_load: torch.Tensor | None = None,
             sole_height: torch.Tensor | None = None):
        """One env step at the pelvis's true pose (n, 3). still (n,): the low-passed command's norm is under the stand
        gate and the robot stands on its own feet (False while it hangs). active (n,): the env has an arm goal that can be held (not a rest pose, not hung). foot_load (n, 2) N and
        sole_height (n, 2) m are for the estimator's error (None: none is added at touchdowns)."""
        p = self.p
        pose = pose.to(self.dtype)
        self.still_steps = torch.where(still, self.still_steps + 1, 0)
        self.release_steps = self.release_steps + 1
        if not self.enabled:
            self._ride_from_here(slice(None))
            return
        hold = active & still & (self.still_steps >= self.wait) & (self.release_steps >= self.wait)
        latch = hold & ~self.held
        self._advance_error(latch, foot_load, sole_height)
        believed = torch.cat([pose[:, :2] + self.error[:, :2] + self.drift, pose[:, 2:] + self.error[:, 2:]], dim=1)
        # the anchors: where the goals are now, so that latching moves nothing
        self.anchor_true = torch.where(latch[:, None], compose(pose, self.d_true), self.anchor_true)
        self.anchor_believed = torch.where(latch[:, None], compose(believed, self.d_believed), self.anchor_believed)
        self.held = hold
        goal = torch.where(hold[:, None], between(believed, self.anchor_believed), 0.0)
        # let go when either arm's goal is too far from where it rides
        carried = (move_goals(goal, self.ride)[..., :2] - self.ride[..., :2]).norm(dim=-1).amax(dim=1)
        self.released = hold & (carried > p.release_dist)
        self.held = hold & ~self.released
        self.release_steps = torch.where(self.released, 0, self.release_steps)
        held = self.held[:, None]
        self.d_believed = self._slew(self.d_believed, torch.where(held, goal, 0.0))
        self.d_true = self._slew(self.d_true, torch.where(held, between(pose, self.anchor_true), 0.0))
        self.d_believed = torch.where(active[:, None], self.d_believed, 0.0)  # no goal to glide
        self.d_true = torch.where(active[:, None], self.d_true, 0.0)
        self.hold_steps = torch.where(self.held, self.hold_steps + 1, 0)
        self.world_true = compose(pose, self.d_true)

    def believed_goal_v(self) -> torch.Tensor:
        """(n, arms, 7): the goals in the stance frame as the robot believes them (the actors', the joint solution's)."""
        return move_goals(self.d_believed, self.ride)

    def true_goal_v(self, pose: torch.Tensor | None = None) -> torch.Tensor:
        """(n, arms, 7): the true goals in the stance frame. With pose, the pelvis's pose now (rewards run after physics
        and before step()): a held goal keeps its place in the world, a riding one its place in the stance frame."""
        d = self.d_true
        if pose is not None:
            d = torch.where(self.held[:, None], between(pose.to(self.dtype), self.world_true), d)
        return move_goals(d, self.ride)

    def stats(self) -> dict[str, torch.Tensor]:
        """Per env, to log: held and released (now), hold_s (since the latch), offset (m, the goal's from its riding place) and
        belief_error (m, between the believed and the true goal's place)."""
        gap = (move_goals(self.d_believed, self.ride) - move_goals(self.d_true, self.ride))[..., :2].norm(dim=-1).amax(dim=1)
        return {"held": self.held, "released": self.released, "hold_s": self.hold_steps * self.dt,
                "offset": self.d_true[:, :2].norm(dim=1), "belief_error": gap}

    def _slew(self, d: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        move = target - d
        dist = move[:, :2].norm(dim=1, keepdim=True)
        xy = move[:, :2] * (self.p.slew * self.dt / dist.clamp_min(1e-12)).clamp(max=1.0)
        turn = wrap(move[:, 2:]).clamp(-self.p.slew_yaw * self.dt, self.p.slew_yaw * self.dt)
        return d + torch.cat([xy, turn], dim=1)

    def _advance_error(self, latch: torch.Tensor, foot_load, sole_height):
        """The estimator's error: none at a latch (only motion since then matters), then a slow drift and a jump at each
        touchdown of a foot that had really left the ground. Every env draws at every step, whatever its state."""
        p, n = self.p, self.n
        u = torch.rand(n, 6, device=self.device, generator=self.generator, dtype=self.dtype)
        g = torch.randn(n, 4, device=self.device, generator=self.generator, dtype=self.dtype)
        self.drift_scale = torch.where(latch, p.drift_rms[0] + (p.drift_rms[1] - p.drift_rms[0]) * u[:, 4], self.drift_scale)
        self.error = torch.where(latch[:, None], 0.0, self.error)
        a = math.exp(-self.dt / p.drift_tau)
        step = math.sqrt((1.0 - a * a) / 2.0) * self.drift_scale[:, None] * g[:, :2]
        self.drift = torch.where(latch[:, None], 0.0, torch.where(self.held[:, None], a * self.drift + step, self.drift))
        if foot_load is None or sole_height is None:
            return
        above = sole_height - sole_height.amin(dim=1, keepdim=True) > p.lift_height
        self.lifted = self.lifted | ((foot_load < p.lift_load) & above)
        down = self.lifted & (foot_load > p.touch_load)
        self.lifted = self.lifted & ~down
        hit = (down & (self.held & ~latch)[:, None]).to(self.dtype)
        size = p.step_error[0] + (p.step_error[1] - p.step_error[0]) * u[:, 0:2]
        angle = 2.0 * math.pi * u[:, 2:4]
        jump = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1) * size[..., None]
        self.error = self.error + torch.cat([(jump * hit[..., None]).sum(dim=1),
                                             (p.step_error_yaw * g[:, 2:4] * hit).sum(dim=1, keepdim=True)], dim=1)
