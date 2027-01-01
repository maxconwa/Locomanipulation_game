"""How GOLEM's step skill walks a policy that takes velocities to a place: golem_skills' skills/step.py (_exec_step) with
step_profile lmg and the values measured for the baseline policy (config/h12/step_gaits.yaml), for one robot.

A turn in place if the yaw is far off, then one walk, steered on the averaged odometry and stopped where its measured coast
should end on the target; zeros until the base is still; up to 4 corrections while it stands outside the tolerance.

Left out, for a flat floor with nothing near: the map, the clearances and the workspace, the approach to an obstacle, the
balance guard, and the recovery walk; and its waits for a quiet /cmd_vel (1.2 s) and for steady legs (1 s), so it takes about
2 s less here than in GOLEM. It has no deadline of its own (in GOLEM 125 s and more). The caps of 0.7 m and 1 rad a goal are lifted, or the
longer goals would be refused. Pure Python, no simulator; test_golem_step.py compares it with GOLEM's own functions.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

RATE_HZ = 20.0  # the command loop
YAW_LEVER_M = 0.3
AIM_DIRECTIONS, AIM_MIN_M, AIM_MIN_TURN_SEC = 144, 0.10, 0.5
ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class StepCfg:
    """GOLEM's step_* parameters by the same names (m, rad, s)."""

    lin_tol: float = 0.08
    ang_tol: float = 0.15
    filter_sec: float = 0.6
    stall_lin: float = 0.01
    stall_ang: float = 0.02
    zero_sec: float = 2.2  # lmg_coast_sec, as profile_config sets it; lmg_hold_gap too
    still_sec: float = 1.0
    still_lin: float = 0.03
    still_ang: float = 0.03
    still_max_wait: float = 8.0
    drift_ratio: float = 2.0
    max_corrections: int = 4
    lmg_hold_gap: float = 2.2
    lmg_stall_sec: float = 6.0
    lmg_speed: float = 0.22
    lmg_max_vy: float = 0.25
    lmg_turn: float = 0.30
    lmg_turn_first: float = 0.15
    lmg_heading_gain: float = 1.0
    lmg_heading_ki: float = 0.5
    lmg_heading_max_wz: float = 0.30
    lmg_heading_period: float = 0.5
    lmg_pose_gain: float = 1.0
    lmg_pose_min_speed: float = 0.2
    lmg_coast_forward: tuple = (0.30, -0.20, -0.02)
    lmg_coast_back: tuple = (-0.03, -0.06, -0.14)
    lmg_coast_left: tuple = (0.09, 0.02, -0.02)
    lmg_coast_right: tuple = (0.08, -0.15, -0.07)
    lmg_coast_turn_left: tuple = (0.11, -0.08, 0.07)
    lmg_coast_turn_right: tuple = (0.10, -0.08, -0.23)


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def compose(pose, dx, dy, dyaw):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + c * dx - s * dy, y + s * dx + c * dy, wrap_angle(yaw + dyaw))


def relative(pose, other):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    ddx, ddy = other[0] - x, other[1] - y
    return (c * ddx + s * ddy, -s * ddx + c * ddy, wrap_angle(other[2] - yaw))


def within_tolerance(err, cfg, scale=1.0):
    return math.hypot(err[0], err[1]) <= cfg.lin_tol * scale and abs(err[2]) <= cfg.ang_tol * scale


def mean_pose(samples):
    """The mean (x, y, yaw) of samples (t, x, y, yaw)."""
    n = len(samples)
    yaw = math.atan2(sum(math.sin(p[3]) for p in samples), sum(math.cos(p[3]) for p in samples))
    return (sum(p[1] for p in samples) / n, sum(p[2] for p in samples) / n, yaw)


def predicted_pose(samples, lead):
    """The mean pose moved on for lead s at the samples' least-squares velocity."""
    x, y, yaw = mean_pose(samples)
    ts = [p[0] for p in samples]
    t_mean = sum(ts) / len(ts)
    var = sum((t - t_mean) ** 2 for t in ts)
    if len(samples) < 2 or var <= 0.0:
        return (x, y, yaw)

    def slope(values):
        v_mean = sum(values) / len(values)
        return sum((t - t_mean) * (v - v_mean) for t, v in zip(ts, values)) / var
    yaws = [samples[0][3]]
    for p in list(samples)[1:]:
        yaws.append(yaws[-1] + wrap_angle(p[3] - yaws[-1]))
    return (x + slope([p[1] for p in samples]) * lead, y + slope([p[2] for p in samples]) * lead,
            wrap_angle(yaw + slope(yaws) * lead))


def hold_left(kind, cmd, start, target, samples, lead):
    """lmg_hold_left: what a hold has left along its own axis (m, or rad for a turn), predicted lead s ahead."""
    x, y, yaw = mean_pose(samples)
    moved = predicted_pose(samples, 1.0)
    if kind == "turn":
        sign = math.copysign(1.0, cmd[2])
        rate = max(0.0, wrap_angle(moved[2] - yaw) * sign)
        return wrap_angle(target[2] - start[2]) * sign - wrap_angle(yaw - start[2]) * sign - rate * lead
    speed = math.hypot(cmd[0], cmd[1])
    c, s = math.cos(start[2]), math.sin(start[2])
    ux, uy = (c * cmd[0] - s * cmd[1]) / speed, (s * cmd[0] + c * cmd[1]) / speed
    rate = max(0.0, (moved[0] - x) * ux + (moved[1] - y) * uy)
    return ((target[0] - start[0]) * ux + (target[1] - start[1]) * uy
            - ((x - start[0]) * ux + (y - start[1]) * uy) - rate * lead)


def pose_command(pose, target, cfg, integral=0.0):
    """lmg_pose_command: the velocity of a walk steered from pose toward target."""
    x, y, yaw = pose
    ex, ey = target[0] - x, target[1] - y
    wz = cfg.lmg_heading_gain * wrap_angle(target[2] - yaw) + integral
    wz = max(-cfg.lmg_heading_max_wz, min(cfg.lmg_heading_max_wz, wz))
    c, s = math.cos(yaw), math.sin(yaw)
    vx = max(-cfg.lmg_speed, min(cfg.lmg_speed, cfg.lmg_pose_gain * (c * ex + s * ey)))
    vy = max(-cfg.lmg_max_vy, min(cfg.lmg_max_vy, cfg.lmg_pose_gain * (-s * ex + c * ey)))
    speed = math.hypot(vx, vy)
    if 1e-9 < speed < cfg.lmg_pose_min_speed:
        vx, vy = vx * cfg.lmg_pose_min_speed / speed, vy * cfg.lmg_pose_min_speed / speed
    return (vx, vy, wz)


def aim(pose, target, cfg):
    """lmg_aim with nothing near: (command, where to stop, predicted miss in m), or None."""
    best = None
    for i in range(AIM_DIRECTIONS):
        a = 2.0 * math.pi * i / AIM_DIRECTIONS
        c, s = math.cos(a), math.sin(a)
        ahead = cfg.lmg_coast_forward if c >= 0.0 else cfg.lmg_coast_back
        side = cfg.lmg_coast_left if s >= 0.0 else cfg.lmg_coast_right
        w = abs(c) / (abs(c) + abs(s))
        coast = [w * p + (1.0 - w) * q for p, q in zip(ahead, side)]
        dx, dy, dyaw = relative(pose, compose(target, *relative(coast, ZERO)))
        length = max(AIM_MIN_M, c * dx + s * dy)
        if length * c - dx > cfg.lin_tol / 2.0:
            continue
        miss = math.hypot(length * c - dx, length * s - dy)
        if best is None or miss < best[0]:
            best = (miss, (c, s), (length * c, length * s, dyaw))
    if best is None:
        return None
    miss, (c, s), stop = best
    vx, vy = cfg.lmg_speed * c, cfg.lmg_speed * s
    k = min(1.0, cfg.lmg_max_vy / max(abs(vy), 1e-9))
    return (vx * k, vy * k, 0.0), compose(pose, *stop), miss


def travel_direction(start, dx, dy, dyaw):
    lin = math.hypot(dx, dy)
    if lin <= 0.0 or lin <= abs(dyaw) * YAW_LEVER_M:
        return None
    c, s = math.cos(start[2]), math.sin(start[2])
    return ((c * dx - s * dy) / lin, (s * dx + c * dy) / lin)


def overshoot_retarget(target, live, direction):
    """The target with what the base went past it along direction accepted, and how far that is (m)."""
    if direction is None:
        return target, 0.0
    along = (target[0] - live[0]) * direction[0] + (target[1] - live[1]) * direction[1]
    if along >= 0.0:
        return target, 0.0
    return (target[0] - along * direction[0], target[1] - along * direction[1], target[2]), -along


def is_still(samples, window, lin_eps, ang_eps):
    if not samples or samples[-1][0] - samples[0][0] < window:
        return False
    t_end, x, y, yaw = samples[-1]
    for t, sx, sy, syaw in reversed(samples):
        if t < t_end - window:
            break
        if math.hypot(sx - x, sy - y) > lin_eps or abs(wrap_angle(syaw - yaw)) > ang_eps:
            return False
    return True


class StallWatch:
    def __init__(self, seconds, lin_progress, ang_progress):
        self.seconds, self.lin_progress, self.ang_progress = seconds, lin_progress, ang_progress
        self._best = self._since = None

    def update(self, t, err):
        lin, ang = math.hypot(err[0], err[1]), abs(err[2])
        if self._best is None:
            self._best, self._since = (lin, ang), t
            return False
        if lin < self._best[0] - self.lin_progress or ang < self._best[1] - self.ang_progress:
            self._best, self._since = (min(lin, self._best[0]), min(ang, self._best[1])), t
            return False
        return t - self._since >= self.seconds


class _End(Exception):
    pass


class StepRun:
    """One goal, offset (x, y in m, yaw in rad) from pose. run() is a generator: it yields a velocity (vx, vy, wz), is sent
    (time in s, measured pose) 1 / RATE_HZ later, and returns how it ended, in GOLEM's words."""

    def __init__(self, cfg: StepCfg, offset, now: float, pose):
        self.cfg, self.offset, self.now, self.pose = cfg, tuple(offset), now, tuple(pose)
        self.walked = False

    def run(self):
        try:
            return (yield from self._goal())
        except _End as end:
            return str(end)

    def _send(self, command):
        self.now, pose = yield command
        self.pose = tuple(pose)

    def _err(self):
        return relative(self.pose, self.target)

    def _goal(self):
        cfg, (dx, dy, dyaw) = self.cfg, self.offset
        if math.hypot(dx, dy) <= cfg.lin_tol and abs(dyaw) <= cfg.ang_tol:
            return "nothing to move"
        start = self.pose
        self.target = asked = compose(start, dx, dy, dyaw)
        travel = travel_direction(start, dx, dy, dyaw)
        corrections = 0
        while not within_tolerance(self._err(), cfg):
            yield from self._drive()
            rest = yield from self._settle()
            self.target, past = overshoot_retarget(self.target, self.pose, travel)
            if within_tolerance(self._err() if past > 0.0 else rest, cfg):
                break
            if corrections >= cfg.max_corrections:
                raise _End("stalled")
            corrections += 1
        miss, (_, over) = relative(self.pose, asked), overshoot_retarget(asked, self.pose, travel)
        return "overshot" if over > 0.0 and math.hypot(miss[0], miss[1]) > cfg.lin_tol else "reached"

    def _drive(self):
        """_step_drive_aimed."""
        cfg, err = self.cfg, self._err()
        turned = abs(err[2]) > max(cfg.ang_tol, cfg.lmg_turn_first)
        if turned:
            coast = cfg.lmg_coast_turn_left if err[2] > 0.0 else cfg.lmg_coast_turn_right
            x, y, yaw = self.target
            yield from self._hold("turn", (0.0, 0.0, math.copysign(cfg.lmg_turn, err[2])), (x, y, wrap_angle(yaw - coast[2])),
                                  AIM_MIN_TURN_SEC)
            end = self.now + cfg.lmg_hold_gap
            while self.now < end:
                yield from self._send(ZERO)
            if within_tolerance(self._err(), cfg):
                return
        walk = aim(self.pose, self.target, cfg)
        if walk is None or walk[2] > cfg.lin_tol:
            if turned:
                return
            raise _End("stalled" if self.walked else "refused")
        yield from self._hold("translate", *walk[:2])

    def _hold(self, kind, cmd, target, min_sec=0.0):
        """_step_lmg_hold with no stop lag: the coast is in the target."""
        cfg, self.walked = self.cfg, True
        watch = StallWatch(cfg.lmg_stall_sec, cfg.stall_lin, cfg.stall_ang)
        t0, start, samples = self.now, self.pose, deque()
        sent, reaim_at, integral = cmd, t0, 0.0
        while True:
            now = self.now
            samples.append((now, *self.pose))
            while samples[0][0] < now - cfg.filter_sec:
                samples.popleft()
            left = hold_left(kind, cmd, start, target, samples, cfg.filter_sec / 2.0)
            if now - t0 >= min_sec and left <= (cfg.ang_tol if kind == "turn" else cfg.lin_tol) / 2.0:
                return
            mean = mean_pose(samples)
            if watch.update(now, relative(mean, self.target)):
                raise _End("stalled")
            if kind == "translate" and now >= reaim_at:
                if now > t0:
                    integral += cfg.lmg_heading_ki * wrap_angle(target[2] - mean[2]) * cfg.lmg_heading_period
                    integral = max(-cfg.lmg_heading_max_wz, min(cfg.lmg_heading_max_wz, integral))
                sent = pose_command(mean, target, cfg, integral)
                reaim_at = now + cfg.lmg_heading_period
            yield from self._send(sent)

    def _settle(self):
        """_step_settle: zeros until the base is still; what is left to the target then."""
        cfg, start, samples = self.cfg, self.now, []
        while True:
            yield from self._send(ZERO)
            now = self.now
            if now - start >= cfg.zero_sec:
                samples.append((now, *self.pose))
                drift = relative(mean_pose([p for p in samples if p[0] >= now - cfg.filter_sec]), self.target)
                if now - start >= cfg.zero_sec + cfg.filter_sec and not within_tolerance(drift, cfg, cfg.drift_ratio):
                    return drift
                if is_still(samples, cfg.still_sec, cfg.still_lin, cfg.still_ang):
                    return self._err()
            if now - start > cfg.zero_sec + cfg.still_max_wait:
                raise _End("stalled")
