"""Targets (x, y, heading) for N robots in a test, as the JAX port trains them (locomanipulation_mjx/target.py): the simulated
odometry, the target's place on the floor, the way there in the stance frame and the asked speed (mdp/target_law.py).
Numpy; the same for MuJoCo and Isaac. A robot's errors follow from the seed and its case number alone.

    walk = TargetWalk(ODOMETRY, dt, cases, seed)
    each policy step, after the physics:  walk.step(pose)     # (N, 3) true x, y, heading
    walk.seen()     (N, 8) the legs' input "target"       walk.command    (N, 3) the speed asked, for the gait clock and the arms
    walk.walking    (N,)   whether the clock runs         walk.give(...)  new targets, before a step"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

ZERO = 0.03  # zero_cmd_eps
ODOMETRY = dict(every=(3, 10), delay_steps=(2, 15), noise=(0.005,) * 3, offset=(0.01,) * 3, offset_s=5.0)  # training's


def _law():
    path = Path(__file__).resolve().parents[2] / "source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/mdp/target_law.py"
    spec = importlib.util.spec_from_file_location("lmg_target_law", path)  # by its path: the package needs Isaac
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


L = _law()


class TargetWalk:
    def __init__(self, odometry: dict, dt: float, cases, seed: int, points: int = 12, gain: float = 1.0, slowest: float = 1.0, lowpass_s: float = 0.0):
        """points: the longest route's. gain, slowest, lowpass_s: for a policy trained on velocity commands; lowpass_s > 0
        replaces the law's limits on the command's change by its own training's low-pass."""
        self.o, self.dt, self.cases, self.K = odometry, dt, np.atleast_1d(np.asarray(cases, int)), points
        self.gain, self.slowest, self.alpha = gain, slowest, 1.0 - math.exp(-dt / lowpass_s) if lowpass_s > 0 else None
        self.n = n = len(self.cases)
        self.rng = [np.random.default_rng([seed, int(c), 78]) for c in self.cases]
        draw = lambda r: np.array([g.integers(r[0], r[1] + 1) for g in self.rng])  # noqa: E731
        self.every, self.delay = draw(odometry["every"]), draw(odometry["delay_steps"])
        self.due = draw((0, 1000)) % self.every
        self.offset = self._normal() * odometry["offset"]
        z = lambda *s: np.zeros((n, *s))  # noqa: E731
        self.past, self.read, self.at_yaw = None, z(3), z()
        self.points, self.end, self.count, self.at = z(points, 2), z(), np.ones(n, int), np.zeros(n, int)
        self.limits, self.next, self.clock, self.age = np.tile([0.5, 1.0], (n, 1)), z(), z(), z()
        self.on, self.command, self.way, self.shift = np.zeros((n, 2), bool), z(3), z(3), z(3)
        self.asked, self.arrived, self.restarts = None, np.zeros(n, bool), np.zeros(n, int)

    def _normal(self):
        return np.stack([g.standard_normal(3) for g in self.rng])

    @property
    def walking(self):
        return np.linalg.norm(self.command, axis=1) >= ZERO

    def seen(self):
        return L.inputs(self.way, self.limits)

    def _here(self, pose):
        """The stance frame as the robot knows it: the last reading's place, the heading turned on by the IMU since."""
        return np.concatenate([self.read[:, :2], (self.read[:, 2] + L.wrap(pose[:, 2] - self.at_yaw))[:, None]], 1)

    def _reading(self, pose):
        o, first = self.o, self.past is None
        if first:
            self.past = np.repeat(pose[:, None], o["delay_steps"][1] + 1, 1)
        else:
            self.past = np.concatenate([pose[:, None], self.past[:, :-1]], 1)
            stay = math.exp(-self.dt / o["offset_s"])
            self.offset = stay * self.offset + math.sqrt(1.0 - stay**2) * self._normal() * o["offset"]
        late, due, noise = self.past[np.arange(self.n), self.delay], (self.due <= 0) | first, self._normal() * o["noise"]
        self.read = np.where(due[:, None], late + self.offset + noise, self.read)
        self.at_yaw = np.where(due, late[:, 2], self.at_yaw)
        self.due = np.where(self.due <= 0, self.every - 1, self.due - 1)

    def give(self, pose, points, end, count, limits, next_m=0.45, clock=0.0, who=None):
        """New targets for the robots in `who` (N, bool; None: all), in the stance frame of the moment: points (N, K, 2), the
        heading at the last (N,), how many points (N,). next_m: the next point is given this near the last one; clock > 0: one
        every clock seconds instead. pose: the true one, for `asked`: the end point (N, 3) as whoever asked it meant it."""
        pose = np.asarray(pose, float)
        if self.past is None:
            self._reading(pose)
        who, here = np.ones(self.n, bool) if who is None else who, self._here(pose)
        k = lambda x: np.broadcast_to(np.asarray(x, float), (self.n,))  # noqa: E731
        points, count, end = np.asarray(points, float), np.asarray(count, int), k(end)
        full = np.concatenate([points, np.repeat(points[:, -1:], self.K - points.shape[1], 1)], 1)
        full = np.where((np.arange(self.K) < count[:, None])[..., None], full, full[np.arange(self.n), count - 1][:, None])
        put = lambda f: np.stack([L.place(f, np.concatenate([full[:, i], end[:, None]], 1)) for i in range(self.K)], 1)  # noqa: E731
        floor, meant = put(here), put(pose)[np.arange(self.n), count - 1]
        self.asked = np.where(who[:, None], meant, pose if self.asked is None else self.asked)
        new = {"points": floor[..., :2], "end": floor[:, 0, 2], "count": count, "at": 0, "limits": np.asarray(limits, float), "next": k(next_m), "clock": k(clock),
               "age": 0.0, "shift": self.offset, "on": True, "arrived": False, "restarts": 0}
        for name, x in new.items():
            old = getattr(self, name)
            setattr(self, name, np.where(who.reshape((-1,) + (1,) * (old.ndim - 1)), x, old))

    def step(self, pose):
        pose = np.asarray(pose, float)
        self._reading(pose)
        here, rows = self._here(pose), np.arange(self.n)
        near = np.linalg.norm(self.points[rows, self.at] - here[:, :2], axis=1) < self.next
        timed = np.minimum((self.age / np.maximum(self.clock, 1e-9)).astype(int) + 1, self.count - 1) if (self.clock > 0).any() else self.at
        self.at = np.where(self.clock > 0, np.maximum(self.at, timed), self.at + (near & (self.at < self.count - 1)))
        legs = np.diff(self.points, axis=1)
        left = (np.linalg.norm(legs, axis=2) * (np.arange(self.K - 1) >= self.at[:, None])).sum(1)
        leg = legs[rows, np.minimum(self.at, self.K - 2)]
        yaw = np.where(self.at >= self.count - 1, self.end, np.arctan2(leg[:, 1], leg[:, 0]))
        target = np.concatenate([self.points[rows, self.at], yaw[:, None]], 1)
        self.way = L.way(here, target)
        want, on = L.wanted(self.way, left, self.on, self.limits, gain=self.gain, slowest=self.slowest)
        now = ~on.any(1)
        self.restarts = self.restarts + (self.arrived & ~now)
        self.on, self.arrived, self.age = on, now, self.age + self.dt
        self.command = L.follow(self.command, want, self.dt) if self.alpha is None else self.command + self.alpha * (want - self.command)
        self.target = target - self.shift  # where the odometry put it, on the true floor
