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


def _law(name="target_law"):
    path = Path(__file__).resolve().parents[2] / f"source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/mdp/{name}.py"
    spec = importlib.util.spec_from_file_location(f"lmg_{name}", path)  # by its path: the package needs Isaac
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


L, C = _law(), _law("target_carry")


# NOT READY, off by default: with these values it also stops good moves of real policies (24 Dec 2026: 61 of 162).
# When to give a target up and stand (step(); None: never). lost_* and window_*: a reading that can't be true, LMG 4090's rule
# (short_moves.FAULTS). apart_*: the reading's way differs from the way asked for by more than this, plus this share of the
# metres asked. way_*, time_*: more metres asked or more seconds gone than the plan, times the share, plus this.
GUARD = dict(lost_s=0.3, lost_speed=1.5, lost_step=0.05, window_s=0.5, window_speed=1.0, apart_m=0.12, apart_share=0.5, way_share=1.5, way_m=0.2, time_share=1.5, time_s=5.0)


class TargetWalk:
    def __init__(self, odometry: dict, dt: float, cases, seed: int, points: int = 12, gain: float = 1.0, slowest: float = 1.0, lowpass_s: float = 0.0,
                 near: tuple | None = None, settle_s: float = 0.0, tries: float = math.inf, turns: float | None = None, aim: tuple = (0.0, 0.0), learn: float = 0.0, guard: dict | None = None, carry: dict | None = None, final: float = math.inf, reopen: tuple | None = None):
        """points: the longest route's. gain, slowest, lowpass_s: for a policy trained on velocity commands; lowpass_s > 0
        replaces the law's limits on the command's change by its own training's low-pass. near: the law's other distances for
        "arrived". settle_s: once arrived it stands this long before it looks again (a robot coasts past the target). tries: how often it corrects after arriving,
        then it stands. turns: a budget of its own for corrections of the heading alone (None: they count as tries). aim: m forward and left, in the target's frame: where the last point is put instead, for a policy that
        always comes to stand beside where it stops walking (BEST: 2.7 forward, 2.9 cm right). learn: m, at most this far from the target the aim
        may go: a correction aims beside by the error the robot was seen to stand with, for a carry nobody measured; the next
        target starts from `aim` again. Needs settle_s, longer than the carry lasts. guard: GUARD. carry: C.CARRY, the hidden force after a stop:
        whoever runs the simulator puts `force` (N, 2; forward and left, a share of the robot's weight) on the pelvis. Its numbers come from seed and case too.
        final: s, arrived this long without a break the move is over: it stands until the next target, wherever it drifts to.
        reopen: m, rad, s: unless the reading is further off than this for this long: then it walks again, with fresh tries."""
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
        self.turns, self.turn_restarts = turns, np.zeros(n, int)
        self.near, self.settle, self.tries, self.quiet = near, settle_s, tries, np.zeros(n)
        if learn and settle_s <= 0:
            raise ValueError("learn needs settle_s: the error counts once the robot stands")
        self.aim, self.learn = np.array([*aim, 0.0]), learn
        self.beside, self.seen_off = np.tile(self.aim, (n, 1)), np.zeros((n, max(1, round(0.5 / dt)), 2))
        self.carry, self.force, self.want, self.final = carry, z(2), z(3), final
        self.reopen, self.off, self.used = reopen, z(), np.zeros(n, int)  # used: the tries (place and heading) spent before it was opened again
        if carry:
            self.carry_rng = [np.random.default_rng([seed, int(c), 79]) for c in self.cases]
            u, normal = np.array([[g.random(), g.standard_normal()] for g in self.carry_rng]).T
            self.around, self.pushed = C.episode(carry, u, normal), C.none(n)
        self.guard, self.lost, self.stopped, self.why = guard, np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, int)
        self.bias, self.ref, self.read_age, self.ref_age = z(2), z(2), z(), z()
        self.gone, self.turned, self.moved, self.began, self.plan = z(), z(), z(2), z(2), z(3)  # asked since the target was given: m, rad, m on the floor; the reading then; planned m, rad, s
        self.fault = {"kind": np.zeros(n, int), "at": np.full(n, np.inf), "push": z(2)}  # bad_reading()
        self.asked, self.arrived, self.restarts = None, np.zeros(n, bool), np.zeros(n, int)
        self.without = np.zeros(n, bool)  # no target: lose()
        self.zeros = False  # its inputs then: target_law.nothing, for a policy whose export says target.law.none: zeros

    def lose(self, who=None):
        """The target is taken away, as GOLEM's walk_target.py does after a lost reading or when the robot strays: a way of 0, no speed
        (the command runs down), the limits as they were, until the next give()."""
        self.without = self.without | (np.ones(self.n, bool) if who is None else who)

    def bad_reading(self, kind, at, push):
        """For a test: the reading fails `at` seconds after the last target was given. kind: 0 not at all, 1 no more readings,
        2 a jump by push (N, 2; m), 3 it runs away at push (m/s)."""
        self.fault = {"kind": np.asarray(kind, int), "at": np.asarray(at, float), "push": np.asarray(push, float)}

    def _normal(self):
        return np.stack([g.standard_normal(3) for g in self.rng])

    @property
    def walking(self):
        return np.linalg.norm(self.command, axis=1) >= ZERO

    def seen(self):
        seen = L.inputs(self.way, self.limits)
        return np.where(self.without[:, None], L.nothing(self.n), seen) if self.zeros else seen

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
        f, on, dt = self.fault, self.age >= self.fault["at"], self.dt
        self.bias = self.bias + f["push"] * (((f["kind"] == 2) & on & (self.age < f["at"] + dt)) + dt * ((f["kind"] == 3) & on))[:, None]
        arrives = due & ~((f["kind"] == 1) & on)
        fresh = late + self.offset + noise
        fresh[:, :2] += self.bias
        if self.guard and not first:  # LMG 4090's rule for noticing: no reading for long, a leap, or too fast over half a second
            g, to = self.guard, lambda x: np.linalg.norm(fresh[:, :2] - x[:, :2], axis=1)
            self.read_age, self.ref_age = self.read_age + dt, self.ref_age + dt
            leap = arrives & (to(self.read) > g["lost_speed"] * self.read_age + g["lost_step"])
            away = arrives & (to(self.ref) > g["window_speed"] * self.ref_age + g["lost_step"])
            self.lost = self.lost | (~arrives & (self.read_age > g["lost_s"] + 0.5 * dt)) | leap | away
            new = arrives & (self.ref_age >= g["window_s"] + 0.5 * dt)
            self.ref, self.ref_age = np.where(new[:, None], fresh[:, :2], self.ref), np.where(new, 0.0, self.ref_age)
            self.read_age = np.where(arrives, 0.0, self.read_age)
        elif first:
            self.ref = fresh[:, :2]
        self.read = np.where(arrives[:, None], fresh, self.read)
        self.at_yaw = np.where(arrives, late[:, 2], self.at_yaw)
        self.due = np.where(self.due <= 0, self.every - 1, self.due - 1)

    def give(self, pose, points, end, count, limits, next_m=0.45, clock=0.0, who=None):
        """New targets for the robots in `who` (N, bool; None: all), in the stance frame of the moment: points (N, K, 2), the
        heading at the last (N,), how many points (N,). next_m: the next point is given this near the last one; clock > 0: one
        every clock seconds instead. pose: the true one, for `asked`: the end point (N, 3) as whoever asked it meant it."""
        pose = np.asarray(pose, float)
        if self.past is None:
            self._reading(pose)
        least = L.least(self.slowest)
        if (np.asarray(limits, float) < np.array(least) - 1e-9).any():
            raise ValueError(f"a speed limit under the law's slowest speeds, {least[0]:.2f} m/s and {least[1]:.2f} rad/s: it would not be kept")
        who, here = np.ones(self.n, bool) if who is None else who, self._here(pose)
        k = lambda x: np.broadcast_to(np.asarray(x, float), (self.n,))  # noqa: E731
        points, count, end = np.asarray(points, float), np.asarray(count, int), k(end)
        full = np.concatenate([points, np.repeat(points[:, -1:], self.K - points.shape[1], 1)], 1)
        full = np.where((np.arange(self.K) < count[:, None])[..., None], full, full[np.arange(self.n), count - 1][:, None])
        put = lambda f: np.stack([L.place(f, np.concatenate([full[:, i], end[:, None]], 1)) for i in range(self.K)], 1)  # noqa: E731
        floor, meant = put(here), put(pose)[np.arange(self.n), count - 1]
        self.asked = np.where(who[:, None], meant, pose if self.asked is None else self.asked)
        new = {"points": floor[..., :2], "end": floor[:, 0, 2], "count": count, "at": 0, "limits": np.asarray(limits, float), "next": k(next_m), "clock": k(clock),
               "age": 0.0, "shift": self.offset, "on": True, "arrived": False, "restarts": 0, "turn_restarts": 0, "beside": self.aim}
        way = np.concatenate([np.linalg.norm(full[:, :1], axis=2), np.linalg.norm(np.diff(full, axis=1), axis=2)], 1).sum(1)
        new |= {"gone": 0.0, "turned": 0.0, "moved": 0.0, "began": here[:, :2], "without": False, "lost": False, "stopped": False, "why": 0,
                "plan": np.stack([way, np.abs(L.wrap(end)) + np.where(way > 1.0, 2 * np.pi, 0.0),
                                  np.maximum(L.nominal(np.concatenate([full[:, 0], end[:, None]], 1), np.asarray(limits, float), way - np.linalg.norm(full[:, 0], axis=1)), self.clock * count)], 1)}
        if self.final < math.inf:
            new |= {"quiet": 0.0, "off": 0.0, "used": 0}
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
        goal = np.where((self.at >= self.count - 1)[:, None], L.place(target, self.beside), target)
        if self.learn:  # standing, it is the target that counts, not the place it aimed at
            off = L.way(target, here)[:, :2]  # where it is, in the target's frame
            self.seen_off = np.concatenate([off[:, None], self.seen_off[:, :-1]], 1)
            goal = np.where(self.arrived[:, None], target, goal)
        self.way = L.way(here, goal)
        want, on = L.wanted(self.way, left, self.on, self.limits, gain=self.gain, slowest=self.slowest, near=self.near)
        over, again = self.arrived & (self.quiet >= self.final - 1e-9), np.zeros(self.n, bool)
        if self.reopen:
            true = L.way(here, target)
            away = over & ((np.linalg.norm(true[:, :2], axis=1) > self.reopen[0]) | (np.abs(true[:, 2]) > self.reopen[1]))
            self.off = np.where(away, self.off + self.dt, 0.0)
            again = self.off >= self.reopen[2] - 1e-9
            over, self.off = over & ~again, np.where(again, 0.0, self.off)
            self.used = np.where(again, self.restarts + 1, self.used)
        rest = over | (self.arrived & ~again & ((self.quiet < self.settle) | (self.restarts - self.used >= self.tries)))
        if self.turns is None:
            still = np.stack([rest, rest], 1)
        else:  # place and heading each with a budget of its own
            still = np.stack([rest, over | self.arrived & ((self.quiet < self.settle) | (self.turn_restarts >= self.turns))], 1)
        want, on = np.where(still[:, [0, 0, 1]], 0.0, want), on & ~still
        if self.without.any():
            gone = self.without[:, None]
            self.way, want, on = np.where(gone, 0.0, self.way), np.where(gone, 0.0, want), on & ~gone
        if self.guard:  # one stop for the rest of this target: it stands until the next is given
            g = self.guard
            off = np.linalg.norm(here[:, :2] - self.began - self.moved, axis=1)  # the reading's way against the way asked for
            why = np.select([self.lost, off > g["apart_m"] + g["apart_share"] * self.gone, self.gone > g["way_share"] * self.plan[:, 0] + g["way_m"],
                             self.age > g["time_share"] * self.plan[:, 2] + g["time_s"]], [1, 2, 3, 4], 0)
            self.why = np.where(self.stopped, self.why, why)
            self.stopped = self.stopped | (why > 0)
            want, on = np.where(self.stopped[:, None], 0.0, want), on & ~self.stopped[:, None]
        if self.carry:
            stop = (want == 0).all(1) & (self.want != 0).any(1)
            u, normal = np.stack([g.random(4) for g in self.carry_rng]), np.array([g.standard_normal() for g in self.carry_rng])
            self.pushed = C.step(self.carry, self.pushed, stop, self.around, u, normal, self.dt)
            self.force = C.force(self.pushed)
        self.want = want
        now = ~on.any(1) & ~self.stopped
        again = self.arrived & ~now
        if self.learn:
            beside = self.beside[:, :2] - self.seen_off.mean(1)
            beside = beside * np.minimum(1.0, self.learn / np.maximum(np.linalg.norm(beside, axis=1), 1e-9))[:, None]
            self.beside = np.where((again & on[:, 0])[:, None], np.c_[beside, np.zeros(self.n)], self.beside)
        only_turn = again & ~on[:, 0] & (self.turns is not None)
        self.restarts, self.turn_restarts = self.restarts + (again & ~only_turn), self.turn_restarts + only_turn
        self.quiet = np.where(now, self.quiet + self.dt, 0.0)
        self.on, self.arrived, self.age = on, now, self.age + self.dt
        self.command = L.follow(self.command, want, self.dt) if self.alpha is None else self.command + self.alpha * (want - self.command)
        c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
        v = self.command * self.dt
        self.gone, self.turned = self.gone + np.linalg.norm(v[:, :2], axis=1), self.turned + np.abs(v[:, 2])
        self.moved = self.moved + np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], 1)
        self.target = target - self.shift  # where the odometry put it, on the true floor
