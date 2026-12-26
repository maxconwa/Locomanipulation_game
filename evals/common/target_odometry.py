"""The legs' input `target_odometry` of a run trained with the JAX port's short moves, variant 3 (locomanipulation_mjx/
short_moves.py): the way to where the current move should end (x, y, yaw in the pelvis's horizontal frame), as an odometry
would report it: late, at its own rate, with noise and a slow offset. The same model as training's
(velocity.VelocityCommand._odometry), for the tests in MuJoCo and in Isaac. Numpy, for N robots."""

from __future__ import annotations

import math

import numpy as np


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def ahead(pose, moved):
    """pose (N, 3: x, y, yaw) after `moved` (N, 3) in its own frame."""
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    return pose + np.stack([c * moved[:, 0] - s * moved[:, 1], s * moved[:, 0] + c * moved[:, 1], moved[:, 2]], 1)


def to_target(pose, target, cap):
    d, c, s = target[:, :2] - pose[:, :2], np.cos(pose[:, 2]), np.sin(pose[:, 2])
    d = d * np.minimum(cap["pos_cap"] / np.maximum(np.linalg.norm(d, axis=1), 1e-9), 1.0)[:, None]
    yaw = np.clip(wrap(target[:, 2] - pose[:, 2]), -cap["yaw_cap"], cap["yaw_cap"])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], yaw], 1)


class TargetOdometry:
    """tracked: (N,) the robots whose moves keep their target through the stop, as after /skill/step. For the others a target
    applies only while they stand, from where they were when the command ended. blind: the input stays 0.
    cases: (N,) each robot's case number. A robot's delay, errors and the steps its reading comes on follow from the seed and its
    case alone, so a case has the same ones in both simulators, whoever else is in the batch."""

    def __init__(self, short_moves: dict, cases, dt: float, seed: int, tracked, blind: bool = False):
        self.c, self.cap, self.dt, self.seed = short_moves["odometry"], short_moves["distance"], dt, seed
        self.cases = np.atleast_1d(np.asarray(cases, int))
        self.n = n = len(self.cases)
        self.tracked, self.blind = np.broadcast_to(np.asarray(tracked, bool), (n,)), blind
        self.reset()

    def reset(self):
        self.rngs, self.k = [np.random.default_rng([self.seed, int(i), 77]) for i in self.cases], 0
        lo, hi = self.c["delay_steps"]
        self.delay = np.array([r.integers(lo, hi + 1) for r in self.rngs])
        self.offset = self._normal() * self.c["offset"]
        self.past = self.read = self.target = self.asked = None
        self.out = np.zeros((self.n, 3))

    def _normal(self):
        return np.stack([r.standard_normal(3) for r in self.rngs])

    def step(self, pose, command, asked):
        """After a policy step's physics. pose (N, 3): the pelvis's true x, y, yaw; command (N, 3): low-passed, as the policy
        sees it; asked (N, 3): the one before the low-pass. -> (N, 3)."""
        pose, command, asked = (np.asarray(x, float) for x in (pose, command, asked))
        c = self.c
        first = self.past is None
        if first:
            self.past = np.repeat(pose[:, None], c["delay_steps"][1] + 1, 1)
            self.read = pose.copy()
            fresh = np.ones(self.n, bool)
        else:
            self.past = np.concatenate([pose[:, None], self.past[:, :-1]], 1)
            stay = math.exp(-self.dt / c["offset_s"])
            self.offset = stay * self.offset + math.sqrt(1.0 - stay**2) * self._normal() * c["offset"]
            was, now = np.any(self.asked != 0, 1), np.any(asked != 0, 1)
            fresh = np.any(self.asked != asked, 1) & ~(self.tracked & was & ~now)  # the stop after a tracked move keeps its target
        due = first | ((self.cases + self.k) % c["every"] == 0)
        late = self.past[np.arange(self.n), self.delay]
        noise = self._normal() * c["noise"]
        self.read = np.where(np.reshape(due, (-1, 1)), late + self.offset + noise, self.read)
        self.target = ahead(self.read if first else np.where(fresh[:, None], self.read, self.target), self.dt * command)
        self.asked, self.k = asked.copy(), self.k + 1
        on = self.tracked | ~np.any(asked != 0, 1)
        self.out = to_target(self.read, self.target, self.cap) * on[:, None] * (not self.blind)
        return self.out
