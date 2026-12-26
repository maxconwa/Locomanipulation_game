"""The H1-2's leg drives as series-elastic actuators: the real robot's 20 Hz hip-roll resonance.

On the robot a hip roll follows its target about 0.05 at 10 Hz, 0.10-0.13 at 20 Hz (phase about -90 deg) and 0.03-0.08 at
30 Hz while walking (sport mode, FastEnv60k and Coop bags alike; ~/bags/coop150k_2026-11-24/analysis/drive20/). A rigid
joint under the same PD follows 20 Hz targets 5-20x less, so a policy that rings on the robot through the 12 ms
velocity lag (Coop150k) stays quiet in the sim. Here each modelled joint has a rotor (inertia J) on which the motor's PD
acts, coupled to the link by a gear spring k and damper c; the encoder reads the rotor:

    J th'' = tau_pd - k (th - q) - c (th' - q'),     tau_pd = clip(kp (target - th - enc) - kd th', +-effort)
    the link gets  k (th - q) + c (th' - q'),        the robot reports th, th' (through its velocity low-pass), tau_pd

The rotor is integrated with SUBSTEPS semi-implicit Euler steps per physics step with the link's state held, and the
link sees the mean spring torque over the step (the spring never enters MuJoCo's own integrator). The torque clamp is
on the motor's PD, as on the robot, never on the spring. With the drive the joint targets also reach the motors
delay_ms late (drive20.json: 4 ms). GOLEM's sim draws 4 to 16 ms per reset since 2026-12-18, and 4 ms more for the arms.

GOLEM's RoboCasa sim models the robot this way by default (golem_robocasa/h12_drive.py, the same J, k, c); MarlMujoco
takes it with drive=load_params(physics) (the evals' --drive on).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

PARAMS = Path(__file__).with_name("drive20.json")
SUBSTEPS = 10


def load_params(physics: str, path: Path = PARAMS) -> dict:
    """The fitted drive for a plant ("robocasa" or "isaac"): {"joints": [patterns], "J", "k", "c", "delay_ms", ...}."""
    return json.loads(Path(path).read_text())[physics]


class SeriesDrive:
    """The rotors of the joints idx (indices into the sim's joint order)."""

    def __init__(self, names: list[str], params: dict):
        pats = params["joints"]
        self.idx = np.array([i for i, n in enumerate(names) if any(re.fullmatch(p, n) for p in pats)], dtype=int)
        n = len(self.idx)
        self.J = np.full(n, float(params["J"]))
        self.k = np.full(n, float(params["k"]))
        self.c = np.full(n, float(params["c"]))
        self.th = np.zeros(n)
        self.thd = np.zeros(n)
        self.tau_pd = np.zeros(n)

    def reset(self, q: np.ndarray, qd: np.ndarray):
        """The rotors where the links are (q, qd over all joints), the spring unloaded."""
        self.th, self.thd = q[self.idx].astype(float).copy(), qd[self.idx].astype(float).copy()
        self.tau_pd = np.zeros(len(self.idx))

    def step(self, target, q, qd, kp, kd, effort, enc, dt: float) -> np.ndarray:
        """One physics step of dt with the link (q, qd), the target and the gains held, all over every joint; returns
        the mean spring torque on the modelled links (in idx's order)."""
        i = self.idx
        t, ql, qdl, kp, kd, eff, en = target[i], q[i], qd[i], kp[i], kd[i], effort[i], enc[i]
        h = dt / SUBSTEPS
        spring = np.zeros(len(i))
        for _ in range(SUBSTEPS):
            self.tau_pd = np.clip(kp * (t - self.th - en) - kd * self.thd, -eff, eff)
            s = self.k * (self.th - ql) + self.c * (self.thd - qdl)
            self.thd = self.thd + h * (self.tau_pd - s) / self.J
            self.th = self.th + h * self.thd
            spring += s
        return spring / SUBSTEPS
