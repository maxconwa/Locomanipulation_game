"""A synthetic dataset in the exact on-disk format of wm/schema.py (schema.json + chunk_<i>.pt), so the replay buffer, the
world model and the fit are testable without Isaac.

The system is small but has every kind the real state has: float groups (position, velocity, angular velocity, a clamped
integral, the last action, the command), a quaternion (wxyz) integrated from the angular velocity, a wrapping angle
(always spinning, so it wraps every ~1.5 s), a bool latch (sets once, holds), int counters (command age reset by an exo
resample, episode step). Per-term rewards (one rare and large, the November pitfall), termination terms, the e-stop
trip's first step, time-outs from xi, exo command resamples, xi constant per episode, noise-free observations after the
step, and extra chunk keys (fake actor LSTM states and the clipped action) to exercise the generic carry-through.

With process_noise = 0 the step is deterministic: every state group, reward term and observation is an exact function
of (s, a, xi, exo), so a one-step fit should reach near-zero error on all of them.
"""

from __future__ import annotations

import math
import os

import torch

from .schema import Group, Schema

DT = 0.02
ACTION_DIMS = {"legs": 4, "arms": 3}
STATE = [("phys/pos", 3, "float"), ("phys/vel", 3, "float"), ("phys/quat", 4, "quat"), ("phys/omega", 3, "float"),
         ("phys/yaw", 1, "angle"), ("ctrl/integral", 3, "float"), ("ctrl/freeze", 1, "bool"), ("cmd/value", 3, "float"),
         ("cmd/age", 1, "int"), ("ep/step", 1, "int"), ("buf/last_action", 7, "float")]
XI = [("dr/friction", 1, "float"), ("dr/mass", 1, "float"), ("lambda/legs", 1, "float"), ("lambda/arms", 1, "float"),
      ("ep/max_steps", 1, "float")]
EXO = [("cmd/new_value", 3, "float"), ("cmd/resampled", 1, "bool")]
REWARDS = {"legs/track_vel": 2.0, "legs/action_rate": -0.1, "legs/fall": -200.0, "arms/upright": 1.0,
           "arms/freeze": -1.0, "arms/age": 0.01}
DONES = ["legs/fall", "golem_trip_new_arms", "time_out"]


def _groups(spec) -> list[Group]:
    out, start = [], 0
    for name, size, kind in spec:
        out.append(Group(name, start, size, kind, source="synthetic"))
        start += size
    return out


def make_schema() -> Schema:
    """The synthetic system's schema."""
    return Schema(state_groups=_groups(STATE), xi_groups=_groups(XI), exo_groups=_groups(EXO),
                  action_dims=dict(ACTION_DIMS), reward_terms=list(REWARDS), reward_weights=dict(REWARDS),
                  share_terms={"legs": ["legs/track_vel"], "arms": ["arms/upright"]}, done_terms=list(DONES),
                  obs_groups={"legs": [0, 19], "arms": [19, 9], "critic": [28, 30]}, step_dt=DT,
                  termination_penalty=-200.0, golem_estop_penalty=-1.0,
                  meta={"synthetic": True, "quat": "wxyz",  # a resample's new command IS the next cmd/value
                        "exo_overwrites": [dict(exo="cmd/new_value", state="cmd/value", flag="cmd/resampled")]})


def _quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _quat_exp(v):
    half = v.norm(dim=-1, keepdim=True) / 2
    return torch.cat([torch.cos(half), v * 0.5 * torch.sinc(half / math.pi)], -1)


def _split(x, spec):
    return dict(zip([n for n, _, _ in spec], x.split([s for _, s, _ in spec], -1)))


class SyntheticEnv:
    """N envs of the synthetic system, stepped in torch."""

    def __init__(self, n_envs: int, seed: int = 0, process_noise: float = 0.0, device: str = "cpu"):
        self.n, self.noise, self.dev = n_envs, process_noise, device
        self.g = torch.Generator(device).manual_seed(seed)
        w = torch.Generator().manual_seed(1234)  # the system's fixed parameters, the same for every dataset
        self.A = (torch.randn(3, 7, generator=w) * 0.8).to(device)
        self.C = (torch.randn(3, 7, generator=w) * 0.8).to(device)
        self.s = torch.zeros(n_envs, sum(s for _, s, _ in STATE), device=device)
        self.xi = torch.zeros(n_envs, sum(s for _, s, _ in XI), device=device)
        self.act = torch.zeros(n_envs, 7, device=device)
        self.h = torch.zeros(n_envs, 8, device=device)
        self.reset(torch.ones(n_envs, dtype=torch.bool, device=device))

    def _u(self, n, d, lo, hi):
        return lo + (hi - lo) * torch.rand(n, d, generator=self.g, device=self.dev)

    def reset(self, mask):
        """New xi and initial state for the masked envs."""
        n = int(mask.sum())
        if n == 0:
            return
        xi = torch.cat([self._u(n, 1, 0.5, 1.5), self._u(n, 1, 0.8, 1.2), self._u(n, 2, 0, 1),
                        torch.randint(150, 400, (n, 1), generator=self.g, device=self.dev).float()], -1)
        q = _quat_exp(self._u(n, 3, -0.3, 0.3))
        s = torch.cat([self._u(n, 3, -0.3, 0.3), torch.zeros(n, 3, device=self.dev), q,
                       torch.zeros(n, 3, device=self.dev), self._u(n, 1, -math.pi, math.pi),
                       torch.zeros(n, 4, device=self.dev), self._u(n, 3, -1, 1), torch.zeros(n, 9, device=self.dev)], -1)
        self.xi[mask], self.s[mask] = xi, s
        self.act[mask], self.h[mask] = 0.0, 0.0

    @staticmethod
    def dynamics(s, a, xi, exo, A, C, noise=None):
        """The deterministic step: (s, a, xi, exo) -> (s_next, r (K,), d_terms without time_out, o)."""
        S, X, E = _split(s, STATE), _split(xi, XI), _split(exo, EXO)
        flag = E["cmd/resampled"] > 0.5
        cmd = torch.where(flag, E["cmd/new_value"], S["cmd/value"])
        age = torch.where(flag, torch.zeros_like(S["cmd/age"]), S["cmd/age"] + 1)
        fr, mass = X["dr/friction"], X["dr/mass"]
        force = torch.tanh(a @ A.T + 0.5 * S["phys/vel"])
        vel = S["phys/vel"] + DT * (2 * force / mass - fr * S["phys/vel"] - S["phys/pos"] + (cmd - S["phys/vel"])
                                    + 0.3 * S["ctrl/integral"])
        if noise is not None:
            vel = vel + noise
        pos = S["phys/pos"] + DT * vel
        omega = S["phys/omega"] + DT * (3 * torch.tanh(a @ C.T) - (0.5 + fr) * S["phys/omega"])
        quat = _quat_mul(S["phys/quat"], _quat_exp(DT * omega))
        quat = quat / quat.norm(dim=-1, keepdim=True)
        yaw = torch.remainder(S["phys/yaw"] + DT * (4 + 2 * omega[:, 2:3]) + math.pi, 2 * math.pi) - math.pi
        integral = (S["ctrl/integral"] + DT * (cmd - vel)).clamp(-0.5, 0.5)
        trip = (pos.abs().sum(-1, keepdim=True) > 1.1).float()
        freeze = torch.maximum(S["ctrl/freeze"], trip)
        trip_new = freeze - S["ctrl/freeze"]
        fall = (pos[:, 2:3].abs() > 0.75).float()
        s_next = torch.cat([pos, vel, quat, omega, yaw, integral, freeze, cmd, age, S["ep/step"] + 1, a], -1)
        r = torch.cat([2.0 * torch.exp(-((vel - cmd) ** 2).sum(-1, keepdim=True) / 0.25),
                       -0.1 * ((a - S["buf/last_action"]) ** 2).sum(-1, keepdim=True), -200.0 * fall,
                       quat[:, :1] ** 2, -1.0 * freeze, 0.01 * age.clamp(max=50)], -1)
        qw, qv = quat[:, :1], quat[:, 1:]
        grav = torch.tensor([0.0, 0.0, -1.0], device=s.device).expand_as(qv)  # gravity in the body frame (q^-1 g q)
        t = 2 * torch.cross(-qv, grav, dim=-1)
        pg = grav + qw * t + torch.cross(-qv, t, dim=-1)
        o_legs = torch.cat([vel, omega, pg, cmd, a], -1)
        o_arms = torch.cat([pos, integral, torch.sin(yaw), torch.cos(yaw), freeze], -1)
        o = torch.cat([o_legs, o_arms, o_legs, o_arms, fr, mass], -1)
        return s_next, r, torch.cat([fall, trip_new], -1), o

    def step(self):
        """One step under a smooth random policy; returns the record dict of wm/schema.py (+ extra keys)."""
        n = self.n
        self.act = 0.85 * self.act + 0.5 * torch.randn(n, 7, generator=self.g, device=self.dev)
        a = self.act.clone()
        flag = (torch.rand(n, 1, generator=self.g, device=self.dev) < 0.01).float()
        exo = torch.cat([self._u(n, 3, -1, 1) * flag, flag], -1)
        noise = self.noise * torch.randn(n, 3, generator=self.g, device=self.dev) if self.noise > 0 else None
        rec = {"s": self.s.clone(), "a": a, "xi": self.xi.clone(), "exo": exo, "h_legs": self.h.clone(),
               "a_applied": a.clamp(-1, 1)}
        s_next, r, d, o = self.dynamics(self.s, a, self.xi, exo, self.A, self.C, noise)
        time_out = (s_next[:, 22:23] >= self.xi[:, 4:5]).float()  # ep/step >= ep/max_steps
        rec.update(r=r, d=torch.cat([d, time_out], -1), o=o)
        reset = (d[:, 0] > 0) | (time_out[:, 0] > 0)
        rec["reset"] = reset
        self.h = torch.tanh(0.9 * self.h + 0.1 * torch.cat([a, o[:, :1]], -1))
        self.s = s_next
        self.reset(reset)
        return rec


def generate(out_dir: str, n_envs: int = 256, steps: int = 2000, chunk_len: int = 500, seed: int = 0,
             process_noise: float = 0.0, warmup: int = 200) -> Schema:
    """Write schema.json and chunk_<i>.pt (T, N, D) to out_dir; returns the schema."""
    os.makedirs(out_dir, exist_ok=True)
    schema = make_schema()
    with open(os.path.join(out_dir, "schema.json"), "w") as f:
        f.write(schema.to_json())
    env = SyntheticEnv(n_envs, seed, process_noise)
    for _ in range(warmup):  # desynchronise episodes
        env.step()
    for i in range(0, steps, chunk_len):
        recs = [env.step() for _ in range(min(chunk_len, steps - i))]
        torch.save({k: torch.stack([r[k] for r in recs]) for k in recs[0]}, os.path.join(out_dir, f"chunk_{i // chunk_len}.pt"))
    return schema


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out_dir")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    generate(a.out_dir, a.envs, a.steps, seed=a.seed, process_noise=a.noise)
