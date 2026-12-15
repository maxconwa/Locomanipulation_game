"""Imagined rollouts through the world model for the actors' analytic-gradient update (SuperMimic sec. 3.3, the design's
phase 4), and the critics' targets.

A rollout starts from replay states s with their xi and the actors' LSTM states (zeros, or burnt in over the replay
window's prefix with the recorded observations), and steps H times:

    a_i      = actor_i(o_i, rnn_i) (the mean plus its std x a standard-normal sample: reparameterised)
    s', r, done logits, o' = WM.step(s, a, xi, exo)        (exo 0: the draws are held over the horizon)
    reward_i = compose(r, p(done), lambda, ramp) with the straight-through floor (compose.floor0)
    alive   *= 1 - p(terminated)                           (soft survival, SuperMimic's c_t)

p(terminated) is the larger of the learned fell head and a hard check on the predicted pelvis (|roll| > max_roll,
|pitch| > max_pitch, height < min_height; MarlTerminationsCfg.fell), straight-through, so the policy cannot exploit a
wrong fell logit. Agent i's objective is the discounted, survival-weighted reward sum plus gamma^H alive_H times its
value of the last state, V_own_i + lambda_i V_track_j (the reward share's critic heads); gradients flow through the
world model (its weights frozen) into both actors. Per-step torch.utils.checkpoint and rollout chunks bound the
memory.
"""

from __future__ import annotations

import dataclasses
import math

import torch
from torch.utils.checkpoint import checkpoint

from .compose import Composer
from .model import WorldModel


class ObsNoise:
    """The actors' observation noise from schema.meta["obs_noise"] (wm/obs_noise.py), re-added to the world model's
    noise-free observations: per corrupted actor term, UniformNoiseCfg (add U[n_min, n_max]) or SpeedScaledNoiseCfg
    (the task's joint_noise.speed_scaled_gaussian_noise, loaded by file: std floor + per_speed |x|). The noise is a
    constant offset for the gradient (its std is not differentiated). Not covered yet: the IMU's noise inside its
    observation functions and the encoder offsets (zero in noise-off data; meta["obs_noise"]["imu"/"encoder_offset"])."""

    def __init__(self, meta: dict | None, device="cpu"):
        import importlib.util
        import os
        import sys
        import types
        self.terms = []
        if not meta:
            return
        name = "wm_joint_noise"
        if name not in sys.modules:
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tasks", "locomanip_marl",
                                "joint_noise.py")
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        self._speed = sys.modules[name].speed_scaled_gaussian_noise
        for term in meta["terms"]:
            nz = term.get("noise")
            if not nz or not term.get("corrupted_in_training"):
                continue
            a, n = term["o_slice"]
            if nz["type"] == "UniformNoiseCfg":
                self.terms.append(("uniform", a, n, float(nz["n_min"]), float(nz["n_max"])))
            elif nz["type"] == "SpeedScaledNoiseCfg":
                self.terms.append(("speed", a, n, types.SimpleNamespace(
                    floor=torch.as_tensor(nz["floor"], device=device), per_speed=torch.as_tensor(nz["per_speed"],
                                                                                              device=device))))
            else:
                raise ValueError(f"obs noise type {nz['type']} not handled")

    def __call__(self, o):
        if not self.terms:
            return o
        parts, last = [], 0
        for term in sorted(self.terms, key=lambda x: x[1]):
            kind, a, n = term[:3]
            x = o[..., a:a + n]
            if kind == "uniform":
                noise = torch.rand_like(x) * (term[4] - term[3]) + term[3]
            else:
                noise = self._speed(x.detach(), term[3]) - x.detach()
            parts += [o[..., last:a], x + noise]
            last = a + n
        parts.append(o[..., last:])
        return torch.cat(parts, -1)


@dataclasses.dataclass
class ImagineCfg:
    horizon: int = 100            # H (wm_design: 1.0 s at 100 Hz; 64 / 32 as fallbacks)
    gamma: float = 0.99
    gae_lambda: float = 0.95
    sample_actions: bool = True   # reparameterised Gaussian actions (False: the mean)
    ckpt_steps: bool = True       # torch.utils.checkpoint around each imagined step
    max_roll: float = 0.8         # MarlTerminationsCfg.fell
    max_pitch: float = 1.0
    min_height: float = 0.0       # > 0: a pelvis below this (env frame, m) counts as fallen (contact proxy)
    fall_temp: float = 0.05       # the straight-through hard check's surrogate sigmoid temperature
    ramp: float = 1.0             # the arm goals' ramp (compose)
    obs_noise: bool = True        # re-add the actors' observation noise (ObsNoise; needs meta["obs_noise"])


def _roll_pitch(q):
    w, x, y, z = q.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1 + 1e-6, 1 - 1e-6))
    return roll, pitch


class Imaginer:
    """Rollouts of the agents through a frozen world model (see the module docstring)."""

    def __init__(self, wm: WorldModel, agents: dict, cfg: ImagineCfg, noise_meta: dict | None = None):
        """noise_meta: the dataset schema's meta["obs_noise"] (default: the world model's schema's)."""
        self.wm, self.agents, self.cfg = wm, agents, cfg
        dev = next(wm.parameters()).device
        self.noise = ObsNoise((noise_meta or wm.schema.meta.get("obs_noise")) if cfg.obs_noise else None, dev)
        for p in wm.parameters():
            p.requires_grad_(False)
        sch = wm.schema
        self.compose = Composer(sch)
        self.uids = list(sch.meta["possible_agents"])
        self.obs = {u: sch.obs_groups[u] for u in self.uids + ["critic"]}
        acts, start = {}, 0
        for u, n in sch.action_dims.items():
            acts[u] = (start, n)
            start += n
        self.acts = acts
        X = {g.name: g for g in sch.xi_groups}
        self.lam = X["lambdas"].start if "lambdas" in X else None
        self.lam_order = list(sch.meta.get("lambda_agents", self.uids))
        names = sch.done_terms
        self.done_full = len(names)
        self.learned_pos = torch.tensor([names.index(n) for n in wm.done_names])
        self.term_names = list(sch.meta["terminated_terms"])
        self.fell = wm.done_names.index("fell") if "fell" in wm.done_names else None
        self.other = {self.uids[0]: self.uids[1], self.uids[1]: self.uids[0]} if len(self.uids) == 2 else {}

    def _o(self, o, u):
        a, n = self.obs[u]
        return o[..., a:a + n]

    def _hard_fall(self, s):
        """(B,) 0/1 with a sigmoid surrogate gradient: the predicted pelvis is tilted or low past the task's limits."""
        c = self.cfg
        roll, pitch = _roll_pitch(s[..., 3:7])
        margin = torch.maximum(roll.abs() - c.max_roll, pitch.abs() - c.max_pitch)
        if c.min_height > 0:
            margin = torch.maximum(margin, c.min_height - s[..., 2])
        soft = torch.sigmoid(margin / c.fall_temp)
        return (margin > 0).to(s.dtype) + soft - soft.detach()

    def _step(self, s, o, h, xi, exo, lam, noise):
        """One imagined step: (s', o', new rnn per agent, per-agent reward, p(terminated), parts) ."""
        acts, new_h = [], {}
        o_noisy = self.noise(o)  # the actors see noisy observations; the critics the clean ones
        for u in self.uids:
            a, _, _, new_h[u] = self.agents[u].act(self._o(o_noisy, u), h[u], noise[u] if noise is not None else None)
            acts.append(a)
        a = torch.cat(acts, -1)
        p = self.wm(s, a, xi, exo)
        s1, o1 = p["s_next"], p["o"]
        d = torch.zeros(*s.shape[:-1], self.done_full, device=s.device, dtype=s.dtype)
        d = d.index_copy(-1, self.learned_pos.to(s.device), torch.sigmoid(p["done"]))
        hard = self._hard_fall(s1)
        if self.fell is not None:  # the learned fell head or the hard check, whichever is larger
            fi = int(self.learned_pos[self.fell])
            d = d.index_copy(-1, torch.tensor([fi], device=s.device), torch.maximum(d[..., fi], hard).unsqueeze(-1))
        rew, parts = self.compose(p["r"], d, lam, self.cfg.ramp, straight_through=True, parts=True)
        term = d.index_select(-1, self.compose.term_cols.to(s.device)).amax(-1)
        return s1, o1, new_h, rew, term, parts

    def rollout(self, s, o, xi, rnn: dict | None = None, exo=None, boot_weight: float = 1.0,
                value_clamp: tuple | None = None):
        """Imagine H steps from states s (B, Ds) whose current observations are o (B, Do) (the recorded obs after the
        step that led to s), with context xi (B, Dxi). Returns a dict: "J" {uid: (B,) objective with bootstrap},
        "rewards" {uid: (H, B)}, "alive" (H+1, B), "own"/"track" {body: (H, B)} (detached), "states" (H+1, B, Ds)
        and "obs" (H+1, B, Do) (detached, for the critics), "lam" (B, 2). boot_weight scales the critic bootstrap (0
        through the critics' warm-up); value_clamp (lo, hi) clamps the bootstrap values."""
        c, B, dev = self.cfg, s.shape[0], s.device
        exo = torch.zeros(B, self.wm.schema.exo_dim, device=dev) if exo is None else exo
        lam = xi[..., self.lam:self.lam + 2] if self.lam is not None else torch.zeros(B, 2, device=dev)
        h = rnn or {u: self.agents[u].initial_state(B, dev) for u in self.uids}
        alive = torch.ones(B, device=dev)
        disc = 1.0
        J = {u: torch.zeros(B, device=dev) for u in self.uids}
        out = {"rewards": {u: [] for u in self.uids}, "alive": [alive.detach()], "own": {}, "track": {},
               "states": [s.detach()], "obs": [o.detach()], "lam": lam}
        for t in range(c.horizon):
            noise = {u: torch.randn(B, self.acts[u][1], device=dev) for u in self.uids} if c.sample_actions else None
            flat_h = [x for u in self.uids for x in h[u]]

            def f(s_, o_, *hh, _noise=noise):
                hd = {u: (hh[2 * i], hh[2 * i + 1]) for i, u in enumerate(self.uids)}
                s1, o1, nh, rew, term, parts = self._step(s_, o_, hd, xi, exo, lam, _noise)
                return (s1, o1, rew, term, *[x for u in self.uids for x in nh[u]],
                        *[parts[k][b] for k in ("own", "track") for b in self.compose.bodies])

            res = checkpoint(f, s, o, *flat_h, use_reentrant=False) if c.ckpt_steps else f(s, o, *flat_h)
            s, o, rew, term = res[:4]
            nh = res[4:4 + 2 * len(self.uids)]
            h = {u: (nh[2 * i], nh[2 * i + 1]) for i, u in enumerate(self.uids)}
            pr = res[4 + 2 * len(self.uids):]
            nb = len(self.compose.bodies)
            for i, b in enumerate(self.compose.bodies):
                out["own"].setdefault(b, []).append(pr[i].detach())
                out["track"].setdefault(b, []).append(pr[nb + i].detach())
            for k, u in enumerate(self.uids):
                J[u] = J[u] + disc * alive * rew[..., k]
                out["rewards"][u].append(rew[..., k].detach())
            alive = alive * (1.0 - term)
            disc *= c.gamma
            out["alive"].append(alive.detach())
            out["states"].append(s.detach())
            out["obs"].append(o.detach())
        crit = self._o(o, "critic")
        V = {u: self.agents[u].values(crit) for u in self.uids}
        if value_clamp is not None:
            V = {u: v.clamp(*value_clamp) for u, v in V.items()}
        for k, u in enumerate(self.uids):
            j = self.other.get(u)
            boot = V[u][..., 0] + (lam[..., self.lam_order.index(u)] * V[j][..., 1] if j else 0.0)
            out.setdefault("J_noboot", {})[u] = J[u].detach()
            J[u] = J[u] + boot_weight * disc * alive * boot
        out["J"] = J
        out["rnn_end"] = {u: tuple(x.detach() for x in h[u]) for u in self.uids}
        for key in ("states", "obs", "alive"):
            out[key] = torch.stack(out[key])
        for u in self.uids:
            out["rewards"][u] = torch.stack(out["rewards"][u])
        for k in ("own", "track"):
            out[k] = {b: torch.stack(v) for b, v in out[k].items()}
        return out


def critic_targets(imaginer: Imaginer, out: dict) -> dict:
    """Per agent, the two heads' GAE(lambda) returns over the imagined rollout, (H, B, 2), from the detached own and
    track streams, the agent's critic on the imagined states and the survival weights (as SuperMimic: targets fixed
    per rollout). Head 0 is the agent's own return, head 1 its command-following return."""
    c = imaginer.cfg
    crit = imaginer._o(out["obs"], "critic")  # (H+1, B, Dc)
    alive = out["alive"]
    targets = {}
    with torch.no_grad():
        for u in imaginer.uids:
            body = u if u in out["own"] else list(out["own"])[imaginer.uids.index(u)]
            v = imaginer.agents[u].values(crit)  # (H+1, B, 2)
            streams = (out["own"][body], out["track"][body])
            rets = []
            for head, rew in enumerate(streams):
                H = rew.shape[0]
                ret = torch.zeros_like(rew)
                nxt = v[H, :, head]
                gae = torch.zeros_like(nxt)
                for t in reversed(range(H)):
                    cont = alive[t + 1] / alive[t].clamp(min=1e-6)
                    delta = rew[t] + c.gamma * cont * v[t + 1, :, head] - v[t, :, head]
                    gae = delta + c.gamma * c.gae_lambda * cont * gae
                    ret[t] = gae + v[t, :, head]
                rets.append(ret)
            targets[u] = torch.stack(rets, -1)
    return targets
