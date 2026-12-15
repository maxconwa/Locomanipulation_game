"""The world model: a deterministic, differentiable surrogate of one env step, (s, a, xi, exo) -> (s', r terms, done
logits, o) (SuperMimic sec. 3.2 / Table A.4), built from a wm/schema.py Schema.

Dynamics trunk: an MLP (3 x 2048 by default) on the normalised inputs predicts the next state as a residual, per state
kind (Group.kind) (the bools in a second stage, see bool below; both are "dynamics" for the optimiser):
  float  the delta s' - s, normalised per dimension (target statistics fitted on data)
  int    the same (counters are smooth in delta: +1 per step, or a reset to 0); rounded only when round_int=True
         (evaluation / imagination, straight-through so gradients pass)
  angle  the wrapped delta wrap(s' - s), normalised; s' = wrap(s + delta); the input feature is (sin, cos), not the angle
  quat   (w, x, y, z) unit quaternions: the body-frame rotation vector log(q^-1 q') (3 numbers, normalised), and
         q' = q exp(delta): always unit, no sign ambiguity (q and -q give the same delta)
  bool   a logit (BCE) from a small second-stage MLP on the input and the next state with its continuous part already
         updated (latches and flags are thresholds of the next state: a smooth trunk alone learns them poorly);
         s' = the hard 0/1 value with a straight-through sigmoid gradient, so rollouts stay on {0, 1}

Heads (separate parameters, never shared with the trunk or each other): one small MLP PER REWARD TERM (a GroupedMLP:
K independent MLPs evaluated in one batched matmul), one per learned termination term (every done term except
"time_out", which is a time limit read from xi; the golem_trip_new flags included), one per observation group. Head
input: the trunk's normalised input and the features of the predicted next state. Reward and obs targets are
normalised per term / per dimension, so a rare large term (the November e-stop pitfall) weighs as much as any other.
`detach_heads=True` (the fit's default) stops the head losses from reaching the trunk; at imagination time
(detach_heads=False) gradients flow from every head through s' back to the action.

The normalisers are buffers (saved with the model). step() has no data-dependent python control flow, so it compiles,
and bf16 autocast can wrap the matmuls (bf16=True); the residual sums stay float32.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import Schema

# ---- rotations (w, x, y, z) --------------------------------------------------------------------------------------


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_conj(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def quat_exp(v):
    """Rotation vector (..., 3) -> unit quaternion (..., 4); smooth at 0."""
    half = torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-20) / 2
    return torch.cat([torch.cos(half), v * 0.5 * torch.sinc(half / math.pi)], -1)


def quat_log(q):
    """Unit quaternion (..., 4) -> rotation vector (..., 3), the shorter way round (q and -q give the same)."""
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
    w, xyz = q[..., :1].clamp(max=1.0), q[..., 1:]
    s = torch.sqrt((xyz * xyz).sum(-1, keepdim=True) + 1e-20)
    scale = torch.where(s < 1e-6, 2.0 / w.clamp(min=1e-6), 2.0 * torch.atan2(s, w) / s)
    return xyz * scale


def wrap(x):
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


# ---- building blocks ---------------------------------------------------------------------------------------------


class Normaliser(nn.Module):
    """Per-dimension mean/std (buffers), fitted by merging batch statistics (Chan et al.); `floor` bounds the std (a
    float, or a (dim,) tensor of per-dimension floors)."""

    def __init__(self, dim: int, floor: float | torch.Tensor = 1e-3):
        super().__init__()
        self.register_buffer("floor", torch.as_tensor(floor, dtype=torch.float32).expand(dim).clone())
        self.register_buffer("count", torch.zeros(()))
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("m2", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    @torch.no_grad()
    def update(self, x: torch.Tensor, w: torch.Tensor | None = None):
        """Merge a batch (M, dim), optionally weighted by w (M,) in {0, 1}."""
        x = x.reshape(-1, self.mean.numel()).float()
        w = torch.ones(len(x), device=x.device) if w is None else w.reshape(-1).float()
        n = w.sum()
        if n == 0:
            return
        mean = (w[:, None] * x).sum(0) / n
        m2 = (w[:, None] * (x - mean) ** 2).sum(0)
        tot = self.count + n
        delta = mean - self.mean
        self.mean += delta * n / tot
        self.m2 += m2 + delta**2 * self.count * n / tot
        self.count.copy_(tot)
        self.std.copy_(torch.sqrt(self.m2 / tot).clamp_min(self.floor))

    def norm(self, x):
        return (x - self.mean) / self.std

    def denorm(self, y):
        return y * self.std + self.mean


def mlp(din: int, hidden, dout: int) -> nn.Sequential:
    """An MLP with LayerNorm + SiLU after each hidden layer."""
    layers, d = [], din
    for h in hidden:
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, dout))


class GroupedMLP(nn.Module):
    """H independent MLPs (din -> hidden -> hidden -> dout each) on the same input, one batched matmul per layer; the
    heads share no parameters, so one head's loss never moves another's weights."""

    def __init__(self, n: int, din: int, hidden: int, dout: int = 1):
        super().__init__()
        self.n, self.dout = n, dout

        def init(i, o):
            return nn.Parameter(torch.randn(n, i, o) / math.sqrt(i))

        self.w1, self.b1 = init(din, hidden), nn.Parameter(torch.zeros(n, 1, hidden))
        self.w2, self.b2 = init(hidden, hidden), nn.Parameter(torch.zeros(n, 1, hidden))
        self.w3, self.b3 = nn.Parameter(0.1 * init(hidden, dout).data), nn.Parameter(torch.zeros(n, 1, dout))

    def forward(self, x):  # (B, din) -> (B, n * dout)
        h = F.silu(torch.einsum("bd,ndh->nbh", x, self.w1) + self.b1)
        h = F.silu(torch.bmm(h, self.w2) + self.b2)
        return (torch.bmm(h, self.w3) + self.b3).permute(1, 0, 2).reshape(x.shape[0], self.n * self.dout)


# ---- the state layout --------------------------------------------------------------------------------------------


class Layout:
    """Index maps from the schema's state groups to the model's spaces: the continuous output (float, int and angle
    columns, then 3 per quaternion), the bool logits, and the input features; plus the "error space" used by the
    report (one entry per continuous output and per bool column) with its group index."""

    def __init__(self, schema: Schema):
        cont, ang, ints, quats, bools, cont_g, quat_g, bool_g = [], [], [], [], [], [], [], []
        for gi, g in enumerate(schema.state_groups):
            cols = list(range(g.start, g.start + g.size))
            if g.kind == "quat":
                assert g.size % 4 == 0, f"quat group {g.name} must have 4k columns"
                quats += [cols[i:i + 4] for i in range(0, g.size, 4)]
                quat_g += [gi] * (g.size // 4)
            elif g.kind == "bool":
                bools += cols
                bool_g += [gi] * g.size
            else:
                cont += cols
                cont_g += [gi] * g.size
                ang += [g.kind == "angle"] * g.size
                ints += [g.kind == "int"] * g.size
        self.ds, self.n_cont, self.n_quat, self.n_bool = schema.state_dim, len(cont), len(quats), len(bools)
        self.n_out = self.n_cont + 3 * self.n_quat  # continuous (normalised) outputs
        L = torch.long
        self.cont = torch.tensor(cont, dtype=L)
        self.is_angle = torch.tensor(ang, dtype=torch.bool)
        self.is_int = torch.tensor(ints, dtype=torch.bool)
        self.quat = torch.tensor(quats, dtype=L).reshape(-1, 4)
        self.bool = torch.tensor(bools, dtype=L)
        order = torch.cat([self.cont, self.quat.reshape(-1), self.bool])
        self.inv = torch.empty_like(order)
        self.inv[order] = torch.arange(len(order))  # s = cat(cont, quat, bool)[:, inv]
        angle_cols = self.cont[self.is_angle]
        mask = torch.ones(self.ds, dtype=torch.bool)
        mask[angle_cols] = False
        self.plain = torch.arange(self.ds)[mask]  # input columns used as-is (normalised)
        self.angle_cols = angle_cols
        self.n_feat = len(self.plain) + 2 * len(angle_cols)
        self.err_group = torch.tensor(cont_g + [g for g in quat_g for _ in range(3)] + bool_g, dtype=L)
        self.err_is_bool = torch.cat([torch.zeros(self.n_out, dtype=torch.bool), torch.ones(self.n_bool, dtype=torch.bool)])

    def to(self, device):
        for k, v in vars(self).items():
            if isinstance(v, torch.Tensor):
                setattr(self, k, v.to(device))
        return self

    def diff(self, s0, s1):
        """The state change s0 -> s1 in error space: (s1 - s0) wrapped for angles, log(q0^-1 q1) per quaternion, and
        the bool change. For a prediction and its target, diff(target, pred) is the error."""
        dc = s1[..., self.cont] - s0[..., self.cont]
        dc = torch.where(self.is_angle, wrap(dc), dc)
        q0, q1 = s0[..., self.quat], s1[..., self.quat]
        dq = quat_log(quat_mul(quat_conj(q0), q1)).flatten(-2)
        return torch.cat([dc, dq, s1[..., self.bool] - s0[..., self.bool]], -1)

    def targets(self, s0, s1):
        """The trunk's targets: the continuous delta (n_out) and the bool next values."""
        d = self.diff(s0, s1)
        return d[..., :self.n_out], s1[..., self.bool]

    def apply(self, s, delta, logit, round_int: bool = False):
        """The next state from the current one, the continuous delta and the bool logits (None: bools unchanged)."""
        c = s[..., self.cont] + delta[..., :self.n_cont]
        c = torch.where(self.is_angle, wrap(c), c)
        if round_int:
            c = torch.where(self.is_int, c + (torch.round(c) - c).detach(), c)
        q = s[..., self.quat]
        q = quat_mul(q, quat_exp(delta[..., self.n_cont:].reshape(*q.shape[:-1], 3)))
        q = q / q.norm(dim=-1, keepdim=True)
        if logit is None:  # bools kept at their current values
            b = s[..., self.bool]
        else:
            p = torch.sigmoid(logit)
            b = (logit > 0).to(p.dtype) + p - p.detach()
        return torch.cat([c, q.flatten(-2), b], -1)[..., self.inv]


# ---- the model ---------------------------------------------------------------------------------------------------


class WorldModel(nn.Module):
    """The world model of a Schema (see the module docstring); `cfg` holds the sizes and switches, saved with it."""

    DEFAULTS = dict(hidden=(2048, 2048, 2048), bool_hidden=256, reward_hidden=128, done_hidden=128, obs_hidden=512, bf16=False)

    def __init__(self, schema: Schema, **cfg):
        super().__init__()
        self.schema, self.cfg = schema, {**self.DEFAULTS, **cfg}
        self.layout = Layout(schema)
        L = self.layout
        self.done_idx = [i for i, n in enumerate(schema.done_terms) if "time_out" not in n]
        self.done_names = [schema.done_terms[i] for i in self.done_idx]
        self.obs_slices = sorted(schema.obs_groups.items(), key=lambda kv: kv[1][0])
        assert sum(s for _, (_, s) in self.obs_slices) == schema.obs_dim
        self.n_in = L.n_feat + schema.action_dim + schema.xi_dim + schema.exo_dim
        self.n_reward, self.n_done = len(schema.reward_terms), len(self.done_idx)
        n_head_in = self.n_in + L.n_feat
        self.trunk = mlp(self.n_in, self.cfg["hidden"], L.n_out)
        self.bool_net = mlp(self.n_in + L.n_feat, (self.cfg["bool_hidden"],) * 2, max(L.n_bool, 1))
        self.reward_head = GroupedMLP(self.n_reward, n_head_in, self.cfg["reward_hidden"])
        self.done_head = GroupedMLP(max(self.n_done, 1), n_head_in, self.cfg["done_hidden"])
        self.obs_head = nn.ModuleList(mlp(n_head_in, (self.cfg["obs_hidden"],) * 2, s) for _, (_, s) in self.obs_slices)
        self.norm_s, self.norm_a = Normaliser(schema.state_dim), Normaliser(schema.action_dim)
        self.norm_xi, self.norm_exo = Normaliser(schema.xi_dim), Normaliser(schema.exo_dim)
        self.norm_delta = Normaliser(L.n_out, floor=1e-6)
        # a reward term's std floor: 1% of its weight (r = value x weight, values of order 1). A term that is almost
        # always 0 (a rare bonus or penalty, absent from the normaliser's sample) otherwise gets std ~1e-6 and its rare
        # events normalised errors of ~1e6, which swamp the reward loss (measured: reward loss spikes of 3e6)
        r_floor = torch.tensor([max(1e-4, 0.01 * abs(schema.reward_weights.get(t, 0.0))) for t in schema.reward_terms])
        self.norm_r = Normaliser(self.n_reward, floor=r_floor)
        self.norm_o = Normaliser(schema.obs_dim, floor=1e-6)

    def to(self, *args, **kwargs):
        out = super().to(*args, **kwargs)
        self.layout.to(self.norm_s.mean.device)
        return out

    def param_groups(self) -> dict:
        """The parameter groups that get their own optimiser and grad clip in the fit: the continuous dynamics
        ("trunk"), the bool stage ("bools"), and the reward / done / obs heads ("heads"). Separate clips keep one
        group's large gradients (the trunk's k-step state loss, a rare large reward) from shrinking another's steps."""
        groups = {"trunk": [], "bools": [], "heads": []}
        for n, p in self.named_parameters():
            groups["trunk" if n.startswith("trunk.") else "bools" if n.startswith("bool_net.") else "heads"].append(p)
        return groups

    @torch.no_grad()
    def update_normalisers(self, b: dict):
        """Merge the statistics of a batch of transitions: "s" (..., 2, Ds) [s_t, s_t+1], "a", "xi", "exo", "r", "o"
        (..., D) and "live" (...) (the state delta and obs of a resetting step are not counted)."""
        live = b["live"].reshape(-1)
        s0, s1 = b["s"][..., 0, :], b["s"][..., 1, :]
        self.norm_s.update(s0)
        self.norm_a.update(b["a"])
        self.norm_xi.update(b["xi"])
        self.norm_exo.update(b["exo"])
        self.norm_delta.update(self.layout.targets(s0, s1)[0], live)
        self.norm_r.update(b["r"])
        self.norm_o.update(b["o"], live)

    def features(self, s):
        """The state's input features (normalised; angles as sin/cos)."""
        L = self.layout
        x = self.norm_s.norm(s)
        a = s[..., L.angle_cols]
        return torch.cat([x[..., L.plain], torch.sin(a), torch.cos(a)], -1)

    def forward(self, s, a, xi, exo, detach_heads: bool = False, round_int: bool = False) -> dict:
        """One step. Returns s_next, the trunk's normalised delta "y" and bool "logit", the reward terms "r" (and
        normalised "r_n"), the learned termination logits "done", the noise-free obs "o" (and normalised "o_n")."""
        L = self.layout
        x = torch.cat([self.features(s), self.norm_a.norm(a), self.norm_xi.norm(xi), self.norm_exo.norm(exo)], -1)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.cfg["bf16"] and x.is_cuda):
            y = self.trunk(x).float()
        delta = self.norm_delta.denorm(y)
        # bools (latches, flags) are mostly thresholds of the NEXT continuous state: a second stage predicts their
        # logits from the input and the next state with the continuous part already updated
        s_mid = L.apply(s, delta, None, round_int)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.cfg["bf16"] and x.is_cuda):
            logit = self.bool_net(torch.cat([x, self.features(s_mid)], -1)).float()[..., :L.n_bool]
        s_next = L.apply(s, delta, logit, round_int)
        hn = self.features(s_next.detach() if detach_heads else s_next)
        hx = torch.cat([x, hn], -1)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.cfg["bf16"] and x.is_cuda):
            r_n = self.reward_head(hx).float()
            done = self.done_head(hx).float()[..., :self.n_done]
            o_n = torch.cat([h(hx) for h in self.obs_head], -1).float()
        return dict(s_next=s_next, y=y, logit=logit, r_n=r_n, r=self.norm_r.denorm(r_n), done=done, o_n=o_n,
                    o=self.norm_o.denorm(o_n))

    def step(self, s, a, xi, exo, round_int: bool = False):
        """Differentiable step for imagination: (s_next, r_terms (K, schema.reward_terms order), done_logits (the
        learned done terms, self.done_names order), o)."""
        p = self.forward(s, a, xi, exo, round_int=round_int)
        return p["s_next"], p["r"], p["done"], p["o"]

    def losses(self, p: dict, s0, s1, r, d, o, live) -> dict:
        """Per-sample loss parts of one step (each (B,)): "state" (mean normalised squared delta error over the
        continuous outputs + mean BCE over the bools), "reward" (mean over the terms of the
        normalised squared error), "done" (mean BCE over the learned done terms), "obs" (mean normalised squared error).
        The state and obs parts are masked by live (0 where the step reset)."""
        L = self.layout
        tc, tb = L.targets(s0, s1)
        st = ((p["y"] - self.norm_delta.norm(tc)) ** 2).mean(-1)
        if L.n_bool:
            st = st + F.binary_cross_entropy_with_logits(p["logit"], tb, reduction="none").mean(-1)
        rw = ((p["r_n"] - self.norm_r.norm(r)) ** 2).mean(-1)
        dn = F.binary_cross_entropy_with_logits(p["done"], d[..., self.done_idx], reduction="none").mean(-1) \
            if self.n_done else torch.zeros_like(rw)
        ob = ((p["o_n"] - self.norm_o.norm(o)) ** 2).mean(-1)
        return dict(state=st * live, reward=rw, done=dn, obs=ob * live)

    def save(self, path: str, extra: dict | None = None):
        torch.save({"schema": self.schema.to_json(), "cfg": self.cfg, "state_dict": self.state_dict(),
                    "extra": extra or {}}, path)

    @staticmethod
    def load(path: str, device="cpu") -> "WorldModel":
        ck = torch.load(path, map_location=device, weights_only=False)
        m = WorldModel(Schema.from_json(ck["schema"]), **ck["cfg"])
        m.load_state_dict(ck["state_dict"])
        return m.to(device)
