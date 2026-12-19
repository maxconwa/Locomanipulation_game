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
import re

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


def _sq(e, huber: float = 0.0):
    """e^2, or (huber > 0) 2 x the Huber loss with threshold huber (e^2 inside, 2 huber |e| - huber^2 outside)."""
    if huber <= 0:
        return e * e
    a = e.abs()
    return torch.where(a < huber, e * e, 2 * huber * a - huber * huber)


def _is_flag(g) -> bool:
    """An exo group that marks a draw (a resample / draw flag)."""
    return g.kind == "bool" and re.search(r"(resampled|drawn|draw|_flag)$", g.name) is not None


def exo_overwrite_map(schema: Schema) -> list[dict]:
    """[{exo, state, flag}]: the exo fields that, on a step whose draw flag fired, ARE the next value of a state group.
    schema.meta["exo_overwrites"] (a list of such dicts) if given; else derived from the names: an exo group whose
    source names a state group (exactly, or "command <term>.<attr>" for env.command_manager._terms[<term>].<attr>), of
    the same size, gated by the one draw flag (_is_flag) among the exo groups of its parent ("exo/<term>/...")."""
    meta = schema.meta if isinstance(schema.meta, dict) else {}
    if meta.get("exo_overwrites"):
        return list(meta["exo_overwrites"])
    S = {g.name: g for g in schema.state_groups}
    out = []
    for e in schema.exo_groups:
        if _is_flag(e):
            continue
        name = e.source if e.source in S else None
        m = re.match(r"command (\w+)\.(\w+)$", e.source or "")
        if name is None and m:
            name = f"env.command_manager._terms[{m.group(1)}].{m.group(2)}"
        if name not in S or S[name].size != e.size:
            continue
        parent = e.name.rsplit("/", 1)[0]
        flags = [g.name for g in schema.exo_groups if _is_flag(g) and g.name.rsplit("/", 1)[0] == parent]
        if len(flags) == 1:
            out.append(dict(exo=e.name, state=name, flag=flags[0]))
    return out


class ExactRewards:
    """The schedule-dependent legs reward terms by the task's formulas (mdp/rewards.py), per second times weight as
    the recorded r:
      track_lin_vel_xy  track_velocity_cycle_exp: exp(-|cmd_xy - mean(buffer)|^2 / lin_std^2): the gait-cycle buffer
                        and its count at t+1, the command the term reads (vel_command_filtered as of t: the rewards
                        come before the command's update in the step; checked on v3 / policy_v2 to 5e-7)
      track_ang_vel_z   the same for the yaw rate with ang_std
      action_accel      action_term_accel_l2: |a - 2 prev + prev2|^2 x (seen >= 2) x action_accel_scale, a the legs'
                        mean action (smoothness_on_mean_action), the history as of t (5e-8)
    sched: {"lin_std", "ang_std", "accel_scale"}, floats or (B,)."""

    TERMS = ("legs/track_lin_vel_xy", "legs/track_ang_vel_z", "legs/action_accel")

    def __init__(self, schema: Schema, params: dict | None = None):
        """params: the env cfg's reward parameters (schedule.reward_params): with them legs/feet_pass is exact too
        (feet_pass_cycle: clamp(min(max dx, max -dx) / target, 0, 1) x (|v_x command| >= min_speed), dx the gait-cycle
        buffer at t+1, the command as of t)."""
        self.feet = None
        if params and "legs/feet_pass" in params:
            self.TERMS = self.TERMS + ("legs/feet_pass",)
            fp = params["legs/feet_pass"]
            self.feet = (float(fp["target"]), float(fp["min_speed"]))
        G = {g.name: g for g in schema.state_groups}
        R = {n: i for i, n in enumerate(schema.reward_terms)}
        self.cols = [R[n] for n in self.TERMS]
        self.cols_t = torch.tensor(self.cols, dtype=torch.long)
        self.w = [float(schema.reward_weights[n]) for n in self.TERMS]
        S = lambda n: G[n].start  # noqa: E731
        self.cmd = S("env.command_manager._terms[base_velocity].vel_command_filtered")
        lin, ang = "env.reward_managers[legs]@track_lin_vel_xy", "env.reward_managers[legs]@track_ang_vel_z"
        self.lin_buf, self.lin_cnt, self.ang_buf, self.ang_cnt = (S(lin + "._samples"), S(lin + "._count"),
                                                                  S(ang + "._samples"), S(ang + "._count"))
        acc = "env.reward_managers[legs]@action_accel._accel."
        self.prev, self.prev2, self.seen = S(acc + "_prev"), S(acc + "_prev2"), S(acc + "_seen")
        self.feet_buf = S("env.reward_managers[legs]@feet_pass._samples") if self.feet else None
        self.legs = schema.action_dims[schema.meta["possible_agents"][0]] if "legs" not in schema.action_dims \
            else schema.action_dims["legs"]

    def __call__(self, s, s_next, a_mean, sched: dict):
        def std(x):
            return x if not torch.is_tensor(x) else x.reshape(-1)
        cmd = s[..., self.cmd:self.cmd + 3]
        lin = s_next[..., self.lin_buf:self.lin_buf + 140].reshape(*s.shape[:-1], 70, 2).sum(-2) \
            / s_next[..., self.lin_cnt:self.lin_cnt + 1].clamp(min=1.0)
        ang = s_next[..., self.ang_buf:self.ang_buf + 70].sum(-1, keepdim=True) \
            / s_next[..., self.ang_cnt:self.ang_cnt + 1].clamp(min=1.0)
        r_lin = torch.exp(-((cmd[..., :2] - lin) ** 2).sum(-1) / std(sched["lin_std"]) ** 2)
        r_ang = torch.exp(-((cmd[..., 2:3] - ang) ** 2).sum(-1) / std(sched["ang_std"]) ** 2)
        a = a_mean[..., :self.legs]
        acc = ((a - 2 * s[..., self.prev:self.prev + self.legs] + s[..., self.prev2:self.prev2 + self.legs]) ** 2).sum(-1)
        r_acc = acc * (s[..., self.seen] >= 2).to(acc.dtype) * std(sched["accel_scale"])
        out = [r_lin * self.w[0], r_ang * self.w[1], r_acc * self.w[2]]
        if self.feet is not None:
            dx = s_next[..., self.feet_buf:self.feet_buf + 70]
            lead = torch.minimum(dx.amax(-1), (-dx).amax(-1))
            walking = (cmd[..., 0].abs() >= self.feet[1]).to(dx.dtype)
            out.append((lead / self.feet[0]).clamp(0.0, 1.0) * walking * self.w[3])
        return torch.stack(out, -1)


class ExactArmTarget:
    """The arm action's (IKPostureArmAction.process_actions at step t) integrated residual and commanded target at t+1,
    from the state, the arms' action and the arm goals' ramp, with the env cfg's settings (schedule.arm_target_cfg):
        residual' = residual if frozen else clamp(leak residual + integrate_gain a, +-clamp)
        target    = clamp(clamp(ik_q' + gravity' + integral' + residual' scale gain ramp, position bounds),
                          torque bounds at the step's start: q + (kd qd -+ headroom effort) / kp, nominal gains)
    ik_q', gravity', integral' are the model's predictions (they stay learned); checked on v3 (ramp 1) and v2b (ramp 0)
    with the true states: 0 error."""

    def __init__(self, schema: Schema, cfg: dict):
        from .exact_buffers import joint_names
        G = {g.name: g for g in schema.state_groups}
        P = "env.action_manager._terms[arm_pos]."
        S = lambda n: G[P + n].start  # noqa: E731
        self.res, self.app, self.ik, self.grav, self.integ, self.frozen = (S("_residual"), S("_applied"), S("_ik_q"),
                                                                          S("_gravity"), S("_integral"), S("_frozen"))
        self.groups = [P + "_residual", P + "_applied"]
        self.cols = torch.cat([torch.arange(G[g].start, G[g].start + 15) for g in self.groups])
        jp, jv = G["physics/joint_pos"].start, G["physics/joint_vel"].start
        names = joint_names(schema)
        idx = torch.tensor([names.index(n) for n in cfg["names"]])
        self.jp, self.jv = idx + jp, idx + jv
        agents = schema.meta["possible_agents"]
        self.a0 = sum(schema.action_dims[u] for u in agents[:agents.index("arms")])
        self.c = cfg
        T = lambda k: torch.tensor(cfg[k])  # noqa: E731
        self.scale, self.low, self.high = T("scale"), T("low"), T("high")
        h = cfg["torque_headroom"]
        self.kd_kp, self.tau_kp = T("kd") / T("kp"), h * T("effort") / T("kp")

    def __call__(self, s, s_next, a, ramp):
        c, dev = self.c, s.device
        sc, lo, hi, kdkp, taukp = (x.to(dev) for x in (self.scale, self.low, self.high, self.kd_kp, self.tau_kp))
        a = a[..., self.a0:self.a0 + 15]
        r0 = s[..., self.res:self.res + 15]
        stepped = (c["residual_leak"] * r0 + c["residual_integrate_gain"] * a).clamp(-c["residual_clamp"],
                                                                                     c["residual_clamp"])
        r1 = torch.where(s[..., self.frozen:self.frozen + 1] > 0.5, r0, stepped)
        gain = c["residual_gain"] * (ramp if c["residual_ramp"] else 1.0)
        if torch.is_tensor(gain):
            gain = gain.reshape(-1, 1)
        target = (s_next[..., self.ik:self.ik + 15] + s_next[..., self.grav:self.grav + 15]
                  + s_next[..., self.integ:self.integ + 15] + r1 * sc * gain)
        bounded = torch.maximum(torch.minimum(target, hi), lo)
        q, qd = s[..., self.jp.to(dev)], s[..., self.jv.to(dev)]
        applied = torch.maximum(torch.minimum(bounded, q + kdkp * qd + taukp), q + kdkp * qd - taukp)
        return torch.cat([r1, applied], -1)


class WorldModel(nn.Module):
    """The world model of a Schema (see the module docstring); `cfg` holds the sizes and switches, saved with it."""

    # sizes, and the generalisation / rare-event switches (all off by default):
    #   drop_const  inputs whose fitted std is at its floor (constant over the data) are fed as 0
    #   in_clip     > 0: normalised inputs clipped to +-in_clip (a dim that varies in a handful of envs otherwise
    #               gives those envs huge, identifying input values)
    #   xi_dropout  fit only: each normalised xi dim set to 0 (its mean) with this probability
    #   xi_noise    fit only: Gaussian noise of this std added to the normalised xi
    #   bool_loss   "bce" | "balanced" (pos_weight (1-p)/p from the training frequency of 1, capped at loss_cap) |
    #               "flip" (steps where the bool changes weighted by 0.5 / flip rate, capped) | "focal" (gamma 2)
    #   linear_skip a linear map from the trunk's input to its output, added to the MLP: shift registers (stride
    #               buffers, target histories), delay lines and linear filters are exact linear maps of the input
    #   a_mean      the policy's mean action (the chunk key "a_mean": what the smoothness terms charge) as a second
    #               action input; None: on when the schema lists it (meta chunk_keys_extra). step() without it uses a
    #   golem_head  a regression head for the per-body GOLEM e-stop margins (the chunk key "golem", meta golem_margins:
    #               [pos excess (> 0 trips), vel ratio, torque ratio (> 1 trip)] per body); None: on when listed
    #   golem_flags with the head: the trip flags env.golem_tripped_by[<body>] (and env.golem_tripped, their OR) and
    #               the golem_trip_new_<body> done terms are DERIVED from the predicted margins (logit = golem_scale x
    #               the largest margin over its threshold) instead of learned as bools
    #   exo_overwrite  on a step whose draw flag fired, each state group an exo field overwrites takes the exo value
    #               as its next value (exact) and has no loss there; mapping from the schema (exo_overwrite_map)
    #   dls_hint    the arms' base controller's per-step seed_q solve, computed from the state (wm/dls_hint.py), as an
    #               extra trunk input: hint = solve(believed_b, seed_q) - seed_q (the model still predicts seed_q);
    #               detached (no gradient through the solve). "state" (or True): from the state's believed_b, one step
    #               stale. "next": from the trunk's predicted believed_b(t+1), into a small second stage (seed_net) that
    #               predicts seed_q's delta on the steps the task solves. "exact": believed_b, seed_q, seed_error and
    #               the arm action's _posture at t+1 are the task's own update (wm/dls_hint.exact_next) on the predicted root pose, not learned (no
    #               loss on them), differentiable (Max 2026-12-14)
    #   exact_buffers  the reward-sample buffers and their counts at t+1 are computed (wm/exact_buffers.py: shift
    #               + a new sample from the predicted s_{t+1}), not learned (no loss on them) (Max 2026-12-15)
    #   exact_rewards  legs/track_lin_vel_xy, legs/track_ang_vel_z and legs/action_accel computed (ExactRewards), off
    #               the reward loss; the kernel stds / accel scale come in as forward(sched=...). lin_vel_stds /
    #               ang_vel_stds: the task's kernel std lists (the fit maps a window's recorded stages through them)
    #               reward_params: the env cfg's term parameters (schedule.reward_params); with them feet_pass too
    #   exact_arm_target  the arm action's _residual and commanded target _applied at t+1 computed (ExactArmTarget,
    #               Max's decision B): target = bounds(ik_q + gravity + integral + residual x scale x gain x ramp) on
    #               the predicted (learned) ik_q / gravity / integral; arm_target: schedule.arm_target_cfg
    #   done_loss   "bce" | "balanced" | "focal" for the termination heads (balanced/focal logits are not calibrated
    #               probabilities: mind the soft survival in imagination)
    DEFAULTS = dict(hidden=(2048, 2048, 2048), bool_hidden=256, reward_hidden=128, done_hidden=128, obs_hidden=512,
                    bf16=False, drop_const=False, in_clip=0.0, xi_dropout=0.0, xi_noise=0.0, bool_loss="bce",
                    done_loss="bce", loss_cap=50.0, linear_skip=False, a_mean=None, golem_head=None, golem_flags=True,
                    golem_scale=50.0, exo_overwrite=True, dls_hint=False, exact_buffers=False, exact_rewards=False,
                    lin_vel_stds=None, ang_vel_stds=None, reward_params=None, exact_arm_target=False, arm_target=None,
                    exact_pretrain_motion="")

    def __init__(self, schema: Schema, **cfg):
        super().__init__()
        self.schema, self.cfg = schema, {**self.DEFAULTS, **cfg}
        self.layout = Layout(schema)
        L = self.layout
        self.done_idx = [i for i, n in enumerate(schema.done_terms) if "time_out" not in n]
        self.done_names = [schema.done_terms[i] for i in self.done_idx]
        self.obs_slices = sorted(schema.obs_groups.items(), key=lambda kv: kv[1][0])
        assert sum(s for _, (_, s) in self.obs_slices) == schema.obs_dim
        extra = schema.meta.get("chunk_keys_extra", []) if isinstance(schema.meta, dict) else []
        if self.cfg["a_mean"] is None:
            self.cfg["a_mean"] = "a_mean" in extra
        margins = schema.meta.get("golem_margins", []) if isinstance(schema.meta, dict) else []
        if self.cfg["golem_head"] is None:
            self.cfg["golem_head"] = bool(margins) and "golem" in extra
        self.n_golem = len(margins) if self.cfg["golem_head"] else 0
        self._golem_setup(schema, margins, L)
        self._exo_setup(schema, L)
        self.n_in = L.n_feat + schema.action_dim * (2 if self.cfg["a_mean"] else 1) + schema.xi_dim + schema.exo_dim
        self.hint, self.hint_mode = None, {True: "state", "True": "state", "state": "state", "stale": "state",
                                           "next": "next", "exact": "exact"}.get(self.cfg["dls_hint"])
        if self.hint_mode:
            from .dls_hint import DLSHint
            self.hint = DLSHint(schema, "cpu")
            if self.hint_mode == "state":
                self.n_in += 15
        self.n_reward, self.n_done = len(schema.reward_terms), len(self.done_idx)
        n_head_in = self.n_in + L.n_feat
        self.trunk = mlp(self.n_in, self.cfg["hidden"], L.n_out)
        self.exact_err = torch.zeros(L.n_out + L.n_bool, dtype=torch.bool)  # error dims computed exactly (no loss)
        if self.hint_mode == "exact":  # believed_b, seed_q, seed_error at t+1: the task's own update (no learning)
            pre = self.hint.PREFIX
            names = [pre + n for n in ("believed_b", "seed_q", "seed_error")] + ["env.action_manager._terms[arm_pos]._posture"]
            gidx = [i for i, g in enumerate(schema.state_groups) if g.name in names]
            self.exact_err = torch.isin(L.err_group, torch.tensor(gidx))
            G = {g.name: g for g in schema.state_groups}
            self.exact_cols = torch.cat([torch.arange(G[n].start, G[n].start + G[n].size) for n in names])
        self.exact_buf = None
        self.exact_rw = ExactRewards(schema, self.cfg["reward_params"]) if self.cfg["exact_rewards"] else None
        self.exact_pretrain_rw = None
        if self.cfg["exact_pretrain_motion"]:
            from .pretrain_rewards import ExactPretrainRewards
            self.exact_pretrain_rw = ExactPretrainRewards(schema, self.cfg["exact_pretrain_motion"])
        self.exact_arm = ExactArmTarget(schema, self.cfg["arm_target"]) if self.cfg["exact_arm_target"] else None
        if self.exact_arm is not None:
            gidx = [i for i, g in enumerate(schema.state_groups) if g.name in self.exact_arm.groups]
            self.exact_err = self.exact_err | torch.isin(L.err_group, torch.tensor(gidx))
        self.r_keep = torch.ones(len(schema.reward_terms), dtype=torch.bool)
        if self.exact_rw is not None:
            self.r_keep[self.exact_rw.cols] = False
        if self.exact_pretrain_rw is not None:
            self.r_keep[self.exact_pretrain_rw.cols] = False
        if self.cfg["exact_buffers"]:
            from .exact_buffers import ExactBuffers
            self.exact_buf = ExactBuffers(schema)
            gidx = [i for i, g in enumerate(schema.state_groups) if g.name in self.exact_buf.groups]
            self.exact_err = self.exact_err | torch.isin(L.err_group, torch.tensor(gidx))
        if self.hint_mode == "next":  # a second stage for seed_q on the steps the task solves (dls_hint=next)
            self.seed_net = mlp(self.n_in + L.n_feat + 15, (self.cfg["bool_hidden"],) * 2, 15)
            seed_cols = set(range(self.hint.q0, self.hint.q0 + 15))
            self.seed_pos = torch.tensor([i for i, c in enumerate(L.cont.tolist()) if c in seed_cols], dtype=torch.long)
            assert len(self.seed_pos) == 15
        if self.cfg["linear_skip"]:
            self.trunk.add_module("skip", nn.Linear(self.n_in, L.n_out))  # in the trunk's parameter group
            nn.init.zeros_(self.trunk.skip.weight)
            nn.init.zeros_(self.trunk.skip.bias)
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
        self.norm_flip = Normaliser(max(L.n_bool, 1), floor=0.0)  # mean = how often each bool changes per step
        self.norm_d = Normaliser(max(self.n_done, 1), floor=0.0)  # mean = how often each done term fires
        self.norm_am = Normaliser(schema.action_dim)
        self.norm_hint = Normaliser(15)
        self.golem_head = GroupedMLP(max(self.n_golem, 1), self.n_in + L.n_feat, self.cfg["done_hidden"])
        self.norm_g = Normaliser(max(self.n_golem, 1))

    def _exo_setup(self, schema, L):
        """The exo overwrites (exo_overwrite_map): (B, n_map) flags -> per-map state-column and error-dim masks."""
        maps = exo_overwrite_map(schema) if self.cfg["exo_overwrite"] else []
        self.ow_names = [(m["exo"], m["state"], m["flag"]) for m in maps]
        self.n_ow = len(maps)
        X = {g.name: g for g in schema.exo_groups}
        S = {g.name: g for g in schema.state_groups}
        ds, n_err = schema.state_dim, L.n_out + L.n_bool
        col2err = torch.full((ds,), -1, dtype=torch.long)  # a state column's error dim (quat: its first of 3)
        col2err[L.cont] = torch.arange(L.n_cont)
        for qi, q in enumerate(L.quat.tolist()):
            for c in q:
                col2err[c] = L.n_cont + 3 * qi
        col2err[L.bool] = L.n_out + torch.arange(L.n_bool)
        m_state, m_err = torch.zeros(max(self.n_ow, 1), ds), torch.zeros(max(self.n_ow, 1), n_err)
        ex_cols, st_cols, flags = [], [], []
        for i, m in enumerate(maps):
            e, s = X[m["exo"]], S[m["state"]]
            cols = list(range(s.start, s.start + s.size))
            ex_cols += list(range(e.start, e.start + e.size))
            st_cols += cols
            m_state[i, cols] = 1.0
            for c in cols:
                k = int(col2err[c])
                m_err[i, k:k + (3 if s.kind == "quat" else 1)] = 1.0
            flags.append(X[m["flag"]].start)
        self.ow_exo_cols = torch.tensor(ex_cols or [0], dtype=torch.long)
        self.ow_state_cols = torch.tensor(st_cols or [0], dtype=torch.long)
        self.ow_flags = torch.tensor(flags or [0], dtype=torch.long)
        self.ow_m_state, self.ow_m_err = m_state, m_err
        draw = sorted({X[m["flag"]].start for m in maps} | {g.start for g in schema.exo_groups if _is_flag(g)})
        self.draw_flags = torch.tensor(draw or [0], dtype=torch.long)
        self.n_draw = len(draw)

    def draw_fired(self, exo):
        """(B,) bool: any draw / resample flag fired at this step."""
        if not self.n_draw:
            return torch.zeros(exo.shape[:-1], dtype=torch.bool, device=exo.device)
        return (exo[..., self.draw_flags] > 0.5).any(-1)

    def _golem_setup(self, schema, margins, L):
        """Index maps for the golem flags: per body its margins' columns and thresholds, its trip flag's position in
        the bool vector and its golem_trip_new done term; the OR flag. golem_flags is turned off if any is missing."""
        self.golem_bodies = list(dict.fromkeys(m.split("/")[0] for m in margins)) if self.n_golem else []
        names = {g.name: g for g in schema.state_groups}
        bool_pos = {int(c): i for i, c in enumerate(L.bool.tolist())}
        flag = lambda n: bool_pos.get(names[n].start) if n in names else None  # noqa: E731
        pos = [flag(f"env.golem_tripped_by[{b}]") for b in self.golem_bodies]
        any_pos = flag("env.golem_tripped")
        done = [self.done_names.index(f"golem_trip_new_{b}") if f"golem_trip_new_{b}" in self.done_names else None
                for b in self.golem_bodies]
        ok = self.n_golem and None not in pos and None not in done and any_pos is not None
        if not ok:
            self.cfg["golem_flags"] = False
        self.g_cols = [[i for i, m in enumerate(margins) if m.startswith(b + "/")] for b in self.golem_bodies]
        self.g_thr = torch.tensor([0.0 if m.endswith("pos_excess") else 1.0 for m in margins]) if margins else torch.zeros(1)
        self.g_flag_pos = torch.tensor((pos + [any_pos]) if ok else [0], dtype=torch.long)
        self.g_done_pos = torch.tensor(done if ok else [0], dtype=torch.long)
        self.g_state_col = torch.tensor([names[f"env.golem_tripped_by[{b}]"].start for b in self.golem_bodies]
                                        if ok else [0], dtype=torch.long)

    def _apply(self, fn, *args, **kwargs):  # .to() / .cuda() / .cpu(): move the non-buffer tensors along
        out = super()._apply(fn, *args, **kwargs)
        dev = self.norm_s.mean.device
        self.layout.to(dev)
        if hasattr(self, "seed_pos"):
            self.seed_pos = self.seed_pos.to(dev)
        self.exact_err = self.exact_err.to(dev)
        self.r_keep = self.r_keep.to(dev)
        if self.exact_buf is not None:
            self.exact_buf.to(dev)
        if hasattr(self, "exact_cols"):
            self.exact_cols = self.exact_cols.to(dev)
        if self.hint is not None and self.hint.low.device != dev:
            from .dls_hint import DLSHint
            self.hint = DLSHint(self.schema, dev, self.hint.cfg)
        self.g_thr, self.g_flag_pos, self.g_done_pos, self.g_state_col = (
            v.to(dev) for v in (self.g_thr, self.g_flag_pos, self.g_done_pos, self.g_state_col))
        for k in ("ow_exo_cols", "ow_state_cols", "ow_flags", "ow_m_state", "ow_m_err", "draw_flags"):
            setattr(self, k, getattr(self, k).to(dev))
        return out

    def param_groups(self) -> dict:
        """The parameter groups that get their own optimiser and grad clip in the fit: the continuous dynamics
        ("trunk"), the bool stage ("bools"), and the reward / done / obs heads ("heads"). Separate clips keep one
        group's large gradients (the trunk's k-step state loss, a rare large reward) from shrinking another's steps."""
        groups = {"trunk": [], "bools": [], "heads": []}
        for n, p in self.named_parameters():
            groups["trunk" if n.startswith(("trunk.", "seed_net.")) else "bools" if n.startswith("bool_net.")
                   else "heads"].append(p)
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
        L = self.layout
        if L.n_bool:
            self.norm_flip.update((s1[..., L.bool] - s0[..., L.bool]).abs(), live)
        if "d" in b and self.n_done:
            self.norm_d.update(b["d"][..., self.done_idx])
        if self.cfg["a_mean"] and "a_mean" in b:
            self.norm_am.update(b["a_mean"])
        if self.hint is not None:
            nb = s1[..., self.hint.b0:self.hint.b0 + 14] if self.hint_mode == "next" else None  # (next: the true b(t+1))
            self.norm_hint.update(self.hint(s0, believed_b=nb))
        if self.n_golem and "golem" in b:
            self.norm_g.update(b["golem"].clamp(-5, 5))

    def _seed_stage(self, s, x, y, round_int):
        """dls_hint=next: the task's seed_q solve from the trunk's predicted believed_b(t+1) (detached), and a small
        second stage that predicts seed_q's (normalised) delta from it, the input and the predicted next state, on the
        steps the task solves (arm_mode, no rest goal); the trunk's seed_q output elsewhere."""
        L, H = self.layout, self.hint
        s_mid = L.apply(s, self.norm_delta.denorm(y), None, round_int)
        with torch.no_grad():
            h = H(s.detach(), believed_b=s_mid[..., H.b0:H.b0 + 14].detach())
        on = ((s[..., H.arm] > 0.5) & (s[..., H.rest] < 0.5)).unsqueeze(-1)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.cfg["bf16"] and x.is_cuda):
            ys = self.seed_net(torch.cat([x, self.features(s_mid), self._in(self.norm_hint, h)], -1)).float()
        return y.index_copy(-1, self.seed_pos, torch.where(on, ys, y[..., self.seed_pos]))

    def _trunk(self, x):
        """The trunk MLP (its Sequential layers), plus the linear skip if on."""
        y = x
        for name, layer in self.trunk.named_children():
            if name != "skip":
                y = layer(y)
        return y + self.trunk.skip(x) if self.cfg["linear_skip"] else y

    def _in(self, norm: Normaliser, x):
        """A normalised input, with the drop_const / in_clip switches."""
        x = norm.norm(x)
        if self.cfg["drop_const"]:
            x = torch.where(norm.std > norm.floor, x, torch.zeros_like(x))
        if self.cfg["in_clip"] > 0:
            x = x.clamp(-self.cfg["in_clip"], self.cfg["in_clip"])
        return x

    def features(self, s):
        """The state's input features (normalised; angles as sin/cos)."""
        L = self.layout
        x = self._in(self.norm_s, s)
        a = s[..., L.angle_cols]
        return torch.cat([x[..., L.plain], torch.sin(a), torch.cos(a)], -1)

    def xi_input(self, xi, augment: bool = False):
        """The normalised xi input; augment (the fit only) applies xi_dropout and xi_noise."""
        x = self._in(self.norm_xi, xi)
        if augment and self.cfg["xi_dropout"] > 0:
            x = x * (torch.rand_like(x) >= self.cfg["xi_dropout"])
        if augment and self.cfg["xi_noise"] > 0:
            x = x + self.cfg["xi_noise"] * torch.randn_like(x)
        return x

    def forward(self, s, a, xi, exo, a_mean=None, detach_heads: bool = False, round_int: bool = False,
                augment: bool = False, exact_grad: bool = True, ramp=None, sched: dict | None = None,
                detach_flags_heads: bool = False) -> dict:
        """One step. Returns s_next, the trunk's normalised delta "y" and bool "logit", the reward terms "r" (and
        normalised "r_n"), the termination logits "done" (learned, or derived from the golem margins), the noise-free
        obs "o" (and normalised "o_n"), the golem margins "golem" (and normalised "g_n") if the head is on.
        augment: the fit's input augmentation (xi dropout / noise); off for evaluation and imagination.
        ramp: the arm goals' ramp (a float or (B,): the exact arm update's torso bounds; the fit passes the data's
        recorded glob, imagination the schedule's); None: 1.
        exact_grad: gradients through the exact arm update (dls_hint=exact); the fit turns it off (its gradient
        through the solve is ~200x the rest of the trunk's and took over the clipped step), imagination keeps it."""
        L = self.layout
        parts = [self.features(s), self._in(self.norm_a, a)]
        if self.cfg["a_mean"]:
            parts.append(self._in(self.norm_am, a if a_mean is None else a_mean))
        if self.hint_mode == "state":  # detached: the solve's backward has NaNs (masked envs' unused branch); an input hint
            with torch.no_grad():
                h = self.hint(s.detach())
            parts.append(self._in(self.norm_hint, h))
        x = torch.cat(parts + [self.xi_input(xi, augment), self._in(self.norm_exo, exo)], -1)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.cfg["bf16"] and x.is_cuda):
            y = self._trunk(x).float()
        if self.hint_mode == "next":
            y = self._seed_stage(s, x, y, round_int)
        delta = self.norm_delta.denorm(y)
        # bools (latches, flags) are mostly thresholds of the NEXT continuous state: a second stage predicts their
        # logits from the input and the next state with the continuous part already updated
        s_mid = L.apply(s, delta, None, round_int)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.cfg["bf16"] and x.is_cuda):
            xm = torch.cat([x, self.features(s_mid)], -1)
            logit = self.bool_net(xm).float()[..., :L.n_bool]
            g_n = self.golem_head(xm).float()[..., :self.n_golem] if self.n_golem else None
        z = None
        if self.n_golem and self.cfg["golem_flags"]:  # trip flags = thresholds of the predicted margins
            over = self.norm_g.denorm(g_n) - self.g_thr
            z = self.cfg["golem_scale"] * torch.stack([over[..., c].amax(-1) for c in self.g_cols], -1)
            logit = logit.index_copy(-1, self.g_flag_pos, torch.cat([z, z.amax(-1, keepdim=True)], -1))
        s_next = L.apply(s, delta, logit, round_int)
        if self.hint_mode == "exact":  # the task's per-step update on the predicted root pose (differentiable)
            b1, q1, e1 = self.hint.exact_next(s, s_next, exact_grad, ramp)
            p1 = self.hint.posture_next(s)  # the clamp of the current seed_q (process_actions at step t)
            s_next = s_next.index_copy(-1, self.exact_cols, torch.cat([b1, q1, e1, p1], -1))
        if self.exact_arm is not None:  # the arm action's residual and target (the learned ik_q / gravity / integral)
            s_next = s_next.index_copy(-1, self.exact_arm.cols.to(s.device),
                                       self.exact_arm(s, s_next, a, 1.0 if ramp is None else ramp))
        if self.exact_buf is not None:  # the reward-sample buffers: shift + the new sample from the predicted s_{t+1}
            s_next = s_next.index_copy(-1, self.exact_buf.cols, self.exact_buf.next(s, s_next))
        ow_err = None
        if self.n_ow:  # drawn this step: the exo value is the next value
            f = (exo[..., self.ow_flags] > 0.5).to(s_next.dtype)
            full = torch.zeros_like(s_next).index_copy(-1, self.ow_state_cols, exo[..., self.ow_exo_cols])
            s_next = torch.where(f @ self.ow_m_state > 0, full, s_next)
            ow_err = f @ self.ow_m_err > 0
        if detach_heads:
            s_heads = s_next.detach()
        elif detach_flags_heads:  # the bool flags' straight-through gradient does not reach the heads' inputs
            s_heads = s_next.index_copy(-1, L.bool, s_next[..., L.bool].detach()) if L.n_bool else s_next
        else:
            s_heads = s_next
        hn = self.features(s_heads)
        hx = torch.cat([x, hn], -1)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.cfg["bf16"] and x.is_cuda):
            r_n = self.reward_head(hx).float()
            done = self.done_head(hx).float()[..., :self.n_done]
            o_n = torch.cat([h(hx) for h in self.obs_head], -1).float()
        if z is not None:  # golem_trip_new_<body>: a trip now that was not one at the previous step
            new = torch.where(s[..., self.g_state_col] > 0.5, torch.full_like(z, -20.0), z)
            done = done.index_copy(-1, self.g_done_pos, new)
        r = self.norm_r.denorm(r_n)
        if self.exact_rw is not None and sched is not None:  # the task's formulas on the (exact) next state
            am = a if a_mean is None else a_mean
            r = r.index_copy(-1, self.exact_rw.cols_t.to(r.device), self.exact_rw(s, s_next, am, sched).to(r.dtype))
        if self.exact_pretrain_rw is not None:  # XSoma-style analytic differentiable Stage-1 tracking rewards
            r = r.index_copy(-1, self.exact_pretrain_rw.cols_t, self.exact_pretrain_rw(s, s_next).to(r.dtype))
        out = dict(s_next=s_next, ow_err=ow_err, y=y, logit=logit, r_n=r_n, r=r, done=done, o_n=o_n,
                   o=self.norm_o.denorm(o_n))
        if g_n is not None:
            out.update(g_n=g_n, golem=self.norm_g.denorm(g_n))
        return out

    def step(self, s, a, xi, exo, a_mean=None, round_int: bool = False, ramp=None, sched=None):
        """Differentiable step for imagination: (s_next, r_terms (K, schema.reward_terms order), done_logits (the
        learned done terms, self.done_names order), o)."""
        p = self.forward(s, a, xi, exo, a_mean, round_int=round_int, ramp=ramp, sched=sched)
        return p["s_next"], p["r"], p["done"], p["o"]

    def losses(self, p: dict, s0, s1, r, d, o, live, golem=None, huber: float = 0.0) -> dict:
        """Per-sample loss parts of one step (each (B,)): "state" (mean normalised squared delta error over the
        continuous outputs + mean BCE over the bools), "reward" (mean over the terms of the
        normalised squared error), "done" (mean BCE over the learned done terms), "obs" (mean normalised squared error).
        The state and obs parts are masked by live (0 where the step reset). "golem": the margins' mean normalised
        squared error (0 without the head). huber > 0: the state and obs squared errors become Huber (2x, so equal to
        the square below huber normalised units, linear above): one wild window no longer dominates a step."""
        L = self.layout
        tc, tb = L.targets(s0, s1)
        keep = (~p["ow_err"]).to(tc.dtype) if p.get("ow_err") is not None else torch.ones_like(tc[..., :1])
        if self.exact_err.any():  # computed exactly: not learned
            keep = keep * (~self.exact_err).to(tc.dtype)
        kc = keep[..., :L.n_out] if keep.shape[-1] > 1 else keep
        st = (_sq(p["y"] - self.norm_delta.norm(tc), huber) * kc).mean(-1)
        if L.n_bool:
            kb = keep[..., L.n_out:] if keep.shape[-1] > 1 else keep
            st = st + (self._bce(p["logit"], tb, self.cfg["bool_loss"], self.norm_s.mean[L.bool],
                                 self.norm_flip.mean, s0[..., L.bool]) * kb).mean(-1)
        rw = ((p["r_n"] - self.norm_r.norm(r)) ** 2)
        rw = rw[..., self.r_keep.to(rw.device)].mean(-1) if self.exact_rw is not None else rw.mean(-1)
        dn = self._bce(p["done"], d[..., self.done_idx], self.cfg["done_loss"], self.norm_d.mean[:self.n_done]).mean(-1) \
            if self.n_done else torch.zeros_like(rw)
        ob = _sq(p["o_n"] - self.norm_o.norm(o), huber).mean(-1)
        gl = ((p["g_n"] - self.norm_g.norm(golem.clamp(-5, 5))) ** 2).mean(-1) \
            if self.n_golem and golem is not None else torch.zeros_like(rw)
        return dict(state=st * live, reward=rw, done=dn, obs=ob * live, golem=gl)

    def _bce(self, logit, target, kind: str, p_pos, flip_rate=None, current=None):
        """Per-element BCE of a loss kind (see DEFAULTS); p_pos: the training frequency of 1 per column."""
        cap = self.cfg["loss_cap"]
        if kind == "balanced":
            pw = ((1 - p_pos) / p_pos.clamp_min(1e-6)).clamp(1.0, cap)
            return F.binary_cross_entropy_with_logits(logit, target, pos_weight=pw, reduction="none")
        bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
        if kind == "focal":
            pt = torch.exp(-bce)
            return (1 - pt) ** 2 * bce
        if kind == "flip" and current is not None:
            w = (0.5 / flip_rate.clamp_min(1e-6)).clamp(1.0, cap)
            return bce * torch.where((target - current).abs() > 0.5, w, torch.ones_like(w))
        return bce

    def save(self, path: str, extra: dict | None = None):
        torch.save({"schema": self.schema.to_json(), "cfg": self.cfg, "state_dict": self.state_dict(),
                    "extra": extra or {}}, path)

    @staticmethod
    def load(path: str, device="cpu") -> "WorldModel":
        ck = torch.load(path, map_location=device, weights_only=False)
        m = WorldModel(Schema.from_json(ck["schema"]), **ck["cfg"])
        missing, unexpected = m.load_state_dict(ck["state_dict"], strict=False)
        new_norms = [k for k in missing if k.split(".")[0] in ("norm_hint",)]  # added after older checkpoints
        if unexpected or len(missing) != len(new_norms):
            raise RuntimeError(f"checkpoint mismatch: missing {sorted(set(missing) - set(new_norms))}, "
                               f"unexpected {unexpected}")
        return m.to(device)
