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


def _task_file(name: str, rel: str):
    """A task module loaded by file (pure torch: no Isaac)."""
    import importlib.util
    import os
    import sys
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), *rel.split("/"))
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _euler_quat(roll, pitch, yaw):
    """isaaclab quat_from_euler_xyz (w, x, y, z)."""
    cr, sr, cp, sp, cy, sy = (torch.cos(roll / 2), torch.sin(roll / 2), torch.cos(pitch / 2), torch.sin(pitch / 2),
                              torch.cos(yaw / 2), torch.sin(yaw / 2))
    return torch.stack([cy * cr * cp + sy * sr * sp, cy * sr * cp - sy * cr * sp, cy * cr * sp + sy * sr * cp,
                        sy * cr * cp - cy * sr * sp], -1)


def _qrot_inv(q, v):
    w, x, y, z = q.unbind(-1)
    qv = torch.stack([x, y, z], -1)
    tt = 2 * torch.cross(qv, v, dim=-1)
    return v - w.unsqueeze(-1) * tt + torch.cross(qv, tt, dim=-1)


class SensorNoise:
    """The torso IMU's and the encoders' noise on the actors' observations, per rollout (stateful), from
    meta["obs_noise"]["imu"] / ["encoder_offset"] (lowstate_imu.LowstateImu with its nominal cfg) and the run's physics
    dt / decimation:
      base_ang_vel       + the gyro low-pass (imu_filter.GyroLowpass, imported by file: linear, so the noisy minus
                         the clean output is the low-pass of the noise alone) of bias + white noise + vibration, at
                         the physics rate (decimation samples per policy step)
      projected_gravity  the clean vector seen through the bias rotation and a fresh roll / pitch noise rotation
      joint_pos          + each leg joint's encoder offset (rad_by_pattern), drawn per rollout
    Draws per rollout from the cfg ranges (the per-episode draws). Not modelled: the quaternion's lag (<= 5 ms) and the
    offsets' effect on the motors (zero in noise-off data, so outside the world model)."""

    def __init__(self, meta: dict, physics_dt: float, decimation: int, step_dt: float, target_rate_col=None,
                 device="cpu"):
        import re
        self.imu, self.dt, self.dec, self.step_dt = meta["imu"]["cfg"], physics_dt, decimation, step_dt
        self.hz = float(meta["imu"]["gyro_lowpass_hz"])
        self.lp = _task_file("wm_imu_filter", "tasks/locomanip_marl/imu_filter.py")
        terms = [x for x in meta["terms"] if x["corrupted_in_training"]]
        self.gyro = [x["o_slice"][0] for x in terms if x["func"] == "lowstate_gyro"]
        self.grav = [x["o_slice"][0] for x in terms if x["func"] == "lowstate_projected_gravity"]
        self.jpos = [x["o_slice"][0] for x in terms if x["func"] == "joint_pos_rel_measured"]
        lower = _lower_joint_names()
        pats = meta["encoder_offset"]["rad_by_pattern"] or {}
        amp = [next((v for p_, v in pats.items() if re.fullmatch(p_, n)), 0.0) for n in lower]
        self.enc_amp = torch.tensor(amp, device=device)
        self.target_rate_col = target_rate_col
        self.device = device

    def start(self, n: int):
        """Draw the per-rollout parameters and reset the noise filter."""
        c, dev = self.imu, self.device
        u = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(n, *s, device=dev)  # noqa: E731
        deg = math.pi / 180
        b = c["quat_bias_deg"]
        self.bias_q = _euler_quat(*(u(b[k][0] * deg, b[k][1] * deg) for k in ("roll", "pitch", "yaw")))
        center, lim = torch.tensor(c["gyro_bias_center"], device=dev), torch.tensor(c["gyro_bias"], device=dev)
        self.gbias = center + (2 * torch.rand(n, 3, device=dev) - 1) * lim
        self.vgain, self.vhz = u(*c["vibration_gain"]), u(*c["vibration_hz"])
        self.vphase, self.time = u(0.0, 2 * math.pi, 3), torch.zeros(n, device=dev)
        self.axes = torch.tensor(c["vibration_axes"], device=dev)
        self.filt = self.lp.GyroLowpass(self.hz, self.dt, n, dev)
        self.enc = (2 * torch.rand(n, len(self.enc_amp), device=dev) - 1) * self.enc_amp

    def __call__(self, o, s):
        """o with the sensors' noise (one policy step: advances the gyro filter by decimation samples)."""
        c = self.imu
        rate = s[..., self.target_rate_col].detach() if self.target_rate_col is not None else torch.zeros_like(self.time)
        std = c["vibration_per_target_rate"] * self.vgain * rate
        for _ in range(self.dec):
            wave = torch.sin(2 * math.pi * self.vhz.unsqueeze(1) * self.time.unsqueeze(1) + self.vphase)
            u = self.gbias + c["gyro_noise"] * torch.randn_like(self.gbias) + math.sqrt(2.0) * std.unsqueeze(1) \
                * self.axes * wave
            self.filt(u)
            self.time = self.time + self.dt
        g_noise = self.filt.output.to(o.dtype)
        nz = torch.randn(o.shape[0], 2, device=o.device) * (c["quat_noise_deg"] * math.pi / 180)
        q = _qmul_(self.bias_q, _euler_quat(nz[:, 0], nz[:, 1], torch.zeros_like(nz[:, 0])))
        parts, last = [], 0
        edits = sorted([(a, 3, "g") for a in self.gyro] + [(a, 3, "p") for a in self.grav]
                       + [(a, len(self.enc_amp), "e") for a in self.jpos])
        for a, n, kind in edits:
            x = o[..., a:a + n]
            if kind == "g":
                x = x + g_noise
            elif kind == "p":
                x = x + (_qrot_inv(q, x.detach()) - x.detach())
            else:
                x = x + self.enc
            parts += [o[..., last:a], x]
            last = a + n
        parts.append(o[..., last:])
        return torch.cat(parts, -1)


def _qmul_(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _lower_joint_names() -> list:
    """assets/h1_2.py's LOWER_JOINT_NAMES, read from the file's source (the actors' first 12 joint_pos columns)."""
    import ast
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "h1_2.py")
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "LOWER_JOINT_NAMES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("LOWER_JOINT_NAMES not found in assets/h1_2.py")


@dataclasses.dataclass
class ImagineCfg:
    horizon: int = 100            # H (wm_design: 1.0 s at 100 Hz; 64 / 32 as fallbacks)
    trunc: int = 32               # BPTT window (Max 2026-12-15, option b): the rollout's state and LSTM states are
    #                               detached every trunc steps, each window bootstrapped by the critic at its end; 0: none
    gamma: float = 0.99
    gae_lambda: float = 0.95
    sample_actions: bool = True   # reparameterised Gaussian actions (False: the mean)
    ckpt_steps: bool = True       # torch.utils.checkpoint around each imagined step
    max_roll: float | None = None   # overrides of the fall termination's limits; None: the run's env cfg
    max_pitch: float | None = None  # (terminations.fell.params, passed to Imaginer as term_params)
    min_height: float = 0.0       # > 0: a pelvis below this (env frame, m) counts as fallen (contact proxy)
    fall_temp: float = 0.05       # the straight-through hard check's surrogate sigmoid temperature
    ramp: float = 1.0             # the arm goals' ramp (compose)
    detach_flags: str = "state"   # (Max 2026-12-15: "state" is the default) the bool flags' straight-through gradients (the derived golem trip flags amplify
    #                               ~50x): "none"; "state": not through the state they feed back into the next step;
    #                               "state_reward": nor into this step's heads' inputs and the trip terms' penalties
    exact_grad: bool = True       # gradients through the exact arm update (False: its value only)
    sched: dict | None = None     # the exact reward terms' {"lin_std", "ang_std", "accel_scale"} (set from the schedule)
    obs_noise: bool = True        # re-add the actors' observation noise (ObsNoise; needs meta["obs_noise"])
    sensor_noise: bool = True     # the IMU's and the encoders' noise too (SensorNoise; needs the run's env cfg)


def _roll_pitch(q):
    w, x, y, z = q.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1 + 1e-6, 1 - 1e-6))
    return roll, pitch


class Imaginer:
    """Rollouts of the agents through a frozen world model (see the module docstring)."""

    def __init__(self, wm: WorldModel, agents: dict, cfg: ImagineCfg, noise_meta: dict | None = None,
                 term_params: dict | None = None, env_cfg: dict | None = None):
        """noise_meta: the dataset schema's meta["obs_noise"] (default: the world model's schema's). term_params: the
        run's fall termination parameters (schedule.termination_cfg), overridden by cfg.max_roll / max_pitch."""
        self.wm, self.agents, self.cfg = wm, agents, cfg
        tp = term_params or {}
        self.max_roll = cfg.max_roll if cfg.max_roll is not None else tp.get("max_roll")
        self.max_pitch = cfg.max_pitch if cfg.max_pitch is not None else tp.get("max_pitch")
        if self.max_roll is None or self.max_pitch is None:
            raise ValueError("the fall limits: pass term_params (the run's env cfg) or set ImagineCfg.max_roll/max_pitch")
        dev = next(wm.parameters()).device
        meta = noise_meta or wm.schema.meta.get("obs_noise")
        self.noise = ObsNoise(meta if cfg.obs_noise else None, dev)
        self.sensor = None
        if cfg.sensor_noise and meta and env_cfg is not None:
            G = {g.name: g for g in wm.schema.state_groups}
            col = G["env.lowstate_imu.target_rate"].start if "env.lowstate_imu.target_rate" in G else None
            self.sensor = SensorNoise(meta, float(env_cfg["sim"]["dt"]), int(env_cfg["decimation"]),
                                      wm.schema.step_dt, col, dev)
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
        self.keep_actions = None  # a list: rollout keeps each step's actions with their gradients (diagnostic)
        self.trace = None  # a list: each step's termination paths and pelvis (the fall diagnostic)
        self.ref = None  # {uid: Agent}: the anchor's reference actors (frozen; e.g. the initial checkpoint's)
        self.anchor = "kl"  # "kl": KL(pi || pi_ref) of the diagonal Gaussians; "mse": squared distance of the means
        L = wm.layout
        self.bool_cols = L.bool.cpu() if L.n_bool else None
        trips = [i for i, n in enumerate(wm.done_names) if n.startswith("golem_trip_new")]
        self.trip_pos = torch.tensor(trips, dtype=torch.long) if trips else None

    def _o(self, o, u):
        a, n = self.obs[u]
        return o[..., a:a + n]

    def _hard_fall(self, s):
        """(B,) 0/1 with a sigmoid surrogate gradient: the predicted pelvis is tilted or low past the task's limits."""
        c = self.cfg
        roll, pitch = _roll_pitch(s[..., 3:7])
        margin = torch.maximum(roll.abs() - self.max_roll, pitch.abs() - self.max_pitch)
        if c.min_height > 0:
            margin = torch.maximum(margin, c.min_height - s[..., 2])
        soft = torch.sigmoid(margin / c.fall_temp)
        return (margin > 0).to(s.dtype) + soft - soft.detach()

    def _step(self, s, o, h, xi, exo, lam, noise):
        """One imagined step: (s', o', new rnn per agent, per-agent reward, p(terminated), parts) ."""
        acts, new_h = [], {}
        o_noisy = o  # (the noise is added by rollout, outside the checkpointed step: the sensor state is stateful)
        for u in self.uids:
            a, _, _, new_h[u] = self.agents[u].act(self._o(o_noisy, u), h[u], noise[u] if noise is not None else None)
            acts.append(a)
        a = torch.cat(acts, -1)
        if self.keep_actions is not None:  # the gradient-reach diagnostic: dJ/da_t per step (no step checkpointing)
            a.retain_grad()
            self.keep_actions.append(a)
        p = self.wm(s, a, xi, exo, ramp=self.cfg.ramp, sched=self.cfg.sched, exact_grad=self.cfg.exact_grad,
                    detach_flags_heads=self.cfg.detach_flags == "state_reward")
        s1, o1 = p["s_next"], p["o"]
        d = torch.zeros(*s.shape[:-1], self.done_full, device=s.device, dtype=s.dtype)
        pd = torch.sigmoid(p["done"])
        if self.cfg.detach_flags == "state_reward" and self.trip_pos is not None:  # the trip terms' penalties
            pd = pd.index_copy(-1, self.trip_pos.to(s.device), pd[..., self.trip_pos.to(s.device)].detach())
        d = d.index_copy(-1, self.learned_pos.to(s.device), pd)
        hard = self._hard_fall(s1)
        if self.trace is not None:  # the fall diagnostic: which termination path fires, and the pelvis
            roll, pitch = _roll_pitch(s1[..., 3:7])
            fl = torch.sigmoid(p["done"][..., self.fell]) if self.fell is not None else torch.zeros_like(hard)
            self.trace.append({"fell_learned": fl.detach(), "hard": hard.detach(), "height": s1[..., 2].detach(),
                               "roll": roll.detach(), "pitch": pitch.detach()})
        if self.fell is not None:  # the learned fell head or the hard check, whichever is larger
            fi = int(self.learned_pos[self.fell])
            d = d.index_copy(-1, torch.tensor([fi], device=s.device), torch.maximum(d[..., fi], hard).unsqueeze(-1))
        rew, parts = self.compose(p["r"], d, lam, self.cfg.ramp, straight_through=True, parts=True)
        term = d.index_select(-1, self.compose.term_cols.to(s.device)).amax(-1)
        return s1, o1, new_h, rew, term, parts

    def _bootstrap(self, o, lam, value_clamp):
        """{uid: (B,)} agent i's value of the state whose observations are o: V_own_i + lambda_i V_track_j (the
        reward share's critic heads), clamped."""
        crit = self._o(o, "critic")
        V = {u: self.agents[u].values(crit) for u in self.uids}
        if value_clamp is not None:
            V = {u: v.clamp(*value_clamp) for u, v in V.items()}
        out = {}
        for u in self.uids:
            j = self.other.get(u)
            out[u] = V[u][..., 0] + (lam[..., self.lam_order.index(u)] * V[j][..., 1] if j else 0.0)
        return out

    def rollout(self, s, o, xi, rnn: dict | None = None, exo=None, boot_weight: float = 1.0,
                value_clamp: tuple | None = None, action_std: torch.Tensor | None = None):
        """Imagine H steps from states s (B, Ds) whose current observations are o (B, Do) (the recorded obs after the
        step that led to s), with context xi (B, Dxi). Returns a dict: "J" {uid: (B,) objective with bootstrap},
        "rewards" {uid: (H, B)}, "alive" (H+1, B), "own"/"track" {body: (H, B)} (detached), "states" (H+1, B, Ds)
        J is the sum over the BPTT windows (cfg.trunc) of c_w [sum_t gamma^(t-t_w) alive_t/alive_t_w r_t + gamma^L_w
        alive_end/alive_t_w V(s_end)], c_w = gamma^t_w alive_t_w (a constant): each window a short-horizon problem
        with the critic at its end, gradients only inside it (SHAC); trunc = 0: one window, the whole rollout.
        and "obs" (H+1, B, Do) (detached, for the critics), "lam" (B, 2). action_std (B,): the actions' noise std per
        rollout instead of the policy's own (0: the mean). boot_weight scales the critic bootstrap (0
        through the critics' warm-up); value_clamp (lo, hi) clamps the bootstrap values."""
        c, B, dev = self.cfg, s.shape[0], s.device
        exo = torch.zeros(B, self.wm.schema.exo_dim, device=dev) if exo is None else exo
        lam = xi[..., self.lam:self.lam + 2] if self.lam is not None else torch.zeros(B, 2, device=dev)
        h = rnn or {u: self.agents[u].initial_state(B, dev) for u in self.uids}
        if self.sensor is not None:
            self.sensor.start(B)
        alive = torch.ones(B, device=dev)  # survival from the rollout's start (detached: stats, critic targets)
        disc = 1.0
        J = {u: torch.zeros(B, device=dev) for u in self.uids}  # the objective: the windows' sum
        J_noboot = {u: torch.zeros(B, device=dev) for u in self.uids}
        # the current BPTT window: its weight c_w = gamma^t0 alive_t0 (a constant), its own discount and survival
        # relative to its start (with gradients inside the window), its reward sum
        c_w = torch.ones(B, device=dev)
        disc_w, alive_w = 1.0, torch.ones(B, device=dev)
        J_w = {u: torch.zeros(B, device=dev) for u in self.uids}
        out = {"rewards": {u: [] for u in self.uids}, "alive": [alive.detach()], "own": {}, "track": {},
               "states": [s.detach()], "obs": [o.detach()], "lam": lam}
        # the anchor to the reference actors on the imagined states (inputs and LSTM states detached: a regulariser of
        # the policy at the states it visits, not of the states), survival-weighted, averaged over the steps
        anchor = {u: torch.zeros(B, device=dev) for u in self.uids if self.ref is not None and u in self.ref}
        h_ref = {u: tuple(x.detach().clone() for x in h[u]) for u in anchor}
        for t in range(c.horizon):
            noise = {u: torch.randn(B, self.acts[u][1], device=dev) for u in self.uids} if c.sample_actions else None
            if action_std is not None:  # a given per-rollout action noise std (e.g. a collector's scheme)
                noise = {}
                for u in self.uids:
                    ag = self.agents[u]
                    std_u = ag.policy.log_std_parameter.detach().clamp(*ag.log_std_bounds).exp()
                    noise[u] = torch.randn(B, self.acts[u][1], device=dev) * action_std.view(-1, 1) / std_u
            flat_h = [x for u in self.uids for x in h[u]]

            def f(s_, o_, *hh, _noise=noise):
                hd = {u: (hh[2 * i], hh[2 * i + 1]) for i, u in enumerate(self.uids)}
                s1, o1, nh, rew, term, parts = self._step(s_, o_, hd, xi, exo, lam, _noise)
                return (s1, o1, rew, term, *[x for u in self.uids for x in nh[u]],
                        *[parts[k][b] for k in ("own", "track") for b in self.compose.bodies])

            o_in = self.noise(o)  # the actors see noisy observations; the critics the clean ones
            if self.sensor is not None:
                o_in = self.sensor(o_in, s)
            for u in anchor:
                x = self._o(o_in, u).detach()
                _, m, ls, _ = self.agents[u].act(x, tuple(z.detach() for z in h[u]))
                with torch.no_grad():
                    _, m0, ls0, h_ref[u] = self.ref[u].act(x, h_ref[u])
                if self.anchor == "kl":
                    dist = (ls0 - ls + (torch.exp(2 * ls) + (m - m0) ** 2) / (2 * torch.exp(2 * ls0)) - 0.5).sum(-1)
                else:
                    dist = ((m - m0) ** 2).mean(-1)
                anchor[u] = anchor[u] + alive.detach() * dist / c.horizon
            res = checkpoint(f, s, o_in, *flat_h, use_reentrant=False) if c.ckpt_steps else f(s, o_in, *flat_h)
            s, o, rew, term = res[:4]
            if c.detach_flags in ("state", "state_reward") and self.bool_cols is not None:  # flags fed back as values
                s = s.index_copy(-1, self.bool_cols.to(s.device), s[..., self.bool_cols.to(s.device)].detach())
            nh = res[4:4 + 2 * len(self.uids)]
            h = {u: (nh[2 * i], nh[2 * i + 1]) for i, u in enumerate(self.uids)}
            pr = res[4 + 2 * len(self.uids):]
            nb = len(self.compose.bodies)
            for i, b in enumerate(self.compose.bodies):
                out["own"].setdefault(b, []).append(pr[i].detach())
                out["track"].setdefault(b, []).append(pr[nb + i].detach())
            for k, u in enumerate(self.uids):
                J_w[u] = J_w[u] + disc_w * alive_w * rew[..., k]
                J_noboot[u] = J_noboot[u] + disc * alive * rew[..., k].detach()
                out["rewards"][u].append(rew[..., k].detach())
            alive = alive * (1.0 - term.detach())
            alive_w = alive_w * (1.0 - term)
            disc *= c.gamma
            disc_w *= c.gamma
            out["alive"].append(alive.detach())
            out["states"].append(s.detach())
            out["obs"].append(o.detach())
            last = t + 1 == c.horizon
            if last or (c.trunc > 0 and (t + 1) % c.trunc == 0):  # close the window: bootstrap at its end
                boot = self._bootstrap(o, lam, value_clamp)
                for u in self.uids:
                    J[u] = J[u] + c_w * (J_w[u] + boot_weight * disc_w * alive_w * boot[u])
                if not last:  # the next window starts here, its state and LSTM states detached
                    c_w = c_w * disc_w * alive_w.detach()
                    disc_w, alive_w = 1.0, torch.ones(B, device=dev)
                    J_w = {u: torch.zeros(B, device=dev) for u in self.uids}
                    s, o = s.detach(), o.detach()
                    h = {u: tuple(x.detach() for x in h[u]) for u in self.uids}
        out["J_noboot"] = J_noboot
        out["anchor"] = anchor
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
