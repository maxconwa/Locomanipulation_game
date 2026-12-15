"""The arms' base controller's per-step joint solve for the world model: a hint input, or the exact update.

Each step the task (mdp/commands.py, ArmTargetsCommand._update_command) moves seed_q a few coupled damped-least-squares
iterations (step_solve_iters) toward believed_b, inside the solve bounds, for the envs in arm_mode without a rest
goal; seed_error is then the solution's worst wrist position error. This module runs the SAME solve
(mdp/arm_kinematics.py's ArmKinematics.solve, loaded from its file so no Isaac import happens) on a state batch, in
torch, and returns hint = solve(believed_b, seed_q) - seed_q (0 where the task does not solve).

The model still predicts seed_q itself (Max: the model learns everything); the hint is only an input (WorldModel
switch dls_hint). It uses the state's believed_b, i.e. the goal in the pelvis frame BEFORE this step's motion: the
task re-expresses the goal in the new pelvis frame first, so the hint is one step stale where the pelvis moves.

exact_next() is the whole per-step update on a predicted next state (WorldModel dls_hint="exact", Max 2026-12-14:
compute seed_q exactly, not learn it): believed_b, seed_q and seed_error at t+1, from the predicted root pose and s.

The solve's settings: schema.meta["arm_ik"] if the collector wrote it, else ArmIKCfg's defaults (the paper task's
values: ArmTargetsCommandCfg's solve settings, and the solve bounds as the goal pool cache records them).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import sys

import torch

from .schema import Schema

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ARM_KIN = os.path.join(_PKG, "tasks", "locomanip_marl", "mdp", "arm_kinematics.py")
_GOLEM = os.path.join(_PKG, "tasks", "locomanip_marl", "golem_safety.py")
_ASSETS = os.environ.get("CL_ASSETS_DIR", "/home/max/Locomanipulation_game/third_party/CL_Assets")


def _arm_kinematics_module(name: str = "wm_arm_kinematics"):
    """mdp/arm_kinematics.py by file (pure torch + yaml): importing it through the package would load Isaac."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _ARM_KIN)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # (torch.compile looks modules up by name)
    spec.loader.exec_module(mod)
    return mod


def _gradient_safe_module():
    """A second copy of mdp/arm_kinematics.py whose two module-level rotation helpers have finite derivatives
    everywhere (sqrt / norm at 0 give inf and NaN gradients: the solve's backward was non-finite for ~60% of envs). Used
    only for the GRADIENT of the exact update (straight-through: the value is always the unmodified task code's)."""
    mod = _arm_kinematics_module("wm_arm_kinematics_grad")
    if getattr(mod, "_gradient_safe", False):
        return mod
    mod._gradient_safe = True
    eps = 1e-12

    def quat_from_matrix(R):
        m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
        w = 0.5 * torch.sqrt((1 + m00 + m11 + m22).clamp(min=0) + eps)
        x = 0.5 * torch.sqrt((1 + m00 - m11 - m22).clamp(min=0) + eps).copysign(R[..., 2, 1] - R[..., 1, 2])
        y = 0.5 * torch.sqrt((1 - m00 + m11 - m22).clamp(min=0) + eps).copysign(R[..., 0, 2] - R[..., 2, 0])
        z = 0.5 * torch.sqrt((1 - m00 - m11 + m22).clamp(min=0) + eps).copysign(R[..., 1, 0] - R[..., 0, 1])
        q = torch.stack([w, x, y, z], dim=-1)
        return q / q.norm(dim=-1, keepdim=True)

    def rotation_error(R_goal, R):
        q = quat_from_matrix(R_goal @ R.transpose(-1, -2))
        v = q[..., 1:]
        s = torch.sqrt((v * v).sum(-1, keepdim=True) + eps)
        return v / s * (2.0 * torch.atan2(s, q[..., :1]))

    mod.quat_from_matrix, mod.rotation_error = quat_from_matrix, rotation_error
    return mod


def _qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _qconj(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def _qrot(q, v):
    return _qmul(_qmul(q, torch.cat([torch.zeros_like(v[..., :1]), v], -1)), _qconj(q))[..., 1:]


def _yaw(q):
    """The heading part of (w, x, y, z) quaternions (isaaclab yaw_quat)."""
    w, x, y, z = q.unbind(-1)
    half = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) / 2
    return torch.stack([half.cos(), torch.zeros_like(half), torch.zeros_like(half), half.sin()], -1)


def _sanitize_grad(x):
    """x, with non-finite entries of its incoming gradient set to 0."""
    if x.requires_grad:
        x = x.clone()
        x.register_hook(lambda g: torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0))
    return x


def _golem_safety_module():
    """tasks/locomanip_marl/golem_safety.py by file. It imports isaaclab.utils only for @configclass: without Isaac
    (no pxr) a stand-in whose configclass is the identity is put in sys.modules for the import and taken out after."""
    name = "wm_golem_safety"
    if name in sys.modules:
        return sys.modules[name]
    stub = {}
    try:
        import isaaclab.utils  # noqa: F401
    except Exception:  # no Isaac here
        import types
        root, utils = types.ModuleType("isaaclab"), types.ModuleType("isaaclab.utils")
        utils.configclass, root.utils = (lambda c: c), utils
        stub = {"isaaclab": root, "isaaclab.utils": utils}
        for k in stub:
            sys.modules.pop(k, None)
        sys.modules.update(stub)
    try:
        spec = importlib.util.spec_from_file_location(name, _GOLEM)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        for k, v in stub.items():
            if sys.modules.get(k) is v:
                del sys.modules[k]
    return mod


def posture_bounds(cfg: "ArmIKCfg", names: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """(15,), (15,): the arm action's posture clamp (IKPostureArmAction._ik_lower / _ik_upper), as the task builds it:
    position_bounds = the hard limits (the URDF's) less GOLEM's target clip, narrowed to golem_safety.position_envelope
    (the env cfg feeds it as joint_limits), then limit_margin inside. The envelope comes from the task's own code."""
    import re
    import types
    import xml.etree.ElementTree as ET
    gs = _golem_safety_module()
    env = gs.position_envelope(types.SimpleNamespace(position_margin=cfg.golem_position_margin,
                                                     joint_position_margins=dict(cfg.golem_joint_margins)))
    joints = {j.get("name"): j for j in ET.parse(cfg.urdf).getroot().findall("joint")}
    lo, hi = [], []
    for n in names:
        lim = joints[n].find("limit")
        low, high = float(lim.get("lower")) + gs.GOLEM_TARGET_CLIP, float(lim.get("upper")) - gs.GOLEM_TARGET_CLIP
        if n in env:
            low, high = max(low, env[n][0]), min(high, env[n][1])
        lo.append(low + cfg.limit_margin)
        hi.append(high - cfg.limit_margin)
    return torch.tensor(lo), torch.tensor(hi)


UPPER_JOINTS = ["torso_joint"] + [f"{a}_{j}_joint" for a in ("left", "right") for j in
                                  ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll",
                                   "wrist_pitch", "wrist_yaw")]


@dataclasses.dataclass
class _ImplicitSolve(torch.autograd.Function):
    """The per-step solve's gradient by linearisation at its solution q1 (the implicit-function gradient of one damped
    least-squares step, Max 2026-12-15, option c), instead of backpropagating through the task's unrolled iterations
    (which amplified the gradient ~1.8x per imagined step). With J the coupled, row-weighted wrist Jacobian at q1, W_q
    the joint weights (the torso's torso_weight) and K = W_q J^T (J W_q J^T + damping^2 I)^-1 (the damped
    pseudo-inverse the solve steps with):
        dq1/d(goal)  = K d(err)/d(goal)              err = the weighted wrist position / rotation error at q1
        dq1/dq0      = (I - K J)^iters               each iteration contracts (eigenvalues in [0, 1])
    Joints at a bound of the solve (within 1e-4) get no gradient (they are pinned by the clamp). The torso's nullspace
    pull and the max_step clamp are not in the gradient. The forward value is the task's (passed in)."""

    @staticmethod
    def forward(ctx, b, q0, q_val, hint, ramp):
        ctx.hint, ctx.ramp = hint, ramp
        ctx.save_for_backward(b, q0, q_val)
        return q_val.clone()

    @staticmethod
    def backward(ctx, g):
        b, q0, q1 = ctx.saved_tensors
        h, c = ctx.hint, ctx.hint.cfg
        kin = h.kin_grad
        mod = sys.modules["wm_arm_kinematics_grad"]
        ramp = ctx.ramp
        if torch.is_tensor(ramp):
            lows, highs = zip(*(h.bounds(float(v)) for v in ramp.reshape(-1).tolist()))
            low, high = torch.stack(lows), torch.stack(highs)
        else:
            low, high = h.bounds(1.0 if ramp is None else ramp)
        with torch.no_grad():
            q1d = q1.detach()
            p_t, R_t = kin._torso_frame(q1d[:, 0])
            p, R = kin._arm_links_from_torso(q1d[:, 1:].reshape(-1, 2, 7), p_t, R_t)
            W = torch.tensor([1, 1, 1, c.rot_weight, c.rot_weight, c.rot_weight], device=q1.device,
                             dtype=q1.dtype).repeat(2)
            J = kin._coupled_jacobian(p_t, R_t, p, R) * W.view(1, 12, 1)  # (B, 12, 15)
            wq = torch.ones(15, device=q1.device, dtype=q1.dtype)
            wq[0] = c.torso_weight
            Jw = J * wq.view(1, 1, 15)
            A = J @ Jw.transpose(-1, -2) + (c.damping ** 2) * torch.eye(12, device=q1.device, dtype=q1.dtype)
            At = A.transpose(-1, -2)
            free = ((q1d > low + 1e-4) & (q1d < high - 1e-4)).to(g.dtype)
            gf = g * free
            # K^T g = A^-T (Jw g): the weighted error's sensitivity
            y = torch.linalg.solve(At, (Jw @ gf.unsqueeze(-1))).squeeze(-1)  # (B, 12)
            gq = gf
            for _ in range(c.iters):  # g^T (I - K J): g - J^T (K^T g)
                yq = torch.linalg.solve(At, (Jw @ gq.unsqueeze(-1))).squeeze(-1)
                gq = (gq - (J.transpose(-1, -2) @ yq.unsqueeze(-1)).squeeze(-1)) * free
        gb = None
        if ctx.needs_input_grad[0]:
            with torch.enable_grad():
                bb = b.detach().requires_grad_(True)
                goal = bb.reshape(-1, 2, 7)
                Rg = mod.matrix_from_quat(goal[..., 3:])
                err = torch.cat([torch.cat([goal[:, a, :3] - p[:, a, 6], mod.rotation_error(Rg[:, a], R[:, a, 6])], -1)
                                 for a in (0, 1)], -1) * W
                gb, = torch.autograd.grad((err * y).sum(), bb)
        return gb, gq if ctx.needs_input_grad[1] else None, None, None, None


@dataclasses.dataclass
class ArmIKCfg:
    """The per-step solve's settings (LocoManip-Marl-Paper-v0's ArmTargetsCommandCfg / locomanip_marl_env_cfg)."""
    urdf: str = os.path.join(_ASSETS, "ros_assets", "h1_2_magpie.urdf")
    spheres: str = os.path.join(_ASSETS, "curobo_assets", "h1_2_magpie_curobo.yml")
    torso_q: float = 0.0
    # soft limits less joint_range_margin 0.03, with ARM_SOLVE_LIMIT_OVERRIDES ([torso, left 7, right 7])
    low: tuple = (-2.085, -2.8745, -0.05, -2.3465, -0.75, -2.692, -0.38625, -1.139,
                  -2.8745, -3.191, -2.6965, -0.75, -2.431999, -0.38625, -1.139)
    high: tuple = (2.085, 1.3045, 3.191, 2.6965, 2.944, 2.431999, 0.38625, 1.139,
                   1.3045, 0.05, 2.3465, 2.944, 2.692, 0.38625, 1.139)
    stance_height: float = 0.9798  # STANCE_PELVIS_HEIGHT (the stance frame's height over the ground)
    ground_height: float = 0.0     # flat terrain: the ground under the pelvis (v3 checks to 4e-6 m with 0)
    iters: int = 3          # step_solve_iters
    # the arm action's posture clamp (posture_bounds): IKPostureArmActionCfg.limit_margin, GolemEstopCfg's margins
    limit_margin: float = 0.05
    golem_position_margin: float = 0.02   # GOLEM_TARGET_MARGIN
    golem_joint_margins: tuple = ((".*_ankle_roll_joint", (0.04, 0.04)), (".*_(shoulder|elbow|wrist)_.*", (0.1, 0.1)))
    damping: float = 0.05
    rot_weight: float = 0.5
    torso_weight: float = 0.1
    torso_center_gain: float = 0.3


class DLSHint:
    """hint(s) -> (B, 15): the task's per-step seed_q solve from the state, minus seed_q (0 where not solved)."""

    PREFIX = "env.command_manager._terms[arm_targets]."

    def __init__(self, schema: Schema, device="cpu", cfg: ArmIKCfg | None = None):
        meta = schema.meta.get("arm_ik", {}) if isinstance(schema.meta, dict) else {}
        self.cfg = cfg or ArmIKCfg(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in meta.items()
                                       if k in {f.name for f in dataclasses.fields(ArmIKCfg)}})
        G = {g.name: g for g in schema.state_groups}
        col = lambda n: G[self.PREFIX + n].start  # noqa: E731
        self.q0, self.b0, self.arm, self.rest = col("seed_q"), col("believed_b"), col("arm_mode"), col("rest_goal")
        self._g = {n: col(n) for n in ("goal_v", "seed_error")}
        self.kin = _arm_kinematics_module().ArmKinematics(self.cfg.urdf, self.cfg.spheres, device=str(device),
                                                          torso_q=self.cfg.torso_q)
        self.kin_grad = _gradient_safe_module().ArmKinematics(self.cfg.urdf, self.cfg.spheres, device=str(device),
                                                               torso_q=self.cfg.torso_q)
        self.grad_mode = "implicit"  # the exact update's gradient: "implicit" (default) or "unrolled"
        self.low = torch.tensor(self.cfg.low, device=device)
        self.high = torch.tensor(self.cfg.high, device=device)
        self.p_low, self.p_high = (b.to(device) for b in posture_bounds(self.cfg, UPPER_JOINTS))
        from .schedule import _ramp_module
        self._torso_bounds, self._bounds_cache = _ramp_module().torso_bounds, {}
        self.posture0 = G["env.action_manager._terms[arm_pos]._posture"].start if \
            "env.action_manager._terms[arm_pos]._posture" in G else None

    def posture_next(self, s):
        """_posture(t+1), (B, 15): IKPostureArmAction.process_actions at step t clamps the CURRENT seed_q (s's) into
        the posture bounds, for every env."""
        q = s[..., self.q0:self.q0 + 15]
        return torch.maximum(torch.minimum(q, self.p_high), self.p_low)

    def bounds(self, ramp: float = 1.0):
        """ArmTargetsCommand._step_bounds: the solve bounds with the torso's range scaled about its default angle by
        torso_range_scale = the arm goals' ramp (warm_start_torso_hold; mdp/warm_start_ramp.torso_bounds, loaded once
        at construction); ramp >= 1: the full range. Cached per value (torch.compile then sees constants)."""
        ramp = float(ramp)
        if ramp >= 1.0:
            return self.low, self.high
        if ramp not in self._bounds_cache:
            self._bounds_cache[ramp] = self._torso_bounds(self.low, self.high, self.cfg.torso_q, ramp)
        return self._bounds_cache[ramp]

    def solve_ramped(self, believed_b, seed_q, ramp=None, kin=None):
        """The solve with the torso range at ramp: None / a float for the batch, or a (B,) tensor (one solve per
        distinct value, selected per row: the task's bounds are per batch)."""
        if ramp is None or not torch.is_tensor(ramp):
            return self.solve(believed_b, seed_q, kin, self.bounds(1.0 if ramp is None else ramp))
        values = torch.unique(ramp.detach().reshape(-1))
        if len(values) == 1:
            return self.solve(believed_b, seed_q, kin, self.bounds(float(values[0])))
        out = None
        for v in values.tolist():
            q = self.solve(believed_b, seed_q, kin, self.bounds(v))
            m = (ramp.reshape(-1, 1) == v)
            out = q if out is None else torch.where(m, q, out)
        return out

    def solve(self, believed_b, seed_q, kin=None, bounds=None):
        """The task's per-step solve: (B, 15) joint angles from seed_q toward believed_b (B, 14), inside bounds
        (default: the full ranges)."""
        c = self.cfg
        low, high = bounds if bounds is not None else (self.low, self.high)
        return (kin or self.kin).solve(believed_b.reshape(-1, 2, 7), seed_q, low, high, iters=c.iters, damping=c.damping,
                              rot_weight=c.rot_weight, torso_weight=c.torso_weight,
                              torso_center_gain=c.torso_center_gain)

    def seed_error(self, believed_b, q):
        """The solution's worst wrist position error (m), as the task records seed_error."""
        p, _ = self.kin._arm_links(q)
        return (p[:, :, 6] - believed_b.reshape(-1, 2, 7)[..., :3]).norm(dim=-1).amax(dim=1)

    def exact_next(self, s, s_next, grad: bool = True, ramp=None):
        """The task's per-step update (ArmTargetsCommand._update_command) on a predicted next state: (believed_b,
        seed_q, seed_error) at t+1, (B, 14), (B, 15), (B, 1). Where the task solves (arm_mode, no rest goal, from s):
        believed_b(t+1) = the goal_v riding on the stance frame (the pelvis's position at stance_height over the ground,
        its heading) re-expressed in the pelvis frame of s_next's root pose; seed_q(t+1) = the solve from seed_q(t)
        toward it; seed_error(t+1) = the solution's worst wrist position error. Elsewhere believed_b and seed_q are
        unchanged and seed_error is 0. Differentiable in s_next's root pose and in s (non-finite gradients that the
        solve's sqrt / norm at zero can produce are zeroed at its inputs); grad=False: no gradient (the model fit).
        ramp: the arm goals' ramp (the torso range's scale in the solve bounds; a float or (B,)); None: 1."""
        if not grad:
            with torch.no_grad():
                return self.exact_next(s.detach(), s_next.detach(), True, ramp)
        G = self._g
        q = s[..., self.q0:self.q0 + 15]
        b0 = s[..., self.b0:self.b0 + 14]
        goal = s[..., G["goal_v"]:G["goal_v"] + 14].reshape(-1, 2, 7)
        on = ((s[..., self.arm] > 0.5) & (s[..., self.rest] < 0.5)).unsqueeze(-1)
        rp, rq = s_next[..., 0:3], s_next[..., 3:7]
        sp = torch.cat([rp[..., :2], torch.full_like(rp[..., 2:], self.cfg.ground_height + self.cfg.stance_height)], -1)
        yq = _yaw(rq).unsqueeze(1).expand_as(goal[..., 3:])
        wp = sp.unsqueeze(1) + _qrot(yq, goal[..., :3])
        wq = _qmul(yq, goal[..., 3:])
        iq = _qconj(rq).unsqueeze(1).expand_as(wq)
        bq = _qmul(iq, wq)
        bq = bq * torch.where(bq[..., :1] < 0, -1.0, 1.0)
        b1 = torch.cat([_qrot(iq, wp - rp.unsqueeze(1)), bq], -1).reshape(-1, 14)
        b1 = torch.where(on, b1, b0)
        b_in, q_in = _sanitize_grad(b1), _sanitize_grad(q)
        with torch.no_grad():  # the value: the task's own code
            q_val = self.solve_ramped(b_in, q_in, ramp)
        if torch.is_grad_enabled() and (b_in.requires_grad or q_in.requires_grad):
            if self.grad_mode == "implicit":  # the linearised gradient at the solution (Max's decision c)
                q_val = _ImplicitSolve.apply(b_in, q_in, q_val, self, ramp)
            else:  # "unrolled": backprop through the iterations (gradient-safe helpers; explodes over long horizons)
                q_g = q_in + torch.zeros_like(q_in).index_fill(-1, torch.tensor([0], device=q.device), 1e-6) \
                    * (q_in[..., :1].abs() < 1e-6)
                q_s = self.solve_ramped(b_in, q_g, ramp, self.kin_grad)
                q_val = q_s + (q_val - q_s).detach()
        q1 = torch.where(on, q_val, q)
        e1 = torch.where(on, self.seed_error(b_in, q1).unsqueeze(-1), torch.zeros_like(q[..., :1]))
        return b1, q1, e1

    def __call__(self, s, believed_b=None):
        """(B, 15) hint for states s (B, Ds); believed_b overrides the state's (e.g. the next state's, for checks)."""
        q = s[..., self.q0:self.q0 + 15]
        b = s[..., self.b0:self.b0 + 14] if believed_b is None else believed_b
        on = ((s[..., self.arm] > 0.5) & (s[..., self.rest] < 0.5)).unsqueeze(-1)
        q_new = self.solve(b, q)
        return torch.where(on, q_new - q, torch.zeros_like(q))
