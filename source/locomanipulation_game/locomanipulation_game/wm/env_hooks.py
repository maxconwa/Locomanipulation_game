"""The simulator side of the world model's data contract (wm/schema.py): what one env step records.

WMRecorder(env) attaches to an already-built LocoManipMarlEnv (the unwrapped env) at the INSTANCE level: it wraps
env.step and env._get_rewards and each command term's compute / _resample with functions that call the originals
unchanged and only read (clone) tensors. The task's files are not edited. Two things it does that could in principle
touch the env: it recomputes the observation groups without noise (each term's noise cfg set to None for the call and
the CUDA RNG state saved and restored around it, so the env's random stream is the same as without the recorder), and
it reads PhysX's masses and materials once (env.physx_body_props, cached by the env itself).

The state s is not hand-written: discover() walks the env's object graph (the env's attributes, the managers and
their class-based terms, the scene's articulation, actuators and sensors, lowstate_imu, golem_monitor, the prepose
term, ...) and lists every torch tensor whose leading dimension is num_envs, by attribute path. Every discovered path
must have a decision in wm/state_spec.py (s, xi, or denied with a reason): a path the spec doesn't list fails loudly
(SpecError), so the state vector stays auditable and its dimension stable across runs. scripts/wm/discover.py runs the
discovery and the empirical classification (static / reset-only / evolving) that the spec was written from.

Paths: "env.a.b[key]@term.c", where [key] indexes a dict or list and @term picks a manager's class-based term by name
(RewardManager / TerminationManager: "@name"; EventManager: "@mode/name"; ObservationManager: "@group/name").
Paths are re-resolved every step: several attributes are rebound each step (IKPostureArmAction._residual,
LowstateImu._quat_hist, GyroLowpass._y, env.golem_tripped_by, ...), so a tensor captured once would go stale.
"""

from __future__ import annotations

import dataclasses
import re
from collections import OrderedDict
from typing import Any

import torch

from .schema import Group, Schema

# Object types whose attributes are walked: this repo's and Isaac Lab's, minus the configs, the sim, the markers
_WALK_MODULES = ("locomanipulation_game", "isaaclab")
_SKIP_MODULES = ("isaaclab.sim", "isaaclab.markers", "isaaclab.envs.ui", "isaaclab.ui")
_SKIP_ATTRS = {"cfg", "sim", "_sim", "_env", "viewport_camera_controller", "_window", "_ui_window", "render_mode",
               "_kin", "_lib", "_sampler", "_pos", "_vel", "_tau", "_col"}  # static helpers (no per-env state)

# The env's own shortcuts to objects the managers and the scene own: skipped so each tensor gets its canonical path
# (command_manager._terms[arm_targets], scene._articulations[robot], event_manager@reset/prepose, ...)
_ENV_ALIASES = {"_arm_command", "_legs_term", "_delay_terms", "_robot", "reward_share", "_prepose", "hip_roll_drive"}

_TOKEN = re.compile(r"\.([A-Za-z_]\w*)|\[([^\]]+)\]|@([^.\[@]+)")


class SpecError(RuntimeError):
    """A discovered per-env tensor the state spec doesn't list (or a listed one that is gone)."""


"""
Paths.
"""


def parse_path(path: str) -> list[tuple[str, Any]]:
    """"env.a[b]@c.d" -> [("attr", "a"), ("key", "b"), ("term", "c"), ("attr", "d")]."""
    if not path.startswith("env"):
        raise ValueError(f"path {path!r} does not start at env")
    tokens, pos, rest = [], 3, path
    while pos < len(rest):
        m = _TOKEN.match(rest, pos)
        if m is None:
            raise ValueError(f"bad path {path!r} at {rest[pos:]!r}")
        attr, key, term = m.groups()
        if attr is not None:
            tokens.append(("attr", attr))
        elif key is not None:
            tokens.append(("key", int(key) if key.lstrip("-").isdigit() else key))
        else:
            tokens.append(("term", term))
        pos = m.end()
    return tokens


def _term_lists(manager) -> dict[str, Any]:
    """A manager's class-based terms by token name: "name", "mode/name" or "group/name" -> the term instance."""
    out = {}
    if hasattr(manager, "_term_names") and hasattr(manager, "_term_cfgs") and isinstance(manager._term_cfgs, list):
        for name, cfg in zip(manager._term_names, manager._term_cfgs):
            out[name] = cfg.func
    for names_attr, cfgs_attr in (("_mode_term_names", "_mode_term_cfgs"),
                                  ("_group_obs_term_names", "_group_obs_term_cfgs")):
        names, cfgs = getattr(manager, names_attr, None), getattr(manager, cfgs_attr, None)
        if isinstance(names, dict) and isinstance(cfgs, dict):
            for group, group_names in names.items():
                for name, cfg in zip(group_names, cfgs[group]):
                    out[f"{group}/{name}"] = cfg.func
    return {k: v for k, v in out.items() if not _is_function(v)}


def _is_function(obj) -> bool:
    return type(obj).__name__ in ("function", "builtin_function_or_method", "method")


def resolve(env, tokens: list[tuple[str, Any]]):
    """The object a parsed path points at now."""
    obj = env
    for kind, value in tokens:
        if kind == "attr":
            obj = getattr(obj, value)
        elif kind == "key":
            obj = obj[value]
        else:
            obj = _term_lists(obj)[value]
    return obj


"""
Discovery.
"""


def _walkable(obj) -> bool:
    mod = type(obj).__module__ or ""
    name = type(obj).__name__
    if name.endswith("Cfg") or name.endswith("Cfg_"):
        return False
    if any(mod.startswith(m) for m in _SKIP_MODULES):
        return False
    return any(mod.startswith(m) for m in _WALK_MODULES)


def walk(env, max_depth: int = 9) -> tuple["OrderedDict[str, torch.Tensor]", "OrderedDict[str, Any]"]:
    """(every torch tensor reachable from env whose leading dim is env.num_envs, by path; every object walked, by
    path). Breadth first, attributes in sorted order, each object once (its first path)."""
    n = env.num_envs
    found: OrderedDict[str, torch.Tensor] = OrderedDict()
    objects: OrderedDict[str, Any] = OrderedDict([("env", env)])
    seen: set[int] = {id(env.sim)} if hasattr(env, "sim") else set()
    queue: list[tuple[str, Any, int]] = [("env", env, 0)]
    seen.add(id(env))
    while queue:
        path, obj, depth = queue.pop(0)
        children: list[tuple[str, Any]] = []
        if isinstance(obj, dict):
            children = [(f"{path}[{k}]", v) for k, v in obj.items() if isinstance(k, (str, int))]
        elif isinstance(obj, (list, tuple)):
            children = [(f"{path}[{i}]", v) for i, v in enumerate(obj)]
        else:
            attrs = getattr(obj, "__dict__", None)
            if attrs is None and dataclasses.is_dataclass(obj):
                attrs = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
            for k in sorted(attrs or {}):
                if k in _SKIP_ATTRS or (obj is env and k in _ENV_ALIASES):
                    continue
                children.append((f"{path}.{k}", attrs[k]))
            for name, term in _term_lists(obj).items():
                children.append((f"{path}@{name}", term))
        for child_path, value in children:
            if isinstance(value, torch.Tensor):
                if value.ndim >= 1 and value.shape[0] == n and child_path not in found:
                    found[child_path] = value
                continue
            if depth + 1 > max_depth or id(value) in seen:
                continue
            if isinstance(value, (dict, list, tuple)) or _walkable(value):
                seen.add(id(value))
                objects[child_path] = value
                queue.append((child_path, value, depth + 1))
    return found, objects


def discover(env, max_depth: int = 9) -> "OrderedDict[str, torch.Tensor]":
    """Every torch tensor reachable from env whose leading dim is env.num_envs, by path (walk)."""
    return walk(env, max_depth)[0]


"""
The explicit physics groups (not walked: PhysX holds them) and the step's records.
"""


def physics_state(env) -> "OrderedDict[str, torch.Tensor]":
    """The articulation's state as PhysX steps it (reduced coordinates: root pose and twist, every joint's position
    and velocity, the grippers' included). Root position relative to the env's origin."""
    data = env.scene["robot"].data
    return OrderedDict([
        ("physics/root_pos_env", data.root_pos_w - env.scene.env_origins),
        ("physics/root_quat_w", data.root_quat_w),
        ("physics/root_lin_vel_w", data.root_lin_vel_w),
        ("physics/root_ang_vel_w", data.root_ang_vel_w),
        ("physics/joint_pos", data.joint_pos),
        ("physics/joint_vel", data.joint_vel),
    ])


def physx_context(env) -> "OrderedDict[str, torch.Tensor]":
    """The per-env physics draws PhysX holds (the startup events'): every body's mass and every shape's static and
    dynamic friction and restitution, read once (the env caches them while no reset event redraws them)."""
    masses, materials = env.physx_body_props()
    return OrderedDict([
        ("physx/masses", masses.to(env.device).float()),
        ("physx/materials", materials.to(env.device).float().reshape(env.num_envs, -1)),
        ("scene/env_origins", env.scene.env_origins.float()),
    ])


def arm_ik_meta(env) -> dict:
    """The arm command's per-step solve and the arm action's posture clamp as the live env runs them (dls_hint.ArmIKCfg's
    fields): the solve bounds (ArmTargetsCommand._solve_low / _solve_high, full torso range), the torso's default angle,
    the solve's settings, the stance height and IKPostureArmAction._ik_lower / _ik_upper. From the task's own objects:
    the measured joint stops or the URDF's, whichever the run uses."""
    arm = env.command_manager.get_term("arm_targets")
    act = env.action_manager.get_term("arm_pos")
    c = arm.cfg
    cols = getattr(act, "_upper_cols", None) or list(range(act._ik_lower.shape[1]))
    return {"torso_q": float(arm._default_arm_q[0]), "low": arm._solve_low.tolist(), "high": arm._solve_high.tolist(),
            "stance_height": float(c.stance_height), "iters": int(c.step_solve_iters), "damping": float(c.solve_damping),
            "rot_weight": float(c.solve_rot_weight), "torso_weight": float(c.solve_torso_weight),
            "torso_center_gain": float(c.solve_torso_center_gain),
            "posture_low": act._ik_lower[0, cols].tolist(), "posture_high": act._ik_upper[0, cols].tolist()}


def _kind(name: str, t: torch.Tensor) -> str:
    if t.dtype == torch.bool:
        return "bool"
    if not t.is_floating_point():
        return "int"
    if "quat" in name and t.shape[-1] == 4:
        return "quat"
    return "float"


def _flat(t: torch.Tensor, device=None) -> torch.Tensor:
    t = t.reshape(t.shape[0], -1).float()
    return t if device is None else t.to(device)


class WMRecorder:
    """Records each env step as the data contract (wm/schema.py) lays it out. Attach once, after the env is built:

        rec = WMRecorder(env.unwrapped)
        ... env.step(actions) as ever; after each step rec.last holds the step's {"s", "a", ..., "env_reward"}

    `spec` is wm/state_spec.SPEC (path -> "s" | "xi" | "deny: <reason>" | "static: <reason>"), `transforms`
    state_spec.TRANSFORMS (path -> "ring:<slot attribute>": a ring buffer stored oldest first; "minus_origin:<k>":
    world positions, the first k columns relative to the env's origin; "zeros_like:<path>": zeros of that path's
    shape where the cfg leaves the tensor None), `exo_fields`
    state_spec.EXO (command term -> its attributes a mid-episode draw writes). check=False skips the spec check
    (the discovery script). xi_mode "compact" (default): xi is wm/xi.compact_xi, the draws as physical parameters;
    "raw": the spec's xi paths and PhysX buffers (what the round-trip test writes).
    """

    def __init__(self, env, spec: dict | None = None, transforms: dict | None = None, exo_fields: dict | None = None,
                 check: bool = True, globals_spec: dict | None = None, xi_mode: str = "compact"):
        from . import state_spec

        self.env = env
        self.spec = state_spec.SPEC if spec is None else spec
        self.transforms = state_spec.TRANSFORMS if transforms is None else transforms
        self.exo_fields = state_spec.EXO if exo_fields is None else exo_fields
        self.globals_spec = state_spec.GLOBALS if globals_spec is None else globals_spec
        if xi_mode not in ("compact", "raw"):
            raise ValueError(f"xi_mode {xi_mode!r}: 'compact' or 'raw'")
        self.xi_mode = xi_mode
        self.discovered = discover(env)
        if check:
            self.check_spec()
        self._tokens = {p: parse_path(p) for p in self.spec if p.startswith("env")}
        self._context = physx_context(env)
        self.schema = self._build_schema()
        self.last: dict[str, torch.Tensor] = {}
        self.enabled = True
        self._attach()

    """
    Spec.
    """

    def check_spec(self):
        """Every discovered path listed; every listed env path discovered."""
        listed = {p for p in self.spec if p.startswith("env")}
        new = [p for p in self.discovered if p not in listed]
        if new:
            raise SpecError(f"{len(new)} per-env tensors not in wm/state_spec.SPEC (decide s / xi / deny, "
                            "scripts/wm/write_spec.py):\n  " + "\n  ".join(
                                f"{p} {tuple(self.discovered[p].shape)} {self.discovered[p].dtype}" for p in new))
        # listed but not here: fine for denied / static ones (a cfg without that object); s / xi ones need a
        # "zeros_like:<group>" transform (a tensor the cfg leaves None, e.g. encoder_offset with noise off)
        gone = [p for p in listed if p not in self.discovered and self.spec[p] in ("s", "xi")
                and not self.transforms.get(p, "").startswith("zeros_like:")]
        self._absent = set(gone)
        if gone:
            print(f"[WM] {len(gone)} spec paths absent in this task variant (omitted from schema)")

    def _paths(self, decision: str) -> list[str]:
        absent = getattr(self, "_absent", set())
        return [p for p, d in self.spec.items() if d == decision and p not in absent]

    def _get(self, path: str) -> torch.Tensor:
        if path.startswith("physics/"):
            return physics_state(self.env)[path]
        if path in self._context:
            return self._context[path]
        how = self.transforms.get(path, "")
        try:
            t = resolve(self.env, self._tokens[path])
        except (AttributeError, KeyError, IndexError, TypeError):
            t = None
        if t is None:
            if how.startswith("zeros_like:"):
                return torch.zeros_like(self._get(how[len("zeros_like:"):]))
            raise SpecError(f"{path} is not in the env")
        if how.startswith("ring:"):
            owner = resolve(self.env, self._tokens[path][:-1])
            slot = getattr(owner, how[5:])
            t = t.roll(-int(slot), dims=1)  # oldest first, newest last
        elif how.startswith("minus_origin:"):  # world positions relative to the env's origin
            k = int(how.split(":")[1])
            t = t.clone().float()
            t[:, :k] -= self.env.scene.env_origins[:, :k]
        return t

    def set_path(self, path: str, env_ids: torch.Tensor, value: torch.Tensor):
        """Write a group's values (len(env_ids), size), as _get gives them, back into its attribute for env_ids: the
        inverse of the transforms (ring order, origin), bools and ints restored. Physics groups: write_physics."""
        if path.startswith("physics/") or not path.startswith("env"):
            raise ValueError(f"{path}: not an attribute (physics: write_physics; PhysX context: set by the caller)")
        how = self.transforms.get(path, "")
        try:
            t = resolve(self.env, self._tokens[path])
        except (AttributeError, KeyError, IndexError, TypeError):
            t = None
        if t is None:
            return  # a tensor the cfg leaves None (zeros_like)
        v = value.reshape(len(env_ids), *t.shape[1:]).to(t.device)
        if how.startswith("ring:"):
            owner = resolve(self.env, self._tokens[path][:-1])
            v = v.roll(int(getattr(owner, how[5:])), dims=1)
        elif how.startswith("minus_origin:"):
            k = int(how.split(":")[1])
            v = v.clone()
            v[:, :k] += self.env.scene.env_origins[env_ids, :k]
        if t.dtype == torch.bool:
            v = v > 0.5
        elif not t.is_floating_point():
            v = v.round()
        t[env_ids] = v.to(t.dtype)

    def write_physics(self, env_ids: torch.Tensor, values: dict[str, torch.Tensor]):
        """Write the physics groups (values: physics/* -> (len(env_ids), size)) into PhysX for env_ids."""
        robot, origins = self.env.scene["robot"], self.env.scene.env_origins
        pose = torch.cat([values["physics/root_pos_env"] + origins[env_ids], values["physics/root_quat_w"]], dim=1)
        robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        robot.write_root_com_velocity_to_sim(
            torch.cat([values["physics/root_lin_vel_w"], values["physics/root_ang_vel_w"]], dim=1), env_ids=env_ids)
        robot.write_joint_state_to_sim(values["physics/joint_pos"], values["physics/joint_vel"], env_ids=env_ids)

    def _gather(self, paths: list[str]) -> torch.Tensor:
        n = self.env.num_envs
        if not paths:
            return torch.zeros(n, 0, device=self.env.device)
        return torch.cat([_flat(self._get(p), self.env.device) for p in paths], dim=1)

    def _groups(self, paths: list[str]) -> list[Group]:
        groups, start = [], 0
        for p in paths:
            t = self._get(p)
            size = _flat(t).shape[1]
            groups.append(Group(name=p, start=start, size=size, kind=_kind(p, t), source=p))
            start += size
        return groups

    def xi_now(self) -> torch.Tensor:
        """(N, Dxi): the compact xi (wm/xi.py), or the spec's raw xi paths with xi_mode="raw"."""
        if self.xi_mode == "raw":
            return self._gather(self.xi_paths)
        from .xi import compact_xi

        return torch.cat([v.reshape(self.env.num_envs, -1) for v in compact_xi(self.env).values()], dim=1)

    def _xi_groups(self) -> list[Group]:
        if self.xi_mode == "raw":
            return self._groups(self.xi_paths)
        from .xi import compact_xi

        groups, start = [], 0
        for name, v in compact_xi(self.env).items():
            size = v.reshape(self.env.num_envs, -1).shape[1]
            groups.append(Group(name=name, start=start, size=size, kind="float", source=f"wm/xi.py {name}"))
            start += size
        return groups

    def _exo_layout(self) -> list[tuple[str, str, str]]:
        """(term, attribute, group name) per exo field, flags last per term."""
        out = []
        for term, attrs in self.exo_fields.items():
            for attr in attrs:
                out.append((term, attr, f"exo/{term}/{attr}"))
            out.append((term, None, f"exo/{term}/resampled"))
        return out

    def _build_schema(self) -> Schema:
        env, cfg = self.env, self.env.cfg
        self.state_paths = self._paths("s")
        self.xi_paths = self._paths("xi")
        exo_groups, start = [], 0
        cm = env.command_manager
        self._exo_slices = {}
        for term, attr, name in self._exo_layout():
            if attr is None:
                size, kind = 1, "bool"
            else:
                t = self._exo_value(term, attr)
                size, kind = _flat(t).shape[1], _kind(attr, t)
            exo_groups.append(Group(name=name, start=start, size=size, kind=kind, source=f"command {term}.{attr}"))
            self._exo_slices[(term, attr)] = slice(start, start + size)
            start += size
        self._exo_dim = start
        reward_terms, weights, share = [], {}, {}
        for body, manager in env.reward_managers.items():
            for name, tcfg in zip(manager._term_names, manager._term_cfgs):
                reward_terms.append(f"{body}/{name}")
                weights[f"{body}/{name}"] = float(tcfg.weight)
            share[body] = [f"{body}/{n}" for n in cfg.reward_share_terms[body]]
        tm = env.termination_manager
        done_terms = list(tm._term_names) + [f"golem_trip_new_{b}" for b in env.bodies]
        obs_groups, start = {}, 0
        for g in list(cfg.possible_agents) + ["critic"]:
            size = env.observation_manager.group_obs_dim[g][0]
            obs_groups[g] = [start, size]
            start += size
        action_dims = {a: int(cfg.action_spaces[a]) for a in cfg.possible_agents}
        terminated = [n for n, c in zip(tm._term_names, tm._term_cfgs) if not c.time_out]
        meta = {
            "task_cfg": type(cfg).__module__ + ":" + type(cfg).__name__,
            "num_envs": env.num_envs,
            "bodies": list(env.bodies),
            "agent_bodies": {a: list(b) for a, b in cfg.agent_bodies.items()},
            "possible_agents": list(cfg.possible_agents),
            "reward_share_ramp_agents": list(cfg.reward_share_ramp_agents),
            "warm_start_ramp_bodies": list(cfg.warm_start_ramp_bodies),
            "lambda_agents": list(env.reward_share.cfg.agents),
            "lambda_group": ("lambdas" if self.xi_mode == "compact"
                             else "env.command_manager._terms[reward_share].lambdas"),
            "xi_mode": self.xi_mode,
            "terminated_terms": terminated,
            "time_out_terms": [n for n in tm._term_names if n not in terminated],
            "globals": list(self.globals_spec),
            "applied_action_terms": list(env.action_manager.active_terms),
            "chunk_keys_extra": ["a_applied", "a_mean", "golem", "glob", "ramp", "h_legs", "c_legs", "h_arms", "c_arms"],
            "golem_margins": [f"{b}/{q}" for b in ("legs", "arms") for q in ("pos_excess", "vel_ratio", "tau_ratio")],
        }
        schema = Schema(
            state_groups=self._groups(self.state_paths),
            xi_groups=self._xi_groups(),
            exo_groups=exo_groups,
            action_dims=action_dims,
            reward_terms=reward_terms,
            reward_weights=weights,
            share_terms=share,
            done_terms=done_terms,
            obs_groups=obs_groups,
            step_dt=float(env.step_dt),
            termination_penalty=float(cfg.termination_penalty),
            golem_estop_penalty=float(cfg.golem_estop_penalty),
            meta=meta,
        )
        from .obs_noise import obs_noise_meta

        schema.meta["obs_noise"] = obs_noise_meta(env, schema)
        schema.meta["joint_names"] = list(env.scene["robot"].joint_names)  # physics/joint_pos's order
        schema.meta["arm_ik"] = arm_ik_meta(env)
        return schema

    """
    Hooks.
    """

    def _attach(self):
        env = self.env
        self._orig_step = env.step
        self._orig_get_rewards = env._get_rewards
        env.step = self._step
        env._get_rewards = self._get_rewards
        self._exo = None
        self._in_compute = False
        for name, term in env.command_manager._terms.items():
            self._wrap_term(name, term)
        self._golem = None
        self._wrap_golem(env.golem_monitor)

    def _wrap_golem(self, monitor):
        """GolemEstopMonitor.update, wrapped: each check's margins to GOLEM's e-stops, maxed over the step's checks (its
        physics substeps), per body ("golem": (N, 6), legs then arms, each [position excess in rad (> 0 trips), |dq|
        over its threshold, |motor torque| over its threshold (> 1 trips)]). The trip flags are thresholds of these
        substep-level peaks; the margins are their continuous version."""
        orig = monitor.update
        rec = self

        def update():
            if rec.enabled and rec._golem is not None:
                data, ids = monitor.robot.data, monitor.joint_ids
                q = data.joint_pos[:, ids]
                pos = torch.maximum(monitor.q_low - q, q - monitor.q_high)
                vel = data.joint_vel[:, ids].abs() / monitor.dq_max
                tau = monitor._motor_torque().abs() / monitor.tau_max * (~monitor._skip_torque).unsqueeze(1).float()
                cols = []
                for agent in ("legs", "arms"):
                    mask = monitor._agent_joints[agent]
                    cols += [pos[:, mask].amax(dim=1), vel[:, mask].amax(dim=1), tau[:, mask].amax(dim=1)]
                rec._golem = torch.maximum(rec._golem, torch.stack(cols, dim=1))
            return orig()

        monitor.update = update

    def detach(self):
        env = self.env
        del env.step
        del env._get_rewards
        if "update" in env.golem_monitor.__dict__:
            del env.golem_monitor.update
        for term in env.command_manager._terms.values():
            for attr in ("compute", "_resample"):
                if attr in term.__dict__:
                    delattr(term, attr)

    def _wrap_term(self, name: str, term):
        """The term's compute and _resample, wrapped: a resample inside compute (a mid-episode draw, not a reset's)
        marks its envs, and after compute (after _update_command, e.g. the zeroed command of a stand) the term's EXO
        attributes at those envs go into exo with the resampled flag: the values the next state holds."""
        orig_compute, orig_resample = term.compute, term._resample
        rec = self
        drawn: list[torch.Tensor] = []

        def compute(dt):
            rec._in_compute = True
            drawn.clear()
            try:
                out = orig_compute(dt)
            finally:
                rec._in_compute = False
            if drawn and rec.enabled and rec._exo is not None and name in rec.exo_fields:
                ids = torch.cat(drawn).unique()
                for attr in rec.exo_fields[name]:
                    rec._exo[ids, rec._exo_slices[(name, attr)]] = _flat(rec._exo_value(name, attr), rec.env.device)[ids]
                rec._exo[ids, rec._exo_slices[(name, None)]] = 1.0
            return out

        def _resample(env_ids):
            out = orig_resample(env_ids)
            if rec._in_compute:
                ids = torch.as_tensor(env_ids, device=rec.env.device, dtype=torch.long).flatten()
                if len(ids) > 0:
                    drawn.append(ids)
            return out

        term.compute = compute
        term._resample = _resample

    def _exo_value(self, term: str, attr: str) -> torch.Tensor:
        """A command term's attribute as the state records it (its s group's transform, e.g. relative to the env
        origin), or raw when it is no s group."""
        path = f"env.command_manager._terms[{term}].{attr}"
        if path in self._tokens and self.spec.get(path) == "s":
            return self._get(path)
        return getattr(self.env.command_manager.get_term(term), attr)

    def globals_now(self) -> torch.Tensor:
        """The step's non-per-env state (curriculum stages, the warm start, the step counter), state_spec.GLOBALS."""
        env = self.env
        vals = [float(fn(env)) for fn in self.globals_spec.values()]
        return torch.tensor(vals, device=env.device)

    def _step(self, actions):
        if not self.enabled:
            return self._orig_step(actions)
        env = self.env
        rec = {
            "s": self._gather(self.state_paths),
            "xi": self.xi_now(),
            "a": torch.cat([actions[a].to(env.device).float() for a in env.cfg.possible_agents], dim=1),
            "glob": self.globals_now(),
        }
        self._exo = torch.zeros(env.num_envs, self._exo_dim, device=env.device)
        self._golem = torch.full((env.num_envs, 6), -1.0e9, device=env.device)
        out = self._orig_step(actions)
        rec["exo"] = self._exo
        self._exo = None
        rec.update(self._reward_rec)
        rec["golem"] = self._golem
        self._golem = None
        # the actions the smoothness terms charged: the policy's mean where the env got one (smoothness_on_mean_action)
        clip = env.cfg.clip_actions
        mean = getattr(env, "mean_actions", None)
        a_mean = rec["a"].clamp(-clip, clip)
        if mean is not None and mean.fresh:
            a_mean = torch.where(mean.mask, mean.action, a_mean)
        rec["a_mean"] = a_mean
        rec["o"] = self.clean_observations()
        rec["reset"] = env.reset_buf.clone().bool()
        rec["env_reward"] = torch.stack([out[1][a] for a in env.cfg.possible_agents], dim=1).float()
        self.last = rec
        return out

    def _get_rewards(self):
        env = self.env
        new = [(env.golem_tripped_by[b] & ~env._golem_tripped_by_prev[b]).float() for b in env.bodies]
        rewards = self._orig_get_rewards()
        r = torch.cat([env.reward_managers[b]._step_reward for b in env.bodies], dim=1).clone()
        d = torch.cat([env.termination_manager._term_dones.float(), torch.stack(new, dim=1)], dim=1)
        applied = torch.cat([term._processed_actions for term in env._delay_terms], dim=1).clone()
        self._reward_rec = {"r": r, "d": d, "a_applied": applied,
                            "ramp": torch.tensor(float(env._arm_command.goal_ramp), device=env.device)}
        return rewards

    def clean_observations(self) -> torch.Tensor:
        """The actor groups then the critic group as the observation manager computes them with every term's noise
        off and the IMU's quaternion noise at 0, the CUDA RNG state restored after (the env's random stream
        unchanged). The gyroscope's noise is inside its low-pass state and stays (0 in the noise-off cfg)."""
        env = self.env
        om = env.observation_manager
        groups = list(env.cfg.possible_agents) + ["critic"]
        rng = torch.cuda.get_rng_state(env.device) if env.device.startswith("cuda") else torch.get_rng_state()
        saved = {}
        for g in groups:
            for i, tcfg in enumerate(om._group_obs_term_cfgs[g]):
                saved[(g, i)] = tcfg.noise
                tcfg.noise = None
        imu_cfg = env.lowstate_imu.cfg
        quat_noise, imu_cfg.quat_noise_deg = imu_cfg.quat_noise_deg, 0.0
        try:
            obs = torch.cat([om.compute_group(g) for g in groups], dim=1)
        finally:
            imu_cfg.quat_noise_deg = quat_noise
            for (g, i), noise in saved.items():
                om._group_obs_term_cfgs[g][i].noise = noise
            if env.device.startswith("cuda"):
                torch.cuda.set_rng_state(rng, env.device)
            else:
                torch.set_rng_state(rng)
        return obs
