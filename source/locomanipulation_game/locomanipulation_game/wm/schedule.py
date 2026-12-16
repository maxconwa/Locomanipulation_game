"""The PPO recipe's warm start, ramps and curricula, read from a run's params/env.yaml and evaluated from the world-model
trainer's metrics, so the trainer follows whichever recipe the env cfg holds (nothing of it hard-coded here).

From the cfg (LocoManipMarlEnvCfg and its command terms), mirroring LocoManipMarlEnv._update_warm_start / _sport_gate,
ModalVelocityCommand._judge_kernels, ArmTargetsCommand._step_curriculum and the ramps:
  gate              every warm_start_sport_every steps the sport metrics (turn_sense, cos, ang_err, lin_err) against
                    the warm_start_* thresholds; passed after warm_start_sport_checks checks in a row, or at
                    warm_start_deadline_steps (> 0). Then: goals_enabled (the frozen policies train:
                    warm_start_frozen_policies), the arm goals' ramp and the action_accel ramp start.
  goal_ramp         mdp/warm_start_ramp.goal_ramp (imported by file): 0 before the gate, then 0 -> 1 over
                    arm_targets.arm_goal_ramp_steps; it drives the arms' residual (arm_pos.residual_ramp), the legs'
                    share (reward_share_ramp_agents), the torso range (warm_start_torso_hold) and the goal share
  action_accel      0 before the gate, then 0 -> 1 over action_accel_ramp_steps
  kernels           lin / ang tracking-kernel stages (lin_vel_stds / ang_vel_stds): after kernel_window_segments
                    judged segments, promote at a hit share >= kernel_promote_share, demote below kernel_demote_share
  arm level         after curriculum_window finished goals, up at a reach share >= curriculum_up, down below
                    curriculum_down (1 .. curriculum_levels; only once the goals are enabled)
  goal set          goal_select_scale: the torso hold's scale, 0 with warm_start_goals_frozen, the smaller of it and
                    goal_widen's scale (GoalWidening, run from the task's file); sets which pool rows arm goals are
                    drawn from: the draws' distribution (exo), not the step's dynamics or rewards
  hip-roll drive    hip_roll_rigid_prob: with warm_start_rigid every env rigid until the gate, then down to rigid_prob
                    with the goal ramp: the reset draw of the rigid flag (xi), not the step's dynamics
State: from a run's curriculum state_<step>.pt (LocoManipMarlEnv.save_state) or the cfg's start.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import torch
import yaml

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RAMP = os.path.join(_PKG, "tasks", "locomanip_marl", "mdp", "warm_start_ramp.py")
_LIMITS = os.path.join(_PKG, "assets", "h1_2_limits.py")
_WIDEN = os.path.join(_PKG, "tasks", "locomanip_marl", "mdp", "goal_widening.py")


def _widening_module():
    """mdp/goal_widening.py by path (plain torch, no Isaac Lab): GoalWidening, the goal set's performance gate."""
    name = "wm_goal_widening"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _WIDEN)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _limits_module():
    """assets/h1_2_limits.py by path (no Isaac Lab, torch or numpy in it): the measured joint stops and their rule."""
    name = "wm_h1_2_limits"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _LIMITS)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _pick(table, name, default=None):
    """A per-joint cfg value: the value of the first regex key of table that name matches in full (table itself when
    it is not a dict); default when none does."""
    import re
    if not isinstance(table, dict):
        return table
    return next((v for p, v in table.items() if re.fullmatch(p, name)), default)


def hard_joint_limits(env_cfg: dict, names: list[str], urdf: str | None = None) -> list[tuple[float, float]]:
    """Per joint, the hard position limits the task's articulation runs with: GolemSysID's measured stops
    (assets/h1_2_limits.load_stops, LocoManipMarlEnv._set_measured_joint_limits) when the run cfg has
    measured_joint_limits, else the URDF's (the USD's, as imported)."""
    import xml.etree.ElementTree as ET
    stops = _limits_module().load_stops() if env_cfg.get("measured_joint_limits") else {}
    joints = None
    out = []
    for n in names:
        if n in stops:
            out.append(tuple(float(v) for v in stops[n]))
            continue
        if joints is None:
            from .dls_hint import ArmIKCfg
            joints = {j.get("name"): j for j in ET.parse(urdf or ArmIKCfg.urdf).getroot().findall("joint")}
        el = joints[n].find("limit")
        out.append((float(el.get("lower")), float(el.get("upper"))))
    return out


def soft_joint_limits(env_cfg: dict, names: list[str], urdf: str | None = None) -> list[tuple[float, float]]:
    """Per joint, the articulation's soft limits: the hard ones scaled about their middle by the asset's
    soft_joint_pos_limit_factor, or by the run cfg's soft_joint_pos_limit_factors for the joints it names
    (LocoManipMarlEnv._set_soft_joint_limits)."""
    asset = float(env_cfg["scene"]["robot"].get("soft_joint_pos_limit_factor", 1.0))
    per = env_cfg.get("soft_joint_pos_limit_factors") or {}
    out = []
    for n, (lo, hi) in zip(names, hard_joint_limits(env_cfg, names, urdf)):
        f = float(_pick(per, n, asset))
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        out.append((mid - f * half, mid + f * half))
    return out


def arm_ik_cfg(env_cfg: dict) -> dict:
    """The arm command's per-step solve settings (dls_hint.ArmIKCfg's fields) from the run cfg, as ArmTargetsCommand
    builds them: the solve bounds (the soft limits less joint_range_margin, solve_limit_overrides, narrowed to
    solve_clip), the torso's default angle, the solve's iterations / damping / weights, the stance height, and the arm
    action's posture clamp (arm_position_bounds less limit_margin)."""
    at = env_cfg["commands"]["arm_targets"]
    upper = [at.get("torso_joint_name", "torso_joint")] + [n for names in at["joint_names"] for n in names]
    soft = soft_joint_limits(env_cfg, upper)
    m = float(at.get("joint_range_margin", 0.0))
    low, high = [lo + m for lo, _ in soft], [hi - m for _, hi in soft]
    for name, (lo, hi) in (at.get("solve_limit_overrides") or {}).items():
        i = upper.index(name)
        low[i], high[i] = float(lo), float(hi)
    for i, name in enumerate(upper):
        clip = (at.get("solve_clip") or {}).get(name)
        if clip:
            low[i], high[i] = max(low[i], float(clip[0])), min(high[i], float(clip[1]))
    init = env_cfg["scene"]["robot"]["init_state"]["joint_pos"]
    arm = env_cfg["actions"]["arm_pos"]
    pos_lo, pos_hi = arm_position_bounds(env_cfg, upper)
    lm = float(arm.get("limit_margin", 0.0))
    return {"torso_q": float(_pick(init, upper[0], 0.0)), "low": low, "high": high,
            "stance_height": float(at["stance_height"]), "iters": int(at["step_solve_iters"]),
            "damping": float(at["solve_damping"]), "rot_weight": float(at["solve_rot_weight"]),
            "torso_weight": float(at["solve_torso_weight"]), "torso_center_gain": float(at["solve_torso_center_gain"]),
            "posture_low": [v + lm for v in pos_lo], "posture_high": [v - lm for v in pos_hi]}


def arm_position_bounds(env_cfg: dict, names: list[str], urdf: str | None = None) -> tuple[list[float], list[float]]:
    """The arm action's target bounds (actions.position_bounds): the hard limits widened by target_margin (negative:
    inside), narrowed to the action's joint_limits (GOLEM's target envelope, as sync_derived wrote it into the run cfg),
    per joint in names' order."""
    a = env_cfg["actions"]["arm_pos"]
    lim = a.get("joint_limits") or {}
    m = float(a["target_margin"])
    lo, hi = [], []
    for n, (low, high) in zip(names, hard_joint_limits(env_cfg, names, urdf)):
        low, high = low - m, high + m
        if n in lim:
            low, high = max(low, float(lim[n][0])), min(high, float(lim[n][1]))
        lo.append(low)
        hi.append(high)
    return lo, hi


def _ramp_module():
    name = "wm_warm_start_ramp"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _RAMP)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def load_env_yaml(path: str) -> dict:
    """A run's params/env.yaml as plain dicts / lists (its python tags read as their mappings / sequences / scalars)."""
    class Loader(yaml.SafeLoader):
        pass

    def any_tag(loader, suffix, node):
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        return loader.construct_scalar(node)

    Loader.add_multi_constructor("", any_tag)
    with open(path) as f:
        return yaml.load(f, Loader=Loader)


class Schedule:
    """The recipe's schedule state, advanced from the trainer's metrics (module docstring)."""

    def __init__(self, env_cfg: dict, state: dict | None = None, training: bool = True):
        self.cfg = env_cfg
        bv, at = env_cfg["commands"]["base_velocity"], env_cfg["commands"]["arm_targets"]
        self.lin_stds, self.ang_stds = list(bv["lin_vel_stds"]), list(bv["ang_vel_stds"])
        self.kernel_window = int(bv["kernel_window_segments"])
        self.promote, self.demote = float(bv["kernel_promote_share"]), float(bv["kernel_demote_share"])
        self.ramp_steps = int(at["arm_goal_ramp_steps"])
        self.curriculum = bool(at.get("curriculum", False)) and not at.get("curriculum_fixed_level", 0)
        self.levels, self.window = int(at["curriculum_levels"]), int(at["curriculum_window"])
        self.up, self.down = float(at["curriculum_up"]), float(at["curriculum_down"])
        self.accel_steps = int(env_cfg.get("action_accel_ramp_steps", 0))
        self.frozen_until_gate = list(env_cfg.get("warm_start_frozen_policies", []))
        self.share_ramp_agents = list(env_cfg.get("reward_share_ramp_agents", []))
        self.residual_ramp = bool(env_cfg["actions"]["arm_pos"].get("residual_ramp", False))
        # the arm goals' draw set (ArmTargetsCommand.goal_select_scale): the torso hold, warm_start_goals_frozen and
        # the performance-gated widening (goal_widen, mdp/goal_widening.GoalWidening, run as the task runs it)
        self.torso_hold = bool(at.get("warm_start_torso_hold", False))
        self.goals_frozen = bool(at.get("warm_start_goals_frozen", False))
        import types
        gw = at.get("goal_widen") or {}
        self.widening = _widening_module().GoalWidening(types.SimpleNamespace(**gw)) if gw.get("enabled") else None
        # the hip rolls' series drive: the share of envs drawn rigid at a reset (HipRollDriveCfg.warm_start_rigid:
        # 1 through the warm start, down to rigid_prob with the goal ramp; else rigid_prob)
        hr = env_cfg.get("hip_roll_drive") or {}
        self.drive = bool(hr.get("enabled", False))
        self.drive_warm_rigid = self.drive and bool(hr.get("warm_start_rigid", False))
        self.drive_rigid_prob = float(hr.get("rigid_prob", 0.0))
        # state
        self.lin_stage = self.ang_stage = 0
        self.goals_enabled, self.enabled_at, self.accel_at = False, None, None
        self.level, self.streak = 1, 0
        self.kernel_counts = {"lin": [0.0, 0.0], "ang": [0.0, 0.0]}
        self.level_counts = [0.0, 0.0]
        if state is not None:
            self.load_state(state, training)

    @staticmethod
    def from_run(run_dir: str, state_file: str | None = None, training: bool = True) -> "Schedule":
        """The schedule of a run dir (params/env.yaml), with its curriculum state if given (a state_<step>.pt)."""
        cfg = load_env_yaml(os.path.join(run_dir, "params", "env.yaml"))
        state = torch.load(state_file, map_location="cpu", weights_only=False)["env_state"] if state_file else None
        return Schedule(cfg, state, training)

    def load_state(self, state: dict, training: bool = True):
        """LocoManipMarlEnv._load_state: the kernel stages, goals_enabled, the arm level, and a started action_accel
        ramp at full weight (a resumed run restarts its step count); a resumed run's goal ramp is 1 (no start step)."""
        bv = state["base_velocity"]
        self.lin_stage = min(max(int(bv["lin_kernel_stage"]), 0), len(self.lin_stds) - 1)
        self.ang_stage = min(max(int(bv["ang_kernel_stage"]), 0), len(self.ang_stds) - 1)
        self.goals_enabled = bool(state["arm_goals_enabled"])
        self.enabled_at = None
        self.level = int((state.get("arm_targets") or {}).get("curriculum_level", self.level))
        if state.get("action_accel_started"):
            self.accel_at = -max(self.accel_steps, 0)
        if self.widening is not None:  # its scale and baseline (ArmTargetsCommand.load_state_dict)
            self.widening.load_state_dict((state.get("arm_targets") or {}).get("goal_widen"))

    # --- evaluated quantities
    def goal_ramp(self, step: int) -> float:
        return _ramp_module().goal_ramp(self.goals_enabled, self.enabled_at, step, self.ramp_steps)

    def torso_range_scale(self, step: int) -> float:
        """ArmTargetsCommand.torso_range_scale: the goal ramp with warm_start_torso_hold, else 1."""
        return self.goal_ramp(step) if self.torso_hold else 1.0

    def goal_select_scale(self, step: int) -> float:
        """ArmTargetsCommand.goal_select_scale: the scale the arm goals are drawn at (0 frozen; with goal_widen the
        smaller of the torso's range scale and the widening's)."""
        widen = self.widening.scale if self.widening is not None else None
        return _ramp_module().goal_select_scale(self.torso_range_scale(step), self.goals_frozen, widen)

    def hip_roll_rigid_prob(self, step: int) -> float:
        """LocoManipMarlEnv.hip_roll_rigid_prob: the share of envs whose hip rolls are drawn rigid at a reset."""
        if not self.drive:
            return 1.0
        if not self.drive_warm_rigid:
            return self.drive_rigid_prob
        return _ramp_module().drive_rigid_prob(self.drive_rigid_prob, self.goal_ramp(step))

    def observe_widening(self, falls, trips, num_envs: int, cos=None, eligible: bool = True, age=None) -> bool:
        """One env step of the goal set's widening gate (GoalWidening.observe, as the env feeds it); True at a
        window's end. A no-op without goal_widen."""
        if self.widening is None:
            return False
        return self.widening.observe(falls, trips, num_envs, cos=cos, eligible=eligible, age=age)

    def action_accel_scale(self, step: int) -> float:
        if self.accel_at is None:
            return 0.0
        return 1.0 if self.accel_steps <= 0 else min(1.0, max(0.0, (step - self.accel_at) / self.accel_steps))

    def lin_vel_std(self) -> float:
        return self.lin_stds[self.lin_stage]

    def ang_vel_std(self) -> float:
        return self.ang_stds[self.ang_stage]

    def frozen(self) -> list:
        """The agents whose actors do not train now (warm_start_frozen_policies until the gate)."""
        return [] if self.goals_enabled else list(self.frozen_until_gate)

    # --- advanced from metrics
    def sport_check(self, metrics: dict, step: int) -> bool:
        """_sport_gate + _update_warm_start at one check (call every warm_start_sport_every steps with the sport
        metrics): True when the gate opened at this check."""
        c = self.cfg
        passes = (metrics.get("turn_sense", float("nan")) >= c["warm_start_min_turn_sense"]
                  and metrics.get("cos", float("nan")) >= c["warm_start_min_sport_cos"]
                  and metrics.get("ang_err", float("nan")) <= c["warm_start_max_ang_err"]
                  and metrics.get("lin_err", float("nan")) <= c["warm_start_max_lin_err"])
        self.streak = self.streak + 1 if passes else 0
        deadline = 0 < c.get("warm_start_deadline_steps", 0) <= step
        sport = self.streak >= c["warm_start_sport_checks"]
        if self.accel_at is None and (sport or deadline):
            self.accel_at = step
        if not self.goals_enabled and (sport or deadline):
            self.goals_enabled, self.enabled_at = True, step
            return True
        return False

    def add_kernel_segments(self, key: str, hits: float, judged: float):
        """ModalVelocityCommand._end_segments' counts for "lin" / "ang"; judges the stage once the window is full."""
        counts = self.kernel_counts[key]
        counts[0] += hits
        counts[1] += judged
        if counts[1] < self.kernel_window:
            return
        share = counts[0] / counts[1]
        stage, stds = (self.lin_stage, self.lin_stds) if key == "lin" else (self.ang_stage, self.ang_stds)
        if share >= self.promote and stage < len(stds) - 1:
            stage += 1
        elif share < self.demote and stage > 0:
            stage -= 1
        setattr(self, f"{key}_stage", stage)
        self.kernel_counts[key] = [0.0, 0.0]

    def add_goals(self, reached: float, finished: float):
        """ArmTargetsCommand._step_curriculum's counts (all goals): moves the level once the window is full."""
        self.level_counts[0] += reached
        self.level_counts[1] += finished
        if self.level_counts[1] < self.window:
            return
        share = self.level_counts[0] / self.level_counts[1]
        if self.curriculum and self.goals_enabled:
            if share >= self.up and self.level < self.levels:
                self.level += 1
            elif share < self.down and self.level > 1:
                self.level -= 1
        self.level_counts = [0.0, 0.0]

    def state(self, step: int) -> dict:
        return {"lin_kernel_stage": self.lin_stage, "ang_kernel_stage": self.ang_stage,
                "arm_goals_enabled": self.goals_enabled, "goal_ramp": self.goal_ramp(step),
                "action_accel_scale": self.action_accel_scale(step), "arm_level": self.level,
                "frozen": self.frozen(), "lin_vel_std": self.lin_vel_std(), "ang_vel_std": self.ang_vel_std(),
                "torso_range_scale": self.torso_range_scale(step), "goal_select_scale": self.goal_select_scale(step),
                "goal_widen_scale": self.widening.scale if self.widening is not None else None,
                "hip_roll_rigid_prob": self.hip_roll_rigid_prob(step)}


def termination_cfg(env_cfg: dict) -> dict:
    """The fall termination's parameters from the env cfg (terminations.fell.params: max_roll, max_pitch, ...)."""
    fell = (env_cfg.get("terminations") or {}).get("fell") or {}
    params = fell.get("params") or {}
    return {k: v for k, v in params.items() if isinstance(v, (int, float))}


def arm_target_cfg(env_cfg: dict, urdf: str | None = None) -> dict:
    """The arm action's target settings from the env cfg (IKPostureArmActionCfg + the robot's nominal actuators), per
    upper-body joint in the action's order, for the exact target (model.ExactArmTarget): the residual's leak / gain /
    clamp, the residual scale, the position bounds (arm_position_bounds: the run's hard limits, measured or the URDF's,
    less target_margin, narrowed to joint_limits) and the torque bound's nominal kp / kd / effort and headroom
    (actions.torque_bounds reads the nominal gains, as the deploy does)."""
    import math
    import re
    a = env_cfg["actions"]["arm_pos"]
    names = list(a["joint_names"])
    pick = lambda table, n: table if not isinstance(table, dict) else next(  # noqa: E731
        v for p, v in table.items() if re.fullmatch(p, n))
    acts = env_cfg["scene"]["robot"]["actuators"]

    def actuator(n, field):
        for act in acts.values():
            if any(re.fullmatch(p, n) for p in act["joint_names_expr"]):
                return float(pick(act[field], n))
        raise KeyError(n)
    lo, hi = arm_position_bounds(env_cfg, names, urdf)
    dt = float(env_cfg["sim"]["dt"]) * int(env_cfg["decimation"])
    return {"names": names, "scale": [float(pick(a["scale"], n)) for n in names], "low": lo, "high": hi,
            "residual_leak": math.exp(-dt / a["residual_leak_s"]), "residual_integrate_gain": a["residual_integrate_gain"],
            "residual_clamp": a["residual_clamp"], "residual_gain": a["residual_gain"],
            "residual_ramp": bool(a["residual_ramp"]), "torque_headroom": a["torque_headroom"],
            "kp": [actuator(n, "stiffness") for n in names], "kd": [actuator(n, "damping") for n in names],
            "effort": [actuator(n, "effort_limit") for n in names]}


def reward_params(env_cfg: dict) -> dict:
    """The exact reward terms' parameters from the env cfg (rewards.<body>.<term>.params, the numbers)."""
    out = {}
    for body, terms in (env_cfg.get("rewards") or {}).items():
        for name, term in (terms or {}).items():
            if isinstance(term, dict) and "params" in term:
                out[f"{body}/{name}"] = {k: v for k, v in (term["params"] or {}).items() if isinstance(v, (int, float))}
    return out
