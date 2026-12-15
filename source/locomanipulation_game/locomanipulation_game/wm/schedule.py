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

    # --- evaluated quantities
    def goal_ramp(self, step: int) -> float:
        return _ramp_module().goal_ramp(self.goals_enabled, self.enabled_at, step, self.ramp_steps)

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
                "frozen": self.frozen(), "lin_vel_std": self.lin_vel_std(), "ang_vel_std": self.ang_vel_std()}


def termination_cfg(env_cfg: dict) -> dict:
    """The fall termination's parameters from the env cfg (terminations.fell.params: max_roll, max_pitch, ...)."""
    fell = (env_cfg.get("terminations") or {}).get("fell") or {}
    params = fell.get("params") or {}
    return {k: v for k, v in params.items() if isinstance(v, (int, float))}


def arm_target_cfg(env_cfg: dict, urdf: str | None = None) -> dict:
    """The arm action's target settings from the env cfg (IKPostureArmActionCfg + the robot's nominal actuators), per
    upper-body joint in the action's order, for the exact target (model.ExactArmTarget): the residual's leak / gain /
    clamp, the residual scale, the position bounds (the URDF's hard limits less target_margin, narrowed to joint_limits:
    actions.position_bounds) and the torque bound's nominal kp / kd / effort and headroom (actions.torque_bounds reads
    the nominal gains, as the deploy does)."""
    import math
    import re
    import xml.etree.ElementTree as ET
    from .dls_hint import ArmIKCfg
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
    joints = {j.get("name"): j for j in ET.parse(urdf or ArmIKCfg.urdf).getroot().findall("joint")}
    lim = a.get("joint_limits") or {}
    lo, hi = [], []
    for n in names:
        el = joints[n].find("limit")
        low, high = float(el.get("lower")) - a["target_margin"], float(el.get("upper")) + a["target_margin"]
        if n in lim:
            low, high = max(low, lim[n][0]), min(high, lim[n][1])
        lo.append(low)
        hi.append(high)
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
