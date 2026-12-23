"""From the policies' actions to joint torques: the legs' bounded targets, the command delay, the encoders' offsets, the
motors' PD and the hip rolls' series drive (main's mdp/actions.py, hip_roll_drive.py and locomanip_marl_env.py)."""
import math
import re

import jax
import jax.numpy as jp
import numpy as np


def nominal(cfg: dict, joints: list[str]) -> dict[str, np.ndarray]:
    """Per joint: kp, kd, effort (the motor's limit), armature, speed (the limit Isaac Lab writes into PhysX, rad/s), and
    whether the simulator integrates its PD implicitly."""
    def value(v, name):
        if isinstance(v, dict):
            v = next((x for p, x in v.items() if re.fullmatch(p, name)), None)
        return v
    out = {k: np.zeros(len(joints)) for k in ("kp", "kd", "effort", "armature", "speed")}
    out["implicit"] = np.zeros(len(joints), bool)
    for i, n in enumerate(joints):
        g = [a for a in cfg["scene"]["robot"]["actuators"].values()
             if any(re.fullmatch(p, n) for p in ([a["joint_names_expr"]] if isinstance(a["joint_names_expr"], str) else a["joint_names_expr"]))]
        assert len(g) == 1, (n, len(g))
        g = g[0]
        limit = value(g["effort_limit"], n)
        out["effort"][i] = value(g["effort_limit_sim"], n) if limit is None else limit
        out["kp"][i], out["kd"][i], out["armature"][i] = (value(g[k], n) for k in ("stiffness", "damping", "armature"))
        out["speed"][i] = value(g["velocity_limit_sim"], n)
        out["implicit"][i] = g["class_type"].endswith(":ImplicitActuator")
    return out


def torque_bounds(q, dq, kp, kd, effort, headroom):
    """The targets whose PD torque at the measured state stays within headroom x effort."""
    return q + (kd * dq - headroom * effort) / kp, q + (kd * dq + headroom * effort) / kp


class LegTargets:
    """BoundedJointPositionAction: default pose + scale x action, inside the position bounds, then the torque bounds."""

    def __init__(self, cfg: dict, L, hard_limits: np.ndarray):
        a = cfg["actions"]["joint_pos"]
        if a["target_lowpass_hz"] or a["clip"] or not a["use_default_offset"]:
            raise NotImplementedError("the legs' target low-pass, clip or a fixed offset")
        names = a["joint_names"]
        self.i = i = L.j(names)
        self.scale = np.array([next(v for p, v in a["scale"].items() if re.fullmatch(p, n)) for n in names])
        self.offset, self.headroom = L.default_q[i], a["torque_headroom"]
        low, high = hard_limits[i, 0] - a["target_margin"], hard_limits[i, 1] + a["target_margin"]
        clip = np.array([a["joint_limits"][n] for n in names])
        self.low, self.high = np.maximum(low, clip[:, 0]), np.minimum(high, clip[:, 1])
        self.kp, self.kd, self.effort = L.kp[i], L.kd[i], L.effort[i]

    def __call__(self, action, q, dq):
        """-> the bounded targets, and what the position bounds cut off (action units)."""
        target = action * self.scale + self.offset
        bounded = jp.clip(target, self.low, self.high)
        low, high = torque_bounds(q[:, self.i], dq[:, self.i], self.kp, self.kd, self.effort, self.headroom)
        return jp.maximum(jp.minimum(bounded, high), low), jp.abs(target - bounded) / self.scale

    def in_action_units(self, target):
        return (target - self.offset) / self.scale


def push_targets(history, target):
    """history (N, depth, J), newest first."""
    return jp.concatenate([target[:, None], history[:, :-1]], 1)


def delayed(history, delay, substep: int, decimation: int):
    """The targets a physics substep applies, `delay` (N,) substeps late."""
    back = (jp.maximum(delay - substep, 0) + decimation - 1) // decimation
    return history[jp.arange(history.shape[0]), back]


def history_depth(cfg: dict) -> int:
    late = max(cfg["action_delay_range"][1], (cfg["action_delay_warm_start_range"] or [0, 0])[1])
    return -(-late // cfg["decimation"]) + 1


def pd(target, q, dq, kp, kd, limit):
    return jp.clip(kp * (target - q) - kd * dq, -limit, limit)


def cap_speed(qpos_before, qpos, qvel, cap, dt):
    """PhysX's joint speed limit after one MuJoCo step of dt: a hinge faster than cap (J,) leaves the step at cap, and its angle
    as if the step had integrated that speed. Joints below it, and the free pelvis, keep their bits; a non-finite speed stays
    for the env to see. MuJoCo solved the contacts without the limit, and the cap has no reaction on the other joints: a motor
    that keeps pushing a joint at its limit in the air spins the parent link up, where PhysX's joint impulse would not.
    -> qpos, qvel, which joints were cut (N, J)."""
    v = qvel[:, 6:]
    over = jp.isfinite(v) & (jp.abs(v) > cap)
    capped = jp.clip(v, -cap, cap)
    q = jp.where(over, qpos_before[:, 7:] + dt * capped, qpos[:, 7:])
    return qpos.at[:, 7:].set(q), qvel.at[:, 6:].set(jp.where(over, capped, v)), over


def longest_run(cut, over):
    """The most consecutive steps any one joint was cut: cut (T, N, J) bool; over (T, N): that step ended the env's episode."""
    def step(run, x):
        run = jp.where(x[0], run + 1, 0)
        return jp.where(x[1][:, None], 0, run), run.max()
    return jax.lax.scan(step, jp.zeros(cut.shape[1:], jp.int32), (cut, over))[1].max()


class HipRollDrive:
    """The hip rolls' motor on a rotor sprung to the link (SeriesElasticActuator). State: pos, vel (N, 2) of the rotors,
    and per env inertia, spring, damper and whether the joints are rigid."""

    def __init__(self, cfg: dict):
        self.dt = cfg["sim"]["dt"]
        self.steps = max(10, int(round(self.dt / 0.0002)))  # main's rotor_substeps; checked in the tests

    def __call__(self, s, target, q, dq, kp, kd, limit):
        """One physics step with the links held at (q, dq). -> the state, the motors' torque, the torque on the links."""
        h, th, thd, total = self.dt / self.steps, s["pos"], s["vel"], 0.0
        for _ in range(self.steps):
            motor = pd(target, th, thd, kp, kd, limit)
            spring = s["spring"] * (th - q) + s["damper"] * (thd - dq)
            thd = thd + h * (motor - spring) / s["inertia"]
            th = th + h * thd
            total = total + spring
        rigid = s["rigid"][:, None]
        link = pd(target, q, dq, kp, kd, limit)
        s = {**s, "pos": jp.where(rigid, q, th), "vel": jp.where(rigid, dq, thd)}
        return s, jp.where(rigid, link, motor), jp.where(rigid, link, total / self.steps)

    @staticmethod
    def reported(s, q, dq):
        """What the hip rolls' encoders read with the links at (q, dq) now: the rotor, or the link itself where rigid."""
        rigid = s["rigid"][:, None]
        return jp.where(rigid, q, s["pos"]), jp.where(rigid, dq, s["vel"])


def lowpass_gain(tau: float, dt: float) -> float:
    return 1.0 - math.exp(-dt / tau) if tau > 0 else 1.0
