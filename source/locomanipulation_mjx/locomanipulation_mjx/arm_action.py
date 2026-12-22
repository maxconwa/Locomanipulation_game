"""The arms' action (main's mdp/actions.py IKPostureArmAction): a synchronized joint trajectory to the goal's solution, a
gravity offset, an integral of the measured pose error and the policy's integrated residual, bounded like the legs'.
Joints in the action's order: torso, left 7, right 7."""
import math
import re

import jax.numpy as jp
import numpy as np

from .actuation import torque_bounds
from .arm_goals import rotation_angle
from .kinematics import Arms, mv, quat_from_matrix, wrist_link_com
from .maths import axis_angle, quat_conj, quat_mul
from .velocity import where


class ArmAction:
    def __init__(self, cfg: dict, L, hard_limits: np.ndarray, arms: Arms, gravity: float = 9.81):
        self.c = c = cfg["actions"]["arm_pos"]
        if c["hold_zero"] or c["clip"]:
            raise NotImplementedError("hold_zero or a clip on the arms' action")
        names = c["joint_names"]
        assert names == [c["torso_joint_name"], *c["arm_joint_names"][0], *c["arm_joint_names"][1]]
        self.i = i = L.j(names)
        self.arms, self.dt, self.g, self.com = arms, L.step_dt, gravity, wrist_link_com()
        self.scale = np.array([next(v for p, v in c["scale"].items() if re.fullmatch(p, n)) for n in names])
        clip = np.array([c["joint_limits"][n] for n in names])
        self.low = np.maximum(hard_limits[i, 0] - c["target_margin"], clip[:, 0])
        self.high = np.minimum(hard_limits[i, 1] + c["target_margin"], clip[:, 1])
        self.kp, self.kd, self.effort = L.kp[i], L.kd[i], L.effort[i]
        self.leak = {k: math.exp(-self.dt / c[f"{k}_leak_s"]) for k in ("integral", "residual")}
        self.settle = max(1, int(round(c["freeze_settle_s"] / self.dt)))

    def init(self, q):
        """q: (N, 15) the measured angles the trajectory starts from."""
        z = jp.zeros_like(q)
        return {"residual": z, "target": q, "velocity": z, "integral": z, "frozen": jp.zeros(q.shape[0], bool),
                "settled": jp.zeros(q.shape[0], jp.int32)}

    def reset(self, s, done, q):
        return where(done, self.init(q), s)

    def __call__(self, s, action, goals, q, dq, gravity_b, ramp):
        """One policy step. goals: ArmGoals' env state; q, dq: (N, J) measured; gravity_b: its direction in the pelvis;
        ramp: goal_ramp. -> the state and the joints' targets (N, 15)."""
        c, dt = self.c, self.dt
        q, dq = q[:, self.i], dq[:, self.i]
        residual = jp.clip(self.leak["residual"] * s["residual"] + c["residual_integrate_gain"] * action,
                           -c["residual_clamp"], c["residual_clamp"])
        residual = jp.where(s["frozen"][:, None], s["residual"], residual)
        # the trajectory: straight in joint space to the posture, the fastest joint at the speed and acceleration caps
        posture = jp.clip(goals["seed"], self.low + c["limit_margin"], self.high - c["limit_margin"])
        delta = posture - s["target"]
        dist = jp.maximum(jp.abs(delta).max(1, keepdims=True), 1e-9)
        cap = jp.minimum(jp.sqrt(2.0 * c["trajectory_max_acc"] * dist), c["trajectory_max_vel"])
        dv = delta / dt * jp.minimum(cap * dt / dist, 1.0) - s["velocity"]
        v = s["velocity"] + dv * jp.minimum(c["trajectory_max_acc"] * dt / jp.maximum(jp.abs(dv).max(1, keepdims=True), 1e-12), 1.0)
        target = jp.clip(s["target"] + v * dt, self.low, self.high)
        arrived = (jp.abs(target - posture).max(1) < c["arrived_tol"]) & (goals["seed_error"] < c["arrived_reach_tol"])
        # the pose error's integral, one weighted damped-least-squares step on the measured wrists
        frames = self.arms.frames(q)
        pos, quat = frames[1][0][:, :, 6], quat_from_matrix(frames[1][1][:, :, 6])
        goal = goals["goal"]
        w = jp.array([1.0, 1, 1, c["rot_weight"], c["rot_weight"], c["rot_weight"]], q.dtype)
        err = jp.concatenate([goal[..., :3] - pos, axis_angle(quat_mul(goal[..., 3:], quat_conj(quat)))], -1) * w
        J = (self.arms.jacobian_at(q, self.com) * w[:, None]).reshape(-1, 12, 15)
        Jq, JT = J * jp.ones(15, q.dtype).at[0].set(c["torso_integral_weight"]), jp.swapaxes(J, 1, 2)
        A = Jq @ JT + c["integral_damping"] ** 2 * jp.eye(12, dtype=q.dtype)
        step = mv(jp.swapaxes(Jq, 1, 2), jp.linalg.solve(A, err.reshape(-1, 12, 1))[..., 0])
        integral = self.leak["integral"] * s["integral"] + c["integral_gain"] * step * arrived[:, None]
        integral = jp.clip(integral, -c["integral_clamp"], c["integral_clamp"])
        limit = c["integral_clamp"] * ramp  # the torso's within the range it may use now (torso_range_scale)
        integral = integral.at[:, 0].set(jp.clip(integral[:, 0], -limit, limit))
        offset = -self.arms.gravity_torques(target, gravity_b * self.g) / self.kp
        gain = (ramp if c["residual_ramp"] else 1.0) * c["residual_gain"]
        want = jp.clip(target + offset + integral + residual * self.scale * gain, self.low, self.high)
        low, high = torque_bounds(q, dq, self.kp, self.kd, self.effort, c["torque_headroom"])
        # latch the residual once settled on the goal; a new goal or the goal's end releases it
        near = jp.linalg.norm(pos - goal[..., :3], axis=-1) < c["freeze_pos_tol"]
        on = goals["arm_mode"] & (near & (rotation_angle(quat, goal[..., 3:]) < c["freeze_rot_tol"])).all(1)
        frozen = s["frozen"] & arrived & goals["arm_mode"]
        settled = jp.where(arrived & on & ~frozen, s["settled"] + 1, 0)
        s = {"residual": residual, "target": target, "velocity": v, "integral": integral,
             "frozen": frozen | (settled >= self.settle), "settled": settled}
        return s, jp.maximum(jp.minimum(want, high), low)
