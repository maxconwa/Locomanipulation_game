"""Joint-position actions with bounded targets: the legs' (BoundedJointPositionAction) and the arms'
(IKPostureArmAction: a base controller toward the arm command's joint solution plus the policy's residual).

Both bound each target to [hard lower - target_margin, hard upper + target_margin] (a negative margin keeps it
inside GOLEM's clip), narrowed to joint_limits where the cfg gives them (GOLEM's position e-stop range), and then to
where the PD torque it asks for at the measured state, stiffness (target - q) - damping qd, stays within
torque_headroom of the joint's effort limit (torque_bounds): GOLEM's safety layer e-stops on torque. What the policies
observe of their action: the legs the applied target in action units, the arms their integrated residual. The legs'
beyond_bounds (action units) is what the position bound cut off, for their action_beyond_clip penalty.
"""

from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass
from locomanipulation_game.lab.math import (compute_pose_error, matrix_from_quat, quat_apply, quat_error_magnitude, quat_inv,
                                 subtract_frame_transforms)

from ..hip_roll_drive import motor_effort_limits
from .payload import jacobian_at_offset
from .warm_start_ramp import ramped_lowpass_alpha
from locomanipulation_game.lab.robot import jacobians as lab_jacobians
from locomanipulation_game.lab.view import data as lab_data

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

__all__ = [
    "BoundedJointPositionAction",
    "BoundedJointPositionActionCfg",
    "IKPostureArmAction",
    "IKPostureArmActionCfg",
]


def position_bounds(asset, joint_ids, joint_names, margin: float, joint_limits: dict | None):
    """(lower, upper) of each target, (N, J): the hard limits widened by margin, narrowed to joint_limits[name]."""
    hard = lab_data(asset).joint_pos_limits[:, joint_ids]
    lower, upper = hard[..., 0] - margin, hard[..., 1] + margin
    for i, name in enumerate(joint_names):
        if joint_limits and name in joint_limits:
            low, high = joint_limits[name]
            lower[:, i] = lower[:, i].clamp(min=low)
            upper[:, i] = upper[:, i].clamp(max=high)
    return lower, upper


def torque_bounds(asset, joint_ids, headroom: float, joint_vel=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per joint, the targets whose PD torque at the measured state stays within headroom x the motor's effort limit
    (hip_roll_drive.motor_effort_limits): [q + (-h tau + kd qd) / kp, q + (h tau + kd qd) / kp], with the configured
    gains (explicit actuators zero the sim's). joint_vel: qd over every robot joint as the encoders read it
    (env.encoder_joint_vel), which is what lmg_deploy's bound uses; None: PhysX's."""
    data = lab_data(asset)
    q, qd = data.joint_pos[:, joint_ids], (data.joint_vel if joint_vel is None else joint_vel)[:, joint_ids]
    kp, kd = data.default_joint_stiffness[:, joint_ids], data.default_joint_damping[:, joint_ids]
    tau = headroom * motor_effort_limits(asset)[:, joint_ids]
    return q + (kd * qd - tau) / kp, q + (kd * qd + tau) / kp


class _BoundedTargets(JointPositionAction):
    """JointPositionAction whose targets are bounded (the module docstring); subclasses compute the target."""

    def __init__(self, cfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._lower, self._upper = position_bounds(
            self._asset, self._joint_ids, self._joint_names, cfg.target_margin, cfg.joint_limits
        )
        self._applied = lab_data(self._asset).joint_pos[:, self._joint_ids].clone()

    def _describe(self, extra: str = "") -> None:
        print(f"[INFO] {type(self).__name__}: {extra}targets within the hard limits +- {self.cfg.target_margin} rad"
              f"{' and joint_limits' if self.cfg.joint_limits else ''}: " + ", ".join(
                  f"{n} [{lo:.3f}, {hi:.3f}]" for n, lo, hi in zip(self._joint_names, self._lower[0].tolist(), self._upper[0].tolist())))

    def _apply_bounds(self, target: torch.Tensor) -> torch.Tensor:
        """Bound the target, apply it; returns the position-bounded target (before the torque bound)."""
        bounded = torch.maximum(torch.minimum(target, self._upper), self._lower)
        low, high = torque_bounds(self._asset, self._joint_ids, self.cfg.torque_headroom,
                                  getattr(self._env, "encoder_joint_vel", None))
        self._applied = torch.maximum(torch.minimum(bounded, high), low)
        self._processed_actions = self._applied
        return bounded

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._applied[ids] = lab_data(self._asset).joint_pos[ids][:, self._joint_ids]


class BoundedJointPositionAction(_BoundedTargets):
    """JointPositionAction (target = action * scale + offset, offset the default pose) with an optional one-pole
    target low-pass (target_lowpass_hz: y += alpha (target - y), alpha = 1 - exp(-2 pi f step_dt), before bounds;
    matches GOLEM lmg_deploy controller.py leg_action_lowpass_hz) and the bounds. A scale of 0 on every joint holds the
    default pose whatever the action (LocoManip-ArmsOnly-v0's legs); its applied action and its overshoot past the
    bounds then read 0, not the division by 0."""

    cfg: BoundedJointPositionActionCfg

    def __init__(self, cfg: BoundedJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._beyond = torch.zeros_like(self._raw_actions)
        self._held = not bool(torch.as_tensor(self._scale).any())
        hz = float(cfg.target_lowpass_hz or 0.0)
        self._lowpass_alpha = 1.0 - math.exp(-2.0 * math.pi * hz * env.step_dt) if hz > 0.0 else 1.0
        self._lowpass = lab_data(self._asset).joint_pos[:, self._joint_ids].clone()
        extra = "the default pose held (scale 0): " if self._held else ""
        if not self._held and hz > 0.0:
            ramp_note = ", ramped after warm-start" if cfg.ramp_lowpass else ""
            extra += f"target low-pass {hz:g} Hz (alpha={self._lowpass_alpha:.3f}{ramp_note}), "
        self._describe(extra)

    @property
    def effective_lowpass_alpha(self) -> float:
        """Current one-pole alpha: 1.0 during warm-start when ramp_lowpass is True, else target _lowpass_alpha."""
        if not self.cfg.ramp_lowpass or self._lowpass_alpha >= 1.0:
            return self._lowpass_alpha
        return ramped_lowpass_alpha(self._lowpass_alpha, float(getattr(self._env, "action_accel_scale", 1.0)))

    @property
    def applied_actions(self) -> torch.Tensor:
        if self._held:
            return torch.zeros_like(self._raw_actions)
        return (self._applied - self._offset) / self._scale

    @property
    def beyond_bounds(self) -> torch.Tensor:
        return self._beyond

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        target = self._raw_actions * self._scale + self._offset
        if not self._held:
            alpha = self.effective_lowpass_alpha
            if alpha < 1.0:
                self._lowpass = self._lowpass + alpha * (target - self._lowpass)
                target = self._lowpass
            else:
                self._lowpass = target.clone()
        bounded = self._apply_bounds(target)
        self._beyond = torch.zeros_like(target) if self._held else (target - bounded).abs() / abs(self._scale)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._beyond[ids] = 0.0
        self._lowpass[ids] = lab_data(self._asset).joint_pos[ids][:, self._joint_ids]


@configclass
class BoundedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = BoundedJointPositionAction

    target_margin: float = MISSING
    """rad past each hard joint limit a target may go (negative: inside it)."""
    joint_limits: dict[str, tuple[float, float]] | None = None
    """joint name -> (low, high) the target must also stay inside (golem_safety.position_envelope)."""
    torque_headroom: float = MISSING
    """Share of the effort limit the PD torque of a target may ask for at the measured state."""
    target_lowpass_hz: float = 0.0
    """Hz: one-pole low-pass cutoff on the joint target before bounds (exported as leg_action_lowpass_hz); 0: off."""
    ramp_lowpass: bool = False
    """If True, hold alpha=1.0 (unfiltered) through warm-start then ramp to target_lowpass_hz with action_accel_scale."""


GENTLE_PAST = 0.02
"""rad a joint may run past its posture before it brakes harder than trajectory_gentle_acc: GOLEM's GENTLE_PAST (golem_control
ik/arm_pipeline.py)."""


def gentle_step(ik_q, traj_v, posture, dt: float, max_vel: float, max_acc: float, gentle_acc: float, past: float):
    """One step of the trajectory of (N, joints) ik_q (rad) at traj_v (rad/s) toward posture: (ik_q, traj_v) after it. All joints
    move together along the straight line, the fastest at max_vel (rad/s), with gentle_acc (rad/s^2) for starts and planned stops,
    and up to max_acc for a joint that would otherwise run more than past rad over its target: a new goal behind it or right ahead.

    GOLEM's rule (golem_control ik/arm_pipeline.py, ArmPipeline._synchronized_step); evals/deploy/test_golem_arm_path.py holds it
    to GOLEM's own function."""
    delta = posture - ik_q
    dist = delta.abs().amax(dim=1, keepdim=True).clamp(min=1e-9)
    gentle = min(gentle_acc, max_acc)
    room = (delta * torch.sign(traj_v)).clamp(min=0.0) + past
    need = (traj_v.square() / (2.0 * room)).amax(dim=1, keepdim=True)
    acc = need.clamp(min=gentle, max=max_acc)
    # the most from which a stop at the target fits, with the way this step still goes at it: GOLEM's
    # gentle * (sqrt(dt^2 + 2 dist / gentle) - dt), written without the difference, which float32 would round off
    cap = (2.0 * dist / (torch.sqrt(dt**2 + 2.0 * dist / gentle) + dt)).clamp(max=max_vel)
    dv = delta / dt * (cap * dt / dist).clamp(max=1.0) - traj_v
    v = traj_v + dv * (acc * dt / dv.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)).clamp(max=1.0)
    return ik_q + v * dt, v


class IKPostureArmAction(_BoundedTargets):
    """Arm joint targets: a base controller toward the arm command's joint solution, plus the policy's residual.

    Each policy step:
    - the posture: the arm command's joint solution for the commanded wrist poses (ArmTargetsCommand.seed_q, damped
      least squares re-solved every step; the default angles for the rest pose), inside the target bounds less
      limit_margin;
    - the trajectory: the target moves from its own last value toward the posture, each arm's joints together along
      the straight joint-space line, the fastest at trajectory_max_vel, starting and arriving gently
      (trajectory_gentle_acc) and never changing its velocity by more than trajectory_max_acc (_synchronized_step);
    - the gravity offset: each arm joint's gravity torque at the trajectory's target (the command's ArmKinematics, the
      URDF's masses, gravity from the pelvis's projected gravity) over its nominal kp, so the PD holds the target's
      angles instead of sagging under the arms' weight;
    - the pose-error integral: each step the trajectory has arrived at the posture (_arrived), the damped-least-squares
      step that would close the measured wrists' pose error (the 6-D error in the pelvis frame, [position, rot_weight
      x axis-angle], the wrist Jacobian's rows weighted alike) times integral_gain is added to it; it leaks toward 0
      (integral_leak_s) and is clamped to +-integral_clamp rad per joint. The Jacobian is PhysX's with its linear rows
      moved back to the URDF's wrist centre of mass (_urdf_com_jacobian): a hand payload moves the body's, and the
      controller's kinematics never see the load (lmg_deploy's upper_jacobian is the URDF's);
    - the residual: the policy's action integrated, each step leaking toward 0 (time constant residual_leak_s), gaining
      residual_integrate_gain x the action and clamped to +-residual_clamp action units; the policy observes it;
    - the target: the sum of the four, the residual times scale x residual_gain (and, with residual_ramp, the arm
      command's goal_ramp: 0 until the warm start ends), bounded (the module doc).

    The residual is latched once the trajectory has arrived and both wrists have been inside freeze_pos_tol /
    freeze_rot_tol of the command for freeze_settle_s: the policy's output is ignored and its correction held as it
    was, until the next goal or the arm goal's end.
    """

    cfg: IKPostureArmActionCfg

    def __init__(self, cfg: IKPostureArmActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        robot = self._asset
        self._arm_cols, self._jac_cols, self._body_ids, self._jac_body_ids = [], [], [], []
        names = list(self._joint_names)
        # PhysX Jacobians of a floating base have 6 leading root columns; a fixed base's (the pelvis pinned,
        # LocoManip-ArmsOnly-v0) have none and leave the root body out of their rows
        root_cols, root_rows = (0, 1) if robot.is_fixed_base else (6, 0)
        for body, arm_joints in zip(cfg.body_names, cfg.arm_joint_names):
            joint_ids, _ = robot.find_joints(arm_joints, preserve_order=True)
            self._arm_cols.append([names.index(j) for j in arm_joints])  # columns in this term's action
            self._jac_cols.append([j + root_cols for j in joint_ids])
            self._body_ids.append(robot.find_bodies(body)[0][0])
            self._jac_body_ids.append(self._body_ids[-1] - root_rows)
        self._torso_col = (names.index(cfg.torso_joint_name)
                           if cfg.torso_joint_name and cfg.torso_joint_name in names else None)
        if self._torso_col is not None:
            torso_jid = robot.find_joints([cfg.torso_joint_name], preserve_order=True)[0][0]
            self._torso_jac_col = torso_jid + root_cols
            self._upper_cols = [self._torso_col] + [c for cols in self._arm_cols for c in cols]
            self._upper_jac_cols = [self._torso_jac_col] + [c for cols in self._jac_cols for c in cols]
        self._residual = torch.zeros_like(self._raw_actions)  # the integrated residual, action units
        self._rest = lab_data(robot).default_joint_pos[:, self._joint_ids].clone()
        self._ik_lower = self._lower + cfg.limit_margin
        self._ik_upper = self._upper - cfg.limit_margin
        self._row_weight = torch.tensor([1.0, 1.0, 1.0, cfg.rot_weight, cfg.rot_weight, cfg.rot_weight],
                                        device=self.device)
        self._eye6 = torch.eye(6, device=self.device) * cfg.integral_damping ** 2
        if self._torso_col is not None:
            self._row_weight12 = self._row_weight.repeat(len(cfg.body_names))
            self._eye12 = torch.eye(6 * len(cfg.body_names), device=self.device) * cfg.integral_damping ** 2
            self._upper_joint_weights = torch.ones(len(self._upper_cols), device=self.device)
            self._upper_joint_weights[0] = cfg.torso_integral_weight
        self._posture = self._rest.clone()  # where the trajectory goes
        self._ik_q = lab_data(robot).joint_pos[:, self._joint_ids].clone()  # the trajectory's target, its own last value
        self._traj_v = torch.zeros_like(self._ik_q)  # the trajectory's velocity (rad/s)
        self._frozen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # the residual latched
        self._settled_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._settle_steps = max(1, int(round(cfg.freeze_settle_s / env.step_dt)))
        self._kp_nominal = lab_data(robot).default_joint_stiffness[:, self._joint_ids].clone()
        self._gravity = torch.zeros_like(self._ik_q)  # the last step's gravity offset (rad)
        self._integral = torch.zeros_like(self._ik_q)  # the pose error's integral (rad)
        self._integral_leak = math.exp(-env.step_dt / cfg.integral_leak_s)
        self._residual_leak = math.exp(-env.step_dt / cfg.residual_leak_s)
        self._describe(f"arms on {cfg.body_names}: trajectory at {cfg.trajectory_max_vel} rad/s, "
                       f"{cfg.trajectory_max_acc} rad/s^2, residual scale {cfg.scale}; ")

    @property
    def applied_actions(self) -> torch.Tensor:
        return self._residual

    @property
    def frozen(self) -> torch.Tensor:
        """(N,): the envs whose residual is latched."""
        return self._frozen

    def _hold_zero(self, actions: torch.Tensor) -> bool:
        """cfg.hold_zero (evaluations with no arms policy): every arm joint's target 0 rad, no base controller, no
        residual."""
        if not self.cfg.hold_zero:
            return False
        self._raw_actions[:] = actions
        self._residual = torch.zeros_like(self._residual)
        self._apply_bounds(torch.zeros_like(self._applied))
        return True

    def _urdf_com_jacobian(self, jac: torch.Tensor, arm: int) -> torch.Tensor:
        """jac (N, 6, cols): the arm's wrist Jacobian from PhysX, world frame, whose linear rows give the velocity of
        the body's centre of mass as PhysX holds it, which a hand payload (mdp.payload.add_hand_payload) moved toward
        the pinch point. Returns it with the linear rows at the URDF's centre of mass (v + w x r, r from the moved
        centre to the URDF's), so the base controller's kinematics are load-free, as lmg_deploy's; jac itself without
        a payload event (env.payload_com_shift_b)."""
        shift = getattr(self._env, "payload_com_shift_b", None)
        if shift is None:
            return jac
        body = self._body_ids[arm]
        r = quat_apply(lab_data(self._asset).body_quat_w[:, body], -shift[:, body])  # world: moved centre -> URDF's
        return jacobian_at_offset(jac, r)

    def _wrist_and_jacobian(self, arm: int, jacobians: torch.Tensor, to_root: torch.Tensor, root_pos: torch.Tensor,
                            root_quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One arm's wrist position (N, 3) and quaternion (N, 4) in the root frame, and its Jacobian (N, 6, arm
        joints) rotated into that frame."""
        robot, body = self._asset, self._body_ids[arm]
        ee_pos, ee_quat = subtract_frame_transforms(
            root_pos, root_quat, lab_data(robot).body_pos_w[:, body], lab_data(robot).body_quat_w[:, body])
        jac = self._urdf_com_jacobian(jacobians[:, self._jac_body_ids[arm]][:, :, self._jac_cols[arm]], arm)  # world
        return ee_pos, ee_quat, torch.cat([torch.bmm(to_root, jac[:, :3]), torch.bmm(to_root, jac[:, 3:])], dim=1)

    def _gravity_offset(self, term, q: torch.Tensor) -> torch.Tensor:
        """(N, joints): minus each upper-body joint's gravity torque at q over its nominal kp."""
        gravity_b = lab_data(self._asset).projected_gravity_b * abs(self._env.sim.cfg.gravity[2])
        kin = term._kin
        if self._torso_col is not None:
            tau = kin.gravity_torques(q[:, self._upper_cols].to(kin.dtype), gravity_b).to(q.dtype)
            self._gravity[:, self._upper_cols] = -tau / self._kp_nominal[:, self._upper_cols]
            return self._gravity
        q_arms = torch.stack([q[:, cols] for cols in self._arm_cols], dim=1)
        tau = kin.gravity_torques(q_arms.to(kin.dtype), gravity_b).to(q.dtype)
        for arm, cols in enumerate(self._arm_cols):
            self._gravity[:, cols] = -tau[:, arm] / self._kp_nominal[:, cols]
        return self._gravity

    def process_actions(self, actions: torch.Tensor):
        if self._hold_zero(actions):
            return
        cfg = self.cfg
        self._raw_actions[:] = actions
        # detached: outside skrl's no_grad the recursion would chain the policy's graph across steps
        stepped = (self._residual_leak * self._residual + cfg.residual_integrate_gain * actions.detach()).clamp(
            -cfg.residual_clamp, cfg.residual_clamp)
        self._residual = torch.where(self._frozen.unsqueeze(1), self._residual, stepped)
        robot = self._asset
        term = self._env.command_manager.get_term(cfg.command_name)
        gain = (term.goal_ramp if cfg.residual_ramp else 1.0) * cfg.residual_gain
        base = self._rest.clone()
        if self._torso_col is not None and term.seed_q.ndim == 2:
            base[:, self._upper_cols] = term.seed_q
        else:
            for arm, cols in enumerate(self._arm_cols):
                base[:, cols] = term.seed_q[:, arm]
        self._posture = torch.maximum(torch.minimum(base, self._ik_upper), self._ik_lower)
        root_pos, root_quat = lab_data(robot).root_pos_w, lab_data(robot).root_quat_w
        self._ik_q = torch.maximum(torch.minimum(self._synchronized_step(), self._upper), self._lower)
        arrived = self._arrived(term)
        if cfg.integral_gain > 0.0:
            to_root = matrix_from_quat(quat_inv(root_quat))
            jacobians = lab_jacobians(robot)
            self._update_integral(term.believed_b, arrived, jacobians, to_root, root_pos, root_quat)
            if self._torso_col is not None:  # the torso's integral within the range it may use now
                limit = cfg.integral_clamp * getattr(term, "torso_range_scale", 1.0)
                self._integral[:, self._torso_col].clamp_(-limit, limit)
        self._apply_bounds(self._ik_q + self._gravity_offset(term, self._ik_q) + self._integral
                           + self._residual * (self._scale * gain))
        self._update_freeze(term, arrived, root_pos, root_quat)

    def _arrived(self, term) -> torch.Tensor:
        """(N,): the trajectory's target is within arrived_tol rad of the posture, and the posture's wrists within
        arrived_reach_tol m of the command (the arm command's seed_error): the integral and the latch run on a goal
        the solution reaches, and never wind up on one out of reach."""
        lag = (self._ik_q - self._posture).abs().amax(dim=1)
        return (lag < self.cfg.arrived_tol) & (term.seed_error < self.cfg.arrived_reach_tol)

    def _update_freeze(self, term, arrived: torch.Tensor, root_pos: torch.Tensor, root_quat: torch.Tensor):
        """Latch (class doc) or release each env's residual for the next step."""
        cfg = self.cfg
        self._frozen &= arrived & term.arm_mode  # a new goal moves the posture
        on_goal = term.arm_mode.clone()
        robot = self._asset
        for arm, body in enumerate(self._body_ids):
            ee_pos, ee_quat = subtract_frame_transforms(
                root_pos, root_quat, lab_data(robot).body_pos_w[:, body], lab_data(robot).body_quat_w[:, body])
            on_goal &= torch.norm(ee_pos - term.believed_b[:, arm, :3], dim=-1) < cfg.freeze_pos_tol
            on_goal &= quat_error_magnitude(ee_quat, term.believed_b[:, arm, 3:]) < cfg.freeze_rot_tol
        settling = arrived & on_goal & ~self._frozen
        self._settled_steps = torch.where(settling, self._settled_steps + 1, torch.zeros_like(self._settled_steps))
        self._frozen |= self._settled_steps >= self._settle_steps

    def _update_integral(self, command, arrived, jacobians, to_root, root_pos, root_quat):
        """Leak the pose-error integral, add integral_gain x the weighted DLS step on the measured wrists' error
        where the trajectory has arrived, clamp (class doc)."""
        cfg = self.cfg
        arrived = arrived.float().unsqueeze(1)
        self._integral *= self._integral_leak
        if self._torso_col is not None:
            robot = self._asset
            jacs, errs = [], []
            for arm, body in enumerate(self._body_ids):
                ee_pos, ee_quat = subtract_frame_transforms(
                    root_pos, root_quat, lab_data(robot).body_pos_w[:, body], lab_data(robot).body_quat_w[:, body])
                jac = self._urdf_com_jacobian(jacobians[:, self._jac_body_ids[arm]][:, :, self._upper_jac_cols], arm)
                jac_b = torch.cat([torch.bmm(to_root, jac[:, :3]), torch.bmm(to_root, jac[:, 3:])], dim=1)
                jacs.append(jac_b)
                pos_err, rot_err = compute_pose_error(ee_pos, ee_quat, command[:, arm, :3], command[:, arm, 3:],
                                                      rot_error_type="axis_angle")
                errs.append(torch.cat([pos_err, rot_err], dim=1))
            jac_w = torch.cat(jacs, dim=1) * self._row_weight12.view(1, -1, 1)
            jac_q = jac_w * self._upper_joint_weights.view(1, 1, -1)
            err_w = (torch.cat(errs, dim=1) * self._row_weight12).unsqueeze(2)
            step = (jac_q.transpose(1, 2) @ torch.linalg.solve(jac_q @ jac_w.transpose(1, 2) + self._eye12, err_w))
            self._integral[:, self._upper_cols] += cfg.integral_gain * step.squeeze(2) * arrived
        else:
            for arm, cols in enumerate(self._arm_cols):
                ee_pos, ee_quat, jac = self._wrist_and_jacobian(arm, jacobians, to_root, root_pos, root_quat)
                jac_w = jac * self._row_weight.view(1, 6, 1)
                pos_err, rot_err = compute_pose_error(ee_pos, ee_quat, command[:, arm, :3], command[:, arm, 3:],
                                                      rot_error_type="axis_angle")
                err_w = (torch.cat([pos_err, rot_err], dim=1) * self._row_weight).unsqueeze(2)
                step = (jac_w.transpose(1, 2) @ torch.linalg.solve(jac_w @ jac_w.transpose(1, 2) + self._eye6, err_w))
                self._integral[:, cols] += cfg.integral_gain * step.squeeze(2) * arrived
        self._integral.clamp_(-cfg.integral_clamp, cfg.integral_clamp)

    def _synchronized_step(self) -> torch.Tensor:
        """(N, joints): the trajectory's next target: all coordinated upper-body joints (torso + both arms when torso
        is unlocked, else per arm) one gentle_step further to the posture."""
        cfg = self.cfg
        ik = self._ik_q.clone()
        for cols in [self._upper_cols] if self._torso_col is not None else self._arm_cols:
            ik[:, cols], self._traj_v[:, cols] = gentle_step(
                self._ik_q[:, cols], self._traj_v[:, cols], self._posture[:, cols], self._env.step_dt, cfg.trajectory_max_vel,
                cfg.trajectory_max_acc, cfg.trajectory_gentle_acc, GENTLE_PAST)
        return ik

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._residual[ids] = 0.0
        self._posture[ids] = self._rest[ids]
        self._ik_q[ids] = lab_data(self._asset).joint_pos[ids][:, self._joint_ids]
        self._traj_v[ids] = 0.0
        self._frozen[ids] = False
        self._settled_steps[ids] = 0
        self._integral[ids] = 0.0


@configclass
class IKPostureArmActionCfg(JointPositionActionCfg):
    """joint_names must cover both arms' joints; scale is the residual's rad per action unit."""

    class_type: type = IKPostureArmAction

    body_names: list[str] = MISSING
    """One end-effector body per arm, in the order of the arm command's bodies."""
    arm_joint_names: list[list[str]] = MISSING
    """Per arm, its joints, in kinematic order."""
    torso_joint_name: str | None = "torso_joint"
    """Optional shared torso joint included in joint_names; when present, solved and integrated jointly with both arms."""
    command_name: str = "arm_targets"
    target_margin: float = MISSING
    joint_limits: dict[str, tuple[float, float]] | None = None
    """joint name -> (low, high) the target must also stay inside (golem_safety.position_envelope)."""
    torque_headroom: float = MISSING
    hold_zero: bool = False
    """Evaluation only (evals/, a legs eval with no arms policy): every arm joint's target is 0 rad, without the
    base controller or the residual. Training never sets it."""

    # -- the trajectory
    limit_margin: float = 0.05
    """rad inside the target bounds the posture stays."""
    trajectory_max_vel: float = 2.0
    """rad/s: each arm's joints move together along the straight joint-space line to the posture, the fastest at this
    speed (IKPostureArmAction._synchronized_step)."""
    trajectory_max_acc: float = 10.0
    """rad/s^2 of the fastest-changing joint, at most."""
    trajectory_gentle_acc: float = 3.0
    """rad/s^2 of it for starts and arrivals: GOLEM's GENTLE_ACC (golem_control controllers/whole_body.py), a constant
    there, so the export does not carry it."""
    arrived_tol: float = 0.01
    """rad: the trajectory has arrived with its target this close to the posture ..."""
    arrived_reach_tol: float = 0.01
    """m: ... and the posture's wrists this close to the command (a goal out of reach: no integral, no latch)."""

    # -- the pose-error integral
    integral_gain: float = 0.01
    """Share of the DLS step on the measured pose error added to the target's integral per step; 0: off."""
    integral_leak_s: float = 60.0
    """s: the integral's leak toward 0."""
    integral_clamp: float = 0.3
    """rad per joint: the integral's bound."""
    integral_damping: float = 0.05
    """The integral's damped-least-squares lambda."""
    rot_weight: float = 0.3
    """The pose-error integral's rotation error's and Jacobian rotation rows' weight against position's (1 per m)."""
    torso_integral_weight: float = 0.1
    """Inverse-cost weight on torso_joint in the coupled 15-DoF integral DLS step (1.0 for arm joints)."""

    # -- the residual
    residual_integrate_gain: float = 0.02
    """Action units added to the residual per step per action unit (|a| = 1: the clamp in 0.5 s at 100 Hz)."""
    residual_leak_s: float = 5.0
    """s: the integrated residual's leak toward 0."""
    residual_clamp: float = 1.0
    """Action units: the integrated residual's bound (x scale: rad)."""
    residual_gain: float = 1.0
    """Times scale (one number, so a run can override it; scale is per joint): 0 leaves the base controller alone."""
    residual_ramp: bool = True
    """Scale the residual by the arm command's goal_ramp: the base controller alone until the warm start ends."""
    freeze_pos_tol: float = 0.001
    """m: each wrist's distance from the command (pelvis frame) to count as on the goal for the latch."""
    freeze_rot_tol: float = math.radians(5.0)
    """rad: each wrist's rotation from the command to count as on the goal."""
    freeze_settle_s: float = 0.5
    """s on the goal with the trajectory arrived before the residual is latched."""
