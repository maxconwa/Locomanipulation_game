"""The wrists' passive joint friction (LocoManipMarlEnvCfg.wrist_coulomb_decel / wrist_viscous_rate): GolemSysID's
measured per-joint decelerations turned into the sim's torques through the sim's own inertia, and the per-env draw.

GolemSysID (5070, 2026-12-15) fitted the real wrists' motors-off coast-downs from ~0.8 rad/s (stops in 0.04-0.06 s, a
near-linear decay) and powered tracking as a Coulomb deceleration A (rad/s^2) plus a viscous rate B (1/s) per joint:
torques A x I and B x I for the joint's inertia I. The fit measures accelerations, not torques, so the torques are set
with the plant's own nominal I (the articulation's joint-space inertia at the default pose with the URDF's masses, plus
the armature), which keeps the sim's bare-gripper coast-down at the real one's whatever the model's inertia. The real
coasts were measured with the bare grippers, so the torques are the motor's: drawn before the arm link mass and hand
payload draws, which add inertia, not friction.

Plain torch, no Isaac Lab (evals/common/test_wrist_friction.py); mdp.wrist_friction_from_decel writes it.
"""

from __future__ import annotations

import torch

# rad/s^2: each wrist joint's Coulomb deceleration (GolemSysID's coast-down fit)
WRIST_COULOMB_DECEL = {
    "left_wrist_roll_joint": 18.8, "left_wrist_pitch_joint": 18.9, "left_wrist_yaw_joint": 23.4,
    "right_wrist_roll_joint": 27.0, "right_wrist_pitch_joint": 9.8, "right_wrist_yaw_joint": 9.7}
# 1/s: each wrist joint's passive viscous rate (GolemSysID's powered fit), on top of the motor's kd
WRIST_VISCOUS_RATE = {
    "left_wrist_roll_joint": 5.0, "left_wrist_pitch_joint": 6.4, "left_wrist_yaw_joint": 0.5,
    "right_wrist_roll_joint": 2.4, "right_wrist_pitch_joint": 13.4, "right_wrist_yaw_joint": 9.5}


def friction_scale_draw(num_envs: int, num_joints: int, scale_range: tuple[float, float] | None,
                        generator: torch.Generator | None = None, device="cpu") -> torch.Tensor:
    """(num_envs, num_joints): U(scale_range) per env and joint, or ones when scale_range is None."""
    if scale_range is None:
        return torch.ones(num_envs, num_joints, device=device)
    low, high = (float(v) for v in scale_range)
    if not 0.0 <= low <= high:
        raise ValueError(f"friction scale range {scale_range}: need 0 <= low <= high")
    return low + (high - low) * torch.rand(num_envs, num_joints, generator=generator, device=device)


def wrist_friction_values(inertia: torch.Tensor, decel: torch.Tensor, rate: torch.Tensor,
                          scale: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(Coulomb torque, viscous coefficient), each (num_envs, num_joints): decel x inertia (x scale) in N m, and
    rate x inertia in N m s/rad, for inertia (num_envs, num_joints) kg m^2 and decel / rate (num_joints,)."""
    friction = inertia * decel.to(inertia)
    if scale is not None:
        friction = friction * scale.to(inertia)
    return friction, inertia * rate.to(inertia)
