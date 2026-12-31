"""The H1-2's joint encoders as /lowstate's motor_state reports them, the joint observations every task's actors read.

Velocity noise: a Gaussian whose std grows with the joint's speed, floor + per-speed x |dq|, both per joint group
(JOINT_VEL_NOISE_FLOOR, JOINT_VEL_NOISE_PER_SPEED), the floor above the still robot's. Hip rolls keep an elevated
per-speed slope so the policy does not lean on lagged hip-roll velocity for damping; ankles keep the walking robot's
measured slope; other joints (knees, hip pitch/yaw, torso, arms) use a lower default slope.

Position noise: uniform, the walking robot's worst (JOINT_POS_NOISE).

Encoder offsets: each leg joint's encoder reads its angle plus an offset drawn per reset (ENCODER_OFFSET_RAD), as a
motor zeroed slightly off does: the policy sees angle + offset, and the motor, holding its measured angle at the
target, puts the joint at target - offset (LocoManipMarlEnv applies both). The ankle pitches draw twice the others.

The MuJoCo evals (evals/mujoco/sim.py) load this file by path, outside Isaac Lab: the numbers and per_joint then, not
the noise cfg.
"""

from __future__ import annotations

import re

import torch

try:
    from isaaclab.utils import configclass
    from isaaclab.utils.noise import NoiseCfg
except ImportError:  # loaded by path outside Isaac Lab (the MuJoCo evals): the numbers only
    NoiseCfg = None

# rad/s: the velocity noise's floor per joint (first matching pattern; JOINT_VEL_NOISE_FLOOR_DEFAULT otherwise),
# about 2x the still robot's
JOINT_VEL_NOISE_FLOOR = {r".*_ankle_.*_joint": 0.02, r".*_(shoulder|elbow|wrist)_.*_joint": 0.015}
JOINT_VEL_NOISE_FLOOR_DEFAULT = 0.002
# rad/s of velocity noise std per rad/s of the joint's speed, per joint group (first matching pattern; the default
# otherwise). Hip rolls stay elevated so the policy doesn't lean on lagged hip-roll velocity for damping; ankles keep
# the walking robot's measured slope; other joints (including arms) stay clean.
JOINT_VEL_NOISE_PER_SPEED: dict[str, float] = {r".*_hip_roll_joint": 0.4, r".*_ankle_.*_joint": 0.3}
JOINT_VEL_NOISE_PER_SPEED_DEFAULT = 0.1
# rad: the position noise, uniform +- (the walking robot's worst 0.0025)
JOINT_POS_NOISE = 0.003
# rad: each leg joint's encoder offset, uniform +- per reset (first matching pattern); joints not named draw none
ENCODER_OFFSET_RAD = {r".*_ankle_pitch_joint": 0.025, r".*_(hip_.*|knee|ankle_roll)_joint": 0.02}


def per_joint(names: list[str], table: dict[str, float], default: float) -> list[float]:
    """Each name's value: the first pattern of table it matches in full, else default."""
    return [next((v for p, v in table.items() if re.fullmatch(p, n)), default) for n in names]


def joint_vel_noise_std(dq, floor, per_speed):
    """The velocity noise's std at speeds dq (a tensor or an array): floor + per_speed * |dq|, per column (floor and
    per_speed one per column, or one for all)."""
    return floor + per_speed * abs(dq)


def speed_scaled_gaussian_noise(data: torch.Tensor, cfg: SpeedScaledNoiseCfg) -> torch.Tensor:
    """data plus Gaussian noise of std floor + per_speed * |data|, per column."""
    if not isinstance(cfg.floor, torch.Tensor) or cfg.floor.device != data.device:
        cfg.floor = torch.as_tensor(cfg.floor, dtype=data.dtype, device=data.device)
    if not isinstance(cfg.per_speed, torch.Tensor) or cfg.per_speed.device != data.device:
        cfg.per_speed = torch.as_tensor(cfg.per_speed, dtype=data.dtype, device=data.device)
    return data + torch.randn_like(data) * joint_vel_noise_std(data, cfg.floor, cfg.per_speed)


if NoiseCfg is not None:

    @configclass
    class SpeedScaledNoiseCfg(NoiseCfg):
        """Additive Gaussian noise whose std grows with the observed value: floor (one per column, or one for all)
        plus per_speed times its magnitude (the joint encoders' velocities, module docstring)."""

        func = speed_scaled_gaussian_noise
        floor: torch.Tensor | list[float] | float = JOINT_VEL_NOISE_FLOOR_DEFAULT
        per_speed: torch.Tensor | list[float] | float = JOINT_VEL_NOISE_PER_SPEED_DEFAULT

    def joint_vel_noise(names: list[str], scale: float = 1.0) -> SpeedScaledNoiseCfg:
        """The encoders' velocity noise on the joints names, in that order, times scale."""
        floor = per_joint(names, JOINT_VEL_NOISE_FLOOR, JOINT_VEL_NOISE_FLOOR_DEFAULT)
        per_speed = per_joint(names, JOINT_VEL_NOISE_PER_SPEED, JOINT_VEL_NOISE_PER_SPEED_DEFAULT)
        return SpeedScaledNoiseCfg(floor=[scale * f for f in floor], per_speed=[scale * k for k in per_speed])
