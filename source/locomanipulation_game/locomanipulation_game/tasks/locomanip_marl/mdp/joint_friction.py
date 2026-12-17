"""Per-joint passive Coulomb & viscous friction (LocoManipMarlEnvCfg.joint_coulomb_nm / joint_viscous_nms).

Measured on the real H1-2 on 2026-12-16 (82 bags, mode-1 zero-torque gravity-canceling sweeps and single-joint step
output-error fits; CL_Assets robots/h1_2/joint_dynamics.yaml, mirrored in assets/h1_2_joint_dynamics.yaml).
Supersedes the invalid 2026-12-15 mode-0 brake coast-downs (which measured the motor driver's mode-0 brake).

Hip-roll passive link viscous damping is set to 0.0 in Isaac training because SeriesElasticActuator already models
the gear damper c ~ U(5, 20) N m s/rad; Coulomb friction (1.40 / 1.67 N m) is kept on all 27 joints.

Plain torch + PyYAML, no Isaac Lab (evals/common/test_wrist_friction.py); mdp.joint_friction_from_measured writes it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


def _load_dynamics_module():
    path = Path(__file__).resolve().parents[3] / "assets" / "h1_2_dynamics.py"
    spec = importlib.util.spec_from_file_location("locomanip_h1_2_dynamics", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_DYN = _load_dynamics_module()

# N m and N m s/rad per body joint (27 joints, Unitree motor order) from 2026-12-16 mode-1 SysID.
JOINT_COULOMB_NM, JOINT_VISCOUS_NMS = _DYN.load_friction(zero_hip_roll_viscous=True)
# Per-env multiplicative scale range U(0.5, 1.5) bracketing the measured values and DR intervals.
JOINT_FRICTION_SCALE_RANGE = (0.5, 1.5)


def friction_scale_draw(
    num_envs: int,
    num_joints: int,
    scale_range: tuple[float, float] | None,
    generator: torch.Generator | None = None,
    device="cpu",
) -> torch.Tensor:
    """(num_envs, num_joints): U(scale_range) per env and joint, or ones when scale_range is None."""
    if scale_range is None:
        return torch.ones(num_envs, num_joints, device=device)
    low, high = (float(v) for v in scale_range)
    if not 0.0 <= low <= high:
        raise ValueError(f"friction scale range {scale_range}: need 0 <= low <= high")
    return low + (high - low) * torch.rand(num_envs, num_joints, generator=generator, device=device)


def joint_friction_values(
    coulomb: torch.Tensor,
    viscous: torch.Tensor,
    coulomb_scale: torch.Tensor | None = None,
    viscous_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(Coulomb N m, viscous N m s/rad), each (num_envs, num_joints), scaled per env and joint."""
    c = coulomb.unsqueeze(0) if coulomb.ndim == 1 else coulomb
    v = viscous.unsqueeze(0) if viscous.ndim == 1 else viscous
    if coulomb_scale is not None:
        c = c * coulomb_scale.to(c)
    if viscous_scale is not None:
        v = v * viscous_scale.to(v)
    elif coulomb_scale is not None and v.shape[0] == 1 and coulomb_scale.shape[0] > 1:
        v = v.expand(coulomb_scale.shape[0], -1).clone()
    return c, v


def wrist_friction_values(
    inertia: torch.Tensor,
    decel: torch.Tensor,
    rate: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Legacy helper: (decel * inertia * scale, rate * inertia)."""
    friction = inertia * decel.to(inertia)
    if scale is not None:
        friction = friction * scale.to(inertia)
    return friction, inertia * rate.to(inertia)
