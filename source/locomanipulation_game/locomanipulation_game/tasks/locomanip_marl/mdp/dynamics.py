"""The motors' per-env gains and strength, and the wrists' Coulomb friction."""

from __future__ import annotations

import re

import torch
from typing import TYPE_CHECKING

from isaaclab.actuators import IdealPDActuator
from isaaclab.managers import SceneEntityCfg

from .joint_friction import friction_scale_draw, wrist_friction_values

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_actuator_scales(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    gain_range: tuple[float, float],
    strength_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_gain_ranges: dict[str, tuple[float, float]] | None = None,
):
    """Reset event: per env and joint of every explicit PD actuator (IdealPDActuator, so not the implicit grippers),
    kp and kd x U(gain_range) together and the motor's torque x U(strength_range) (kp, kd and the effort limit
    together), from the actuator's nominal values. The torque bounds and GOLEM's e-stop checks keep reading the
    nominal gains (data.default_joint_stiffness), as the deploy knows only those. joint_gain_ranges (joint name
    pattern -> range) replaces gain_range for the joints it names."""
    robot = env.scene[asset_cfg.name]
    actuators = {n: a for n, a in robot.actuators.items() if isinstance(a, IdealPDActuator)}
    if not hasattr(env, "_actuator_nominal"):
        env._actuator_nominal = {n: (a.stiffness.clone(), a.damping.clone(), a.effort_limit.clone())
                                 for n, a in actuators.items()}
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else torch.as_tensor(env_ids, device=env.device)
    n = len(ids)
    for name, act in actuators.items():
        kp, kd, limit = env._actuator_nominal[name]
        cols = act.num_joints
        low = torch.full((cols,), float(gain_range[0]), device=env.device)
        high = torch.full((cols,), float(gain_range[1]), device=env.device)
        for pattern, (lo, hi) in (joint_gain_ranges or {}).items():
            for i, joint in enumerate(act.joint_names):
                if re.fullmatch(pattern, joint):
                    low[i], high[i] = lo, hi
        gain = low + (high - low) * torch.rand(n, cols, device=env.device)
        strength = strength_range[0] + (strength_range[1] - strength_range[0]) * torch.rand(n, cols, device=env.device)
        act.stiffness[ids] = kp[ids] * gain * strength
        act.damping[ids] = kd[ids] * gain * strength
        act.effort_limit[ids] = limit[ids] * strength



def wrist_friction_from_decel(env: ManagerBasedEnv, env_ids: torch.Tensor | None, decel: dict[str, float],
                              viscous_rate: dict[str, float], scale_range: tuple[float, float] | None,
                              asset_name: str = "robot", add_armature: bool = True):
    """Startup event, before the mass and payload draws (the nominal inertia): per env and named joint, the Coulomb
    friction decel[j] x I x U(scale_range) (static and dynamic alike) and the viscous friction viscous_rate[j] x I
    (Isaac Sim 5: efforts, N m, and N m s/rad). I is the joint's inertia: the articulation's generalized mass matrix's
    diagonal at the current (default) pose, which PhysX gives without the joint's armature, plus the armature
    (add_armature; a wrist roll's diagonal is 0.0023 kg m^2 against its 0.01 armature, and its coast-down decelerates
    at friction / (diagonal + armature)). mdp/joint_friction.py."""
    robot = env.scene[asset_name]
    ids = (torch.arange(env.num_envs, device=env.device) if env_ids is None
           else torch.as_tensor(env_ids, device=env.device))
    names = list(decel)
    joint_ids = robot.find_joints(names, preserve_order=True)[0]
    mass = robot.root_physx_view.get_generalized_mass_matrices().to(env.device)
    off = mass.shape[1] - robot.num_joints  # a floating base's 6 leading rows
    cols = torch.as_tensor(joint_ids, device=env.device) + off
    inertia = mass[ids][:, cols, cols]
    if add_armature:
        inertia = inertia + robot.data.joint_armature[ids][:, joint_ids]
    scale = friction_scale_draw(len(ids), len(names), scale_range, device=env.device)
    a = torch.tensor([decel[n] for n in names], device=env.device)
    b = torch.tensor([viscous_rate.get(n, 0.0) for n in names], device=env.device)
    friction, viscous = wrist_friction_values(inertia, a, b, scale)
    robot.write_joint_friction_coefficient_to_sim(
        joint_friction_coeff=friction, joint_dynamic_friction_coeff=friction, joint_viscous_friction_coeff=viscous,
        joint_ids=torch.as_tensor(joint_ids, device=env.device), env_ids=ids)
    env.wrist_friction = {"names": names, "inertia": inertia, "friction": friction, "viscous": viscous}
    print("[INFO] Wrist friction (mean over envs; I kg m^2, Coulomb N m, viscous N m s/rad): " + ", ".join(
        f"{n} I {i:.4f} F {f:.3f} B {v:.3f}" for n, i, f, v in zip(
            names, inertia.mean(0).tolist(), friction.mean(0).tolist(), viscous.mean(0).tolist())))
