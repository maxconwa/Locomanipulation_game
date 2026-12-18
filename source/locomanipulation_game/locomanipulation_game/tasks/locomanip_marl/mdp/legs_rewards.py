"""The legs' gait clock and the reward terms that read it or the feet."""

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from ..smoothness import term_actions

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# --- gait clock ---
# The stride period and the stand/walk gate are the env cfg's gait_period (s per full stride) and zero_cmd_eps (a
# command norm over vx, vy, wz below it counts as standing).
STANCE_THRESHOLD = 0.55    # phase below this is stance


def standing_command(env: ManagerBasedRLEnv, cmd: torch.Tensor) -> torch.Tensor:
    """Per env, whether the command's norm over (vx, vy, wz) is under the env's zero_cmd_eps."""
    return torch.norm(cmd[:, :3], dim=1) < env.cfg.zero_cmd_eps


def leg_phase(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Each leg's phase in [0, 1), (num_envs, 2): the legs half a stride apart while a walk is commanded, both 0
    while standing."""
    standing = standing_command(env, env.command_manager.get_command(command_name))
    period = env.cfg.gait_period
    t = env.episode_length_buf * env.step_dt
    phase = torch.where(standing, torch.zeros_like(t, dtype=torch.float), (t % period) / period)
    offset = torch.where(standing, 0.0, 0.5)
    return torch.stack([phase, (phase + offset) % 1.0], dim=-1)


def gait_phase_sin(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Observation term: sin of each leg's phase. Shape (num_envs, 2)."""
    return torch.sin(2.0 * math.pi * leg_phase(env, command_name))


def gait_phase_cos(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Observation term: cos of each leg's phase. Shape (num_envs, 2)."""
    return torch.cos(2.0 * math.pi * leg_phase(env, command_name))


def contact_matches_phase(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity"
) -> torch.Tensor:
    """Number of feet whose contact (over the policy step's substeps) matches the gait clock's stance or swing."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history
    phase = leg_phase(env, command_name)
    res = torch.zeros(env.num_envs, device=env.device)
    for i, body_id in enumerate(sensor_cfg.body_ids):
        in_contact = forces[:, :, body_id, 2].max(dim=1)[0] > 1.0
        is_stance = phase[:, i] < STANCE_THRESHOLD
        res += (~(in_contact ^ is_stance)).float()
    return res


def feet_contact_forces(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, max_force: float = 700.0, window: int = 3
) -> torch.Tensor:
    """Each foot's contact force above max_force, summed (N): per foot the peak over the policy step's physics
    substeps of the force averaged over `window` consecutive substeps (6 ms at 500 Hz). The raw per-substep peak
    caught every landing's spike, and a policy charged with it stopped stepping."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1)
    if window > 1:
        force = force.unfold(1, window, 1).mean(dim=-1)  # (N, T - window + 1, B)
    return torch.sum((force.max(dim=1)[0] - max_force).clip(min=0.0), dim=1)


def body_pair_offset_band(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    axis: int,
    min_dist: float = 0.0,
    max_dist: float = 0.05,
    command_name: str | None = None,
) -> torch.Tensor:
    """In [0, 1]: 1 while one component of the two bodies' offset in the pelvis heading frame, |offset[axis]| (0
    fore-aft, 1 lateral), is within [min_dist, max_dist], exp(-100 x) at x m outside (0.37 at 1 cm, 0.05 at 3 cm): a
    reward for staying in the band only, the stance's width and stagger scored apart. With command_name, paid only
    while standing is commanded (0 otherwise)."""
    data = env.scene[asset_cfg.name].data
    offset = data.body_pos_w[:, asset_cfg.body_ids[0]] - data.body_pos_w[:, asset_cfg.body_ids[1]]
    dist = quat_apply_inverse(yaw_quat(data.root_quat_w), offset)[:, axis].abs()
    outside = torch.clamp(min_dist - dist, min=0.0) + torch.clamp(dist - max_dist, min=0.0)
    score = torch.exp(-outside * 100.0)
    if command_name is not None:
        score = score * standing_command(env, env.command_manager.get_command(command_name)).float()
    return score


def feet_load_balance_band(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, max_imbalance: float = 0.1, command_name: str = "base_velocity"
) -> torch.Tensor:
    """In [0, 1] while standing is commanded (0 otherwise): each foot's share of the two feet's vertical contact force
    (mean over the policy step's physics substeps), exp(-20 * the excess of |share - 0.5| over max_imbalance), so 1
    up to 60/40 at 0.1, 0.37 at 65/35, 0.14 at 70/30. Both feet unloaded scores as all on one."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    fz = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, 2].clamp(min=0.0).mean(dim=1)
    share = fz[:, 0] / fz.sum(dim=1).clamp(min=1.0)
    score = torch.exp(-torch.clamp((share - 0.5).abs() - max_imbalance, min=0.0) * 20.0)
    return score * standing_command(env, env.command_manager.get_command(command_name)).float()


def ankle_action_rate_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    action_name: str = "joint_pos",
) -> torch.Tensor:
    """Squared change of the ankles' raw actions since the last step (the sampled ones, or the policy's mean:
    smoothness.py). action_name's term must come first in the action vector (its joints are found by their index in
    that term)."""
    asset: Articulation = env.scene[asset_cfg.name]
    term = env.action_manager.get_term(action_name)
    action_order = {n: i for i, n in enumerate(term._joint_names)}
    ids = [action_order[asset.joint_names[i]] for i in asset_cfg.joint_ids]
    a, prev = term_actions(env, ids)  # the sampled actions, or the policy's mean (smoothness.py)
    return torch.sum(torch.square(prev - a), dim=1)


def standing_action_rate_l2(
    env: ManagerBasedRLEnv,
    action_name: str = "joint_pos",
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Squared change of one action term's raw actions (the sampled ones, or the policy's mean: smoothness.py) while
    standing is commanded, 0 while moving."""
    manager = env.action_manager
    start = 0
    for name, dim in zip(manager.active_terms, manager.action_term_dim):
        if name == action_name:
            idx = slice(start, start + dim)
            break
        start += dim
    else:
        raise KeyError(f"no action term {action_name!r}")
    a, prev = term_actions(env, idx)
    standing = standing_command(env, env.command_manager.get_command(command_name)).float()
    return torch.sum(torch.square(a - prev), dim=1) * standing


def standing_joint_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Sum of squared joint velocities (rad^2/s^2) for asset_cfg's joints while standing is commanded, 0 while moving."""
    dq = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    standing = standing_command(env, env.command_manager.get_command(command_name)).float()
    return torch.sum(torch.square(dq), dim=1) * standing
