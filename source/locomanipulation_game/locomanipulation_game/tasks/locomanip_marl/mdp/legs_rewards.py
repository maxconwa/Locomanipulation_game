"""The legs' gait clock and the reward terms that read it or the feet."""

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from locomanipulation_game.lab.math import quat_apply_inverse, yaw_quat

from ..hip_roll_drive import motor_effort_limits
from ..smoothness import term_actions
from .warm_start_ramp import ramped_threshold
from locomanipulation_game.lab.motion import joint_vel as joint_speed
from locomanipulation_game.lab.view import data as lab_data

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
    forces = lab_data(sensor).net_forces_w_history
    phase = leg_phase(env, command_name)
    if not getattr(sensor, "_left_foot_first", False):  # once: phase has the left leg first
        names = [sensor.body_names[i] for i in sensor_cfg.body_ids]
        if [n.split("_")[0] for n in names] != ["left", "right"]:
            raise RuntimeError(f"contact_matches_phase needs the left and then the right foot, not {names}")
        sensor._left_foot_first = True
    res = torch.zeros(env.num_envs, device=env.device)
    for i, body_id in enumerate(sensor_cfg.body_ids):
        in_contact = forces[:, :, body_id, 2].max(dim=1)[0] > 1.0
        is_stance = phase[:, i] < STANCE_THRESHOLD
        res += (~(in_contact ^ is_stance)).float()
    return res


def feet_contact_forces(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    max_force: float = 700.0,
    window: int = 3,
    max_force_warm_start: float | None = None,
) -> torch.Tensor:
    """Each foot's contact force above max_force, summed (N): per foot the peak over the policy step's physics
    substeps of the force averaged over `window` consecutive substeps (6 ms at 500 Hz). The raw per-substep peak
    caught every landing's spike, and a policy charged with it stopped stepping. With max_force_warm_start set,
    the ceiling ramps from max_force_warm_start (warm-start) down to max_force with env.action_accel_scale."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = lab_data(sensor).net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1)
    if window > 1:
        force = force.unfold(1, window, 1).mean(dim=-1)  # (N, T - window + 1, B)
    limit = (ramped_threshold(max_force_warm_start, max_force, float(getattr(env, "action_accel_scale", 1.0)))
             if max_force_warm_start is not None else max_force)
    return torch.sum((force.max(dim=1)[0] - limit).clip(min=0.0), dim=1)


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
    data = lab_data(env.scene[asset_cfg.name])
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
    fz = lab_data(sensor).net_forces_w_history[:, :, sensor_cfg.body_ids, 2].clamp(min=0.0).mean(dim=1)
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
    dq = joint_speed(env.scene[asset_cfg.name])[:, asset_cfg.joint_ids]
    standing = standing_command(env, env.command_manager.get_command(command_name)).float()
    return torch.sum(torch.square(dq), dim=1) * standing


class feet_impact_vel_l2(ManagerTermBase):
    """Squared excess downward foot velocity (m^2/s^2) on touchdown (first contact step after airborne), ramped in
    after warm-start with env.action_accel_scale so early stepping is never suppressed.

    Uses the previous step's airborne vertical velocity (before PhysX's floor impulse snaps vz to ~0), penalizing
    only downward speed exceeding max_speed (m/s).
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        scfg = cfg.params["sensor_cfg"]
        n_feet = (len(scfg.body_ids) if isinstance(scfg.body_ids, (list, tuple))
                  else len(env.scene.sensors[scfg.name].body_names))
        self._prev_contact = torch.ones((env.num_envs, n_feet), dtype=torch.bool, device=env.device)
        self._prev_vz = torch.zeros((env.num_envs, n_feet), device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._prev_contact[ids] = True
        self._prev_vz[ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        max_speed: float = 0.20,
        contact_threshold: float = 10.0,
        ramped: bool = True,
    ) -> torch.Tensor:
        sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        fz = lab_data(sensor).net_forces_w_history[:, :, sensor_cfg.body_ids, 2].max(dim=1)[0]
        in_contact = fz > contact_threshold
        touchdown = in_contact & ~self._prev_contact
        vz = lab_data(env.scene[asset_cfg.name]).body_lin_vel_w[:, asset_cfg.body_ids, 2]
        # Impact speed: worst downward speed between the last airborne step and the current step
        impact_vz = torch.minimum(self._prev_vz, vz)
        excess = (-impact_vz - max_speed).clamp(min=0.0)
        penalty = torch.sum(torch.square(excess) * touchdown.float(), dim=1)
        self._prev_contact[:] = in_contact
        self._prev_vz[:] = vz
        if ramped:
            penalty = penalty * float(getattr(env, "action_accel_scale", 1.0))
        return penalty


def _sole_pitch(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """(N, feet) sole pitch (rad), -asin(R_foot[2, 0]): + toe down, - toe up (heel-first)."""
    q = lab_data(env.scene[asset_cfg.name]).body_quat_w[:, asset_cfg.body_ids]  # wxyz
    w, x, y, z = q.unbind(-1)
    return -torch.asin((2.0 * (x * z - w * y)).clamp(-1.0, 1.0))


class feet_touchdown_pitch_exp(ManagerTermBase):
    """In [0, feet] per step: at each touchdown (first contact step after airborne, feet_impact_vel_l2's detection) while
    walking forward (vx_cmd >= min_fwd_speed), exp(-((pitch - landing_pitch_rad) / std)^2) on the foot's sole pitch on
    the LAST AIRBORNE step (by the step that registers contact the foot may already have flattened). feet_heel_toe
    scores late swing; this scores the landing itself, which the robot's bag measures (bag 0219: heel-first 83 % of
    touchdowns, 2.1 deg toe-up vs MuJoCo's 96-98 %, 5.0 deg). Ramped in after warm-start."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        scfg = cfg.params["sensor_cfg"]
        n_feet = (len(scfg.body_ids) if isinstance(scfg.body_ids, (list, tuple))
                  else len(env.scene.sensors[scfg.name].body_names))
        self._prev_contact = torch.ones((env.num_envs, n_feet), dtype=torch.bool, device=env.device)
        self._prev_pitch = torch.zeros((env.num_envs, n_feet), device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._prev_contact[ids] = True
        self._prev_pitch[ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        command_name: str = "base_velocity",
        landing_pitch_rad: float = -0.14,
        std: float = 0.10,
        min_fwd_speed: float = 0.10,
        contact_threshold: float = 10.0,
        ramped: bool = True,
    ) -> torch.Tensor:
        sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        fz = lab_data(sensor).net_forces_w_history[:, :, sensor_cfg.body_ids, 2].max(dim=1)[0]
        in_contact = fz > contact_threshold
        touchdown = in_contact & ~self._prev_contact
        pitch = _sole_pitch(env, asset_cfg)
        score = torch.exp(-torch.square((self._prev_pitch - landing_pitch_rad) / std)) * touchdown.float()
        self._prev_contact[:] = in_contact
        self._prev_pitch[:] = pitch
        cmd = env.command_manager.get_command(command_name)
        fwd = (cmd[:, 0] >= min_fwd_speed) & ~standing_command(env, cmd)
        out = score.sum(dim=1) * fwd.float()
        if ramped:
            out = out * float(getattr(env, "action_accel_scale", 1.0))
        return out


def feet_heel_toe_pitch_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    landing_pitch_rad: float = -0.175,
    std: float = 0.15,
    min_fwd_speed: float = 0.10,
    rest_height: float = 0.045,
    min_lift_z: float = 0.015,
    ramped: bool = True,
) -> torch.Tensor:
    """In [0, 2] while walking (0 while standing or grounded): shapes airborne late-swing foot sole pitch for heel-toe
    forward landing, ramped in after warm-start via env.action_accel_scale.

    Gating on foot_z > rest_height + min_lift_z ensures a flat-footed shuffling or standing-still policy never
    collects free reward during walking commands.
    Foot sole pitch = -asin(R_foot[2, 0]) where + is toe-down and - is toe-up (heel-first):
    - Late swing (phase >= 0.72) while airborne: targets landing_pitch_rad (-10 deg, toes up) when walking forward
      (vx_cmd >= min_fwd_speed), else 0 deg (flat) for backward/lateral stepping.
    """
    cmd = env.command_manager.get_command(command_name)
    moving = (~standing_command(env, cmd)).float()
    data = lab_data(env.scene[asset_cfg.name])
    q = data.body_quat_w[:, asset_cfg.body_ids]  # (N, 2, 4) wxyz
    w, x, y, z = q.unbind(-1)
    r20 = (2.0 * (x * z - w * y)).clamp(-1.0, 1.0)
    sole_pitch = -torch.asin(r20)  # + toe down, - toe up (heel-first)

    foot_z = data.body_pos_w[:, asset_cfg.body_ids, 2]
    airborne = foot_z > (rest_height + min_lift_z)
    phase = leg_phase(env, command_name)
    late_swing = (phase >= 0.72) & airborne
    fwd = (cmd[:, 0] >= min_fwd_speed).unsqueeze(1)
    target = torch.where(fwd, landing_pitch_rad, 0.0)
    score = late_swing.float() * torch.exp(-torch.square((sole_pitch - target) / std))
    out = torch.sum(score, dim=1) * moving
    if ramped:
        out = out * float(getattr(env, "action_accel_scale", 1.0))
    return out


def standing_torque_symmetry_l2(
    env: ManagerBasedRLEnv,
    left_cfg: SceneEntityCfg,
    right_cfg: SceneEntityCfg,
    mirror: tuple[float, ...],
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Normalized squared L/R leg torque asymmetry while standing (0 while moving).

    Closes the closed-chain double-stance loophole where joint angles and vertical Fz match while
    L/R knees and ankles fight each other with asymmetric torques.
    """
    asset: Articulation = env.scene[left_cfg.name]
    tau = lab_data(asset).applied_torque
    lim = motor_effort_limits(asset)[:, left_cfg.joint_ids].clamp(min=1.0)
    sign = tau.new_tensor(mirror)
    diff = (tau[:, left_cfg.joint_ids] - sign * tau[:, right_cfg.joint_ids]) / lim
    standing = standing_command(env, env.command_manager.get_command(command_name)).float()
    return torch.sum(torch.square(diff), dim=1) * standing
