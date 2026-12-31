"""Reward terms for the two-agent task.

Both agents' actions live in one ActionManager vector, and self-contact pairs involve both agents' links, so those
terms here are restricted to one agent.
"""

from __future__ import annotations

import re
import torch
from typing import TYPE_CHECKING

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from locomanipulation_game.lab.math import quat_apply_inverse, yaw_quat

from ..golem_safety import GOLEM_LIMITS
from ..smoothness import SecondDifference, rate_l2, term_actions
from .heading_hold import heading_hold_kernel
from ..terrain import ground_height
from .legs_rewards import STANCE_THRESHOLD, leg_phase, standing_command
from locomanipulation_game.lab.motion import joint_acc, joint_vel as joint_speed
from locomanipulation_game.lab.view import data as lab_data

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def action_term_rate_l2(env: ManagerBasedRLEnv, action_name: str) -> torch.Tensor:
    """action_rate_l2 restricted to one action term's slice of the action vector: the sampled actions, or the policy's
    mean for an agent in the env cfg's smoothness_on_mean_action (smoothness.py)."""
    return rate_l2(env, _action_term_slice(env, action_name))


def _action_term_slice(env: ManagerBasedRLEnv, action_name: str) -> slice:
    """The slice of the action vector that action_name's term takes."""
    manager = env.action_manager
    start = 0
    for name, dim in zip(manager.active_terms, manager.action_term_dim):
        if name == action_name:
            return slice(start, start + dim)
        start += dim
    raise KeyError(f"no action term {action_name!r}")


class action_term_accel_l2(ManagerTermBase):
    """The second difference of one action term's raw actions, |a_t - 2 a_t-1 + a_t-2|^2 summed: a reversal of the
    action costs, a steady change does not. Zero for the first two steps of an episode (their history is the reset's).
    The same slice and actions as action_term_rate_l2 (the sampled ones, or the policy's mean: smoothness.py). Times
    env.action_accel_scale where the env has one (the ramp in LocoManipMarlEnv: 0 until the robot walks)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._slice = _action_term_slice(env, cfg.params["action_name"])
        self._accel = SecondDifference(env.num_envs, self._slice.stop - self._slice.start, env.device)

    def reset(self, env_ids=None):
        self._accel.reset(env_ids)

    def __call__(self, env: ManagerBasedRLEnv, action_name: str) -> torch.Tensor:
        a, _ = term_actions(env, self._slice)
        return self._accel(a) * getattr(env, "action_accel_scale", 1.0)


def ang_vel_xy_standing_l2(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """The pelvis's roll and pitch rate squared (base frame, rad^2/s^2) while standing is commanded (the stand/walk
    gate), 0 otherwise."""
    w = lab_data(env.scene["robot"]).root_ang_vel_b[:, :2]
    standing = standing_command(env, env.command_manager.get_command(command_name))
    return torch.sum(torch.square(w), dim=1) * standing.float()


def action_beyond_clip(env, agent: str, action_name: str, clip: float) -> torch.Tensor:
    """How far the raw actions for action_name's joints are beyond the env's clip, plus what that action term's
    position bound cut off, summed over its joints (action units). Nothing else pulls a policy mean back once it drifts
    past the clip. The actions are those of the agent that drives action_name (cfg.agent_action_terms): `agent` in the
    two-agent tasks, the whole-body agent in its task."""
    if action_name not in env.cfg.agent_action_terms.get(agent, []):
        agent = next(a for a, terms in env.cfg.agent_action_terms.items() if action_name in terms)
    start = 0
    for name in env.cfg.agent_action_terms[agent]:
        dim = env.action_manager.get_term(name).action_dim
        if name == action_name:
            break
        start += dim
    excess = (env.actions[agent][:, start : start + dim].abs() - clip).clamp(min=0.0).sum(dim=1)
    return excess + env.action_manager.get_term(action_name).beyond_bounds.sum(dim=1)


class self_contacts_involving(ManagerTermBase):
    """Number of self-contact pairs above `threshold` that include at least one of `own_links`.

    Reads the per-link filtered sensors that TerrainSceneCfg builds: sensor i belongs to sensor_link_names[i] and
    its force-matrix column j is filter_link_names[i + 1 + j] (each pair appears once).
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        own = set(cfg.params["own_links"])
        filter_links = cfg.params["filter_link_names"]
        self._sensors: list[ContactSensor] = []
        self._masks: list[torch.Tensor] = []
        for i, (name, link) in enumerate(zip(cfg.params["sensor_names"], cfg.params["sensor_link_names"])):
            mask = torch.tensor([link in own or other in own for other in filter_links[i + 1 :]], device=env.device)
            if mask.any():
                self._sensors.append(env.scene.sensors[name])
                self._masks.append(mask)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_names: list[str],
        sensor_link_names: list[str],
        filter_link_names: list[str],
        own_links: list[str],
        threshold: float = 0.1,
    ) -> torch.Tensor:
        count = torch.zeros(env.num_envs, device=env.device)
        for sensor, mask in zip(self._sensors, self._masks):
            # (N, T, 1, M, 3) -> peak over history, per filter link -> (N, M)
            peak = lab_data(sensor).force_matrix_w_history.norm(dim=-1).max(dim=1)[0][:, 0]
            count += torch.sum((peak > threshold) & mask, dim=1)
        return count


class _CycleMean(ManagerTermBase):
    """Base for terms that read a quantity's mean over each env's last gait cycle (the env cfg's gait_period): within
    a stride the pelvis sways, surges and twists about as much as a small command asks for, so only the cycle mean
    shows the motion the command asks for."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv, dims: int):
        super().__init__(cfg, env)
        self._window = max(int(round(env.cfg.gait_period / env.step_dt)), 1)
        self._samples = torch.zeros(env.num_envs, self._window, dims, device=env.device)
        self._count = torch.zeros(env.num_envs, device=env.device)
        self._slot = 0

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._samples[ids] = 0.0
        self._count[ids] = 0.0

    def _push(self, x: torch.Tensor) -> torch.Tensor:
        """Add this step's (num_envs, dims) sample; returns the mean over the window so far."""
        self._samples[:, self._slot] = x
        self._slot = (self._slot + 1) % self._window
        self._count = torch.clamp(self._count + 1.0, max=self._window)
        return self._samples.sum(dim=1) / self._count.unsqueeze(1)


class track_velocity_cycle_exp(_CycleMean):
    """exp(-err^2 / std^2) of the velocity command against the pelvis velocity's gait-cycle mean. component "lin_xy":
    (vx, vy) in the pelvis frame, std the command's lin_vel_std; "ang_z": the yaw rate, std its ang_vel_std (the
    command's tracking-kernel curriculum)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env, 2 if cfg.params["component"] == "lin_xy" else 1)

    def __call__(self, env: ManagerBasedRLEnv, command_name: str, component: str) -> torch.Tensor:
        data, term = lab_data(env.scene["robot"]), env.command_manager.get_term(command_name)
        if component == "lin_xy":
            velocity, command, std = data.root_lin_vel_b[:, :2], term.command[:, :2], term.lin_vel_std
        else:
            velocity, command, std = data.root_ang_vel_b[:, 2:3], term.command[:, 2:3], term.ang_vel_std
        mean = self._push(velocity)
        return torch.exp(-torch.sum(torch.square(command - mean), dim=1) / std**2)


def arm_target_pos_exp(env: ManagerBasedRLEnv, command_name: str, arm: int, std: float) -> torch.Tensor:
    """exp(-d^2 / std^2) on one arm's wrist position error."""
    pos_error, _ = env.command_manager.get_term(command_name).errors()
    return torch.exp(-pos_error[:, arm].square() / std**2)


def arm_target_quat_exp(env: ManagerBasedRLEnv, command_name: str, arm: int, std: float) -> torch.Tensor:
    """exp(-theta^2 / std^2) on one arm's wrist rotation error (rad)."""
    _, rot_error = env.command_manager.get_term(command_name).errors()
    return torch.exp(-rot_error[:, arm].square() / std**2)


def arm_target_pos_capped(env: ManagerBasedRLEnv, command_name: str, arm: int, cap: float) -> torch.Tensor:
    """One arm's wrist position error (m), capped at cap: with a negative weight, a constant slope inside cap that a
    far wrist doesn't pay more of (the per-step total is floored at 0)."""
    pos_error, _ = env.command_manager.get_term(command_name).errors()
    return pos_error[:, arm].clamp(max=cap)


def joint_offset_band(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, max_offset: float, scale: float = 0.05,
                      command_name: str | None = None, arm_command_name: str | None = None) -> torch.Tensor:
    """In [0, 1]: the mean over asset_cfg's joints of 1 within max_offset (rad) of the default pose, exp(-x / scale) at
    x rad beyond it. With command_name, paid only while standing is commanded (0 otherwise). With arm_command_name,
    1 whatever the joints' angles while that command's arm goal needs the pelvis lowered (needs_legs): the band
    asks for the standing pose only for goals within the standing reach."""
    data = lab_data(env.scene[asset_cfg.name])
    offset = (data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]).abs()
    score = torch.exp(-torch.clamp(offset - max_offset, min=0.0) / scale).mean(dim=1)
    if arm_command_name is not None:
        arm = env.command_manager.get_term(arm_command_name)
        score = torch.where(arm.needs_legs & arm.arm_mode, torch.ones_like(score), score)
    if command_name is not None:
        score = score * standing_command(env, env.command_manager.get_command(command_name)).float()
    return score


def target_near_bounds(env: ManagerBasedRLEnv, action_name: str, margin: float,
                       joint_weights: dict[str, float] | None = None) -> torch.Tensor:
    """A cost: per joint of action_name's term (mdp.BoundedJointPositionAction), ((margin - d) / margin)^2 for a target
    d rad inside its position bound (target_limits, GOLEM's e-stop range) with d < margin, 1 at the bound, times its
    joint weight (joint_weights: name pattern -> weight; 1 for the rest), summed."""
    term = env.action_manager.get_term(action_name)
    target = term._applied
    room = torch.minimum(target - term._lower, term._upper - target)
    cost = torch.square(torch.clamp((margin - room) / margin, min=0.0, max=1.0))
    if joint_weights:
        weights = getattr(term, "_near_bound_weights", None)
        if weights is None:
            weights = torch.ones(len(term._joint_names), device=env.device)
            for pattern, weight in joint_weights.items():
                for i, name in enumerate(term._joint_names):
                    if re.fullmatch(pattern, name):
                        weights[i] = weight
            term._near_bound_weights = weights
        cost = cost * weights
    return torch.sum(cost, dim=1)


def arm_goal_reached(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """1 on the step after both wrists were first held on the goal: a one-off bonus, so finishing pays more than
    hovering just outside the tolerance."""
    return env.command_manager.get_term(command_name).just_reached.float()


def arm_hold_still(env: ManagerBasedRLEnv, command_name: str, tolerance: float, scale: float,
                   pos_tol: float | None = None, rot_tol: float | None = None) -> torch.Tensor:
    """While both wrists are on the goal (inside pos_tol m / rot_tol rad, by default the arm command's reach
    tolerances), exp(-excess / scale), the excess the faster wrist's travel this policy step (its world speed x step_dt,
    m) beyond tolerance: 1 at or under it; 0 off the goal."""
    term = env.command_manager.get_term(command_name)
    pos_error, rot_error = term.errors()
    pos_tol = term.cfg.reach_pos_tol if pos_tol is None else pos_tol
    rot_tol = term.cfg.reach_rot_tol if rot_tol is None else rot_tol
    on_goal = (pos_error < pos_tol).all(dim=1) & (rot_error < rot_tol).all(dim=1)
    speed = lab_data(env.scene[term.cfg.asset_name]).body_lin_vel_w[:, term.body_ids].norm(dim=-1).amax(dim=1)
    excess = (speed * env.step_dt - tolerance).clamp(min=0.0)
    return torch.exp(-excess / scale) * (on_goal & term.arm_mode)


def joint_vel_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Isaac Lab's, with the env's joint speed (lab/motion.py)."""
    return torch.sum(torch.square(joint_speed(env.scene[asset_cfg.name])[:, asset_cfg.joint_ids]), dim=1)


def joint_acc_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Isaac Lab's, with the env's joint speed (lab/motion.py)."""
    return torch.sum(torch.square(joint_acc(env.scene[asset_cfg.name])[:, asset_cfg.joint_ids]), dim=1)


def joint_power_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Mechanical power over asset_cfg's joints (W): sum of |applied torque x joint velocity|. Zero for a joint held
    still, whatever torque holds it: a standing crouch is the torque terms', not this one's."""
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(lab_data(asset).applied_torque[:, asset_cfg.joint_ids] * joint_speed(asset)[:, asset_cfg.joint_ids]),
                     dim=1)


class feet_pass_cycle(_CycleMean):
    """In [0, 1] while walking forward or backward (|v_x command| at least min_speed; 0 otherwise): how far each foot
    got ahead of the other over the last gait cycle, the lesser of the two, over target. The feet's fore-aft offset
    dx (left less right, forward in the pelvis heading frame) swings to both sides of 0 in a step-through gait and
    stays on one side in a step-to gait. The
    unfilled slots after a reset read 0, which pays nothing."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env, 1)

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str, target: float = 0.05,
                 min_speed: float = 0.15) -> torch.Tensor:
        data = lab_data(env.scene[asset_cfg.name])
        offset = data.body_pos_w[:, asset_cfg.body_ids[0]] - data.body_pos_w[:, asset_cfg.body_ids[1]]
        self._push(quat_apply_inverse(yaw_quat(data.root_quat_w), offset)[:, 0:1])
        dx = self._samples[:, :, 0]
        lead = torch.minimum(dx.max(dim=1).values, (-dx).max(dim=1).values)
        walking = env.command_manager.get_command(command_name)[:, 0].abs() >= min_speed
        return torch.clamp(lead / target, 0.0, 1.0) * walking.float()


def knee_valgus(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, margin: float = 0.0) -> torch.Tensor:
    """How far each knee sits medial of its hip-ankle line beyond margin, summed over the legs (m).

    Seen from the front in the pelvis's heading frame (yaw only, z up): the y of the line from the hip to the ankle at
    the knee's height, minus the knee's y, toward the midline. It is 0 at the default pose, where hip, knee and ankle
    share one y, and grows when the knees fall inward, as in a crouch on hip yaw turned in. Knees bowed outward
    cost nothing. asset_cfg's bodies are the left hip, knee and ankle, then the right (preserve_order).
    """
    asset = env.scene[asset_cfg.name]
    pos_w = lab_data(asset).body_pos_w[:, asset_cfg.body_ids]  # (n, 6, 3)
    n, k = pos_w.shape[:2]
    quat = yaw_quat(lab_data(asset).root_quat_w).unsqueeze(1).expand(n, k, 4).reshape(-1, 4)
    rel = quat_apply_inverse(quat, (pos_w - lab_data(asset).root_pos_w.unsqueeze(1)).reshape(-1, 3)).view(n, 2, 3, 3)
    hip, knee, ankle = rel[:, :, 0], rel[:, :, 1], rel[:, :, 2]  # (n, leg, xyz)
    # the ankle is below the hip; the clamp only guards the division
    s = (knee[..., 2] - hip[..., 2]) / (ankle[..., 2] - hip[..., 2]).clamp(max=-0.05)
    line_y = hip[..., 1] + s * (ankle[..., 1] - hip[..., 1])
    medial = (line_y - knee[..., 1]) * torch.tensor([1.0, -1.0], device=pos_w.device)  # the right leg's midline is +y
    return (medial - margin).clamp(min=0.0).sum(dim=1)


def feet_swing_height_tracking_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    rest_height: float,
    lift_height: float,
    command_name: str = "base_velocity",
    above_ground: bool = False,
    std: float = 0.03,
    soft_landing_ramp: bool = True,
) -> torch.Tensor:
    """lift_share * exp(-(foot_z - reference)^2 / std^2) per foot in its swing phase, summed over the feet; stance
    feet give 0.

    s is the swing's progress on the gait clock and the reference rest_height + lift_height * lift_share, over the
    ground under the pelvis with above_ground (terrain.py), else over z = 0. With soft_landing_ramp=True, lift_share
    holds at sin(pi * s) through warm-start (strong early foot-lift gradient) and morphs smoothly via
    env.action_accel_scale to sin^2(pi * s) after warm-start (same apex at s = 0.5, dz/ds = 0 at lift-off and
    touchdown to soften footstrike).
    """
    asset = env.scene[asset_cfg.name]
    foot_z = lab_data(asset).body_pos_w[:, asset_cfg.body_ids, 2]
    if above_ground:
        foot_z = foot_z - ground_height(env).unsqueeze(1)
    phase = leg_phase(env, command_name)
    swing = phase >= STANCE_THRESHOLD
    progress = ((phase - STANCE_THRESHOLD) / (1.0 - STANCE_THRESHOLD)).clamp(0.0, 1.0)
    s_sin = torch.sin(torch.pi * progress)
    if soft_landing_ramp:
        ramp = float(getattr(env, "action_accel_scale", 1.0))
        lift_share = (1.0 - ramp) * s_sin + ramp * torch.square(s_sin)
    else:
        lift_share = torch.square(s_sin)
    reference = rest_height + lift_height * lift_share
    error_sq = torch.square(foot_z - reference)
    kernel = torch.exp(-error_sq / std**2)
    kernel = torch.nan_to_num(kernel, nan=0.0)
    return torch.sum(lift_share * kernel * swing, dim=1)


class golem_limits(ManagerTermBase):
    """The measured joint state against GOLEM's e-stop thresholds (golem_safety.GOLEM_LIMITS, relax_safety_split),
    summed over asset_cfg's joints. The target clip bounds only the targets: a joint pushed past its target by the
    robot's weight still e-stops the robot.

    quantity:
    - "position": how far each joint is inside `margin` (rad) of its position thresholds (rad); `joint_margins`
      (joint-name regex -> rad) overrides the margin for the joints it matches.
    - "velocity", "torque": how far |dq| or the motor's PD torque is beyond `margin` x the threshold, as a share of
      the threshold.
    - "velocity_l2", "torque_l2": (dq / threshold)^2 or (tau / threshold)^2; margin unused.
    With command_name, "position" pays only while that velocity command is standing (the stand/walk gate).

    Torque is the motor's PD demand at the measured state with the motor's own damping, as GolemEstopMonitor computes
    it (GOLEM reads the motor's torque estimate).
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset = env.scene[asset_cfg.name]
        ids = asset_cfg.joint_ids
        self._ids = list(range(self._asset.num_joints)) if isinstance(ids, slice) else list(ids)
        rows = {row[0]: row for row in GOLEM_LIMITS}
        names = [self._asset.joint_names[i] for i in self._ids]
        missing = [n for n in names if n not in rows]
        if missing:
            raise ValueError(f"golem_limits: no GOLEM limits for {missing}")
        # (motor, low, high, velocity, torque, clip offset, estop offset, velocity ratio, torque ratio)
        table = torch.tensor([rows[n][1:] for n in names], device=env.device)
        low, high, vel, tau, _, q_off, vel_ratio, tau_ratio = table.T
        self._q_low, self._q_high = low + q_off, high - q_off
        self._dq_max, self._tau_max = vel * vel_ratio, tau * tau_ratio
        overrides = cfg.params.get("joint_margins") or {}
        margins = []
        for name in names:
            matched = [m for pattern, m in overrides.items() if re.fullmatch(pattern, name)]
            margins.append(matched[0] if matched else cfg.params.get("margin", 0.0))
        self._q_margin = torch.tensor(margins, device=env.device)

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, quantity: str, margin: float = 0.0,
                 joint_margins: dict[str, float] | None = None, command_name: str | None = None):
        data, ids = lab_data(self._asset), self._ids
        if quantity == "position":
            q, m = data.joint_pos[:, ids], self._q_margin
            inside = (self._q_low + m - q).clamp(min=0.0) + (q - (self._q_high - m)).clamp(min=0.0)
            if command_name is not None:  # only while standing is commanded
                return inside.sum(dim=1) * standing_command(env, env.command_manager.get_command(command_name)).float()
            return inside.sum(dim=1)
        if quantity.startswith("velocity"):
            ratio = joint_speed(self._asset)[:, ids].abs() / self._dq_max
        else:
            error = data.joint_pos_target[:, ids] - data.joint_pos[:, ids]
            torque = data.default_joint_stiffness[:, ids] * error - data.default_joint_damping[:, ids] * joint_speed(self._asset)[:, ids]
            ratio = torque.abs() / self._tau_max
        if quantity.endswith("_l2"):
            return ratio.square().sum(dim=1)
        return (ratio - margin).clamp(min=0.0).sum(dim=1)


class arm_joint_target_rate_l2(ManagerTermBase):
    """Squared change of the arm joints' position targets since the last policy step, summed (rad^2), during arm goals.

    The arms' target is their base controller's plus the residual, so this charges a dithering target that the
    action_rate term on the raw action alone misses. Squared, it charges a smooth reach far less. Zero on an
    episode's first step.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._ids = env.scene[cfg.params["asset_cfg"].name].find_joints(cfg.params["asset_cfg"].joint_names, preserve_order=True)[0]
        self._prev = torch.zeros(env.num_envs, len(self._ids), device=env.device)
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self._fresh[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, arm_command_name: str) -> torch.Tensor:
        target = lab_data(env.scene[asset_cfg.name]).joint_pos_target[:, self._ids]
        rate = torch.sum(torch.square(target - self._prev), dim=1)
        rate = torch.where(self._fresh, torch.zeros_like(rate), rate)
        self._prev[:] = target
        self._fresh[:] = False
        arm = env.command_manager.get_term(arm_command_name).arm_mode
        return rate * arm.float()


def pose_target_exp(env: ManagerBasedRLEnv, command_name: str, pos_std: float, yaw_std: float) -> torch.Tensor:
    """exp(-(d / pos_std)^2 - (yaw / yaw_std)^2) of the pelvis's horizontal distance d (m) and yaw error (rad) to the
    velocity command's pose target, while it applies (a stand or short-move command), 0 otherwise."""
    dist, yaw, active = env.command_manager.get_term(command_name).pose_target_error()
    return torch.exp(-(dist / pos_std).square() - (yaw / yaw_std).square()) * active.float()


def heading_hold_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """exp(-(dyaw / std)^2) of the pelvis's heading less the velocity command's target heading (the integral of the
    low-passed commanded yaw rate since the command's first step), on walks of pure translation; 0 otherwise
    (ModalVelocityCommand.heading_hold_error): a straight walk keeps its heading instead of drifting."""
    error, active = env.command_manager.get_term(command_name).heading_hold_error()
    return heading_hold_kernel(error, active, std)


def pose_target_linear(env: ManagerBasedRLEnv, command_name: str, pos_cap: float, yaw_cap: float,
                       yaw_scale: float) -> torch.Tensor:
    """min(d, pos_cap) + yaw_scale x min(yaw, yaw_cap), in m, of the pelvis's horizontal distance d (m) and yaw error
    (rad) to the pose target while it applies (pose_target_exp), 0 otherwise: with a negative weight, a slope from
    outside the kernel, capped so a far pelvis pays no more."""
    dist, yaw, active = env.command_manager.get_term(command_name).pose_target_error()
    return (dist.clamp(max=pos_cap) + yaw_scale * yaw.clamp(max=yaw_cap)) * active.float()


def _near_goal(env: ManagerBasedRLEnv, command_name: str, pos_tol: float, rot_tol: float) -> torch.Tensor:
    """(num_envs, arms): each arm on an arm goal (not the rest pose) within pos_tol (m) and rot_tol (rad)."""
    term = env.command_manager.get_term(command_name)
    pos_error, rot_error = term.errors()
    goal = (term.arm_mode & ~term.rest_goal).unsqueeze(1)
    return (pos_error < pos_tol) & (rot_error < rot_tol) & goal


def arm_settle_exp(env: ManagerBasedRLEnv, command_name: str, pos_std: float, rot_std: float) -> torch.Tensor:
    """Mean over the arms of exp(-(d / pos_std)^2 - (theta / rot_std)^2): tight kernel on position and rotation."""
    term = env.command_manager.get_term(command_name)
    pos_error, rot_error = term.errors()
    k = torch.exp(-(pos_error / pos_std).square() - (rot_error / rot_std).square()).mean(dim=1)
    return k * (term.arm_mode & ~term.rest_goal).float()


def arm_near_goal_velocity_l2(env: ManagerBasedRLEnv, command_name: str, pos_tol: float, rot_tol: float,
                              ang_weight: float = 0.1) -> torch.Tensor:
    """Summed over the arms within pos_tol / rot_tol of their goal: wrist squared speed relative to its goal frame."""
    term = env.command_manager.get_term(command_name)
    data = lab_data(env.scene[term.cfg.asset_name])
    v = data.body_lin_vel_w[:, term.body_ids]
    w = data.body_ang_vel_w[:, term.body_ids]
    fixed = getattr(term, "world_fixed", torch.zeros_like(v[..., 0], dtype=torch.bool)).unsqueeze(-1)
    v = torch.where(fixed, v, v - data.root_lin_vel_w.unsqueeze(1))
    w = torch.where(fixed, w, w - data.root_ang_vel_w.unsqueeze(1))
    cost = v.square().sum(dim=-1) + ang_weight * w.square().sum(dim=-1)
    return (cost * _near_goal(env, command_name, pos_tol, rot_tol).float()).sum(dim=1)


def arm_near_goal_action_rate_l2(env: ManagerBasedRLEnv, command_name: str, action_name: str, pos_tol: float,
                                 rot_tol: float) -> torch.Tensor:
    """Arms' raw action rate squared and summed while both wrists are within pos_tol / rot_tol."""
    rate = rate_l2(env, _action_term_slice(env, action_name))
    return rate * _near_goal(env, command_name, pos_tol, rot_tol).all(dim=1).float()


def torso_near_goal_velocity_l2(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg, pos_tol: float,
                                rot_tol: float) -> torch.Tensor:
    """asset_cfg's joints' squared velocity summed while any wrist is within pos_tol / rot_tol of its goal."""
    dq = joint_speed(env.scene[asset_cfg.name])[:, asset_cfg.joint_ids]
    return dq.square().sum(dim=1) * _near_goal(env, command_name, pos_tol, rot_tol).any(dim=1).float()


def joint_near_limit_sq(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, limit: float, margin: float) -> torch.Tensor:
    """Summed over asset_cfg's joints: ((|q| - (limit - margin)) / margin)^2 clamped to [0, 1] before squaring."""
    q = lab_data(env.scene[asset_cfg.name]).joint_pos[:, asset_cfg.joint_ids].abs()
    return ((q - (limit - margin)) / margin).clamp(0.0, 1.0).square().sum(dim=1)


def stance_symmetry_l2(env: ManagerBasedRLEnv, left_cfg: SceneEntityCfg, right_cfg: SceneEntityCfg,
                       mirror: tuple[float, ...], roll_weight: float = 1.0,
                       command_name: str = "base_velocity") -> torch.Tensor:
    """While standing is commanded: sum of (q_left - mirror * q_right)^2 plus roll_weight * roll^2."""
    data = lab_data(env.scene[left_cfg.name])
    sign = torch.tensor(mirror, device=env.device)
    diff = data.joint_pos[:, left_cfg.joint_ids] - sign * data.joint_pos[:, right_cfg.joint_ids]
    g = data.projected_gravity_b
    roll = torch.atan2(g[:, 1], -g[:, 2])
    cost = diff.square().sum(dim=1) + roll_weight * roll.square()
    return cost * standing_command(env, env.command_manager.get_command(command_name)).float()


def arm_near_goal_residual_l2(env: ManagerBasedRLEnv, command_name: str, action_name: str, pos_tol: float,
                              rot_tol: float) -> torch.Tensor:
    """Arms' integrated residual squared and summed while both wrists are within pos_tol / rot_tol."""
    residual = env.action_manager.get_term(action_name)._residual
    return residual.square().sum(dim=1) * _near_goal(env, command_name, pos_tol, rot_tol).all(dim=1).float()


def stance_height_exp(env: ManagerBasedRLEnv, height: float, std: float, arm_command_name: str,
                      command_name: str = "base_velocity") -> torch.Tensor:
    """exp(-((h - height) / std)^2) on pelvis height while standing and the arm goal needs no crouch."""
    data = lab_data(env.scene["robot"])
    h = data.root_pos_w[:, 2] - ground_height(env)
    arm = env.command_manager.get_term(arm_command_name)
    free = ~(arm.needs_legs & arm.arm_mode)
    still = standing_command(env, env.command_manager.get_command(command_name))
    return torch.exp(-((h - height) / std).square()) * (free & still).float()


def walk_height_exp(env: ManagerBasedRLEnv, height: float, std: float, arm_command_name: str,
                    command_name: str = "base_velocity", ramped: bool = True) -> torch.Tensor:
    """exp(-((h - height) / std)^2) on pelvis height while walking and the arm goal needs no crouch (ramped)."""
    data = lab_data(env.scene["robot"])
    h = data.root_pos_w[:, 2] - ground_height(env)
    arm = env.command_manager.get_term(arm_command_name)
    free = ~(arm.needs_legs & arm.arm_mode)
    moving = ~standing_command(env, env.command_manager.get_command(command_name))
    out = torch.exp(-((h - height) / std).square()) * (free & moving).float()
    if ramped:
        out = out * float(getattr(env, "action_accel_scale", 1.0))
    return out


def stance_pitch_exp(env: ManagerBasedRLEnv, std: float, arm_command_name: str,
                     command_name: str = "base_velocity") -> torch.Tensor:
    """exp(-(pitch / std)^2) on pelvis pitch while standing and the arm goal needs no crouch."""
    data = lab_data(env.scene["robot"])
    g = data.projected_gravity_b
    pitch = torch.atan2(g[:, 0], -g[:, 2])
    arm = env.command_manager.get_term(arm_command_name)
    free = ~(arm.needs_legs & arm.arm_mode)
    still = standing_command(env, env.command_manager.get_command(command_name))
    return torch.exp(-(pitch / std).square()) * (free & still).float()


def arm_near_goal_residual_aged(env: ManagerBasedRLEnv, command_name: str, action_name: str, pos_tol: float,
                                rot_tol: float, ramp_s: float, max_scale: float) -> torch.Tensor:
    """arm_near_goal_residual_l2 scaled by min(goal_age / ramp_s, max_scale)."""
    term = env.command_manager.get_term(command_name)
    scale = (term.goal_age / ramp_s).clamp(max=max_scale)
    return arm_near_goal_residual_l2(env, command_name, action_name, pos_tol, rot_tol) * scale


def arm_settle_early(env: ManagerBasedRLEnv, command_name: str, pos_tol: float, rot_tol: float,
                     tau: float) -> torch.Tensor:
    """exp(-goal_age / tau) while both wrists are within pos_tol / rot_tol of an arm goal."""
    term = env.command_manager.get_term(command_name)
    inside = _near_goal(env, command_name, pos_tol, rot_tol).all(dim=1)
    return torch.exp(-term.goal_age / tau) * inside.float()
