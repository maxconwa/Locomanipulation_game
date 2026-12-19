"""Compact, minimal-reward MDP terms shared by Stage-1 pretraining and Stage-2 post-training."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor

from .legs_rewards import standing_command
from .rewards import golem_limits, self_contacts_involving

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class golem_safety_consolidated(ManagerTermBase):
    """Consolidated hardware safety penalty: position + velocity + torque e-stop margins + self-collision.

    Computes `pos_w * golem_pos + vel_w * golem_vel + torque_w * golem_torque + col_w * self_collision`
    in a single RewardTerm (positive violation sum; pair with negative term weight e.g. `-1.0`).
    All individual safety counters are still logged per step under `Safety/*` by `GolemEstopMonitor`.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        asset_cfg: SceneEntityCfg = p["asset_cfg"]
        self._pos = golem_limits(
            RewardTermCfg(
                func=golem_limits,
                weight=1.0,
                params={
                    "asset_cfg": asset_cfg,
                    "quantity": "position",
                    "margin": p.get("pos_margin", 0.03),
                    "joint_margins": p.get("joint_margins", None),
                },
            ),
            env,
        )
        self._vel = golem_limits(
            RewardTermCfg(
                func=golem_limits,
                weight=1.0,
                params={"asset_cfg": asset_cfg, "quantity": "velocity", "margin": p.get("rate_margin", 0.8)},
            ),
            env,
        )
        self._tau = golem_limits(
            RewardTermCfg(
                func=golem_limits,
                weight=1.0,
                params={"asset_cfg": asset_cfg, "quantity": "torque", "margin": p.get("rate_margin", 0.8)},
            ),
            env,
        )
        self._col = self_contacts_involving(
            RewardTermCfg(
                func=self_contacts_involving,
                weight=1.0,
                params={
                    "sensor_names": p["sensor_names"],
                    "sensor_link_names": p["sensor_link_names"],
                    "filter_link_names": p["filter_link_names"],
                    "own_links": p["own_links"],
                    "threshold": p.get("threshold", 0.1),
                },
            ),
            env,
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        sensor_names: list[str],
        sensor_link_names: list[str],
        filter_link_names: list[str],
        own_links: list[str],
        pos_weight: float = 40.0,
        vel_weight: float = 10.0,
        torque_weight: float = 10.0,
        collision_weight: float = 1.0,
        pos_margin: float = 0.03,
        joint_margins: dict[str, float] | None = None,
        rate_margin: float = 0.8,
        threshold: float = 0.1,
    ) -> torch.Tensor:
        out = (
            pos_weight * self._pos(env, asset_cfg, "position", pos_margin, joint_margins)
            + vel_weight * self._vel(env, asset_cfg, "velocity", rate_margin)
            + torque_weight * self._tau(env, asset_cfg, "torque", rate_margin)
            + collision_weight * self._col(env, sensor_names, sensor_link_names, filter_link_names, own_links, threshold)
        )
        return out


def feet_slip_standing(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    body_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    lift_weight: float = 0.5,
    contact_threshold: float = 5.0,
) -> torch.Tensor:
    """While standing (`||cmd|| < zero_cmd_eps`), penalize stance-foot xy slip velocity squared and uncommanded lifts.

    Directly targets standing sole creep and in-place stepping under active arm motion (12-16 lesson).
    Returns a non-negative penalty (pair with negative weight, e.g. -2.0).
    """
    cmd = env.command_manager.get_command(command_name)
    standing = standing_command(env, cmd).float()
    robot: Articulation = env.scene[body_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    foot_vel_xy_sq = robot.data.body_lin_vel_w[:, body_cfg.body_ids, :2].square().sum(dim=-1)  # (N, 2)
    forces = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, 2].amax(dim=1)         # (N, 2)
    in_contact = (forces > contact_threshold).float()
    uncommanded_lift = 1.0 - in_contact
    # Mask off while gantry is carrying weight during pre-pose hang
    free = (env.support_share() <= 0.0).float()
    cost = (foot_vel_xy_sq * in_contact + lift_weight * uncommanded_lift).sum(dim=-1)
    return standing * free * cost


def ee_pos_mean_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Mean over left & right wrists of `exp(-pos_err^2 / std^2)`."""
    pos_error, _ = env.command_manager.get_term(command_name).errors()
    return torch.exp(-pos_error.square() / (std * std)).mean(dim=-1)


def ee_quat_mean_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Mean over left & right wrists of `exp(-rot_err^2 / std^2)`."""
    _, rot_error = env.command_manager.get_term(command_name).errors()
    return torch.exp(-rot_error.square() / (std * std)).mean(dim=-1)
