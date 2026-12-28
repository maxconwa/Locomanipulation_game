"""Terminations for the two-agent task."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from locomanipulation_game.lab.math import euler_xyz_from_quat, wrap_to_pi
from locomanipulation_game.lab.view import data as lab_data

if TYPE_CHECKING:
    from ..locomanip_marl_env import LocoManipMarlEnv

__all__ = ["episode_limit_reached", "golem_estop", "pelvis_contact_or_tilt"]


def episode_limit_reached(env: LocoManipMarlEnv) -> torch.Tensor:
    """The time-out with a length drawn per episode (cfg.episode_length_range_s; LocoManipMarlEnv.episode_limit, in
    policy steps), never past max_episode_length (episode_length_s); Isaac Lab's time_out without a draw."""
    limit = getattr(env, "episode_limit", None)
    if limit is None:
        return env.episode_length_buf >= env.max_episode_length
    return env.episode_length_buf >= torch.clamp(limit, max=env.max_episode_length)


def pelvis_contact_or_tilt(env: LocoManipMarlEnv, sensor_cfg: SceneEntityCfg, max_roll: float,
                           max_pitch: float, self_sensor_name: str = "self_contact_pelvis") -> torch.Tensor:
    """The fall check: a contact force over 1 N on sensor_cfg's bodies (the pelvis) from anything but the robot
    itself in this step's last substep, or the pelvis rolled past max_roll or pitched past max_pitch (rad). Not
    while a pre-pose gantry carries any of the robot's weight (env.support_share; mdp.prepose_reset).

    The robot's own links touching the pelvis (a hand or forearm at the hip: GOLEM's look and prep postures) are not
    a fall: their forces, the pelvis's self-contact sensor's (self_sensor_name, filtered against every other link of
    the robot: scene_cfg.TerrainSceneCfg), are taken off the net force first. The self-collision penalty prices them.
    Without that sensor in the scene the net force is judged as is."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = lab_data(sensor).net_forces_w[:, sensor_cfg.body_ids]  # (N, B, 3)
    self_sensor = env.scene.sensors.get(self_sensor_name)
    if self_sensor is not None:
        if force.shape[1] != 1:
            raise ValueError(f"{self_sensor_name} is one body's self-contacts; sensor_cfg names {force.shape[1]} bodies")
        # (N, 1, M, 3): the pelvis's forces from each other link; summed, the robot's share of the net force
        force = force - lab_data(self_sensor).force_matrix_w.sum(dim=2)
    contact = torch.any(force.norm(dim=-1) > 1.0, dim=1)
    roll, pitch, _ = euler_xyz_from_quat(lab_data(env.scene["robot"]).root_quat_w)
    fell = contact | (wrap_to_pi(roll).abs() > max_roll) | (wrap_to_pi(pitch).abs() > max_pitch)
    return fell & ~(env.support_share() > 0.0)


def golem_estop(env: LocoManipMarlEnv) -> torch.Tensor:
    """Never ends the episode: a termination term so it runs once per step, after the physics substeps. The env's
    GOLEM e-stop monitor (golem_safety.py) has checked every substep but the last; this checks the last, keeps the
    step's trips (env.golem_tripped, and per agent env.golem_tripped_by: the env charges the agent whose joint tripped
    cfg.golem_estop_penalty on its trip's first step) and its log, and clears the flags."""
    monitor = env.golem_monitor
    monitor.update()
    env.golem_tripped = monitor.tripped().clone()
    env.golem_tripped_by = {agent: monitor.tripped_by(agent).clone() for agent in env.golem_tripped_by}
    env.golem_log = monitor.log()
    monitor.clear()
    return torch.zeros_like(env.golem_tripped)
