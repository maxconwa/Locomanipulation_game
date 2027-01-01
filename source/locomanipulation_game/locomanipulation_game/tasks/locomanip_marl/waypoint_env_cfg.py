"""LocoManip-Marl-Waypoint-v0: the two-agent task with the legs commanded by waypoints (mdp/waypoint.py) in place of
velocities. The command keeps its name and its three numbers in the observations, so the networks' shapes, the mirror
symmetry and everything else are LocoManip-Marl-Paper-v0's. The arms still see a velocity: the one the waypoint asks for."""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from . import mdp
from .locomanip_marl_env_cfg import ANG_VEL_STDS, LIN_VEL_STDS, LocoManipMarlEnvCfg, MarlCommandsCfg, MarlObservationsCfg

_COMMAND = {"command_name": "base_velocity"}


@configclass
class WaypointCommandsCfg(MarlCommandsCfg):
    base_velocity = mdp.WaypointCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 8.0),
        heading_command=False,
        debug_vis=False,
        ranges=MarlCommandsCfg().base_velocity.ranges,
        lin_vel_stds=LIN_VEL_STDS,
        ang_vel_stds=ANG_VEL_STDS,
    )


@configclass
class WaypointObservationsCfg(MarlObservationsCfg):
    @configclass
    class LegsCfg(MarlObservationsCfg.LegsCfg):
        velocity_commands = ObsTerm(func=mdp.waypoint_in_heading, params=_COMMAND)

    @configclass
    class ArmsCfg(MarlObservationsCfg.ArmsCfg):
        velocity_commands = ObsTerm(func=mdp.waypoint_velocity, params=_COMMAND)

    @configclass
    class CriticCfg(MarlObservationsCfg.CriticCfg):
        waypoint = ObsTerm(func=mdp.waypoint_state, params=_COMMAND)

    legs: LegsCfg = LegsCfg()
    arms: ArmsCfg = ArmsCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class WaypointEnvCfg(LocoManipMarlEnvCfg):
    commands: WaypointCommandsCfg = WaypointCommandsCfg()
    observations: WaypointObservationsCfg = WaypointObservationsCfg()
