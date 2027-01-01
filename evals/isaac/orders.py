"""What a test orders the legs to do, in the form their task takes: velocities (ModalVelocityCommand) or places
(WaypointCommand). The task decides (orders_for); a test orders the same either way.

A velocity order becomes, for a waypoint policy, a waypoint that keeps running ahead of the robot, as far ahead as makes the
task's own reference velocity (speed_gain x the way left) the velocity ordered. It is held to the task's max_speed and
max_turn_rate. An order to stand is one place, where the robot stood when it was given: pushed away, a waypoint policy is
still asked to be there, where a velocity policy is only asked not to walk.
"""

from __future__ import annotations

import torch


def orders_for(vel) -> "VelocityOrders":
    """The orders for the command term vel ("base_velocity")."""
    from locomanipulation_game.tasks.locomanip_marl.mdp.waypoint import WaypointCommand
    return WaypointOrders(vel) if isinstance(vel, WaypointCommand) else VelocityOrders(vel)


class VelocityOrders:
    places = False
    note = ""  # for the reports

    def __init__(self, vel):
        self.vel = vel

    def stand(self, ids: torch.Tensor):
        """Stand; may be called every step."""
        self.vel.stand(ids)

    def stand_on_hoist(self, hangs: torch.Tensor):
        """Every step of a hoist start: no velocity. hangs (num_envs,): the hoist still carries some weight."""
        self.vel.vel_command_b[:] = 0.0
        self.vel.is_standing_env[:] = True

    def velocity(self, command: torch.Tensor):
        """(num_envs, 3): vx, vy (m/s), yaw rate (rad/s), before the command's low-pass, every step."""
        self.vel.vel_command_b[:] = command
        self.vel.is_standing_env[:] = False  # the term would zero the order of a standing env

    def draw(self, ids: torch.Tensor):
        """New random velocities (and stands) for ids, from the velocity task's distribution."""
        self.vel._resample(ids)

    def keep(self):
        """Before every step after draw(): keep what was drawn."""


# the settings of ModalVelocityCommand that say which velocities are drawn
DRAW_SETTINGS = ("rel_standing_envs", "pure_longitudinal_prob", "pure_longitudinal_speed", "pure_lateral_prob",
                 "pure_lateral_speed", "pure_turn_prob", "pure_turn_speed")


class WaypointOrders(VelocityOrders):
    places = True
    note = ("velocities turned into places ahead of the robot, and held to the waypoint task's 0.5 m/s in any direction and "
            "0.8 rad/s: about a fifth of the walks drawn are slower than a velocity policy's (by 20,000 draws)")

    def __init__(self, vel):
        super().__init__(vel)
        from locomanipulation_game.tasks.locomanip_marl.locomanip_marl_env_cfg import MarlCommandsCfg
        velocity_task = MarlCommandsCfg().base_velocity
        for name in DRAW_SETTINGS:  # a waypoint command draws by its own settings and does not read these
            setattr(vel.cfg, name, getattr(velocity_task, name))
        self._all = torch.arange(vel.num_envs, device=vel.device)
        self.walk = torch.zeros(vel.num_envs, 3, device=vel.device)

    def stand(self, ids: torch.Tensor):
        """Stay where the robot is when this is first called; a robot that stands by order already keeps its place."""
        self._stand_here(ids[self.vel.mode[ids] != 1])

    def _stand_here(self, ids: torch.Tensor):
        if len(ids) > 0:
            self.vel.stand(ids)
            self.vel.observed[ids] = 0.0  # seen before the next update when the observations are refreshed

    def stand_on_hoist(self, hangs: torch.Tensor):
        """The place to stand is where the robot is until the hoist lets go of it, and stays from then on."""
        self._stand_here(self._all[hangs])
        self.stand(self._all[~hangs])

    def velocity(self, command: torch.Tensor):
        self.walk = self._held(command)
        self.keep()

    def draw(self, ids: torch.Tensor):
        from locomanipulation_game.tasks.locomanip_marl.mdp.commands import ModalVelocityCommand
        ModalVelocityCommand._resample_command(self.vel, ids)  # the velocity task's draw, into vel_command_b
        drawn = self.vel.vel_command_b[ids] * (~self.vel.is_standing_env[ids]).float().unsqueeze(1)
        self.walk[ids] = self._held(drawn)
        self.vel.mode[ids] = 0  # a stand drawn now is a new place
        self.keep()

    def keep(self):
        vel, cfg = self.vel, self.vel.cfg
        walks = self.walk.norm(dim=1) >= vel._env.cfg.zero_cmd_eps
        self.stand(self._all[~walks])
        ids = self._all[walks]
        if len(ids) == 0:
            return
        ahead = self.walk[ids] / self.walk.new_tensor([cfg.speed_gain, cfg.speed_gain, cfg.turn_gain])
        slow = vel.vel_command_filtered[ids].clone()
        vel.go_to(ids, ahead)
        vel.observed[ids] = ahead  # seen before the next update when the observations are refreshed
        vel.vel_command_filtered[ids] = slow  # go_to starts the low-pass anew; this walk goes on

    def _held(self, command: torch.Tensor) -> torch.Tensor:
        cfg = self.vel.cfg
        speed = command[:, :2].norm(dim=1, keepdim=True)
        xy = command[:, :2] * (cfg.max_speed / speed.clamp(min=1e-6)).clamp(max=1.0)
        return torch.cat([xy, command[:, 2:].clamp(-cfg.max_turn_rate, cfg.max_turn_rate)], dim=1)
