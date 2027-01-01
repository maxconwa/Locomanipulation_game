"""What a test orders the legs to do, in the form their task takes: velocities (ModalVelocityCommand) or places
(WaypointCommand). The task decides (orders_for); a test orders the same either way.

A waypoint policy gets velocities as GOLEM will give them: the way left it sees is the order / speed_gain (turn_gain), the
same at every step while the order lasts, without the lag and noise of a measured pose. The task's reference velocity (the
gait clock, the arms' velocity) is then the order itself, also where the task would call so short a way done. Orders are held
to the task's max_speed and max_turn_rate. Ordered to stand, the way left is zero: no place is held, and nothing pulls the
robot back after a push (WaypointOrders.standing has other ways, to compare). Every order lasts one step; a test gives it again before each. A goal at a place in the world is
vel.go_to, which these orders don't touch: it has the measured pose and the arrival rule of the training.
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
        """Stand; every step."""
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


STANDS = ("zero", "held", "leash", "noise")
LEASH = (0.049, 0.118)  # m, rad: just inside the task's restart_pos and restart_yaw


class WaypointOrders(VelocityOrders):
    places = True
    standing = "zero"
    """What a waypoint policy sees when ordered to stand. "zero": no way left. "held": the way left, as measured, to the place
    where the robot stood at the order, as in training. "leash": the same, but the place comes along when it would be farther
    away than LEASH, so the robot sees itself drift and is never asked to walk. "noise": none but the noise of the training's
    measured pose. The reference velocity is zero for all but "held"."""
    note = ("velocities as a constant way left (none to stand: no place is held), and held to the waypoint task's 0.5 m/s in any direction and "
            "0.8 rad/s: about a fifth of the walks drawn are slower than a velocity policy's (by 20,000 draws)")

    def __init__(self, vel):
        super().__init__(vel)
        from locomanipulation_game.tasks.locomanip_marl.locomanip_marl_env_cfg import MarlCommandsCfg
        velocity_task = MarlCommandsCfg().base_velocity
        for name in DRAW_SETTINGS:  # a waypoint command draws by its own settings and does not read these
            setattr(vel.cfg, name, getattr(velocity_task, name))
        self._all = torch.arange(vel.num_envs, device=vel.device)
        self.walk = torch.zeros(vel.num_envs, 3, device=vel.device)
        self._ordered = torch.zeros(vel.num_envs, dtype=torch.bool, device=vel.device)  # since the last update
        self._by_order = self._ordered.clone()  # in the last update
        self._feed_orders()

    def _feed_orders(self):
        """For the robots under an order, the way left as GOLEM gives it: exact, and without the arrival rule."""
        vel = self.vel
        measure, reference = vel._measure, vel._reference

        def measured(pose):
            self._by_order, self._ordered = self._ordered, torch.zeros_like(self._ordered)
            late = measure(pose)
            if self.standing == "leash":
                self._pull_place(late)
            if self.standing == "noise":
                size = pose.new_tensor([vel.cfg.pose_noise[0], vel.cfg.pose_noise[0], vel.cfg.pose_noise[1]])
                stands = (vel.mode == 1).unsqueeze(1)
                pose = torch.where(stands, pose + (2.0 * torch.rand_like(pose) - 1.0) * size, pose)
            return torch.where(self._by_order.unsqueeze(1), pose, late)

        def referred(left):
            ordered = vel._closing_velocity(left) * (vel.mode != 1).unsqueeze(1)
            return torch.where(self._by_order.unsqueeze(1), ordered, reference(left))

        vel._measure, vel._reference = measured, referred

    def _pull_place(self, measured: torch.Tensor):
        """Bring the places of the robots that stand to within LEASH of their measured pose."""
        d = self.vel.goal - measured
        d[:, :2] *= (LEASH[0] / d[:, :2].norm(dim=1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
        d[:, 2].clamp_(-LEASH[1], LEASH[1])
        stands = (self.vel.mode == 1) & ~self._by_order
        self.vel.goal[stands] = (measured + d)[stands]

    def stand(self, ids: torch.Tensor):
        """Stand (standing); every step."""
        if self.standing in ("held", "leash"):  # the place stays from the first call on
            ids = ids[self.vel.mode[ids] != 1]
            if len(ids) > 0:
                self.vel.stand(ids)
                self.vel.observed[ids] = 0.0
            return
        if len(ids) > 0:
            self.vel.stand(ids)
            self.vel.observed[ids] = 0.0  # seen before the next update when the observations are refreshed
            self._ordered[ids] = True

    def stand_on_hoist(self, hangs: torch.Tensor):
        self.stand(self._all)

    def velocity(self, command: torch.Tensor):
        self.walk = self._held(command)
        self.keep()

    def draw(self, ids: torch.Tensor):
        from locomanipulation_game.tasks.locomanip_marl.mdp.commands import ModalVelocityCommand
        ModalVelocityCommand._resample_command(self.vel, ids)  # the velocity task's draw, into vel_command_b
        self.vel.mode[ids] = 0  # a stand drawn now is a new place
        drawn = self.vel.vel_command_b[ids] * (~self.vel.is_standing_env[ids]).float().unsqueeze(1)
        self.walk[ids] = self._held(drawn)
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
        self._ordered[ids] = True

    def _held(self, command: torch.Tensor) -> torch.Tensor:
        cfg = self.vel.cfg
        speed = command[:, :2].norm(dim=1, keepdim=True)
        xy = command[:, :2] * (cfg.max_speed / speed.clamp(min=1e-6)).clamp(max=1.0)
        return torch.cat([xy, command[:, 2:].clamp(-cfg.max_turn_rate, cfg.max_turn_rate)], dim=1)
