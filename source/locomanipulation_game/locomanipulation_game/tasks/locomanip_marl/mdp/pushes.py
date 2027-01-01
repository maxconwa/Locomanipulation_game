"""Pushes at the pelvis while training, harder as the robots learn to stay up (env cfg: pelvis_pushes)."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import EventTermCfg, ManagerTermBase
from locomanipulation_game.lab.robot import set_wrench

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

__all__ = ["pelvis_pushes", "push_force"]


CAUGHT_S = 2.0  # s after a push in which the robot catches itself (the command's follow_push)


class pelvis_pushes(ManagerTermBase):
    """Interval event, every policy step (interval_range_s (0, 0), global time).

    A push starts at rate_per_min a minute on average, standing or walking, once the arm goals are on (the warm start is
    over) and only while no hoist carries the robot: a horizontal force in the world, in any direction, on the pelvis
    (evals/isaac/push_test.py's link), U(duration_range) s long, a share U(share_range) of the largest force.

    The largest force starts at force_range[0] and grows by force_step up to force_range[1], each time at least
    survive_share of the last `window` hard pushes (over hard_share of the largest force) were survived: no fall until
    judge_s after their end. An episode that ends otherwise before that leaves its push unjudged.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._asset = env.scene["robot"]
        self._body_ids = self._asset.find_bodies(["pelvis"])[0]
        n, dev = env.num_envs, env.device
        self.time_left = torch.zeros(n, device=dev)  # of the push, then down to -judge_s
        self.pending = torch.zeros(n, dtype=torch.bool, device=dev)  # pushed and not judged yet
        self.hard = torch.zeros(n, dtype=torch.bool, device=dev)
        self.force_w = torch.zeros(n, 1, 3, device=dev)
        self._none = torch.zeros(n, 1, 3, device=dev)
        self.largest = float(cfg.params["force_range"][0])
        self.survived = self.judged = 0
        self.share = float("nan")  # survived, of the last full window
        self.started = 0

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        fell = getattr(self._env, "termination_manager", None)
        if fell is not None:
            lost = self.pending[ids] & self.hard[ids] & fell.terminated[ids]
            self.judged += int(lost.sum())
        self.pending[ids] = False
        self.time_left[ids] = 0.0
        self.force_w[ids] = 0.0

    def __call__(self, env: ManagerBasedEnv, env_ids, rate_per_min: float, duration_range: tuple[float, float],
                 share_range: tuple[float, float], force_range: tuple[float, float], force_step: float, window: int,
                 survive_share: float, hard_share: float, judge_s: float):
        dt, dev, n = env.step_dt, env.device, env.num_envs
        self.time_left -= dt
        self.force_w[self.time_left <= 0.0] = 0.0
        over = self.pending & (self.time_left <= -judge_s)
        if over.any():
            hard = int((over & self.hard).sum())
            self.survived += hard
            self.judged += hard
            self.pending &= ~over
        if self.judged >= window:
            self.share = self.survived / self.judged
            if self.share >= survive_share:
                self.largest = min(self.largest + force_step, force_range[1])
            self.survived = self.judged = 0
        start = ~self.pending & (torch.rand(n, device=dev) < rate_per_min / 60.0 * dt) & (env.support_share() <= 0.0)
        if env._arm_command.goals_enabled and start.any():
            ids = start.nonzero(as_tuple=True)[0]
            k = len(ids)
            share = torch.empty(k, device=dev).uniform_(*share_range)
            way = 2.0 * torch.pi * torch.rand(k, device=dev)
            self.force_w[ids, 0] = (share * self.largest).unsqueeze(1) * torch.stack(
                [torch.cos(way), torch.sin(way), torch.zeros_like(way)], dim=1)
            self.time_left[ids] = torch.empty(k, device=dev).uniform_(*duration_range)
            self.pending[ids], self.hard[ids] = True, share >= hard_share
            self.started += k
            legs = env.command_manager.get_term("base_velocity")
            legs.follow_push(ids, self.time_left[ids] + CAUGHT_S)
        set_wrench(self._asset, self.force_w, self._none, self._body_ids, is_global=True)

    def state_dict(self) -> dict:
        return {"largest": torch.tensor(self.largest)}

    def load_state_dict(self, state: dict):
        if "largest" in state:
            self.largest = float(state["largest"])


def push_force(env: ManagerBasedRLEnv, env_ids) -> dict[str, float]:
    """Logs the largest push (N), the share of hard pushes survived in the last full window, and the pushes so far."""
    push = env.event_manager.get_term_cfg("pelvis_push").func
    return {"largest_n": push.largest, "survived_share": push.share, "pushes": float(push.started)}
