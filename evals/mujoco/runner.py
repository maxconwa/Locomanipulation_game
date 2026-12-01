"""The MuJoCo scorecards' episodes: one robot per job (jobs in parallel processes), recorded at the policy rate in the
arrays evals/common/legs_scorecard.py and arms_scorecard.py score.

Arm goals come from the arms export's goal pool, drawn as training draws them (GoalPool).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .policy import actor
from .sim import MarlMujoco, arm_kinematics, default_reward_share, pinned_model, qconj, qmul

FALL_HEIGHT = 0.55                   # m: the episode ends below it, or tilted past 1 rad (sim.fell)
CONTACT_N = 5.0                      # N: a foot counts as down (as the Isaac scorecard's contact sensor threshold)


class GoalPool:
    """An export's arm goals (arm_goal_pool.npz: per arm the wrist poses in the pelvis frame and a joint solution of
    each) and mdp.ArmTargetsCommand's draw from them."""

    def __init__(self, settings: dict):
        if not settings["arm_goals"]:
            raise ValueError("the arms' export never trained an arm goal (arm_goals: false)")
        sampler = settings["arm_goal_sampler"]
        data = np.load(sampler["pool"])
        self.poses = [data[f"poses_{i}"].astype(float) for i in range(2)]
        self.joints = [data[f"joints_{i}"].astype(float) for i in range(2)]
        self.pair_retries = int(sampler["pair_retries"])
        self.levels, self.z_offset = int(sampler["curriculum_levels"]), sampler["curriculum_z_offset"]
        self._kin = arm_kinematics(torso_q=float(settings["default_joint_pos"][12]))

    def draw(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """(poses (2, 7), joints (2, 7)): a pool row per arm, drawn again (pair_retries times) while the two arms'
        stored solutions collide with each other; the last draw is kept."""
        for _ in range(self.pair_retries + 1):
            rows = [rng.integers(len(p)) for p in self.poses]
            q = np.stack([j[r] for j, r in zip(self.joints, rows)])
            if not bool(self._kin.collides(torch.tensor(q)[None])[0]):
                break
        return np.stack([p[r] for p, r in zip(self.poses, rows)]), q

    def height_offset(self, rng: np.random.Generator, level: int) -> float:
        """The goal curriculum's height offset (m) at a level, for a goal that is world-fixed when drawn: uniform
        over (level - 1) / (levels - 1) of the last level's range."""
        f = (level - 1) / max(self.levels - 1, 1)
        return float(rng.uniform(f * self.z_offset[0], f * self.z_offset[1]))


def reward_share(settings: dict, given: dict | None) -> dict:
    """Each agent's reward-share lambda for an eval: --reward_share's ({agent: lambda}), else the default."""
    return dict(given) if given is not None else default_reward_share(settings)


def reward_share_condition(share: dict) -> dict:
    """The conditions entry of the lambdas an eval ran with: one number when both are equal, else {agent: lambda}."""
    if share["legs"] == share["arms"]:
        return {"reward_share": float(share["legs"])}
    return {"reward_share": {k: float(v) for k, v in share.items()}}


def command_edges(settings: dict) -> tuple[float, float, float]:
    """The run's velocity command range's edge per axis (vx, vy m/s, wz rad/s)."""
    return tuple(float(max(abs(v) for v in settings["command_ranges"][axis]))
                 for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"))


def make_sim(settings, legs_export, arms_export, plant, pinned=False, hold_zero=False, share=None) -> MarlMujoco:
    """The sim with the exports' actors (None: that body has no policy) and each agent's lambda (share)."""
    actors = {}
    if legs_export is not None:
        actors["legs"] = actor(legs_export, "legs")
    if arms_export is not None:
        actors["arms"] = actor(arms_export, "arms")
    sim = MarlMujoco(actors, settings, physics=plant, model=pinned_model() if pinned else None, pinned=pinned,
                     arms_hold_zero=hold_zero)
    sim.set_reward_share(**reward_share(settings, share))
    return sim


def reset_actors(sim):
    for a in sim.actors.values():
        a.reset_state()


def yaw_frame_velocity(sim) -> np.ndarray:
    """(vx, vy) of the pelvis in its yaw frame and the world yaw rate."""
    d = sim.d
    q = d.qpos[3:7]
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    v = d.qvel[0:3]
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.zeros(9)
    import mujoco
    mujoco.mju_quat2Mat(R, q)
    wz = (R.reshape(3, 3) @ d.qvel[3:6])[2]
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], wz])


def torso_rp(sim, torso_id: int) -> np.ndarray:
    w, x, y, z = sim.d.xquat[torso_id]
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return np.array([roll, pitch])


def fell(sim) -> bool:
    return sim.fell() or sim.root()[0][2] < FALL_HEIGHT


def wrist_errors(sim) -> tuple[np.ndarray, np.ndarray]:
    """Each wrist's position (m) and rotation (rad) error against the arm command (the pelvis frame's, which the sim
    keeps on a world-fixed goal as the pelvis moves: the true target)."""
    cur = sim.wrist_poses_b()
    pos = np.linalg.norm(sim.believed[:, :3] - cur[:, :3], axis=1)
    rot = np.array([2 * math.acos(min(1.0, abs(qmul(b[3:], qconj(c[3:]))[0]))) for b, c in zip(sim.believed, cur)])
    return pos, rot
