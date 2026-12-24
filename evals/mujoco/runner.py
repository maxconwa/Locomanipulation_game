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
# deg: the paper recipe's wrist_up_cone_deg (mdp.ArmTargetsCommandCfg), for an export from before the run's cfg had it
WRIST_UP_CONE_DEG = 45.0


def wrist_up_cone(settings: dict) -> float:
    """deg: how far from up a goal's wrist z axis may point: the run's wrist_up_cone_deg, else WRIST_UP_CONE_DEG."""
    return float(settings["arm_goal_sampler"].get("wrist_up_cone_deg", WRIST_UP_CONE_DEG))


class GoalPool:
    """An export's arm goals (arm_goal_pool.npz: per arm the wrist poses in the stance frame, a joint solution of
    each and the pelvis drops each is reached at) and mdp.ArmTargetsCommand's draw from them. Only the rows training
    can draw are kept: the wrist's z axis within wrist_up_cone (deg) of up, so a pool built before the cone (a run
    from before it) is cut to the rows the recipe draws now."""

    def __init__(self, settings: dict):
        if not settings["arm_goals"]:
            raise ValueError("the arms' export never trained an arm goal (arm_goals: false)")
        sampler = settings["arm_goal_sampler"]
        data = np.load(sampler["pool"])
        self.poses = [data[f"poses_{i}"].astype(float) for i in range(2)]
        self.joints = [data[f"joints_{i}"].astype(float) for i in range(2)]
        self.masks = [data[f"masks_{i}"].astype(np.int64) for i in range(2)]
        self.up_cone = wrist_up_cone(settings)
        for i in range(2):  # the wrist's z axis (x y z qw qx qy qz): its world-z part is 1 - 2 (qx^2 + qy^2)
            qx, qy = self.poses[i][:, 4], self.poses[i][:, 5]
            keep = 1.0 - 2.0 * (qx * qx + qy * qy) >= math.cos(math.radians(self.up_cone)) - 1e-9
            self.poses[i], self.joints[i], self.masks[i] = self.poses[i][keep], self.joints[i][keep], self.masks[i][keep]
        self.drops = data["drops"].astype(float)
        self.pair_retries = int(sampler["pair_retries"])
        # rad: the two rows' torso angles within it (mdp.draw_torso_pairs); absent (a run from before it): independent
        self.pair_torso_tol = float(sampler.get("pair_torso_tol", 0.0))
        self.levels, self.max_drop = int(sampler["curriculum_levels"]), float(sampler["curriculum_drop"])
        self.z_low = float(sampler["goal_box_z_low"])
        # the last level's goals reach max_raise above z_high; absent (a run without it): no upper bound but the pool's
        self.max_raise, self.z_high = float(sampler.get("curriculum_raise", 0.0)), float(sampler.get("goal_box_z_high", math.inf))
        self.z_on_pinch = bool(sampler.get("z_on_pinch", False))
        self.drop = 0.0  # the last draw's pelvis drop (m)
        self._kin = arm_kinematics(torso_q=float(settings["default_joint_pos"][12]))
        self._z_vals = ([self._kin.pinch_points(torch.tensor(p, dtype=self._kin.dtype), a)[:, 2].numpy()
                         for a, p in enumerate(self.poses)]
                        if self.z_on_pinch else [p[:, 2] for p in self.poses])

    def _lowest_drop(self, mask: int) -> float:
        bits = [i for i in range(len(self.drops)) if (mask >> i) & 1]
        return float(self.drops[bits[0]]) if bits else 0.0

    def lowest_drops(self, arm: int) -> np.ndarray:
        """(rows,) each of the arm's rows' smallest pelvis drop (m)."""
        m = self.masks[arm]
        bits = np.stack([(m >> i) & 1 for i in range(len(self.drops))])
        return self.drops[bits.argmax(axis=0)]

    def _torso_pair(self, rng: np.random.Generator, eligible: list[np.ndarray], angles: list[np.ndarray]) -> list[int]:
        """A row per arm (eligible sorted by angles, their torso angles): mdp.draw_torso_pairs for one draw."""
        lead = int(rng.integers(2))
        i = int(rng.integers(len(eligible[lead])))
        j = _nearest_window(angles[1 - lead], float(angles[lead][i]), self.pair_torso_tol, float(rng.random()))
        rows = [0, 0]
        rows[lead], rows[1 - lead] = int(eligible[lead][i]), int(eligible[1 - lead][j])
        return rows

    def draw(self, rng: np.random.Generator, level: int = 1,
             where: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(poses (2, 7), joints): a pool row per arm among the level's (z at least goal_box's lower bound less
        f x curriculum_drop, at most its upper bound plus f x curriculum_raise, reached at a drop no larger; f = (level - 1) / (levels - 1)), drawn again (pair_retries
        times) while the two arms' stored solutions collide with each other or share no drop the level allows; the
        last draw is kept; with the torso unlocked and pair_torso_tol, each draw's rows have torso angles within it of
        each other (mdp.draw_torso_pairs: a lead arm, its row uniform, the other's uniform among its rows within tol,
        the nearest when none is). joints: the rows' stored solutions, (15,) [torso, left 7, right 7] for a pool with
        the torso unlocked (each row's torso angle averaged, as ArmTargetsCommand._combine_pool_q), else (2, 7). self.drop: the pair's pelvis drop (the smallest common one). where: per arm a (rows,) bool
        mask further limiting the rows (the videos' low and high goals; training has none)."""
        frac = (level - 1) / max(self.levels - 1, 1)
        max_drop, z_top = frac * self.max_drop, self.z_high + frac * self.max_raise + 1e-6
        allowed = sum(1 << i for i, d in enumerate(self.drops) if d <= max_drop + 1e-6)
        eligible = [np.flatnonzero((z >= self.z_low - max_drop - 1e-6) & (z <= z_top) & ((m & allowed) != 0))
                    for z, m in zip(self._z_vals, self.masks)]
        if where is not None:
            eligible = [e[w[e]] for e, w in zip(eligible, where)]
            if not all(len(e) for e in eligible):
                raise ValueError("no pool row is both the level's and where's")
        torso = self.joints[0].shape[1] == 8 and self.pair_torso_tol > 0.0
        if torso:  # each arm's eligible rows sorted by their torso angle
            eligible = [e[np.argsort(j[e, 0], kind="stable")] for e, j in zip(eligible, self.joints)]
            angles = [j[e, 0] for e, j in zip(eligible, self.joints)]
        for _ in range(self.pair_retries + 1):
            if torso:
                rows = self._torso_pair(rng, eligible, angles)
            else:
                rows = [int(e[rng.integers(len(e))]) for e in eligible]
            if self.joints[0].shape[1] == 8:
                jl, jr = self.joints[0][rows[0]], self.joints[1][rows[1]]
                q = np.concatenate([[0.5 * (jl[0] + jr[0])], jl[1:], jr[1:]])
            else:
                q = np.stack([j[r] for j, r in zip(self.joints, rows)])
            common = int(self.masks[0][rows[0]] & self.masks[1][rows[1]] & allowed)
            if common and not bool(self._kin.collides(torch.tensor(q)[None])[0]):
                break
        self.drop = (self._lowest_drop(common) if common else
                     max(self._lowest_drop(int(m[r])) for m, r in zip(self.masks, rows)))
        return np.stack([p[r] for p, r in zip(self.poses, rows)]), q


def _nearest_window(angle: np.ndarray, t: float, tol: float, u: float) -> int:
    """mdp.draw_torso_pairs' pick in angle (sorted): uniform (u in [0, 1)) among the angles within tol of t, else the
    nearest one."""
    lo, hi = int(np.searchsorted(angle, t - tol)), int(np.searchsorted(angle, t + tol, side="right"))
    if hi > lo:
        return lo + min(int(u * (hi - lo)), hi - lo - 1)
    at = min(int(np.searchsorted(angle, t)), len(angle) - 1)
    below = max(at - 1, 0)
    return below if abs(angle[below] - t) < abs(angle[at] - t) else at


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


def drive_params(drive, plant: str) -> dict | None:
    """The hip-roll drive for MarlMujoco(drive=...): --drive on (True, "on") the plant's fitted one (drive20.json),
    off (None, False, "off") rigid joints."""
    from .drive import load_params
    if drive in (None, False, "off", "0", 0):
        return None
    if drive in (True, "on", "1", 1):
        return load_params(plant)
    raise ValueError(f"--drive {drive!r}: on or off")


def make_sim(settings, legs_export, arms_export, plant, pinned=False, hold_zero=False, share=None,
             drive=None, obs_delay_ms: float = 0.0) -> MarlMujoco:
    """The sim with the exports' actors (None: that body has no policy) and each agent's lambda (share). A whole-body
    export (whole.pt) drives the bodies it is passed for: as --legs, --arms or both (the same export). drive: on, the
    robot's hip-roll drive (drive.py; GOLEM's sim's default), off/None rigid joints. obs_delay_ms: every joint's q and dq
    reading this late (MarlMujoco; evals --obs_delay_ms)."""
    from pathlib import Path

    legs_export = Path(legs_export) if legs_export is not None else None
    arms_export = Path(arms_export) if arms_export is not None else None
    actors, drives = {}, ("legs", "arms")
    export = legs_export or arms_export
    if export is not None and (export / "whole.pt").is_file():  # one actor for both bodies (MarlMujoco.step)
        if legs_export is not None and arms_export is not None and legs_export.resolve() != arms_export.resolve():
            raise SystemExit(f"{export}: a whole-body actor; pass its checkpoint as both --legs and --arms")
        actors["whole"] = actor(export, "whole")
        drives = tuple(b for b, e in (("legs", legs_export), ("arms", arms_export)) if e is not None)
    else:
        if legs_export is not None:
            actors["legs"] = actor(legs_export, "legs")
        if arms_export is not None:
            actors["arms"] = actor(arms_export, "arms")
    sim = MarlMujoco(actors, settings, physics=plant, model=pinned_model() if pinned else None, pinned=pinned,
                     arms_hold_zero=hold_zero, whole_drives=drives, drive=drive_params(drive, plant),
                     obs_delay_ms=obs_delay_ms)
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
    """Each wrist's position (m) and rotation (rad) error against the arm command in the pelvis frame."""
    cur = sim.wrist_poses_b()
    pos = np.linalg.norm(sim.believed[:, :3] - cur[:, :3], axis=1)
    rot = np.array([2 * math.acos(min(1.0, abs(qmul(b[3:], qconj(c[3:]))[0]))) for b, c in zip(sim.believed, cur)])
    return pos, rot
