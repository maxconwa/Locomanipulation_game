"""Arm goals and reward terms for LocoManip-Marl-Skills-v0 (skills_env_cfg.py): the paper task's goal pool mixed with
the goals GOLEM's grasp and pick_place skills send.

SkillTargetsCommand is ArmTargetsCommand (commands.py) with three kinds of fresh arm goal:
- paper (paper_prob): the paper task's draw (_draw_arm_goals: the rejection-sampled pool, the rest pose share, the
  crouch drops), riding on the stance frame or, per arm with paper_world_prob, world-fixed;
- posture (posture_prob): one of golem_upper_ik's named postures (data/skill_postures.yaml), with small noise
  (posture_pos_noise, posture_rot_noise), both arms, held posture_time_range s (log-uniform);
- task (the rest): a pick-and-place sequence. The working arm (with task_both_prob both arms, each from the
  sequences whose torso angle stays within pair_torso_tol / 2 of 0 throughout, so the pair's agree) runs through
  staging -> pre-grasp -> grasp -> lift -> carry -> pre-place -> place -> retreat, one goal per phase, each lasting
  its phase_time_ranges entry (log-uniform), or with long_hold_prob long_hold_range; the other arm holds the prep
  posture throughout (a one-arm move every phase). The sequences are a pool built once per run (skill_pool_size per
  arm, saved to <log_dir>/<skill_pool_file>), each phase reachable from the rest pose or a random start by damped
  least squares (15-DoF, the other arm at its rest goal) within reach_check_pos_tol / _rot_tol, no self-collision.
  With task_world_prob the working arm's goals are world-fixed for the whole task (the skills anchor the grasp and
  the place in the world).

**World-fixed goals** are per arm. An arm flagged world-fixed holds its world pose (goal_w) while the velocity
command's norm is under world_max_speed and the goal is within world_max_drift (m, pinch point) of where it was drawn
relative to the stance frame (goal_nominal): stepping slowly keeps it in place. Otherwise it rides on the stance frame
at goal_nominal, and is anchored in the world again where it is once both hold again.

The phases' tables (task_*): the stance frame, left arm (the right's y mirrored); the approach axis (the wrist's +x)
pitched below horizontal and turned about the vertical, the fingers' closing axis (the wrist's +y) rolled from
level; roll 0 is golem_skills' top_down pose (the gripper's z up and forward), never the gripper upside down.
"""

from __future__ import annotations

import math
import os
import torch
import yaml
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from locomanipulation_game.lab.math import quat_unique, yaw_quat

from .arm_kinematics import matrix_from_quat, quat_from_matrix, rotation_error
from .commands import ArmTargetsCommand, ArmTargetsCommandCfg, _add_weighted_mean, _apply, _relative
from ..terrain import ground_height
from .legs_rewards import standing_command
from .rewards import _action_term_slice
from ..smoothness import rate_l2
from locomanipulation_game.lab.motion import joint_vel as joint_speed
from locomanipulation_game.lab.view import data as lab_data

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

__all__ = [
    "arm_near_goal_residual_aged",
    "stance_pitch_exp",
    "walk_height_exp",
    "SkillTargetsCommand",
    "SkillTargetsCommandCfg",
    "arm_settle_exp",
    "arm_near_goal_velocity_l2",
    "arm_near_goal_action_rate_l2",
    "torso_near_goal_velocity_l2",
    "joint_near_limit_sq",
    "arm_near_goal_residual_l2",
    "stance_height_exp",
    "arm_settle_early",
    "stance_symmetry_l2",
]

KIND_NONE, KIND_PAPER, KIND_POSTURE, KIND_TASK = -1, 0, 1, 2
PHASES = ("staging", "pre_grasp", "grasp", "lift", "carry", "pre_place", "place", "retreat")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _log_uniform(lo: float, hi: float, n: int, device) -> torch.Tensor:
    return lo * (hi / lo) ** torch.rand(n, device=device)


def _frames(pitch: torch.Tensor, heading: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) wrist rotations: +x the approach, pitched below horizontal (rad) and turned about the vertical
    (heading, rad); +y the closing axis rolled (rad) about the approach from level (roll 0: the gripper's z up)."""
    a = torch.stack([torch.cos(pitch) * torch.cos(heading), torch.cos(pitch) * torch.sin(heading), -torch.sin(pitch)],
                    dim=-1)
    up = torch.zeros_like(a)
    up[..., 2] = 1.0
    y0 = torch.nn.functional.normalize(torch.cross(up, a, dim=-1), dim=-1)
    z0 = torch.cross(a, y0, dim=-1)
    y = torch.cos(roll).unsqueeze(-1) * y0 + torch.sin(roll).unsqueeze(-1) * z0
    return torch.stack([a, y, torch.cross(a, y, dim=-1)], dim=-1)


class SkillTargetsCommand(ArmTargetsCommand):
    """ArmTargetsCommand with the skills' goals (the module doc)."""

    cfg: SkillTargetsCommandCfg

    def __init__(self, cfg: SkillTargetsCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        flags2 = lambda: torch.zeros(n, self.num_arms, dtype=torch.bool, device=dev)  # noqa: E731
        self.kind = torch.full((n,), KIND_NONE, dtype=torch.long, device=dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.task_arms = flags2()  # the arms running the task's sequence
        self.task_rows = torch.zeros(n, self.num_arms, dtype=torch.long, device=dev)
        self.world_flag = flags2()  # per arm: world-fixed when it can be (module doc)
        self.world_fixed = flags2()  # per arm: world-fixed now
        self.goal_w = self.believed_b.clone()  # (n, arms, 7) the world-fixed goals
        self.goal_nominal = self.believed_b.clone()  # (n, arms, 7) the goals as drawn, stance frame
        # a task phase's move in segments (segment_max_dist / segment_max_angle): from, to, count, done, final time
        self.seg_from = self.believed_b.clone()
        self.seg_to = self.believed_b.clone()
        self.seg_n = torch.ones(n, dtype=torch.long, device=dev)
        self.seg_k = torch.ones(n, dtype=torch.long, device=dev)
        self.seg_rows = [torch.zeros(n, 8, device=dev, dtype=self.seed_q.dtype) for _ in range(self.num_arms)]
        self.seg_hold = torch.zeros(n, device=dev)
        self.drawn_kinds = {key: 0 for key in ("paper", "posture", "task", "task_both", "task_world", "long_hold",
                                               "phase_steps")}
        zeros = lambda: torch.zeros(n, device=dev)  # noqa: E731
        self._kind_steps = {k: zeros() for k in ("paper", "posture", "task")}
        self._kind_err = {k: zeros() for k in ("paper", "posture", "task")}
        self._settle_steps, self._goal_steps_s, self._fixed_steps = zeros(), zeros(), zeros()
        self._near_steps, self._near_speed = zeros(), zeros()
        self._load_postures()
        self._load_or_build_skill_pool(env)

    def __str__(self) -> str:
        cfg = self.cfg
        msg = super().__str__()
        msg += (f"\tSkills: paper {cfg.paper_prob}, postures {cfg.posture_prob} ({len(self._posture_names)}: "
                f"{self._posture_names}), tasks {1.0 - cfg.paper_prob - cfg.posture_prob} (both arms "
                f"{cfg.task_both_prob}, world-fixed {cfg.task_world_prob}), sequences {len(self._seq_poses[0])} per arm\n")
        return msg

    """
    Postures and the sequence pool.
    """

    def _load_postures(self):
        """The named postures (cfg.postures_file): per posture the wrist poses (arms, 7) in the stance frame and the
        joint solution (15,), kept when reached within the reach check without self-collision."""
        cfg, kin = self.cfg, self._kin
        with open(cfg.postures_file) as f:
            data = yaml.safe_load(f)["postures"]
        names = [k for k in data if k not in cfg.posture_exclude]
        poses = torch.tensor([[data[k][arm]["wrist_stance"] for arm in ("left", "right")] for k in names],
                             dtype=kin.dtype, device=self.device)
        q_rest = self._default_arm_q.to(kin.dtype)
        gen = torch.Generator(device=self.device).manual_seed(1)
        q, pos_err = kin.solve_from_starts(poses, q_rest, self._solve_low, self._solve_high, gen, random_starts=16,
                                           iters=200, damping=cfg.solve_damping, rot_weight=cfg.solve_rot_weight)
        # the configs golem_upper_ik names have their joint angles: try them as a start too (torso at 0)
        for i, k in enumerate(names):
            joints = data[k].get("joints_L7_R7")
            if joints is None:
                continue
            q0 = torch.tensor([0.0] + list(joints), dtype=kin.dtype, device=self.device).clamp(
                self._solve_low.to(kin.dtype), self._solve_high.to(kin.dtype))
            qi = kin.solve(poses[i:i + 1], q0.unsqueeze(0), self._solve_low, self._solve_high, iters=200,
                           damping=cfg.solve_damping, rot_weight=cfg.solve_rot_weight)
            p, _ = kin._arm_links(qi)
            err = (p[:, :, 6] - poses[i:i + 1, :, :3]).norm(dim=-1)
            if err.amax() < pos_err[i].amax():
                q[i], pos_err[i] = qi[0], err[0]
        p, R = kin._arm_links(q)
        rot_err = rotation_error(matrix_from_quat(poses[..., 3:]), R[:, :, 6]).norm(dim=-1)
        ok = (pos_err.amax(dim=1) < cfg.posture_tol_pos) & (rot_err.amax(dim=1) < cfg.posture_tol_rot)
        ok &= ~kin.collides(q)
        for i, k in enumerate(names):
            print(f"[INFO] SkillTargetsCommand: posture {k}: {'kept' if ok[i] else 'DROPPED'} "
                  f"(pos {1000 * pos_err[i].amax():.1f} mm, rot {math.degrees(rot_err[i].amax()):.1f} deg)")
        keep = torch.nonzero(ok).flatten()
        if len(keep) == 0:
            raise RuntimeError("no reachable skill posture")
        self._posture_names = [names[i] for i in keep.tolist()]
        self._posture_poses = poses[keep].to(self.believed_b.dtype)
        self._posture_q = q[keep].to(self.seed_q.dtype)
        w = torch.tensor([cfg.posture_weights.get(k, 1.0) for k in self._posture_names], device=self.device)
        self._posture_w = w / w.sum()
        self._prep = self._posture_names.index(cfg.prep_posture) if cfg.prep_posture in self._posture_names else 0
        self._staging = [self._posture_names.index(s) if s in self._posture_names else self._prep
                         for s in cfg.staging_postures]

    def _skill_pool_settings(self) -> dict:
        cfg = self.cfg
        keys = ("skill_pool_size", "task_table_height", "task_object_height", "task_pick_x", "task_pick_y",
                "task_pitch_deg", "task_heading_deg", "task_place_heading_deg", "task_roll_deg", "task_pre_grasp", "task_lift",
                "task_place_dist", "task_place_height", "task_pre_place", "task_retreat", "task_carry_rise",
                "reach_check_pos_tol", "reach_check_rot_tol", "joint_range_margin", "stance_height")
        out = {k: (list(v) if isinstance(v, (tuple, list)) else v) for k, v in ((k, getattr(cfg, k)) for k in keys)}
        out["low"] = [round(v, 6) for v in self._solve_low.tolist()]
        out["high"] = [round(v, 6) for v in self._solve_high.tolist()]
        return out

    def _propose_sequences(self, n: int, gen: torch.Generator) -> torch.Tensor:
        """(n, 2, 7 phases after staging, 7): pick-and-place wrist poses per arm, stance frame (the module doc)."""
        cfg, kin, dev, dt = self.cfg, self._kin, self.device, self._kin.dtype
        u = lambda *shape: torch.rand(*shape, generator=gen, device=dev, dtype=dt)  # noqa: E731
        span = lambda r, x: r[0] + (r[1] - r[0]) * x  # noqa: E731
        sh = (n, 2)
        table = span(cfg.task_table_height, u(*sh)) - cfg.stance_height  # the table top, stance frame
        pick = torch.stack([span(cfg.task_pick_x, u(*sh)), span(cfg.task_pick_y, u(*sh)),
                            table + span(cfg.task_object_height, u(*sh))], dim=-1)
        ang = 2 * math.pi * u(*sh)
        dist = span(cfg.task_place_dist, u(*sh))
        place = pick.clone()
        place[..., 0] = (pick[..., 0] + dist * torch.cos(ang)).clamp(*cfg.task_pick_x)
        place[..., 1] = (pick[..., 1] + dist * torch.sin(ang)).clamp(*cfg.task_pick_y)
        place[..., 2] = table + span(cfg.task_place_height, u(*sh))
        deg = lambda r, x: torch.deg2rad(span(r, x))  # noqa: E731
        sym = lambda lim, x: math.radians(lim) * (2 * x - 1)  # noqa: E731
        R_pick = _frames(deg(cfg.task_pitch_deg, u(*sh)), sym(cfg.task_heading_deg, u(*sh)),
                         sym(cfg.task_roll_deg, u(*sh)))
        R_place = _frames(deg(cfg.task_pitch_deg, u(*sh)), sym(cfg.task_place_heading_deg, u(*sh)),
                          sym(cfg.task_roll_deg, u(*sh)))
        up = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=dt)
        a_pick, a_place = R_pick[..., 0], R_place[..., 0]
        pre_grasp = pick - a_pick * span(cfg.task_pre_grasp, u(*sh)).unsqueeze(-1)
        lift = pick + up * span(cfg.task_lift, u(*sh)).unsqueeze(-1)
        pre_place = place + up * span(cfg.task_pre_place, u(*sh)).unsqueeze(-1)
        carry = 0.5 * (lift + pre_place)
        carry[..., 2] = torch.maximum(lift[..., 2], pre_place[..., 2]) + span(cfg.task_carry_rise, u(*sh))
        retreat = place - a_place * span(cfg.task_retreat, u(*sh)).unsqueeze(-1) + up * 0.5 * span(
            cfg.task_retreat, u(*sh)).unsqueeze(-1)
        pinches = torch.stack([pre_grasp, pick, lift, carry, pre_place, place, retreat], dim=2)  # (n, 2, 7, 3)
        R_carry = _frames(deg(cfg.task_pitch_deg, 0.5 * (u(*sh) + u(*sh))), sym(cfg.task_heading_deg, u(*sh)),
                          torch.zeros(*sh, device=dev, dtype=dt))
        rots = torch.stack([R_pick, R_pick, R_pick, R_carry, R_place, R_place, R_place], dim=2)  # (n, 2, 7, 3, 3)
        pinches[:, 1, :, 1] = -pinches[:, 1, :, 1]  # the right arm: y mirrored (a reflection: mirror the rotation too)
        M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=dev, dtype=dt))
        rots[:, 1] = M @ rots[:, 1] @ M
        off = kin.grasp_offset.view(1, 2, 1, 3, 1)
        wrist = pinches - (rots @ off).squeeze(-1)
        return torch.cat([wrist, quat_from_matrix(rots)], dim=-1)

    def _load_or_build_skill_pool(self, env: ManagerBasedEnv):
        """Per arm (S, 7, 7) sequence poses and (S, 7, 8) joint rows [torso, 7 arm joints] (module doc)."""
        cfg, kin = self.cfg, self._kin
        log_dir = getattr(env.cfg, "log_dir", None)
        path = os.path.join(log_dir, cfg.skill_pool_file) if log_dir else None
        settings = self._skill_pool_settings()
        data = None
        if path and os.path.isfile(path):
            saved = torch.load(path, map_location=self.device, weights_only=False)
            if saved.get("settings") == settings:
                data = saved
                print(f"[INFO] SkillTargetsCommand: loaded the sequence pool from {path}")
        if data is None:
            data = self._build_skill_pool()
            data["settings"] = settings
            if path and getattr(env.cfg, "training", True):  # an evaluation leaves the run's own pool alone
                os.makedirs(log_dir, exist_ok=True)
                torch.save(data, path)
        self._seq_poses = [p.to(self.believed_b.dtype) for p in data["poses"]]
        self._seq_joints = [j.to(self.seed_q.dtype) for j in data["joints"]]
        # both-arm tasks: each arm's sequences whose torso angle stays within half the pair tolerance of 0 in every
        # phase, so the two arms' rows never disagree by more than pair_torso_tol (the paper draw's torso pairing)
        half = 0.5 * cfg.pair_torso_tol if cfg.pair_torso_tol > 0 else float("inf")
        self._seq_calm = [torch.nonzero(j[..., 0].abs().amax(dim=-1) <= half).flatten() for j in self._seq_joints]
        if min(len(r) for r in self._seq_calm) == 0:
            raise RuntimeError(f"no pick-and-place sequence keeps |torso| <= {half} rad for both-arm tasks")
        print(f"[INFO] SkillTargetsCommand: both-arm tasks draw among {[len(r) for r in self._seq_calm]} sequences "
              f"with |torso| <= {half:.2f} rad")

    def _build_skill_pool(self) -> dict:
        cfg, kin, dev = self.cfg, self._kin, self.device
        gen = torch.Generator(device=dev).manual_seed(2)
        q_rest = self._default_arm_q.to(kin.dtype)
        rest = self.rest_pose_b.to(kin.dtype)
        nph = len(PHASES) - 1
        poses, joints, kept, tried = [[], []], [[], []], [0, 0], 0
        while min(kept) < cfg.skill_pool_size and tried < 400 * cfg.skill_pool_size:
            batch = cfg.skill_pool_batch
            seq = self._propose_sequences(batch, gen)  # (b, 2, 7, 7)
            tried += batch
            for arm in range(2):
                goal = rest.expand(batch * nph, 2, 7).clone()
                goal[:, arm] = seq[:, arm].reshape(-1, 7)
                q, pos = kin.solve_from_starts(goal, q_rest, self._solve_low, self._solve_high, gen,
                                               random_starts=cfg.reach_random_starts, iters=60,
                                               damping=cfg.solve_damping, rot_weight=cfg.solve_rot_weight)
                _, R = kin._arm_links(q)
                rot = rotation_error(matrix_from_quat(goal[:, arm, 3:]), R[:, arm, 6]).norm(dim=-1)
                ok = (pos[:, arm] < cfg.reach_check_pos_tol) & (rot < cfg.reach_check_rot_tol) & ~kin.collides(q)
                ok = ok.view(batch, nph).all(dim=1)
                rows = torch.nonzero(ok).flatten()
                sl = slice(1 + 7 * arm, 8 + 7 * arm)
                qv = q.view(batch, nph, 15)[rows]
                poses[arm].append(seq[rows, arm])
                joints[arm].append(torch.cat([qv[..., 0:1], qv[..., sl]], dim=-1))
                kept[arm] += len(rows)
        if min(kept) < cfg.skill_pool_size:
            raise RuntimeError(f"only {kept} of {cfg.skill_pool_size} reachable pick-and-place sequences in {tried}")
        print(f"[INFO] SkillTargetsCommand: {cfg.skill_pool_size} pick-and-place sequences per arm, "
              f"{100.0 * min(kept) / tried:.1f}% of the proposals kept")
        return {"poses": [torch.cat(p)[:cfg.skill_pool_size] for p in poses],
                "joints": [torch.cat(j)[:cfg.skill_pool_size] for j in joints]}

    """
    Frames.
    """

    def targets_w(self) -> torch.Tensor:
        """ArmTargetsCommand.targets_w, with the world-fixed arms at goal_w."""
        base = super().targets_w()
        return torch.where(self.world_fixed.unsqueeze(-1), self.goal_w, base)

    def _command_speed(self) -> torch.Tensor:
        command = self._env.command_manager.get_term(self.cfg.velocity_command_name).command
        return torch.norm(command[:, :3], dim=1)

    def _update_world_frames(self):
        """World-fixed arms in and out (the module doc)."""
        if not self.world_flag.any() and not self.world_fixed.any():
            return
        cfg = self.cfg
        root_quat = lab_data(self.robot).root_quat_w
        stance, heading = self._stance_frame(), yaw_quat(root_quat)
        slow = (self._command_speed() < cfg.world_max_speed) & self.arm_mode & ~self.rest_goal
        # where the world-fixed goals sit relative to the stance frame now, against where they were drawn
        rel = _relative(stance, heading, self.goal_w)
        pinch = lambda poses: torch.stack([self._kin.pinch_points(poses[:, a].to(self._kin.dtype), a)  # noqa: E731
                                           for a in range(self.num_arms)], dim=1)
        drift = (pinch(rel) - pinch(self.goal_nominal)).norm(dim=-1).to(self.goal_w.dtype)
        want = self.world_flag & slow.unsqueeze(1) & ((drift < cfg.world_max_drift) | ~self.world_fixed)
        entering = want & ~self.world_fixed
        if entering.any():  # anchored in the world where the riding goal is now
            anchored = _apply(stance, heading, self.goal_v)
            self.goal_w = torch.where(entering.unsqueeze(-1), anchored, self.goal_w)
        leaving = self.world_fixed & ~want
        if leaving.any():  # riding on at the drawn pose
            self.goal_v = torch.where(leaving.unsqueeze(-1), self.goal_nominal, self.goal_v)
        self.world_fixed = want

    def _update_command(self):
        self._update_world_frames()
        super()._update_command()

    """
    Draws.
    """

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = slice(None) if env_ids is None else env_ids
        extras = {}
        for k in self._kind_steps:
            _add_weighted_mean(extras, f"goal_position_error_{k}", self._kind_err[k][ids], self._kind_steps[k][ids])
        _add_weighted_mean(extras, "settle_share", self._settle_steps[ids], self._goal_steps_s[ids])
        _add_weighted_mean(extras, "world_fixed_share", self._fixed_steps[ids], self._goal_steps_s[ids])
        _add_weighted_mean(extras, "near_goal_wrist_speed", self._near_speed[ids], self._near_steps[ids])
        for buf in (*self._kind_steps.values(), *self._kind_err.values(), self._settle_steps, self._goal_steps_s,
                    self._fixed_steps, self._near_steps, self._near_speed):
            buf[ids] = 0.0
        total = max(sum(self.drawn_kinds[k] for k in ("paper", "posture", "task")), 1)
        for k in ("paper", "posture", "task"):
            extras[f"drawn_share_{k}"] = self.drawn_kinds[k] / total
        extras["drawn_task_phase_steps"] = float(self.drawn_kinds["phase_steps"])
        self.kind[ids] = KIND_NONE  # an episode's start continues no task
        self.world_flag[ids] = False
        self.world_fixed[ids] = False
        extras.update(super().reset(env_ids))
        return extras

    def _update_metrics(self):
        super()._update_metrics()  # goal_age too: s since the command last changed (a draw, a phase, a segment)
        cfg = self.cfg
        pos_error, rot_error = self.errors()
        goal = (self.arm_mode & ~self.rest_goal).float()
        err = pos_error.mean(dim=1)
        for k, code in (("paper", KIND_PAPER), ("posture", KIND_POSTURE), ("task", KIND_TASK)):
            sel = goal * (self.kind == code).float()
            self._kind_steps[k] += sel
            self._kind_err[k] += err * sel
        settled = (pos_error < cfg.settle_pos_tol).all(dim=1) & (rot_error < cfg.settle_rot_tol).all(dim=1)
        self._goal_steps_s += goal
        self._settle_steps += goal * settled.float()
        self._fixed_steps += goal * self.world_fixed.any(dim=1).float()
        speed = lab_data(self.robot).body_lin_vel_w[:, self.body_ids].norm(dim=-1).amax(dim=1)
        self._near_steps += goal * settled.float()
        self._near_speed += speed * goal * settled.float()

    def _resample_command(self, env_ids: Sequence[int]):
        self.invalidate_errors()
        cfg, dev = self.cfg, self.device
        env_ids = torch.as_tensor(env_ids, device=dev)
        self.goal_age[env_ids] = 0.0
        # a task's next phase (not after a reset: reset() clears kind)
        task = (self.kind[env_ids] == KIND_TASK) & self.arm_mode[env_ids] & ~self.held[env_ids]
        seg = task & (self.seg_k[env_ids] < self.seg_n[env_ids])
        if seg.any():  # the phase's next segment
            self._next_segment(env_ids[seg])
        cont = task & ~seg & (self.phase[env_ids] < len(PHASES) - 1)
        cont_ids = env_ids[cont]
        if len(cont_ids) > 0:
            self.goal_best_error[cont_ids] = float("inf")
            self.goal_reached[cont_ids] = False
            self.hold_time[cont_ids] = 0.0
            self.hold5[cont_ids] = 0.0
            self.reached5[cont_ids] = False
            self.walked[cont_ids] = False
            self.phase[cont_ids] += 1
            self._set_task_phase(cont_ids)
        fresh_ids = env_ids[~cont & ~seg]
        if len(fresh_ids) == 0:
            return
        self.kind[fresh_ids] = KIND_NONE
        self.world_flag[fresh_ids] = False
        self.world_fixed[fresh_ids] = False
        # the paper task's draw: held envs, rest poses and paper goals (all of them; the other kinds overwrite theirs)
        super()._resample_command(fresh_ids)
        goal_ids = fresh_ids[self.arm_mode[fresh_ids] & ~self.rest_goal[fresh_ids]]
        m = len(goal_ids)
        if m == 0:
            return
        u = torch.rand(m, device=dev)
        paper = goal_ids[u < cfg.paper_prob]
        posture = goal_ids[(u >= cfg.paper_prob) & (u < cfg.paper_prob + cfg.posture_prob)]
        task = goal_ids[u >= cfg.paper_prob + cfg.posture_prob]
        if len(paper) > 0:
            self.kind[paper] = KIND_PAPER
            self.goal_nominal[paper] = self.goal_v[paper]
            self.world_flag[paper] = torch.rand(len(paper), self.num_arms, device=dev) < cfg.paper_world_prob
            self._maybe_long_hold(paper)
            self.drawn_kinds["paper"] += len(paper)
        if len(posture) > 0:
            self._draw_postures(posture)
        if len(task) > 0:
            self._draw_tasks(task)

    def _segment_eligible(self, env_ids: torch.Tensor) -> torch.Tensor:
        """None: the skills' own segments are the task phases' (_next_segment), not the paper task's segment moves."""
        return torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)

    def _maybe_long_hold(self, ids: torch.Tensor):
        long = torch.rand(len(ids), device=self.device) < self.cfg.long_hold_prob
        if long.any():
            self.time_left[ids[long]] = _log_uniform(*self.cfg.long_hold_range, int(long.sum()), self.device)
            self.drawn_kinds["long_hold"] += int(long.sum())

    def _noisy(self, poses: torch.Tensor) -> torch.Tensor:
        """(m, arms, 7) poses moved by up to posture_pos_noise (m) and turned by up to posture_rot_noise (rad)."""
        cfg = self.cfg
        out = poses.clone()
        out[..., :3] += cfg.posture_pos_noise * (2 * torch.rand_like(poses[..., :3]) - 1)
        axis = torch.nn.functional.normalize(torch.randn_like(poses[..., :3]), dim=-1)
        half = 0.5 * cfg.posture_rot_noise * torch.rand_like(poses[..., 0])
        dq = torch.cat([torch.cos(half).unsqueeze(-1), axis * torch.sin(half).unsqueeze(-1)], dim=-1)
        from locomanipulation_game.lab.math import quat_mul
        out[..., 3:] = quat_unique(quat_mul(dq.reshape(-1, 4), poses[..., 3:].reshape(-1, 4))).view_as(dq)
        return out

    def _set_goals(self, ids: torch.Tensor, goal_v: torch.Tensor, start_q: torch.Tensor, moved: torch.Tensor):
        """Set the stance-frame goals goal_v (m, arms, 7) of ids (the arms in moved; the others keep theirs), their
        world anchors and the joint solution from start_q."""
        keep = ~moved.unsqueeze(-1)
        goal_v = torch.where(keep, self.goal_v[ids], goal_v)
        self.goal_v[ids] = goal_v
        self.goal_nominal[ids] = torch.where(keep, self.goal_nominal[ids], goal_v)
        root_pos, root_quat = lab_data(self.robot).root_pos_w[ids], lab_data(self.robot).root_quat_w[ids]
        anchored = _apply(self._stance_frame(ids), yaw_quat(root_quat), goal_v)
        # a moved world-fixed arm: its new goal anchored in the world where the stance frame is now
        fixed = self.world_fixed[ids] & moved
        self.goal_w[ids] = torch.where(fixed.unsqueeze(-1), anchored, self.goal_w[ids])
        self.rest_goal[ids] = False
        self.needs_legs[ids] = False
        self.z_offset[ids] = 0.0
        self.believed_b[ids] = _relative(root_pos, root_quat, self.targets_w()[ids])
        if self.cfg.draw_from_last:  # as ArmTargetsCommand's draw: also from the last solution and the default angles
            # NB: ArmKinematics.solve_best takes no torso_weight / torso_center_gain: it solves at ArmKinematics.solve's
            # defaults (0.1 / 0.3), which equal solve_torso_weight / solve_torso_center_gain only while those keep their
            # defaults (as in Skills-v0 and the paper task). Changing them needs solve_best (here, in
            # ArmTargetsCommand._draw_arm_goals, sim.py and lmg_deploy) to take them too.
            starts = torch.stack([start_q, self.seed_q[ids], self._default_arm_q.expand_as(start_q)]).to(self._kin.dtype)
            seed, _ = self._kin.solve_best(self.believed_b[ids].to(self._kin.dtype), starts, *self._step_bounds(),
                                           iters=self.cfg.draw_solve_iters,
                                           damping=self.cfg.solve_damping, rot_weight=self.cfg.solve_rot_weight)
            self.seed_q[ids] = seed.to(self.seed_q.dtype)
        else:
            self.seed_q[ids] = self._solve(self.believed_b[ids], start_q, self.cfg.draw_solve_iters)
        self.invalidate_errors()

    def _start_q(self, ids: torch.Tensor, rows8: list[torch.Tensor], moved: torch.Tensor) -> torch.Tensor:
        """(m, 15): the moved arms' joint rows [torso, 7], the others' current solution; the torso the pair's when
        both moved, else the current one."""
        pool_q = self._combine_pool_q(rows8[0], rows8[1]).to(self.seed_q.dtype)
        cur = self.seed_q[ids]
        both = (moved[:, 0] & moved[:, 1]).unsqueeze(1)
        q_t = torch.where(both, pool_q[:, 0:1], cur[:, 0:1])
        q_l = torch.where(moved[:, 0:1], pool_q[:, 1:8], cur[:, 1:8])
        q_r = torch.where(moved[:, 1:2], pool_q[:, 8:15], cur[:, 8:15])
        return torch.cat([q_t, q_l, q_r], dim=1)

    def _posture_rows(self, idx: torch.Tensor) -> list[torch.Tensor]:
        q = self._posture_q[idx]
        return [torch.cat([q[:, 0:1], q[:, 1:8]], dim=1), torch.cat([q[:, 0:1], q[:, 8:15]], dim=1)]

    def _draw_postures(self, ids: torch.Tensor):
        m, cfg = len(ids), self.cfg
        idx = torch.multinomial(self._posture_w, m, replacement=True)
        moved = torch.ones(m, self.num_arms, dtype=torch.bool, device=self.device)
        self.kind[ids] = KIND_POSTURE
        self._set_goals(ids, self._noisy(self._posture_poses[idx]), self._start_q(ids, self._posture_rows(idx), moved),
                        moved)
        self.time_left[ids] = _log_uniform(*cfg.posture_time_range, m, self.device)
        self.drawn_kinds["posture"] += m

    def _draw_tasks(self, ids: torch.Tensor):
        m, cfg, dev = len(ids), self.cfg, self.device
        arm = torch.randint(self.num_arms, (m,), device=dev)
        both = torch.rand(m, device=dev) < cfg.task_both_prob
        arms = torch.nn.functional.one_hot(arm, self.num_arms).bool() | both.unsqueeze(1)
        self.task_arms[ids] = arms
        rows = torch.stack([torch.randint(len(p), (m,), device=dev) for p in self._seq_poses], dim=1)
        calm = torch.stack([r[torch.randint(len(r), (m,), device=dev)] for r in self._seq_calm], dim=1)
        self.task_rows[ids] = torch.where(both.unsqueeze(1), calm, rows)
        world = torch.rand(m, device=dev) < cfg.task_world_prob
        self.world_flag[ids] = arms & world.unsqueeze(1)
        self.world_fixed[ids] = False  # anchored by _update_world_frames when the command is slow
        self.kind[ids] = KIND_TASK
        self.phase[ids] = 0
        self.drawn_kinds["task"] += m
        self.drawn_kinds["task_both"] += int(both.sum())
        self.drawn_kinds["task_world"] += int(world.sum())
        self._set_task_phase(ids)

    def _set_task_phase(self, ids: torch.Tensor):
        """The goals of the tasks of ids at their phase: staging (the working arm's staging posture, or both arms'
        own), then the sequence's poses; the other arm at prep throughout."""
        m, cfg, dev = len(ids), self.cfg, self.device
        phase, arms = self.phase[ids], self.task_arms[ids]
        moved = torch.ones(m, self.num_arms, dtype=torch.bool, device=dev)
        # staging: the posture of the working arm (both arms working: each arm its own staging pose)
        stage = phase == 0
        goal = torch.empty(m, self.num_arms, 7, device=dev, dtype=self.goal_v.dtype)
        rows8 = [torch.empty(m, 8, device=dev, dtype=self.seed_q.dtype) for _ in range(self.num_arms)]
        prep_idx = torch.full((m,), self._prep, dtype=torch.long, device=dev)
        prep_pose, prep_rows = self._posture_poses[prep_idx], self._posture_rows(prep_idx)
        for a in range(self.num_arms):
            st_idx = torch.full((m,), self._staging[a], dtype=torch.long, device=dev)
            st_pose, st_rows = self._posture_poses[st_idx][:, a], self._posture_rows(st_idx)[a]
            row = self.task_rows[ids, a]
            k = (phase - 1).clamp(min=0)
            seq_pose, seq_rows = self._seq_poses[a][row, k], self._seq_joints[a][row, k]
            work = torch.where(stage.unsqueeze(1), st_pose, seq_pose)
            work_rows = torch.where(stage.unsqueeze(1), st_rows, seq_rows)
            on = arms[:, a].unsqueeze(1)
            goal[:, a] = torch.where(on, work, prep_pose[:, a])
            rows8[a] = torch.where(on, work_rows, prep_rows[a])
        # the arm at prep doesn't move after the first phase: a one-arm move
        moved &= arms | stage.unsqueeze(1)
        goal = self._noisy(goal) if cfg.task_pose_noise else goal
        goal = torch.where(moved.unsqueeze(-1), goal, self.goal_v[ids])
        lo = torch.tensor([r[0] for r in cfg.phase_time_ranges], device=dev)[phase]
        hi = torch.tensor([r[1] for r in cfg.phase_time_ranges], device=dev)[phase]
        t = lo * (hi / lo) ** torch.rand(m, device=dev)
        long = torch.rand(m, device=dev) < cfg.long_hold_prob
        t = torch.where(long, _log_uniform(*cfg.long_hold_range, m, dev), t)
        self.drawn_kinds["long_hold"] += int(long.sum())
        self.drawn_kinds["phase_steps"] += m
        # the move in segments of at most segment_max_dist (pinch point) and segment_max_angle, as the skills send
        # it (the first phase from a fresh draw: one segment, the paper goals jump too)
        start = self.goal_v[ids]
        pinch = lambda poses: torch.stack([self._kin.pinch_points(poses[:, a].to(self._kin.dtype), a)  # noqa: E731
                                           for a in range(self.num_arms)], dim=1).to(goal.dtype)
        dist = (pinch(goal) - pinch(start)).norm(dim=-1).amax(dim=1)
        dot = (goal[..., 3:] * start[..., 3:]).sum(dim=-1).abs().clamp(max=1.0)
        ang = (2.0 * torch.acos(dot)).amax(dim=1)
        count = torch.maximum(torch.ceil(dist / cfg.segment_max_dist), torch.ceil(ang / cfg.segment_max_angle))
        count = torch.where(phase == 0, torch.ones_like(count), count.clamp(min=1.0)).long()
        self.seg_from[ids], self.seg_to[ids] = start, goal
        self.seg_n[ids], self.seg_k[ids] = count, torch.zeros_like(count)
        self.seg_hold[ids] = t
        for a in range(self.num_arms):
            self.seg_rows[a][ids] = rows8[a]
        self._next_segment(ids, moved)

    def _next_segment(self, ids: torch.Tensor, moved: torch.Tensor | None = None):
        """The next segment of the phase moves of ids: the goal seg_k / seg_n of the way (slerp), segment_time_range s,
        the last one the phase's hold; the joint solution from the current one (the last: from the phase's rows)."""
        cfg, m, dev = self.cfg, len(ids), self.device
        self.seg_k[ids] += 1
        k, n = self.seg_k[ids], self.seg_n[ids]
        frac = (k.float() / n.float()).view(-1, 1, 1).to(self.goal_v.dtype)
        a, b = self.seg_from[ids], self.seg_to[ids]
        pos = a[..., :3] + frac * (b[..., :3] - a[..., :3])
        qa, qb = a[..., 3:], b[..., 3:]
        dot = (qa * qb).sum(dim=-1, keepdim=True)
        qb = torch.where(dot < 0, -qb, qb)
        theta = torch.acos(dot.abs().clamp(max=1.0))
        sin = torch.sin(theta).clamp(min=1e-6)
        wa = torch.where(theta < 1e-4, 1.0 - frac, torch.sin((1.0 - frac) * theta) / sin)
        wb = torch.where(theta < 1e-4, frac, torch.sin(frac * theta) / sin)
        quat = torch.nn.functional.normalize(wa * qa + wb * qb, dim=-1)
        goal = torch.cat([pos, quat], dim=-1)
        if moved is None:
            moved = (b - a).abs().amax(dim=-1) > 1e-9
        last = k >= n
        rows8 = [torch.where(last.unsqueeze(1), r[ids], self._seed_rows(ids)[i]) for i, r in enumerate(self.seg_rows)]
        self._set_goals(ids, goal, self._start_q(ids, rows8, moved), moved)
        seg_t = torch.empty(m, device=dev).uniform_(*cfg.segment_time_range)
        self.time_left[ids] = torch.where(last, self.seg_hold[ids], seg_t)
        self.goal_best_error[ids] = float("inf")
        self.goal_reached[ids] = False
        self.hold_time[ids] = 0.0
        self.hold5[ids] = 0.0
        self.reached5[ids] = False

    def _seed_rows(self, ids: torch.Tensor) -> list[torch.Tensor]:
        q = self.seed_q[ids]
        return [torch.cat([q[:, 0:1], q[:, 1:8]], dim=1), torch.cat([q[:, 0:1], q[:, 8:15]], dim=1)]


@configclass
class SkillTargetsCommandCfg(ArmTargetsCommandCfg):
    """SkillTargetsCommand (the module doc). resampling_time_range is the paper goals' duration."""

    class_type: type = SkillTargetsCommand

    paper_prob: float = 0.4
    posture_prob: float = 0.15
    """Shares of the fresh arm goals (not the rest pose) that are the paper task's and named postures; the rest are
    pick-and-place tasks."""
    paper_world_prob: float = 0.3
    """Per arm, the share of paper goals world-fixed (module doc)."""
    long_hold_prob: float = 0.15
    long_hold_range: tuple[float, float] = (2.0, 45.0)
    """s, log-uniform: the duration of that share of paper goals and of task phases."""

    # -- postures
    postures_file: str = os.path.join(DATA_DIR, "skill_postures.yaml")
    posture_exclude: tuple[str, ...] = ()
    posture_weights: dict = {}
    """Name -> relative weight (1 for the others)."""
    prep_posture: str = "prep"
    staging_postures: tuple[str, str] = ("staging_left", "staging_right")
    posture_pos_noise: float = 0.02
    posture_rot_noise: float = math.radians(8.0)
    posture_time_range: tuple[float, float] = (2.0, 45.0)
    posture_tol_pos: float = 0.01
    posture_tol_rot: float = math.radians(5.0)
    """A posture is kept when solved within these (m, rad)."""

    # -- pick-and-place tasks (module doc)
    task_both_prob: float = 0.1
    """Share of the tasks both arms run (the skills move one arm: grasp to release name only the working arm)."""
    task_world_prob: float = 0.8
    task_pose_noise: bool = False
    skill_pool_size: int = 20_000
    skill_pool_batch: int = 4096
    skill_pool_file: str = "skill_sequence_pool.pt"
    # the GOLEM sim's goals (v2: 1911 goals from 19 runs, pelvis at 0.970 m, the stance frame 1 cm higher), p5-p95 of
    # the moving arm's pinch point: grasp x 0.26-0.48, y -0.19..0.37, world z 0.893-0.950 (table 0.85); lift +~5 cm;
    # pre-place world z 1.04-1.22; place x 0.29-0.48, world z 0.96-1.11; retreat x 0.20-0.40, world z 1.05-1.19. The
    # measured approach pitch (grasp frame, 49-82 deg for pre-grasp to release) sits inside task_pitch_deg, the roll
    # (-9..+4 deg) inside task_roll_deg
    task_table_height: tuple[float, float] = (0.82, 0.92)
    """m over the ground."""
    task_object_height: tuple[float, float] = (0.02, 0.06)
    """m: the grasp's pinch point over the table top."""
    task_pick_x: tuple[float, float] = (0.26, 0.50)
    task_pick_y: tuple[float, float] = (-0.19, 0.37)
    task_pitch_deg: tuple[float, float] = (45.0, 85.0)
    """deg: golem_skills' top_down grasp is 80 deg."""
    task_heading_deg: float = 30.0
    task_place_heading_deg: float = 60.0
    """deg: the grasp's and the place's approach turned about the vertical (v2 measured grasp-frame yaw, pelvis frame,
    p5..p95: grasp -23..+25, place -74..+47, release -56..+48, pre-place -35..+40)."""
    task_roll_deg: float = 15.0
    task_pre_grasp: tuple[float, float] = (0.05, 0.12)
    """m back along the approach from the grasp."""
    task_lift: tuple[float, float] = (0.03, 0.10)
    task_place_dist: tuple[float, float] = (0.05, 0.30)
    """m: the place's pinch point from the pick's, horizontally (clamped into the pick box)."""
    task_place_height: tuple[float, float] = (0.08, 0.24)
    """m over the table top (golem_skills drops from 10 cm)."""
    task_pre_place: tuple[float, float] = (0.03, 0.15)
    task_carry_rise: tuple[float, float] = (0.0, 0.10)
    task_retreat: tuple[float, float] = (0.05, 0.12)
    phase_time_ranges: tuple[tuple[float, float], ...] = (
        (1.0, 50.0), (0.7, 2.0), (0.7, 6.5), (0.7, 2.0), (0.7, 2.0), (0.7, 2.0), (0.5, 2.0), (0.7, 2.0))
    """s, log-uniform, per phase (PHASES): the hold at the phase's goal once its last segment is sent (the GOLEM sim:
    upper_ik settles a segment in a median 1.2 s, grasp and place held 0.7-1.3 s, grasp up to 6.5 s, staging and prep
    up to ~50 s)."""
    segment_max_dist: float = 0.10
    segment_max_angle: float = 0.35
    """m, rad: a phase's move is sent in segments of at most these (golem_skills' servo segments)."""
    segment_time_range: tuple[float, float] = (0.7, 2.0)
    """s: each segment but the last (the GOLEM sim settles one in a median 1.1-1.4 s)."""

    # -- world-fixed goals
    world_max_speed: float = 0.3
    """The velocity command's norm (vx, vy, wz) under which a world-flagged arm stays world-fixed."""
    world_max_drift: float = 0.15
    """m: the pinch point's distance from its drawn stance-frame place beyond which a world-fixed arm rides again."""

    # -- metrics
    settle_pos_tol: float = 0.015
    settle_rot_tol: float = 0.1
    """Settled (settle_share, near_goal_wrist_speed): both wrists within these (m, rad): lmg_deploy's GoalJudge."""


"""
Rewards.
"""


def _near_goal(env: ManagerBasedRLEnv, command_name: str, pos_tol: float, rot_tol: float) -> torch.Tensor:
    """(num_envs, arms): each arm on an arm goal (not the rest pose) within pos_tol (m) and rot_tol (rad)."""
    term = env.command_manager.get_term(command_name)
    pos_error, rot_error = term.errors()
    goal = (term.arm_mode & ~term.rest_goal).unsqueeze(1)
    return (pos_error < pos_tol) & (rot_error < rot_tol) & goal


def arm_settle_exp(env: ManagerBasedRLEnv, command_name: str, pos_std: float, rot_std: float) -> torch.Tensor:
    """Mean over the arms of exp(-(d / pos_std)^2 - (theta / rot_std)^2): the tight kernel on position and rotation
    together, paid on arm goals only."""
    term = env.command_manager.get_term(command_name)
    pos_error, rot_error = term.errors()
    k = torch.exp(-(pos_error / pos_std).square() - (rot_error / rot_std).square()).mean(dim=1)
    return k * (term.arm_mode & ~term.rest_goal).float()


def arm_near_goal_velocity_l2(env: ManagerBasedRLEnv, command_name: str, pos_tol: float, rot_tol: float,
                              ang_weight: float = 0.1) -> torch.Tensor:
    """Summed over the arms within pos_tol / rot_tol of their goal: the wrist's squared speed (m/s)^2 plus
    ang_weight x its squared angular speed (rad/s)^2, relative to its goal's frame: the world for a world-fixed
    arm, else the pelvis's linear and angular velocity removed (the goal rides on the stance frame)."""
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
    """The arms' raw action (the residual) rate, squared and summed, while both wrists are within pos_tol / rot_tol: the
    sampled actions, or the policy's mean (smoothness.py)."""
    rate = rate_l2(env, _action_term_slice(env, action_name))
    return rate * _near_goal(env, command_name, pos_tol, rot_tol).all(dim=1).float()


def torso_near_goal_velocity_l2(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg, pos_tol: float,
                                rot_tol: float) -> torch.Tensor:
    """asset_cfg's joints' squared velocity, summed, while any wrist is within pos_tol / rot_tol of its goal."""
    dq = joint_speed(env.scene[asset_cfg.name])[:, asset_cfg.joint_ids]
    return dq.square().sum(dim=1) * _near_goal(env, command_name, pos_tol, rot_tol).any(dim=1).float()


def joint_near_limit_sq(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, limit: float, margin: float) -> torch.Tensor:
    """Summed over asset_cfg's joints: ((|q| - (limit - margin)) / margin)^2, clamped to [0, 1] before squaring: 0
    up to margin (rad) inside the symmetric limit (rad), 1 at it."""
    q = lab_data(env.scene[asset_cfg.name]).joint_pos[:, asset_cfg.joint_ids].abs()
    return ((q - (limit - margin)) / margin).clamp(0.0, 1.0).square().sum(dim=1)


def stance_symmetry_l2(env: ManagerBasedRLEnv, left_cfg: SceneEntityCfg, right_cfg: SceneEntityCfg,
                       mirror: tuple[float, ...], roll_weight: float = 1.0,
                       command_name: str = "base_velocity") -> torch.Tensor:
    """While standing is commanded: sum of (q_left - mirror * q_right)^2 over the paired leg joints (mirror -1 for
    the roll and yaw joints, whose signs flip between the sides), plus roll_weight x the pelvis's roll^2 (rad, from
    the projected gravity)."""
    data = lab_data(env.scene[left_cfg.name])
    sign = torch.tensor(mirror, device=env.device)
    diff = data.joint_pos[:, left_cfg.joint_ids] - sign * data.joint_pos[:, right_cfg.joint_ids]
    g = data.projected_gravity_b
    roll = torch.atan2(g[:, 1], -g[:, 2])
    cost = diff.square().sum(dim=1) + roll_weight * roll.square()
    return cost * standing_command(env, env.command_manager.get_command(command_name)).float()


def arm_near_goal_residual_l2(env: ManagerBasedRLEnv, command_name: str, action_name: str, pos_tol: float,
                              rot_tol: float) -> torch.Tensor:
    """The arms' integrated residual (mdp.IKPostureArmAction, action units) squared and summed, while both wrists are
    within pos_tol / rot_tol: on the goal the base controller alone is more accurate (GOLEM's replay: 1-3 mm pinned
    at residual 0, 10-20 mm with it), so the residual should leak away there."""
    residual = env.action_manager.get_term(action_name)._residual
    return residual.square().sum(dim=1) * _near_goal(env, command_name, pos_tol, rot_tol).all(dim=1).float()


def stance_height_exp(env: ManagerBasedRLEnv, height: float, std: float, arm_command_name: str,
                      command_name: str = "base_velocity") -> torch.Tensor:
    """exp(-((h - height) / std)^2) on the pelvis's height h over the ground while standing is commanded and the arm
    goal needs no crouch (needs_legs): the stance the arm goals are drawn for, held while the arms move. 0 otherwise."""
    data = lab_data(env.scene["robot"])
    h = data.root_pos_w[:, 2] - ground_height(env)
    arm = env.command_manager.get_term(arm_command_name)
    free = ~(arm.needs_legs & arm.arm_mode)
    still = standing_command(env, env.command_manager.get_command(command_name))
    return torch.exp(-((h - height) / std).square()) * (free & still).float()


def walk_height_exp(env: ManagerBasedRLEnv, height: float, std: float, arm_command_name: str,
                    command_name: str = "base_velocity", ramped: bool = True) -> torch.Tensor:
    """stance_height_exp's complement: exp(-((h - height) / std)^2) on the pelvis's height h over the ground while a
    moving command is active and the arm goal needs no crouch (needs_legs; arm goals stay active while walking), so the
    gait holds the standing height instead of crouching (bag 0219: the pelvis 35 mm lower walking, MuJoCo 27 mm, knees
    0.77 -> 1.0 rad). 0 otherwise; ramped in after warm-start with env.action_accel_scale."""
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
    """exp(-(pitch / std)^2) on the pelvis's pitch (rad, from its projected gravity) while standing is commanded and
    the arm goal needs no crouch (needs_legs): stance_height_exp's gate. The deploy gate's prepose stance sat pitched
    4.5-11.7 deg; this holds the standing pelvis level in pitch. 0 otherwise."""
    data = lab_data(env.scene["robot"])
    g = data.projected_gravity_b
    pitch = torch.atan2(g[:, 0], -g[:, 2])
    arm = env.command_manager.get_term(arm_command_name)
    free = ~(arm.needs_legs & arm.arm_mode)
    still = standing_command(env, env.command_manager.get_command(command_name))
    return torch.exp(-(pitch / std).square()) * (free & still).float()


def arm_near_goal_residual_aged(env: ManagerBasedRLEnv, command_name: str, action_name: str, pos_tol: float,
                                rot_tol: float, ramp_s: float, max_scale: float) -> torch.Tensor:
    """arm_near_goal_residual_l2 times min(goal_age / ramp_s, max_scale): the residual near the goal charged more
    the longer the goal has been held (the arm command's goal_age, s since the command last changed). Early in a
    goal the residual may still close the approach; through a hold it should leak away, so the wrists stop drifting
    out of tolerance (the skill replay: holds 56% with the residual against 64% at residual 0)."""
    term = env.command_manager.get_term(command_name)
    scale = (term.goal_age / ramp_s).clamp(max=max_scale)
    return arm_near_goal_residual_l2(env, command_name, action_name, pos_tol, rot_tol) * scale


def arm_settle_early(env: ManagerBasedRLEnv, command_name: str, pos_tol: float, rot_tol: float,
                     tau: float) -> torch.Tensor:
    """exp(-age / tau) while both wrists are within pos_tol (m) / rot_tol (rad) of an arm goal (not the rest pose),
    age the s since the command last changed (the arm command's goal_age: a draw, a task phase, a segment); 0
    otherwise. Summed over a goal it pays tau x exp(-t_enter / tau): entering the tolerance sooner pays more, so the
    residual is paid to close the settle tail (the gravity offset the integral closes in ~2 s) faster."""
    term = env.command_manager.get_term(command_name)
    inside = _near_goal(env, command_name, pos_tol, rot_tol).all(dim=1)
    return torch.exp(-term.goal_age / tau) * inside.float()
