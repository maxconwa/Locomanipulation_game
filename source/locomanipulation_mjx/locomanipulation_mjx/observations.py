"""The observation groups ("legs", "arms", "critic") in main's order, from the config snapshot. A term is f(s, o, L,
**params): s the step's rewards.State, o the Readings that only the observations use. tests/test_observations.py runs
main's functions beside them."""
import dataclasses
from typing import Any

import jax
import jax.numpy as jp
import numpy as np

from .maths import axis_angle, quat_conj, quat_mul, quat_unique, relative
from .rewards import WRISTS, leg_phase

TERMS = {}


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class Readings:
    gyro: Any            # (N, 3) the IMU's, low-passed
    gravity: Any         # (N, 3) in the IMU's reported frame
    joint_pos: Any       # (N, J) as the encoders read them: rotors on the hip rolls, plus the offsets
    joint_vel: Any       # (N, J) as reported, low-passed where the drivers do
    goal: Any            # (N, 2, 7) the arm command, pelvis frame, w first
    true_goal: Any       # (N, 2, 7) the same against the true pelvis
    applied: dict        # action term -> the last action as applied, in action units
    share: dict          # agent -> (N,) its lambda
    odometry: Any = None  # (N, 3) short_moves.py: the way to the target as the robot could know it; target.py: (N, 8)


def term(f):
    TERMS[f.__name__] = f
    return f


def _xyzw(pos, quat):
    return jp.concatenate([pos, quat[..., 1:], quat[..., :1]], -1).reshape(pos.shape[0], -1)


def _wrists(s, L):
    i = L.b(WRISTS)
    return relative(s.root_pos[:, None], s.root_quat[:, None], s.body_pos[:, i], s.body_quat[:, i])


def _errors(s, L, goal):
    pos, quat = _wrists(s, L)
    rot = axis_angle(quat_mul(goal[..., 3:], quat_conj(quat)))
    return jp.concatenate([goal[..., :3] - pos, rot], -1).reshape(pos.shape[0], -1)


@term
def lowstate_gyro(s, o, L):
    return o.gyro


@term
def lowstate_projected_gravity(s, o, L):
    return o.gravity


@term
def generated_commands(s, o, L, command_name):
    return s.command


@term
def arm_targets_in_root_xyzw(s, o, L, command_name):
    return _xyzw(o.goal[..., :3], o.goal[..., 3:])


@term
def true_arm_targets_in_root_xyzw(s, o, L, command_name):
    return _xyzw(o.true_goal[..., :3], o.true_goal[..., 3:])


@term
def joint_pos_rel_measured(s, o, L, asset_cfg):
    i = L.j(asset_cfg["joint_names"])
    return o.joint_pos[:, i] - L.default_q[i]


@term
def joint_vel_rel_reported(s, o, L, asset_cfg):
    return o.joint_vel[:, L.j(asset_cfg["joint_names"])]


@term
def joint_pos_rel(s, o, L, asset_cfg):
    i = L.j(asset_cfg["joint_names"])
    return s.q[:, i] - L.default_q[i]


@term
def joint_vel_rel(s, o, L, asset_cfg):
    return s.dq[:, L.j(asset_cfg["joint_names"])]


@term
def gait_phase_sin(s, o, L, command_name="base_velocity"):
    return jp.sin(2.0 * jp.pi * leg_phase(s, L))


@term
def gait_phase_cos(s, o, L, command_name="base_velocity"):
    return jp.cos(2.0 * jp.pi * leg_phase(s, L))


@term
def applied_action(s, o, L, action_name):
    return o.applied[action_name]


@term
def reward_share_lambdas(s, o, L, command_name, agents):
    return jp.stack([o.share[a] for a in agents], 1)


@term
def body_pose_in_root_xyzw(s, o, L, asset_cfg):
    assert list(asset_cfg["body_names"]) == WRISTS
    pos, quat = _wrists(s, L)
    return _xyzw(pos, quat_unique(quat))


@term
def arm_target_error_in_root(s, o, L, command_name):
    return _errors(s, L, o.goal)


@term
def true_arm_target_error_in_root(s, o, L, command_name):
    return _errors(s, L, o.true_goal)


@term
def base_lin_vel(s, o, L):
    return s.root_vel_b


@term
def base_ang_vel(s, o, L):
    return s.root_omega_b


@term
def projected_gravity(s, o, L):
    return s.gravity_b


@term
def pelvis_height_above_ground(s, o, L):
    return (s.root_pos[:, 2] - s.ground)[:, None]


@term
def target_distance(s, o, L):
    return s.target_error


@term
def target_odometry(s, o, L):
    return o.odometry


@term
def target_way(s, o, L):
    return o.odometry


def _noise(cfg, key, x):
    name = cfg["func"].split(":")[-1]
    assert cfg["operation"] == "add", cfg
    if name == "uniform_noise":
        return x + jax.random.uniform(key, x.shape, x.dtype, cfg["n_min"], cfg["n_max"])
    if name == "speed_scaled_gaussian_noise":
        std = np.array(cfg["floor"]) + np.array(cfg["per_speed"]) * jp.abs(x)
        return x + std * jax.random.normal(key, x.shape, x.dtype)
    raise NotImplementedError(name)


class Group:
    """One observation group: its terms concatenated in the config's order, with their noise."""

    def __init__(self, cfg: dict, name: str, L):
        group, self.L = cfg["observations"][name], L
        self.corrupt = group["enable_corruption"]
        self.terms = {k: v for k, v in group.items() if isinstance(v, dict)}
        for k, v in self.terms.items():
            f = v["func"].split(":")[-1]
            if f not in TERMS or v["scale"] is not None or v["clip"] is not None or v["history_length"]:
                raise NotImplementedError(f"observations.{name}.{k}: {v}")

    def parts(self, s, o) -> dict:
        return {k: TERMS[v["func"].split(":")[-1]](s, o, self.L, **v["params"]) for k, v in self.terms.items()}

    def __call__(self, s, o, key=None):
        parts = self.parts(s, o)
        if self.corrupt and key is not None:
            for i, (k, v) in enumerate(self.terms.items()):
                if v["noise"]:
                    parts[k] = _noise(v["noise"], jax.random.fold_in(key, i), parts[k])
        return jp.concatenate(list(parts.values()), -1)
