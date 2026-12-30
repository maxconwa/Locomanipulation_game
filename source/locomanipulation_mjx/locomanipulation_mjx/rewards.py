"""The paper task's reward terms: each function has the name and parameters of main's (mdp/rewards.py, legs_rewards.py,
skill_goals.py and Isaac Lab's own), whose docstrings say what it pays. tests/test_rewards.py runs both.

A term is f(s, L, **params) -> (N,), or with memory f(s, L, m, **params) -> ((N,), m): m is a dict of (N, ...) arrays that
starts as the term's `memory` and returns to it at a reset. s is one step's State, L the Layout."""
import dataclasses
import re
from typing import Any

import jax
import jax.numpy as jp
import numpy as np

from . import config
from .maths import quat_apply_inverse, yaw_quat
from .shared import literal

STANCE_THRESHOLD = literal("mdp/legs_rewards", "STANCE_THRESHOLD")
TERMS, MEMORY = {}, {}


@dataclasses.dataclass(frozen=True)
class Layout:
    """What does not change over a run."""
    joints: list[str]
    bodies: list[str]
    actions: dict[str, list[str]]        # action term -> its joints, in the joint action's order
    pairs: list[tuple[str, str]]         # the self-contact link pairs, in State.pair_force's order
    kp: np.ndarray                       # nominal PD gains and torque limits (motors', not the drive's), per joint
    kd: np.ndarray
    effort: np.ndarray
    default_q: np.ndarray
    soft_limits: np.ndarray              # (J, 2)
    golem: dict[str, tuple]              # joint -> (q low, q high, dq max, tau max), GOLEM's e-stops
    target_limits: np.ndarray            # (legs' joints, 2): the legs' targets' bounds
    step_dt: float
    gait_period: float
    zero_cmd_eps: float

    def j(self, names):
        return match(names, self.joints)

    def b(self, names):
        return match(names, self.bodies)

    def action(self, term):
        start = 0
        for name, joints in self.actions.items():
            if name == term:
                return slice(start, start + len(joints))
            start += len(joints)
        raise KeyError(term)

    @property
    def window(self):
        return max(int(round(self.gait_period / self.step_dt)), 1)


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class State:
    """One policy step, batched over envs (N). J joints, B bodies in the Layout's order; w world frame, b pelvis frame."""
    q: Any
    dq: Any
    ddq: Any
    tau: Any                 # the motors' torques
    q_target: Any            # the targets at the motors
    root_pos: Any
    root_quat: Any
    root_vel_w: Any
    root_omega_w: Any
    root_vel_b: Any
    root_omega_b: Any
    gravity_b: Any
    body_pos: Any            # (N, B, 3)
    body_quat: Any
    body_vel: Any
    body_omega: Any
    foot_force: Any          # (N, substeps, 2, 3): left, right
    pair_force: Any          # (N, pairs): peak over the substeps
    ground: Any              # (N,)
    time: Any                # (N,) s since the episode's start
    command: Any             # (N, 3), low-passed
    lin_vel_std: Any
    ang_vel_std: Any
    pose_error: Any          # (dist, yaw, active)
    heading_error: Any       # (error, active)
    pos_error: Any           # (N, 2) the wrists' errors to their goals
    rot_error: Any
    arm_mode: Any
    rest_goal: Any
    needs_legs: Any
    just_reached: Any
    goal_age: Any
    world_fixed: Any         # (N, 2)
    action: Any              # (N, 27) as sampled, before the env's clip
    smooth_action: Any       # what the smoothness terms are charged on, this step's and the last's
    smooth_prev: Any
    beyond_bounds: Any       # (N, 12) what the legs' target bounds cut off
    legs_target: Any         # (N, 12) the legs' bounded targets
    residual: Any            # (N, 15) the arms' integrated residual
    accel_scale: Any         # the ramp after the warm start, 0 -> 1
    change: Any = 0.0        # short_moves.py: how far its rewards are in, 0 -> 1
    target_error: Any = None  # (N, 5) short_moves.py: velocity.VelocityCommand.target_error's


def match(names, among):
    """Indices of names (each a regex, as Isaac Lab matches them) in `among`, in the order asked for."""
    names = [names] if isinstance(names, str) else names
    out = [i for n in names for i, a in enumerate(among) if re.fullmatch(n, a)]
    if not out:
        raise ValueError(f"no match for {names}")
    return np.array(out)


def term(f=None, memory=None):
    if f is None:
        return lambda f: term(f, memory)
    TERMS[f.__name__], MEMORY[f.__name__] = f, memory
    return f


sq = jp.square


def standing(s, L):
    return jp.linalg.norm(s.command, axis=1) < L.zero_cmd_eps


def leg_phase(s, L):
    still = standing(s, L)
    phase = jp.where(still, 0.0, (s.time % L.gait_period) / L.gait_period)
    return jp.stack([phase, (phase + jp.where(still, 0.0, 0.5)) % 1.0], -1)


def feet_fz(s):
    return s.foot_force[..., 2].max(1)


def cycle_push(m, x):
    """A ring over the last gait cycle: the samples and how many are in; the mean over those in."""
    samples = jp.concatenate([x[:, None], m["samples"][:, :-1]], 1)
    count = jp.minimum(m["count"] + 1.0, samples.shape[1])
    return samples.sum(1) / count[:, None], {"samples": samples, "count": count}


def cycle_memory(dims):
    return lambda L, p: {"samples": np.zeros((L.window, dims(p))), "count": np.zeros(())}


# ---------------------------------------------------------------- Isaac Lab's own

@term
def is_alive(s, L):
    # its termination manager's: the caller sets it to 0 for the envs that have just fallen (below)
    return jp.ones(s.q.shape[0], s.q.dtype)


@term
def flat_orientation_l2(s, L):
    return sq(s.gravity_b[:, :2]).sum(1)


@term
def flat_orientation_bend_l2(s, L, pitch_scale):
    """Not main's. flat_orientation_l2, but the pelvis's pitch costs only pitch_scale of it while the robot stands and holds a hand goal that an
    upright pelvis at standing height can't reach. Roll, walking and every other goal cost what they did."""
    free = standing(s, L) & s.needs_legs & s.arm_mode
    return sq(s.gravity_b[:, 1]) + jp.where(free, pitch_scale, 1.0) * sq(s.gravity_b[:, 0])


@term
def lin_vel_z_l2(s, L):
    return sq(s.root_vel_b[:, 2])


@term
def ang_vel_xy_l2(s, L):
    return sq(s.root_omega_b[:, :2]).sum(1)


@term
def joint_torques_l2(s, L, asset_cfg):
    return sq(s.tau[:, L.j(asset_cfg["joint_names"])]).sum(1)


@term
def joint_vel_l2(s, L, asset_cfg):
    return sq(s.dq[:, L.j(asset_cfg["joint_names"])]).sum(1)


@term
def joint_acc_l2(s, L, asset_cfg):
    return sq(s.ddq[:, L.j(asset_cfg["joint_names"])]).sum(1)


@term
def joint_pos_limits(s, L, asset_cfg):
    i = L.j(asset_cfg["joint_names"])
    q, low, high = s.q[:, i], L.soft_limits[i, 0], L.soft_limits[i, 1]
    return (jp.maximum(low - q, 0.0) + jp.maximum(q - high, 0.0)).sum(1)


# ---------------------------------------------------------------- velocity, posture and the gait clock

def _track_memory(L, p):
    size = 2 if p["component"] == "lin_xy" else 1
    return {"samples": np.zeros((L.window, size * (2 if "still" in p or "cap" in p else 1))), "count": np.zeros(())}


@term(memory=_track_memory)
def track_velocity_cycle_exp(s, L, m, command_name, component, still=None):
    """still (short_moves.py; not main's): min_speed, floor. From that commanded speed on, what standing still would earn is
    taken off and the rest scaled so that the exact speed earns 1 as before, the divisor at least `floor`. There the command
    is its own mean over the cycle, as the speed is: with its value now an exact short move would not earn 1."""
    if component == "lin_xy":
        v, c, std = s.root_vel_b[:, :2], s.command[:, :2], s.lin_vel_std
    else:
        v, c, std = s.root_omega_b[:, 2:3], s.command[:, 2:3], s.ang_vel_std
    if still is None:
        mean, m = cycle_push(m, v)
        return jp.exp(-sq(c - mean).sum(1) / std**2), m
    both, m = cycle_push(m, jp.concatenate([v, c], 1))
    mean, asked = jp.split(both, 2, 1)
    old = jp.exp(-sq(c - mean).sum(1) / std**2)
    k, k0 = jp.exp(-sq(asked - mean).sum(1) / std**2), jp.exp(-sq(asked).sum(1) / std**2)
    new = jp.where(jp.linalg.norm(asked, axis=1) >= still["min_speed"], (k - k0) / jp.maximum(1.0 - k0, still["floor"]), old)
    return old + s.change * (new - old), m


@term(memory=_track_memory)
def track_error_linear(s, L, m, command_name, component, cap, earn=False, ramped=False):
    """Not main's. How far the gait cycle's mean velocity is off its mean command, up to cap (m/s or rad/s): track_velocity_cycle_exp's kernel is flat far from
    the command (a robot that turns at 30 % earns 5 % of it), this one pulls as hard there as near it, and a small steady error costs too.
    earn: cap minus the error, for a positive weight: the same pull, without pushing the body's reward under the floor at 0, where nothing is learnt.
    ramped: only after the warm start, in over the same steps as the other ramped terms. From step 0 it kept a run from learning to walk: standing earns part of it."""
    v, c = (s.root_vel_b[:, :2], s.command[:, :2]) if component == "lin_xy" else (s.root_omega_b[:, 2:3], s.command[:, 2:3])
    both, m = cycle_push(m, jp.concatenate([v, c], 1))
    mean, asked = jp.split(both, 2, 1)
    off = jp.minimum(jp.sqrt(sq(asked - mean).sum(1) + 1e-12), cap)
    out = cap - off if earn else off
    return out * s.accel_scale if ramped else out, m


@term
def pose_target_exp(s, L, command_name, pos_std, yaw_std):
    dist, yaw, active = s.pose_error
    return jp.exp(-sq(dist / pos_std) - sq(yaw / yaw_std)) * active


@term
def pose_target_linear(s, L, command_name, pos_cap, yaw_cap, yaw_scale, far=None):
    """far (short_moves.py; not main's): gain, pos_cap: the term's strength and reach once s.change is 1."""
    dist, yaw, active = s.pose_error
    out = jp.minimum(dist, pos_cap) + yaw_scale * jp.minimum(yaw, yaw_cap)
    if far is not None:
        out = out + s.change * (far["gain"] * (jp.minimum(dist, far["pos_cap"]) + yaw_scale * jp.minimum(yaw, yaw_cap)) - out)
    return out * active


@term
def path_place_linear(s, L, pos_cap, yaw_cap, yaw_scale, ramped=True):
    """Not main's. How near the pelvis is to where the command has led since it was given (velocity.py's target: the pose then, moved on by the command), for walks, turns
    and stands alike: pos_cap (m) minus the distance, plus yaw_scale times yaw_cap (rad) minus the angle, each cut at 0. A drift while turning, a way walked too short
    and a heading that slips all cost, from the first centimetre."""
    dist, yaw, _ = s.pose_error
    out = pos_cap - jp.minimum(dist, pos_cap) + yaw_scale * (yaw_cap - jp.minimum(yaw, yaw_cap))
    return out * s.accel_scale if ramped else out


@term
def stand_on_middle(s, L, asset_cfg, middle, free, cap):
    """Not main's. While standing: how far (m, beyond `free`, at most cap) the floor's force lies from `middle`, metres ahead of the ankles (the sole reaches from -.086 to
    .174). Read from the ankle pitch motors' torque over the load on the feet. Without it the policies that learnt to stand still stood on their heels, with
    5 to 7 cm left behind them where BEST has 12, and a shove backwards or 20 N on a hand made them step back."""
    load = jp.maximum(feet_fz(s).sum(1), 100.0)
    ahead = s.tau[:, L.j(asset_cfg["joint_names"])].sum(1) / load
    return jp.minimum(jp.maximum(jp.abs(ahead - middle) - free, 0.0), cap) * standing(s, L)


@term
def stand_level(s, L, free, cap):
    """Not main's. While standing: the pelvis's roll to either side, rad, beyond `free` and at most cap. The square cost on the orientation hardly pulls at 3 deg, and with
    the left-right loss off in the stand (sym_moving) a policy came to stand 3 deg to the left. This asks for a level pelvis, not for the same action left and right."""
    roll = jp.abs(jp.arcsin(jp.clip(s.gravity_b[:, 1], -1.0, 1.0)))
    return jp.minimum(jp.maximum(roll - free, 0.0), cap) * standing(s, L)


@term
def heading_hold_exp(s, L, command_name, std):
    error, active = s.heading_error
    return jp.exp(-sq(error / std)) * active


@term
def ang_vel_xy_standing_l2(s, L, command_name):
    return ang_vel_xy_l2(s, L) * standing(s, L)


def _no_crouch(s):
    return ~(s.needs_legs & s.arm_mode)


@term
def stance_height_exp(s, L, height, std, arm_command_name, command_name="base_velocity"):
    return jp.exp(-sq((s.root_pos[:, 2] - s.ground - height) / std)) * (_no_crouch(s) & standing(s, L))


@term
def walk_height_exp(s, L, height, std, arm_command_name, command_name="base_velocity", ramped=True):
    out = jp.exp(-sq((s.root_pos[:, 2] - s.ground - height) / std)) * (_no_crouch(s) & ~standing(s, L))
    return out * s.accel_scale if ramped else out


@term
def stance_pitch_exp(s, L, std, arm_command_name, command_name="base_velocity"):
    pitch = jp.arctan2(s.gravity_b[:, 0], -s.gravity_b[:, 2])
    return jp.exp(-sq(pitch / std)) * (_no_crouch(s) & standing(s, L))


@term
def stance_symmetry_l2(s, L, left_cfg, right_cfg, mirror, roll_weight=1.0, command_name="base_velocity"):
    diff = s.q[:, L.j(left_cfg["joint_names"])] - np.array(mirror) * s.q[:, L.j(right_cfg["joint_names"])]
    roll = jp.arctan2(s.gravity_b[:, 1], -s.gravity_b[:, 2])
    return (sq(diff).sum(1) + roll_weight * sq(roll)) * standing(s, L)


@term
def standing_torque_symmetry_l2(s, L, left_cfg, right_cfg, mirror, command_name="base_velocity"):
    left, right = L.j(left_cfg["joint_names"]), L.j(right_cfg["joint_names"])
    diff = (s.tau[:, left] - np.array(mirror) * s.tau[:, right]) / np.maximum(L.effort[left], 1.0)
    return sq(diff).sum(1) * standing(s, L)


@term
def joint_offset_band(s, L, asset_cfg, max_offset, scale=0.05, command_name=None, arm_command_name=None):
    i = L.j(asset_cfg["joint_names"])
    score = jp.exp(-jp.maximum(jp.abs(s.q[:, i] - L.default_q[i]) - max_offset, 0.0) / scale).mean(1)
    if arm_command_name is not None:
        score = jp.where(s.needs_legs & s.arm_mode, 1.0, score)
    return score * standing(s, L) if command_name is not None else score


# ---------------------------------------------------------------- feet and knees

def _pair_offset(s, L, asset_cfg):
    a, b = L.b(asset_cfg["body_names"])
    return quat_apply_inverse(yaw_quat(s.root_quat), s.body_pos[:, a] - s.body_pos[:, b])


@term
def body_pair_offset_band(s, L, asset_cfg, axis, min_dist=0.0, max_dist=0.05, command_name=None):
    dist = jp.abs(_pair_offset(s, L, asset_cfg)[:, axis])
    score = jp.exp(-100.0 * (jp.maximum(min_dist - dist, 0.0) + jp.maximum(dist - max_dist, 0.0)))
    return score * standing(s, L) if command_name is not None else score


@term
def contact_matches_phase(s, L, sensor_cfg, command_name="base_velocity"):
    return ((feet_fz(s) > 1.0) == (leg_phase(s, L) < STANCE_THRESHOLD)).sum(1).astype(s.q.dtype)


@term
def feet_contact_forces(s, L, sensor_cfg, max_force=700.0, window=3, max_force_warm_start=None):
    force = jp.linalg.norm(s.foot_force, axis=-1)
    if window > 1:
        n = force.shape[1] - window + 1
        force = jp.stack([force[:, i:i + window].mean(1) for i in range(n)], 1)
    limit = max_force
    if max_force_warm_start is not None:
        limit = max_force_warm_start + jp.clip(s.accel_scale, 0.0, 1.0) * (max_force - max_force_warm_start)
    return jp.maximum(force.max(1) - limit, 0.0).sum(1)


@term
def feet_load_balance_band(s, L, sensor_cfg, max_imbalance=0.1, command_name="base_velocity"):
    fz = jp.maximum(s.foot_force[..., 2], 0.0).mean(1)
    share = fz[:, 0] / jp.maximum(fz.sum(1), 1.0)
    return jp.exp(-20.0 * jp.maximum(jp.abs(share - 0.5) - max_imbalance, 0.0)) * standing(s, L)


@term(memory=lambda L, p: {"contact": np.ones(2, bool), "vz": np.zeros(2)})
def feet_impact_vel_l2(s, L, m, asset_cfg, sensor_cfg, max_speed=0.20, contact_threshold=10.0, ramped=True):
    contact, vz = feet_fz(s) > contact_threshold, s.body_vel[:, L.b(asset_cfg["body_names"]), 2]
    excess = jp.maximum(-jp.minimum(m["vz"], vz) - max_speed, 0.0)
    out = (sq(excess) * (contact & ~m["contact"])).sum(1)
    return out * s.accel_scale if ramped else out, {"contact": contact, "vz": vz}


def _sole_pitch(s, L, asset_cfg):
    w, x, y, z = jp.moveaxis(s.body_quat[:, L.b(asset_cfg["body_names"])], -1, 0)
    return -jp.arcsin(jp.clip(2.0 * (x * z - w * y), -1.0, 1.0))


@term(memory=lambda L, p: {"contact": np.ones(2, bool), "pitch": np.zeros(2)})
def feet_touchdown_pitch_exp(s, L, m, asset_cfg, sensor_cfg, command_name="base_velocity", landing_pitch_rad=-0.14,
                             std=0.10, min_fwd_speed=0.10, contact_threshold=10.0, ramped=True):
    contact = feet_fz(s) > contact_threshold
    score = jp.exp(-sq((m["pitch"] - landing_pitch_rad) / std)) * (contact & ~m["contact"])
    out = score.sum(1) * ((s.command[:, 0] >= min_fwd_speed) & ~standing(s, L))
    return out * s.accel_scale if ramped else out, {"contact": contact, "pitch": _sole_pitch(s, L, asset_cfg)}


@term
def feet_heel_toe_pitch_exp(s, L, asset_cfg, command_name="base_velocity", landing_pitch_rad=-0.175, std=0.15,
                            min_fwd_speed=0.10, rest_height=0.045, min_lift_z=0.015, ramped=True):
    airborne = s.body_pos[:, L.b(asset_cfg["body_names"]), 2] > rest_height + min_lift_z
    target = jp.where(s.command[:, :1] >= min_fwd_speed, landing_pitch_rad, 0.0)
    score = ((leg_phase(s, L) >= 0.72) & airborne) * jp.exp(-sq((_sole_pitch(s, L, asset_cfg) - target) / std))
    out = score.sum(1) * ~standing(s, L)
    return out * s.accel_scale if ramped else out


@term
def feet_swing_height_tracking_exp(s, L, asset_cfg, rest_height, lift_height, command_name="base_velocity",
                                   above_ground=False, std=0.03, soft_landing_ramp=True):
    z = s.body_pos[:, L.b(asset_cfg["body_names"]), 2]
    if above_ground:
        z = z - s.ground[:, None]
    phase = leg_phase(s, L)
    lift = jp.sin(jp.pi * jp.clip((phase - STANCE_THRESHOLD) / (1.0 - STANCE_THRESHOLD), 0.0, 1.0))
    ramp = s.accel_scale if soft_landing_ramp else 1.0
    lift = (1.0 - ramp) * lift + ramp * sq(lift)
    kernel = jp.nan_to_num(jp.exp(-sq(z - rest_height - lift_height * lift) / std**2), nan=0.0)
    return (lift * kernel * (phase >= STANCE_THRESHOLD)).sum(1)


@term(memory=cycle_memory(lambda p: 1))
def feet_pass_cycle(s, L, m, asset_cfg, command_name, target=0.05, min_speed=0.15):
    _, m = cycle_push(m, _pair_offset(s, L, asset_cfg)[:, 0:1])
    dx = m["samples"][:, :, 0]
    lead = jp.minimum(dx.max(1), (-dx).max(1))
    return jp.clip(lead / target, 0.0, 1.0) * (jp.abs(s.command[:, 0]) >= min_speed), m


@term
def knee_valgus(s, L, asset_cfg, margin=0.0):
    rel = quat_apply_inverse(yaw_quat(s.root_quat)[:, None], s.body_pos[:, L.b(asset_cfg["body_names"])] - s.root_pos[:, None])
    hip, knee, ankle = (rel.reshape(-1, 2, 3, 3)[:, :, i] for i in range(3))
    along = (knee[..., 2] - hip[..., 2]) / jp.minimum(ankle[..., 2] - hip[..., 2], -0.05)
    medial = (hip[..., 1] + along * (ankle[..., 1] - hip[..., 1]) - knee[..., 1]) * np.array([1.0, -1.0])
    return jp.maximum(medial - margin, 0.0).sum(1)


# ---------------------------------------------------------------- joints, limits and actions

@term
def joint_power_l1(s, L, asset_cfg):
    i = L.j(asset_cfg["joint_names"])
    return jp.abs(s.tau[:, i] * s.dq[:, i]).sum(1)


@term
def standing_joint_vel_l2(s, L, asset_cfg, command_name="base_velocity"):
    return joint_vel_l2(s, L, asset_cfg) * standing(s, L)


@term
def joint_near_limit_sq(s, L, asset_cfg, limit, margin):
    q = jp.abs(s.q[:, L.j(asset_cfg["joint_names"])])
    return sq(jp.clip((q - (limit - margin)) / margin, 0.0, 1.0)).sum(1)


@term
def golem_limits(s, L, asset_cfg, quantity, margin=0.0, joint_margins=None, command_name=None):
    i = L.j(asset_cfg["joint_names"])
    names = [L.joints[k] for k in i]
    low, high, dq_max, tau_max = np.array([L.golem[n] for n in names]).T
    if quantity == "position":
        g = np.array([next((v for p, v in (joint_margins or {}).items() if re.fullmatch(p, n)), margin) for n in names])
        out = (jp.maximum(low + g - s.q[:, i], 0.0) + jp.maximum(s.q[:, i] - (high - g), 0.0)).sum(1)
        return out * standing(s, L) if command_name is not None else out
    if quantity.startswith("velocity"):
        ratio = jp.abs(s.dq[:, i]) / dq_max
    else:
        ratio = jp.abs(L.kp[i] * (s.q_target[:, i] - s.q[:, i]) - L.kd[i] * s.dq[:, i]) / tau_max
    return sq(ratio).sum(1) if quantity.endswith("_l2") else jp.maximum(ratio - margin, 0.0).sum(1)


def _rate(s, i):
    return sq(s.smooth_action[:, i] - s.smooth_prev[:, i]).sum(1)


@term
def action_term_rate_l2(s, L, action_name):
    return _rate(s, L.action(action_name))


@term
def standing_action_rate_l2(s, L, action_name="joint_pos", command_name="base_velocity"):
    return _rate(s, L.action(action_name)) * standing(s, L)


@term
def ankle_action_rate_l2(s, L, asset_cfg, action_name="joint_pos"):
    return _rate(s, match(asset_cfg["joint_names"], L.actions[action_name]))


@term(memory=lambda L, p: {"prev": np.zeros(len(L.actions[p["action_name"]])),
                           "prev2": np.zeros(len(L.actions[p["action_name"]])), "seen": np.zeros((), np.int32)})
def action_term_accel_l2(s, L, m, action_name):
    a = s.smooth_action[:, L.action(action_name)]
    out = jp.where(m["seen"] >= 2, sq(a - 2.0 * m["prev"] + m["prev2"]).sum(1), 0.0) * s.accel_scale
    return out, {"prev": a, "prev2": m["prev"], "seen": jp.minimum(m["seen"] + 1, 2)}


@term
def action_beyond_clip(s, L, agent, action_name, clip):
    excess = jp.maximum(jp.abs(s.action[:, L.action(action_name)]) - clip, 0.0).sum(1)
    return excess + s.beyond_bounds.sum(1)


@term
def target_near_bounds(s, L, action_name, margin, joint_weights=None):
    room = jp.minimum(s.legs_target - L.target_limits[:, 0], L.target_limits[:, 1] - s.legs_target)
    w = np.array([next((v for p, v in (joint_weights or {}).items() if re.fullmatch(p, n)), 1.0)
                  for n in L.actions[action_name]])
    return (sq(jp.clip((margin - room) / margin, 0.0, 1.0)) * w).sum(1)


@term
def self_contacts_involving(s, L, sensor_names, sensor_link_names, filter_link_names, own_links, threshold=0.1):
    own = set(own_links)
    mask = np.array([a in own or b in own for a, b in L.pairs])
    return ((s.pair_force > threshold) & mask).sum(1).astype(s.q.dtype)


# ---------------------------------------------------------------- the arms

@term
def arm_target_pos_exp(s, L, command_name, arm, std):
    return jp.exp(-sq(s.pos_error[:, arm]) / std**2)


@term
def arm_target_quat_exp(s, L, command_name, arm, std):
    return jp.exp(-sq(s.rot_error[:, arm]) / std**2)


@term
def arm_target_pos_capped(s, L, command_name, arm, cap):
    return jp.minimum(s.pos_error[:, arm], cap)


@term
def arm_goal_reached(s, L, command_name):
    return s.just_reached.astype(s.q.dtype)


WRISTS = ["left_wrist_yaw_link", "right_wrist_yaw_link"]  # the arm command's bodies; checked in the tests


@term
def arm_hold_still(s, L, command_name, tolerance, scale, pos_tol, rot_tol):
    on = ((s.pos_error < pos_tol) & (s.rot_error < rot_tol)).all(1) & s.arm_mode
    speed = jp.linalg.norm(s.body_vel[:, L.b(WRISTS)], axis=-1).max(1)
    return jp.exp(-jp.maximum(speed * L.step_dt - tolerance, 0.0) / scale) * on


@term(memory=lambda L, p: {"prev": np.zeros(len(p["asset_cfg"]["joint_names"])), "fresh": np.ones((), bool)})
def arm_joint_target_rate_l2(s, L, m, asset_cfg, arm_command_name):
    target = s.q_target[:, L.j(asset_cfg["joint_names"])]
    rate = jp.where(m["fresh"], 0.0, sq(target - m["prev"]).sum(1))
    return rate * s.arm_mode, {"prev": target, "fresh": jp.zeros_like(m["fresh"])}


def _near(s, pos_tol, rot_tol):
    return (s.pos_error < pos_tol) & (s.rot_error < rot_tol) & (s.arm_mode & ~s.rest_goal)[:, None]


@term
def arm_settle_exp(s, L, command_name, pos_std, rot_std):
    return jp.exp(-sq(s.pos_error / pos_std) - sq(s.rot_error / rot_std)).mean(1) * (s.arm_mode & ~s.rest_goal)


@term
def arm_settle_early(s, L, command_name, pos_tol, rot_tol, tau):
    return jp.exp(-s.goal_age / tau) * _near(s, pos_tol, rot_tol).all(1)


@term
def arm_near_goal_velocity_l2(s, L, command_name, pos_tol, rot_tol, ang_weight=0.1):
    i, fixed = L.b(WRISTS), s.world_fixed[..., None]
    v = s.body_vel[:, i] - jp.where(fixed, 0.0, s.root_vel_w[:, None])
    w = s.body_omega[:, i] - jp.where(fixed, 0.0, s.root_omega_w[:, None])
    return ((sq(v).sum(-1) + ang_weight * sq(w).sum(-1)) * _near(s, pos_tol, rot_tol)).sum(1)


@term
def low_goal_reach_linear(s, L, cap):
    """Not main's. For the legs: how much nearer than cap (m) the two hands are to a goal that an upright pelvis at standing height can't reach, while the robot
    stands. Every centimetre pays the same, where the arms' own kernels pay almost nothing 15 cm away, so that lowering or tilting the pelvis pays from the first bit."""
    free = standing(s, L) & s.needs_legs & s.arm_mode & ~s.rest_goal
    return (cap - jp.minimum(s.pos_error, cap)).sum(1) * free


@term(memory=lambda L, p: {"prev": np.zeros((2, 3)), "fresh": np.ones((), bool)})
def hand_shock_l2(s, L, m, scale, cap, settle_s, ramped=True):
    """Not main's. How hard the hands are shaken: each wrist's squared acceleration in the world over scale (m/s^2), at most cap, from settle_s after a new goal.
    For the legs: with the learned arm correction off, as deployed, nothing the arms' policy does reaches the hands."""
    v = s.body_vel[:, L.b(WRISTS)]
    a = (v - m["prev"]) / L.step_dt
    cost = jp.minimum(sq(a).sum(-1) / scale**2, cap).sum(1) * (~m["fresh"] & (s.goal_age >= settle_s))
    return cost * s.accel_scale if ramped else cost, {"prev": v, "fresh": jp.zeros_like(m["fresh"])}


@term
def arm_near_goal_action_rate_l2(s, L, command_name, action_name, pos_tol, rot_tol):
    return _rate(s, L.action(action_name)) * _near(s, pos_tol, rot_tol).all(1)


@term
def torso_near_goal_velocity_l2(s, L, command_name, asset_cfg, pos_tol, rot_tol):
    return joint_vel_l2(s, L, asset_cfg) * _near(s, pos_tol, rot_tol).any(1)


@term
def arm_near_goal_residual_l2(s, L, command_name, action_name, pos_tol, rot_tol):
    return sq(s.residual).sum(1) * _near(s, pos_tol, rot_tol).all(1)


@term
def arm_near_goal_residual_aged(s, L, command_name, action_name, pos_tol, rot_tol, ramp_s, max_scale):
    return arm_near_goal_residual_l2(s, L, command_name, action_name, pos_tol, rot_tol) * jp.minimum(
        s.goal_age / ramp_s, max_scale)


# ---------------------------------------------------------------- one body's rewards

class Rewards:
    """One body's active terms ("legs" or "arms") from the config, as Isaac Lab's RewardManager runs them."""

    def __init__(self, cfg: dict, body: str, L: Layout):
        self.L, self.names, self.weights, self._terms = L, [], [], []
        for name, t in config.terms(cfg["rewards"][body]).items():
            f = t["func"].split(":")[-1]
            if f not in TERMS:
                raise NotImplementedError(f"rewards.{body}.{name}: {f} is not ported")
            self.names.append(name)
            self.weights.append(t["weight"])
            self._terms.append((f, t["params"]))
        self.weights = np.array(self.weights)

    def init(self, n: int) -> dict:
        out = {}
        for name, (f, p) in zip(self.names, self._terms):
            if MEMORY[f]:
                out[name] = {k: jp.broadcast_to(jp.asarray(v), (n, *np.shape(v))) for k, v in MEMORY[f](self.L, p).items()}
        return out

    def reset(self, memory: dict, done) -> dict:
        return jax.tree.map(lambda new, old: jp.where(done.reshape((-1,) + (1,) * (old.ndim - 1)), new, old),
                            self.init(done.shape[0]), memory)

    def __call__(self, s: State, memory: dict, terminated):
        """-> the terms' values times their weights (N, terms), before dt, and the new memory."""
        values, out = [], {}
        for name, (f, p) in zip(self.names, self._terms):
            if name in memory:
                v, out[name] = TERMS[f](s, self.L, memory[name], **p)
            else:
                v = TERMS[f](s, self.L, **p)
                if f == "is_alive":
                    v = v * ~terminated
            values.append(v)
        return jp.stack(values, 1) * self.weights, out
