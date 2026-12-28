"""The real H1-2's hip-roll series elasticity, as GOLEM's RoboCasa sim models it (golem_robocasa/h12_drive.py).

On the robot a hip roll follows a 20 Hz target about 0.10-0.13 at about -90 deg, where a rigid joint under the same PD
follows it 5-20x less: the gearbox between the motor and the link is a spring. The model, per hip roll:

    J th'' = tau_pd - k (th - q) - c (th' - q'),    tau_pd = clip(kp (q_cmd - th) + kd (dq_cmd - th') + tau, effort)

a rotor th of inertia J on which the motor's PD acts, coupled to the link q by a gear spring k and damper c; the link
gets the spring torque, and the encoder (the policy's joint_pos and joint_vel, /lowstate) reads the rotor. The rotor
is integrated in SUBSTEPS steps per physics step with the link held, as the GOLEM sim and the evals' MuJoCo drive do.
GOLEM's fit: J 0.08 kg m^2, k 2000 N m/rad, c 10 N m s/rad. The command delay and the drivers' velocity low-pass are
the env's own (action_delay_range, joint_vel_lowpass_hz) and are not repeated here.

LocoManipMarlEnvCfg.hip_roll_drive (a HipRollDriveCfg; off by default, rigid hip rolls), when enabled, moves the hip
rolls from the legs' actuator group into their own SeriesElasticActuatorCfg group (with_hip_roll_drive), which draws
each env's k and c, or a rigid joint, at startup.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import MISSING

import torch

from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions

from locomanipulation_game.lab import motors

from locomanipulation_game.assets.h1_2 import LOWER_JOINT_NAMES
from locomanipulation_game.lab.view import data as lab_data

HIP_ROLL_JOINTS = ["left_hip_roll_joint", "right_hip_roll_joint"]
HIP_ROLL_GROUP = "hip_roll"
"""The actuator group's name in the robot's actuators."""
SUBSTEPS = 10
SUBSTEP_DT = 0.0002  # s: the rotor's integration step (10 per 2 ms physics step)


def rotor_substeps(physics_dt: float) -> int:
    """Rotor steps per physics step: SUBSTEPS at 500 Hz, more at a coarser physics step, so the stiff gear spring is
    always integrated at about SUBSTEP_DT."""
    return max(SUBSTEPS, int(round(physics_dt / SUBSTEP_DT)))
"""Rotor integration steps per physics step (the spring never enters PhysX's integrator)."""
SPRING_EFFORT_LIMIT_SIM = 1.0e4
"""N m: PhysX's clamp on the hip rolls' applied torque, wide so the spring torque reaches the link unclamped; the
motor's own limit (effort_limit) clips the rotor's PD."""


@torch.jit.script
def _integrate_rotors(
    th: torch.Tensor,
    thd: torch.Tensor,
    q_cmd: torch.Tensor,
    dq_cmd: torch.Tensor,
    tau_ff: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    stiffness: torch.Tensor,
    damping: torch.Tensor,
    limit: torch.Tensor,
    spring_k: torch.Tensor,
    spring_c: torch.Tensor,
    inv_rotor_inertia: torch.Tensor,
    rigid: torch.Tensor,
    h: float,
    substeps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused semi-implicit Euler rotor integration over `substeps` steps; returns (th, thd, effort_pd, effort_out)."""
    spring = torch.zeros_like(joint_pos)
    pd = torch.zeros_like(joint_pos)
    for _ in range(substeps):
        pd = torch.clamp(stiffness * (q_cmd - th) + damping * (dq_cmd - thd) + tau_ff, -limit, limit)
        s = spring_k * (th - joint_pos) + spring_c * (thd - joint_vel)
        thd = thd + (h * (pd - s)) * inv_rotor_inertia
        th = th + h * thd
        spring = spring + s
    spring = spring / float(substeps)
    rigid_col = rigid.unsqueeze(1)
    link_pd = torch.clamp(stiffness * (q_cmd - joint_pos) + damping * (dq_cmd - joint_vel) + tau_ff, -limit, limit)
    th_out = torch.where(rigid_col, joint_pos, th)
    thd_out = torch.where(rigid_col, joint_vel, thd)
    eff_pd = torch.where(rigid_col, link_pd, pd)
    eff_out = torch.where(rigid_col, link_pd, spring)
    return th_out, thd_out, eff_pd, eff_out


class SeriesElasticActuator(IdealPDActuator):
    """The motor's PD on a rotor coupled to the link by a spring and damper; the link gets the spring torque.

    Per env and joint the gear stiffness and damping are drawn at construction from the cfg's ranges, and with the
    cfg's rigid_prob an env's joints are rigid: the PD on the link, as IdealPDActuator. computed_effort and
    applied_effort (data.applied_torque) are the PD's torque, what the robot reports as tau_est; the torque written to
    the sim is the spring's. A subclass of IdealPDActuator, so mdp.randomize_actuator_scales scales its kp, kd and
    effort limit."""

    cfg: SeriesElasticActuatorCfg

    def __init__(self, cfg: SeriesElasticActuatorCfg, *args, **kwargs):
        """Draw each env's spring, damper and rigid flag; the rotors are placed at the first compute or place()."""
        super().__init__(cfg, *args, **kwargs)
        shape, dev = (self._num_envs, self.num_joints), self._device
        u = lambda low, high: low + (high - low) * torch.rand(shape, device=dev)  # noqa: E731
        self.spring_k = u(*cfg.stiffness_range)    # N m/rad
        self.spring_c = u(*cfg.damping_range)      # N m s/rad
        if cfg.rotor_inertia_range is not None:
            self.rotor_inertia = u(*cfg.rotor_inertia_range)  # kg m^2 per env and joint
            self._inv_rotor_inertia = 1.0 / self.rotor_inertia
            j_desc = f"U{tuple(cfg.rotor_inertia_range)}"
        else:
            self.rotor_inertia = float(cfg.rotor_inertia)     # kg m^2
            self._inv_rotor_inertia = torch.full(shape, 1.0 / self.rotor_inertia, device=dev)
            j_desc = f"{self.rotor_inertia:g}"
        self.rigid = torch.rand(self._num_envs, device=dev) < cfg.rigid_prob
        # N m: the motor's limit as configured, before any per-env strength draw (mdp.randomize_actuator_scales); the
        # sim's own (effort_limit_sim, data.joint_effort_limits) is widened for the spring (motor_effort_limits)
        self.nominal_effort_limit = motors.limit(self).clone()
        self.rotor_pos = torch.zeros(shape, device=dev)   # rad
        self.rotor_vel = torch.zeros(shape, device=dev)   # rad/s
        self.placed = torch.zeros(self._num_envs, dtype=torch.bool, device=dev)
        n_rigid = int(self.rigid.sum())
        print(f"[INFO] Hip-roll series drive: J {j_desc}, k U{tuple(cfg.stiffness_range)}, "
              f"c U{tuple(cfg.damping_range)}, {rotor_substeps(cfg.physics_dt)} rotor steps per {cfg.physics_dt:g} s; "
              f"{n_rigid}/{self._num_envs} envs rigid")

    def reset(self, env_ids: Sequence[int] | None = None, env_mask=None):
        """Unplace the rotors of env_ids (None: all): place() (the env's reset) or the next compute puts them on their links."""
        if env_mask is not None:
            raise NotImplementedError("hip_roll_drive: Isaac Lab 3.x's masked reset")
        self.placed[slice(None) if env_ids is None else env_ids] = False

    def redraw_rigid(self, env_ids, prob: float):
        """Draw env_ids' rigid flags again, each rigid with prob (HipRollDriveCfg.warm_start_rigid, at an env's
        reset): their rotors are unplaced, so place() or the next compute puts them on their links, the springs
        unloaded, whichever way the flag went."""
        from .mdp.warm_start_ramp import redraw_rigid  # here: mdp's package imports this module

        redraw_rigid(self.rigid, env_ids, prob)
        self.placed[env_ids] = False

    def place(self, env_ids, joint_pos: torch.Tensor, joint_vel: torch.Tensor):
        """Put the rotors of env_ids on their links (joint_pos, joint_vel: those envs' rows of this group's joints),
        the springs unloaded."""
        self.rotor_pos[env_ids] = joint_pos
        self.rotor_vel[env_ids] = joint_vel
        self.placed[env_ids] = True

    def reported(self, joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """What the encoders read of this group's joints (num_envs, joints): the rotors where placed and not rigid,
        the links otherwise."""
        rotor = (self.placed & ~self.rigid).unsqueeze(1)
        return torch.where(rotor, self.rotor_pos, joint_pos), torch.where(rotor, self.rotor_vel, joint_vel)

    def compute(self, control_action: ArticulationActions, joint_pos: torch.Tensor,
                joint_vel: torch.Tensor) -> ArticulationActions:
        """Advance the rotors one physics step with the links held at (joint_pos, joint_vel); return the mean spring
        torque as the joint effort (the PD on the link in rigid envs)."""
        unplaced = ~self.placed
        if unplaced.any():
            self.place(unplaced, joint_pos[unplaced], joint_vel[unplaced])
        q_cmd, dq_cmd = control_action.joint_positions, control_action.joint_velocities
        tau_ff = control_action.joint_efforts
        n = rotor_substeps(self.cfg.physics_dt)
        h = self.cfg.physics_dt / n
        self.rotor_pos, self.rotor_vel, self.computed_effort, eff_out = _integrate_rotors(
            self.rotor_pos, self.rotor_vel, q_cmd, dq_cmd, tau_ff, joint_pos, joint_vel,
            self.stiffness, self.damping, motors.limit(self), self.spring_k, self.spring_c,
            self._inv_rotor_inertia, self.rigid, h, n,
        )
        self.applied_effort = self.computed_effort
        control_action.joint_efforts = eff_out
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class SeriesElasticActuatorCfg(IdealPDActuatorCfg):
    """SeriesElasticActuator's cfg: IdealPDActuatorCfg's motor (its effort_limit clips the rotor's PD) plus the
    rotor and gear."""

    class_type: type = SeriesElasticActuator

    rotor_inertia: float = MISSING
    """kg m^2: nominal rotor inertia (used when rotor_inertia_range is None)."""
    rotor_inertia_range: tuple[float, float] | None = None
    """kg m^2: per env and joint rotor inertia draw U(lo, hi); None uses rotor_inertia."""
    stiffness_range: tuple[float, float] = MISSING
    """N m/rad: the gear spring, drawn per env and joint at startup."""
    damping_range: tuple[float, float] = MISSING
    """N m s/rad: the gear damper, drawn per env and joint at startup."""
    rigid_prob: float = 0.0
    """Each env's chance of rigid joints (the PD on the link), drawn at startup."""
    physics_dt: float = MISSING
    """s: the physics step the rotors advance by at each compute (the env cfg's sim.dt)."""


@configclass
class HipRollDriveCfg:
    """LocoManipMarlEnvCfg.hip_roll_drive: the hip rolls' series elasticity. Defaults bracket both GOLEM's
    walking fit (J 0.08, k 2000, c 10) and the 2026-12-16 hung chirp/step rotor inertia (J ~ 0.131), with 20%
    of envs rigid so the policy holds up on either."""

    enabled: bool = False
    """On: the hip rolls series-elastic. Off: rigid, the legs' actuator group unchanged."""

    rotor_inertia: float = 0.08
    """kg m^2 (fallback when rotor_inertia_range is None)."""
    rotor_inertia_range: tuple[float, float] | None = (0.07, 0.14)
    """kg m^2, per env and joint (brackets 0.08 walking fit through 0.131 hung chirp fit)."""
    stiffness_range: tuple[float, float] = (1200.0, 2600.0)
    """N m/rad, per env and joint."""
    damping_range: tuple[float, float] = (5.0, 20.0)
    """N m s/rad, per env and joint."""
    rigid_prob: float = 0.2
    """Each env's chance of rigid hip rolls."""
    warm_start_rigid: bool = False
    """Training: every env rigid through the warm start, then the rigid share ramps down to rigid_prob with the arm
    goals' goal_ramp after the gate (mdp.warm_start_ramp.drive_rigid_prob); each env's flag is drawn again at its
    reset from the share then, its rotors put back on the links. The legs learn to stand and walk on rigid hip rolls
    first, as every run that left the warm start by ~45k did, and meet the spring once they do. Off: the startup draw
    at rigid_prob for good. Logged: Curriculum/hip_roll_rigid_prob, Curriculum/hip_roll_rigid_share."""


def _for_joints(value, joints: list[str]):
    """An actuator parameter (a number, None or a {name pattern: value} dict) narrowed to joints: a dict becomes
    {joint: the value of the first pattern it matches}, since Isaac Lab refuses a pattern that matches none."""
    if not isinstance(value, dict):
        return value
    out = {}
    for joint in joints:
        hits = [v for pattern, v in value.items() if re.fullmatch(pattern, joint)]
        if not hits:
            raise ValueError(f"hip_roll_drive: no entry of {value} matches {joint}")
        out[joint] = hits[0]
    return out


def with_hip_roll_drive(actuators: dict, drive: HipRollDriveCfg, physics_dt: float, legs_group: str = "legs") -> dict:
    """A copy of actuators with the hip rolls moved from legs_group (an IdealPDActuatorCfg naming its joints) into
    their own SeriesElasticActuatorCfg group, HIP_ROLL_GROUP, with legs_group's gains, limits and armature. A copy
    that already has the group gets its drive and physics_dt rewritten."""
    actuators = dict(actuators)
    if HIP_ROLL_GROUP in actuators:
        actuators[HIP_ROLL_GROUP] = actuators[HIP_ROLL_GROUP].replace(
            rotor_inertia=drive.rotor_inertia,
            rotor_inertia_range=(None if drive.rotor_inertia_range is None else tuple(drive.rotor_inertia_range)),
            stiffness_range=tuple(drive.stiffness_range),
            damping_range=tuple(drive.damping_range), rigid_prob=drive.rigid_prob, physics_dt=physics_dt)
        return actuators
    legs = actuators[legs_group]
    missing = [j for j in HIP_ROLL_JOINTS if j not in legs.joint_names_expr]
    if missing:
        raise ValueError(f"hip_roll_drive: {missing} are not named in the {legs_group!r} actuator group "
                         f"({legs.joint_names_expr})")
    legs_joints = [j for j in legs.joint_names_expr if j not in HIP_ROLL_JOINTS]
    actuators[legs_group] = legs.replace(
        joint_names_expr=legs_joints,
        armature=_for_joints(legs.armature, legs_joints),
    )
    own = lambda value: _for_joints(value, HIP_ROLL_JOINTS)  # noqa: E731
    actuators[HIP_ROLL_GROUP] = motors.make(
        SeriesElasticActuatorCfg, joint_names_expr=list(HIP_ROLL_JOINTS), effort_limit=own(motors.limit(legs)),
        effort_limit_sim=SPRING_EFFORT_LIMIT_SIM, velocity_limit=own(motors.limit(legs, "velocity_limit")),
        velocity_limit_sim=own(motors.limit(legs, "velocity_limit_sim")), stiffness=own(legs.stiffness), damping=own(legs.damping),
        armature=own(legs.armature), rotor_inertia=drive.rotor_inertia,
        rotor_inertia_range=(None if drive.rotor_inertia_range is None else tuple(drive.rotor_inertia_range)),
        stiffness_range=tuple(drive.stiffness_range),
        damping_range=tuple(drive.damping_range), rigid_prob=drive.rigid_prob, physics_dt=physics_dt)
    return actuators


def without_hip_roll_drive(actuators: dict, legs_group: str = "legs") -> dict:
    """A copy of actuators with HIP_ROLL_GROUP's joints back in legs_group (in LOWER_JOINT_NAMES' order), which keeps
    its gain tables; actuators without the group are returned as they are."""
    if HIP_ROLL_GROUP not in actuators:
        return actuators
    actuators = dict(actuators)
    hip = actuators.pop(HIP_ROLL_GROUP)
    legs = actuators[legs_group]
    joints = sorted(list(legs.joint_names_expr) + list(hip.joint_names_expr), key=LOWER_JOINT_NAMES.index)
    if isinstance(legs.armature, dict) and isinstance(hip.armature, dict):
        merged_armature = {**legs.armature, **hip.armature}
        actuators[legs_group] = legs.replace(joint_names_expr=joints, armature=merged_armature)
    else:
        actuators[legs_group] = legs.replace(joint_names_expr=joints)
    return actuators


def motor_effort_limits(asset) -> torch.Tensor:
    """N m per env and robot joint: the motors' nominal torque limits. data.joint_effort_limits, with the hip rolls'
    motor limit in place of the sim's widened one when the asset has the series drive."""
    limits = lab_data(asset).joint_effort_limits
    drive = asset.actuators.get(HIP_ROLL_GROUP)
    if not isinstance(drive, SeriesElasticActuator):
        return limits
    limits = limits.clone()
    limits[:, drive.joint_indices] = drive.nominal_effort_limit
    return limits


def reported_joint_state(env, joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(joint_pos, joint_vel) over every robot joint as the encoders read them: the hip rolls' rotors in place of the
    links when the env has the drive (env.hip_roll_drive, None without it), the inputs unchanged otherwise. joint_vel is
    replaced by the joints' movement when the env measures it (env.encoder_joint_vel, cfg.joint_vel_from_motion)."""
    moved = getattr(env, "encoder_joint_vel", None)
    if moved is not None:
        joint_vel = moved
    drive = getattr(env, "hip_roll_drive", None)
    if drive is None:
        return joint_pos, joint_vel
    ids = drive.joint_indices
    q, dq = drive.reported(joint_pos[:, ids], joint_vel[:, ids])
    joint_pos, joint_vel = joint_pos.clone(), joint_vel.clone()
    joint_pos[:, ids], joint_vel[:, ids] = q, dq
    return joint_pos, joint_vel
