"""GOLEM's safety-layer e-stops, checked in the sim at every physics substep.

On the robot, GOLEM's h12_safety_layer (preset relax_safety_split, the one the real launch uses) clips each position
target inside each joint's limit, and e-stops the robot when the measured state leaves the e-stop range, polled at
500 Hz: a joint within its e-stop offset of its limit, |dq| above the velocity limit times its ratio, or |tau_est| above
the torque limit times its ratio.

The joint limits are GolemSysID's measured stops (assets/h1_2_joint_limits.yaml, per side, in the robot's reported
frame; assets/h1_2_limits.py), with the rule Max set for training and deployment alike (2026-12-15): the e-stop 1 deg
inside each stop (the ankles 1 deg + 0.02 rad), the target clip 2 deg inside (the ankles 2 deg + 0.02): 1 deg inside
the e-stop. The velocity and torque limits and ratios are GOLEM's (core/joint_limits.py and
config/relax_safety_split.yaml): unchanged by the measured stops, with the ankle pitches' torque e-stop at 95 Nm (ratio
1.58334): Unitree's sport mode peaks at 93 Nm on an ankle pitch while walking.

The action terms clip every joint target into position_envelope: h1_2_limits.target_envelope (the clip; the arms at
least ARM_TARGET_MIN_INSET inside) tightened by GolemEstopCfg's position margins (0 by default), so a target never asks
for a position GOLEM would clip or e-stop at. GolemEstopMonitor checks the measured state against the e-stop and the
velocity and torque thresholds times GolemEstopCfg's margins, for the golem_estop term (trips are logged and charged,
never end an episode). Torque is the motor's PD demand at the current state. evals/deploy/test_limits_parity.py checks
this mirror against the table and GOLEM's own config.
"""

from __future__ import annotations

import re

import torch

from isaaclab.utils import configclass

from locomanipulation_game.assets import h1_2_limits as HL
from locomanipulation_game.lab.motion import joint_vel as joint_speed
from locomanipulation_game.lab.view import data as lab_data

GOLEM_PRESET = "relax_safety_split"

# GOLEM's velocity limit, torque limit, velocity ratio and torque ratio per motor (relax_safety_split), Unitree LowCmd
# motor order; unchanged by the measured stops
GOLEM_RATES = {
    "left_hip_yaw_joint": (23.0, 200.0, 1.0, 1.0), "left_hip_pitch_joint": (23.0, 200.0, 1.0, 1.0),
    "left_hip_roll_joint": (23.0, 200.0, 1.0, 1.0), "left_knee_joint": (14.0, 300.0, 1.0, 1.0),
    "left_ankle_pitch_joint": (9.0, 60.0, 3.0, 1.58334), "left_ankle_roll_joint": (9.0, 40.0, 3.0, 1.0),
    "right_hip_yaw_joint": (23.0, 200.0, 1.0, 1.0), "right_hip_pitch_joint": (23.0, 200.0, 1.0, 1.0),
    "right_hip_roll_joint": (23.0, 200.0, 1.0, 1.0), "right_knee_joint": (14.0, 300.0, 1.0, 1.0),
    "right_ankle_pitch_joint": (9.0, 60.0, 3.0, 1.58334), "right_ankle_roll_joint": (9.0, 40.0, 3.0, 1.0),
    "torso_joint": (23.0, 200.0, 1.0, 1.0),
    "left_shoulder_pitch_joint": (9.0, 40.0, 1.0, 1.0), "left_shoulder_roll_joint": (9.0, 40.0, 1.0, 1.0),
    "left_shoulder_yaw_joint": (20.0, 18.0, 1.0, 1.0), "left_elbow_joint": (20.0, 18.0, 1.0, 1.2),
    "left_wrist_roll_joint": (31.4, 19.0, 1.0, 1.0), "left_wrist_pitch_joint": (31.4, 19.0, 1.0, 2.0),
    "left_wrist_yaw_joint": (31.4, 19.0, 1.0, 2.0),
    "right_shoulder_pitch_joint": (9.0, 40.0, 1.0, 1.0), "right_shoulder_roll_joint": (9.0, 40.0, 1.0, 1.0),
    "right_shoulder_yaw_joint": (20.0, 18.0, 1.0, 1.0), "right_elbow_joint": (20.0, 18.0, 1.0, 1.2),
    "right_wrist_roll_joint": (31.4, 19.0, 1.0, 1.0), "right_wrist_pitch_joint": (31.4, 19.0, 1.0, 2.0),
    "right_wrist_yaw_joint": (31.4, 19.0, 1.0, 2.0),
}
JOINT_STOPS = HL.load_stops()
"""joint name -> (low, high) rad: GolemSysID's measured stops (the joint limits everywhere)."""
if set(JOINT_STOPS) != set(GOLEM_RATES):
    raise ValueError(f"{HL.table_path()}: its joints are not GOLEM's 27 ({sorted(set(JOINT_STOPS) ^ set(GOLEM_RATES))})")

# (motor, limit low, limit high, velocity, torque, clip position_offset, estop position_offset, estop velocity_ratio,
#  estop torque_ratio); Unitree LowCmd motor order
GOLEM_LIMITS = [
    (name, *JOINT_STOPS[name], vel, tau, HL.clip_inset(name), HL.estop_inset(name), vel_ratio, tau_ratio)
    for name, (vel, tau, vel_ratio, tau_ratio) in GOLEM_RATES.items()
]
GOLEM_JOINT_NAMES = [row[0] for row in GOLEM_LIMITS]
GOLEM_TARGET_CLIP = HL.CLIP_INSET_DEG * HL.DEG
"""rad: the smallest target clip (every joint's is at least this far inside its stop): the action terms' margin inside
the hard limits, which LocoManipMarlEnv sets to the measured stops; the per-joint clip is position_envelope's."""

CAUSES = ("velocity", "position", "torque")


@configclass
class GolemEstopCfg:
    """GOLEM's e-stops tightened for sim-to-real error (encoder noise, GOLEM's polling, the torque estimate): the
    position margins place the target clip, the velocity and torque margins the monitor's thresholds."""

    velocity_margin: float = 0.9
    """Trip at this fraction of GOLEM's velocity e-stop."""
    torque_margin: float = 0.9
    """Trip at this fraction of GOLEM's torque e-stop."""
    position_margin: float = 0.0
    """Clip targets this far (rad) further inside the target envelope (position_envelope); 0: at the measured-limits
    rule's clip, as GOLEM clips."""
    joint_position_margins: dict[str, tuple[float, float]] = {}
    """Per-joint overrides of position_margin: joint-name regex -> (margin at the lower limit, at the upper)."""


def position_envelope(cfg: GolemEstopCfg) -> dict[str, tuple[float, float]]:
    """joint name -> (low, high): h1_2_limits.target_envelope (the target clip inside the measured stop, the arms at
    least ARM_TARGET_MIN_INSET), tightened by cfg's margins (0 by default)."""
    out = {}
    for name, (edge_low, edge_high) in HL.target_envelope(JOINT_STOPS).items():
        m_low = m_high = cfg.position_margin
        for pattern, (p_low, p_high) in cfg.joint_position_margins.items():
            if re.fullmatch(pattern, name):
                m_low, m_high = p_low, p_high
        out[name] = (edge_low + m_low, edge_high - m_high)
    return out


LEG_JOINT_PREFIXES = ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
ARM_JOINT_PREFIXES = ("left_s", "right_s", "left_e", "right_e", "left_w", "right_w")


@torch.jit.script
def _golem_estop_step(
    q: torch.Tensor,
    dq: torch.Tensor,
    q_target: torch.Tensor,
    kp_nom: torch.Tensor,
    kd_nom: torch.Tensor,
    q_low: torch.Tensor,
    q_high: torch.Tensor,
    dq_max: torch.Tensor,
    tau_max: torch.Tensor,
    skip_torque: torch.Tensor,
    legs_mask: torch.Tensor,
    arms_mask: torch.Tensor,
    flag_pos: torch.Tensor,
    flag_vel: torch.Tensor,
    flag_tau: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused per-substep GOLEM e-stop check across all 27 joints."""
    bad_pos = (q < q_low) | (q > q_high)
    bad_vel = dq.abs() > dq_max
    tau = kp_nom * (q_target - q) - kd_nom * dq
    bad_tau = (tau.abs() > tau_max) & (~skip_torque.unsqueeze(1))
    any_cause = bad_pos | bad_vel | bad_tau
    legs_hit = (any_cause & legs_mask).any(dim=1)
    arms_hit = (any_cause & arms_mask).any(dim=1)
    hit_pos = bad_pos.any(dim=1)
    hit_vel = bad_vel.any(dim=1)
    hit_tau = bad_tau.any(dim=1)
    dhit_pos = (bad_pos & (hit_pos & ~flag_pos).unsqueeze(1)).float().sum(dim=0)
    dhit_vel = (bad_vel & (hit_vel & ~flag_vel).unsqueeze(1)).float().sum(dim=0)
    dhit_tau = (bad_tau & (hit_tau & ~flag_tau).unsqueeze(1)).float().sum(dim=0)
    return legs_hit, arms_hit, hit_pos, hit_vel, hit_tau, dhit_pos, dhit_vel, dhit_tau


class GolemEstopMonitor:
    """Per-env, per-cause e-stop flags, ORed over the physics substeps of a policy step."""

    def __init__(self, robot, cfg: GolemEstopCfg, num_envs: int, device: str):
        self.robot = robot
        self.cfg = cfg
        self.joint_ids = robot.find_joints(GOLEM_JOINT_NAMES, preserve_order=True)[0]
        self._joint_ids_t = torch.as_tensor(self.joint_ids, dtype=torch.long, device=device)
        table = torch.tensor([row[1:] for row in GOLEM_LIMITS], device=device)
        low, high, vel, tau, _, q_off, vel_ratio, tau_ratio = table.T
        for pattern in cfg.joint_position_margins:
            if not any(re.fullmatch(pattern, n) for n in GOLEM_JOINT_NAMES):
                raise ValueError(f"joint_position_margins: {pattern!r} matches no GOLEM joint")
        # GOLEM's own position thresholds: the targets are clipped cfg's margins inside them (position_envelope)
        self.q_low = low + q_off
        self.q_high = high - q_off
        self.dq_max = vel * vel_ratio * cfg.velocity_margin
        self.tau_max = tau * tau_ratio * cfg.torque_margin
        self.flags = {c: torch.zeros(num_envs, dtype=torch.bool, device=device) for c in CAUSES}
        # per agent, the envs one of whose joints tripped (any cause); a joint of neither agent (the torso) is both's
        owner = {"legs": torch.tensor([n.startswith(LEG_JOINT_PREFIXES) for n in GOLEM_JOINT_NAMES], device=device),
                 "arms": torch.tensor([n.startswith(ARM_JOINT_PREFIXES) for n in GOLEM_JOINT_NAMES], device=device)}
        shared = ~(owner["legs"] | owner["arms"])
        self._agent_joints = {agent: mask | shared for agent, mask in owner.items()}
        self._legs_mask = self._agent_joints["legs"].unsqueeze(0)
        self._arms_mask = self._agent_joints["arms"].unsqueeze(0)
        self.agent_flags = {agent: torch.zeros(num_envs, dtype=torch.bool, device=device) for agent in owner}
        self.joint_hits = {c: torch.zeros(len(GOLEM_LIMITS), device=device) for c in CAUSES}
        self._skip_torque = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._kp_nom: torch.Tensor | None = None
        self._kd_nom: torch.Tensor | None = None
        print(f"[INFO] GolemEstopMonitor ({GOLEM_PRESET}, velocity x{cfg.velocity_margin}, torque x{cfg.torque_margin},"
              f" position at GOLEM's thresholds): " + ", ".join(
                  f"{n} q [{lo:.3f}, {hi:.3f}] dq {dq:.1f} tau {t:.1f}" for n, lo, hi, dq, t in zip(
                      GOLEM_JOINT_NAMES, self.q_low.tolist(), self.q_high.tolist(), self.dq_max.tolist(), self.tau_max.tolist())))

    def update(self):
        """Check the current state (the robot's data after the last substep) and OR it into the flags."""
        data = lab_data(self.robot)
        ids = self._joint_ids_t
        if self._kp_nom is None:
            self._kp_nom = data.default_joint_stiffness[:, ids].clone()
            self._kd_nom = data.default_joint_damping[:, ids].clone()
        q = data.joint_pos.index_select(1, ids)
        dq = joint_speed(self.robot).index_select(1, ids)
        q_target = data.joint_pos_target.index_select(1, ids)
        legs_hit, arms_hit, hit_pos, hit_vel, hit_tau, dpos, dvel, dtau = _golem_estop_step(
            q, dq, q_target, self._kp_nom, self._kd_nom,
            self.q_low, self.q_high, self.dq_max, self.tau_max,
            self._skip_torque, self._legs_mask, self._arms_mask,
            self.flags["position"], self.flags["velocity"], self.flags["torque"],
        )
        self._skip_torque.fill_(False)
        self.agent_flags["legs"] |= legs_hit
        self.agent_flags["arms"] |= arms_hit
        self.joint_hits["position"] += dpos
        self.joint_hits["velocity"] += dvel
        self.joint_hits["torque"] += dtau
        self.flags["position"] |= hit_pos
        self.flags["velocity"] |= hit_vel
        self.flags["torque"] |= hit_tau

    def _motor_torque(self) -> torch.Tensor:
        """The motor's PD demand at the current state, with the nominal gains (as GOLEM reads the motor's estimate)."""
        data, ids = lab_data(self.robot), self.joint_ids
        error = data.joint_pos_target[:, ids] - data.joint_pos[:, ids]
        return data.default_joint_stiffness[:, ids] * error - data.default_joint_damping[:, ids] * joint_speed(self.robot)[:, ids]

    def tripped(self) -> torch.Tensor:
        return self.flags["velocity"] | self.flags["position"] | self.flags["torque"]

    def tripped_by(self, agent: str) -> torch.Tensor:
        """The envs where one of agent's joints ("legs" or "arms"; the torso counts for both) tripped."""
        return self.agent_flags[agent]

    def clear(self):
        for flag in (*self.flags.values(), *self.agent_flags.values()):
            flag.zero_()

    def reset(self, env_ids):
        for flag in (*self.flags.values(), *self.agent_flags.values()):
            flag[env_ids] = False
        self._skip_torque[env_ids] = True

    def log(self) -> dict[str, torch.Tensor]:
        """Share of envs tripped this step by each cause, and the trip counts since the last log by joint group."""
        out = {f"Safety/estop_{c}": self.flags[c].float().mean() for c in CAUSES}
        for c in CAUSES:
            hits = self.joint_hits[c]
            for group, prefix in (("legs", LEG_JOINT_PREFIXES), ("torso", ("torso",)), ("arms", ARM_JOINT_PREFIXES)):
                mask = torch.tensor([n.startswith(prefix) for n in GOLEM_JOINT_NAMES], device=hits.device)
                out[f"Safety/{c}_trips_{group}"] = hits[mask].sum()
            hits.zero_()
        return out
