"""Left-right mirror symmetry for the legs policy (XZ-plane reflection: y -> -y).

Pure PyTorch (no Isaac Lab import), so unit tests run directly on CPU without launching the simulator.

Under reflection across the pelvis XZ plane (y -> -y):
- Pitch joints (URDF axis +y) keep sign (+1); roll (+x) and yaw (+z) joints flip sign (-1).
- Left and right leg/arm joint blocks swap; torso_joint (+z) stays in place and flips sign (-1).
- base_ang_vel [wx, wy, wz] -> [-wx, +wy, -wz]; projected_gravity [gx, gy, gz] -> [+gx, -gy, +gz].
- velocity_commands [vx, vy, wz] -> [+vx, -vy, -wz].
- ee_targets [L(x,y,z,qx,qy,qz,qw), R(...)] swaps L <-> R with pos [+x,-y,+z] and quat [-qx,+qy,-qz,+qw].
- gait_phase / gait_phase_cos [L, R] swap L <-> R; reward_share stays unchanged.

Enforcing equivariance mu(mirror(obs)) == mirror(mu(obs)) from zero LSTM state eliminates the rightward vy
bias (-0.05 m/s in nominal sim) and left/right turn asymmetry from step 0 without extra sim steps.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

# URDF joint-axis signs under XZ reflection (y -> -y): pitch (+y) keeps +1; roll (+x) and yaw (+z) flip -1.
LEG_MIRROR_SIGNS: tuple[float, ...] = (-1.0, 1.0, -1.0, 1.0, 1.0, -1.0)
ARM_MIRROR_SIGNS: tuple[float, ...] = (1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
TORSO_MIRROR_SIGN: float = -1.0

# One wrist pose in (x, y, z, qx, qy, qz, qw) order: pos (+x, -y, +z), quat (-qx, +qy, -qz, +qw).
_POSE_XYZW_SIGNS: tuple[float, ...] = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0)


def _body_joints_mirror(offset: int) -> tuple[list[int], list[float]]:
    """Return (perm, sign) for the 27-joint body vector in ALL_JOINTS_NAMES order starting at offset."""
    perm: list[int] = []
    sign: list[float] = []
    # L legs (0..5) <-> R legs (6..11)
    for i, s in enumerate(LEG_MIRROR_SIGNS):
        perm.append(offset + 6 + i)
        sign.append(s)
    for i, s in enumerate(LEG_MIRROR_SIGNS):
        perm.append(offset + i)
        sign.append(s)
    # Torso (12)
    perm.append(offset + 12)
    sign.append(TORSO_MIRROR_SIGN)
    # L arms (13..19) <-> R arms (20..26)
    for i, s in enumerate(ARM_MIRROR_SIGNS):
        perm.append(offset + 20 + i)
        sign.append(s)
    for i, s in enumerate(ARM_MIRROR_SIGNS):
        perm.append(offset + 13 + i)
        sign.append(s)
    return perm, sign


def build_legs_mirror(obs_terms: Sequence[str]) -> tuple[list[int], list[float], list[int], list[float]]:
    """Build (obs_perm, obs_sign, act_perm, act_sign) from the legs actor's ordered observation term names."""
    obs_perm: list[int] = []
    obs_sign: list[float] = []
    offset = 0
    for name in obs_terms:
        if name == "base_ang_vel":
            obs_perm += [offset, offset + 1, offset + 2]
            obs_sign += [-1.0, 1.0, -1.0]
            offset += 3
        elif name == "projected_gravity":
            obs_perm += [offset, offset + 1, offset + 2]
            obs_sign += [1.0, -1.0, 1.0]
            offset += 3
        elif name == "velocity_commands":
            obs_perm += [offset, offset + 1, offset + 2]
            obs_sign += [1.0, -1.0, -1.0]
            offset += 3
        elif name == "ee_targets":
            # Left pose (0..6) <-> Right pose (7..13)
            obs_perm += [offset + 7 + i for i in range(7)] + [offset + i for i in range(7)]
            obs_sign += list(_POSE_XYZW_SIGNS) + list(_POSE_XYZW_SIGNS)
            offset += 14
        elif name in ("joint_pos", "joint_vel"):
            p, s = _body_joints_mirror(offset)
            obs_perm += p
            obs_sign += s
            offset += 27
        elif name in ("gait_phase", "gait_phase_cos"):
            obs_perm += [offset + 1, offset]
            obs_sign += [1.0, 1.0]
            offset += 2
        elif name == "actions":
            obs_perm += [offset + 6 + i for i in range(6)] + [offset + i for i in range(6)]
            obs_sign += list(LEG_MIRROR_SIGNS) + list(LEG_MIRROR_SIGNS)
            offset += 12
        elif name == "reward_share":
            obs_perm += [offset]
            obs_sign += [1.0]
            offset += 1
        else:
            raise ValueError(f"Unsupported legs observation term for mirror symmetry: {name!r}")

    act_perm = [6 + i for i in range(6)] + list(range(6))
    act_sign = list(LEG_MIRROR_SIGNS) + list(LEG_MIRROR_SIGNS)
    return obs_perm, obs_sign, act_perm, act_sign


class LegsMirrorSpec:
    """Device-cached index permutations and sign vectors for mirroring legs observations and actions."""

    def __init__(self, obs_terms: Sequence[str], device: torch.device | str = "cpu"):
        obs_perm, obs_sign, act_perm, act_sign = build_legs_mirror(obs_terms)
        self.obs_perm = torch.tensor(obs_perm, dtype=torch.long, device=device)
        self.obs_sign = torch.tensor(obs_sign, dtype=torch.float32, device=device)
        self.act_perm = torch.tensor(act_perm, dtype=torch.long, device=device)
        self.act_sign = torch.tensor(act_sign, dtype=torch.float32, device=device)

    def mirror_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """Mirror raw (pre-normalized) legs observations (..., D) across the XZ plane."""
        return obs.index_select(-1, self.obs_perm) * self.obs_sign.to(obs.dtype)

    def mirror_act(self, act: torch.Tensor) -> torch.Tensor:
        """Mirror legs action vector (..., 12) across the XZ plane."""
        return act.index_select(-1, self.act_perm) * self.act_sign.to(act.dtype)

    def mirror_std(self, std_param: torch.Tensor) -> torch.Tensor:
        """Mirror positive action std/log_std vector (12,) by swapping L <-> R without sign flip."""
        return std_param.index_select(-1, self.act_perm)


def compute_recurrent_symmetry_loss(
    policy,
    obs_raw: torch.Tensor,
    obs_norm: torch.Tensor,
    obs_preprocessor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    spec: LegsMirrorSpec,
    weight: float,
) -> torch.Tensor:
    """Compute left-right equivariance loss on a recurrent policy's mean actions and log_std.

    Mirrors raw observations before the observation preprocessor (avoiding any asymmetric running-mean drift),
    then runs one fused 2B-sequence forward pass from zero LSTM state (invariant under XZ reflection).
    """
    obs_norm_m = obs_preprocessor(spec.mirror_obs(obs_raw), train=False)
    obs_both = torch.cat([obs_norm, obs_norm_m], dim=0)
    term_both = torch.cat([terminated, terminated], dim=0)
    trunc_both = torch.cat([truncated, truncated], dim=0)
    z = torch.zeros(policy.num_layers, obs_both.shape[0], policy.hidden_size, device=obs_both.device,
                    dtype=obs_both.dtype)
    mu_both, _ = policy.compute({
        "observations": obs_both,
        "rnn": [z, z],
        "terminated": term_both,
        "truncated": trunc_both,
    }, role="policy")
    n = obs_norm.shape[0]
    mu_orig, mu_mirr = mu_both[:n], mu_both[n:]
    mean_loss = F.mse_loss(mu_mirr, spec.mirror_act(mu_orig))
    std_loss = 0.5 * F.mse_loss(policy.log_std_parameter, spec.mirror_std(policy.log_std_parameter))
    return float(weight) * (mean_loss + std_loss)
