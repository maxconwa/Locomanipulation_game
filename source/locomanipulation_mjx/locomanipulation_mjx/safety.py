"""Falls, time-outs and GOLEM's e-stops (main's mdp/terminations.py and golem_safety.py)."""
import jax.numpy as jp
import numpy as np

from .maths import roll_pitch

LEGS, ARMS = (("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"),
              ("left_s", "right_s", "left_e", "right_e", "left_w", "right_w"))


def fell(root_quat, pelvis_force, carried, max_roll, max_pitch):
    """pelvis_force: (N, 3), the net contact force on the pelvis from anything but the robot's own links; carried: the
    pre-pose gantry holds some of the weight."""
    roll, pitch = roll_pitch(root_quat)
    down = (jp.linalg.norm(pelvis_force, axis=-1) > 1.0) | (jp.abs(roll) > max_roll) | (jp.abs(pitch) > max_pitch)
    return down & ~carried


class Estop:
    """Which envs trip an e-stop at this physics step, per body: the caller ORs them over a policy step. fresh: the
    first check since the reset, where the torque isn't judged."""

    def __init__(self, cfg: dict, L):
        self.L = L
        low, high, dq, tau = np.array([L.golem[n] for n in L.joints]).T
        self.low, self.high = low, high
        self.dq, self.tau = dq * cfg["golem_estop"]["velocity_margin"], tau * cfg["golem_estop"]["torque_margin"]
        legs, arms = (np.array([n.startswith(p) for n in L.joints]) for p in (LEGS, ARMS))
        both = ~(legs | arms)  # the torso
        self.legs, self.arms = legs | both, arms | both

    def __call__(self, q, dq, q_target, fresh):
        tau = self.L.kp * (q_target - q) - self.L.kd * dq
        bad = (q < self.low) | (q > self.high) | (jp.abs(dq) > self.dq) | ((jp.abs(tau) > self.tau) & ~fresh[:, None])
        return {"legs": (bad & self.legs).any(1), "arms": (bad & self.arms).any(1)}
