"""One joint speed for everybody: how far the joint moved in the last physics step, over the step's time.

At 100 Hz PhysX reports another speed than the joint moves with (0.6-0.9 rad/s rms at a walking robot's ankles); MJWarp and Steel report the
movement. The robot's encoders see the movement. attach() makes the motors, the policy, the critic, the rewards and the safety check read it;
only joints the solver itself drives (the grippers, at 100 Hz the wrist rolls) are damped with the engine's own speed."""
import torch

from .view import data


class JointMotion:
    """vel: rad/s, (N, joints) of the last physics step; before a reset robot's first step the speed the reset gave it. acc: vel's change over the step."""

    def __init__(self, asset, dt: float):
        self.asset, self.dt = asset, dt
        self._read_at, self._pos = asset.data._sim_timestamp, data(asset).joint_pos.clone()
        self._vel, self._before = data(asset).joint_vel.clone(), data(asset).joint_vel.clone()

    def _follow(self):
        """Once per physics step, at the step's first reader. The motors read in every step, so none is missed."""
        now = self.asset.data._sim_timestamp
        if now == self._read_at:
            return
        steps = round((now - self._read_at) / self.dt)
        if steps != 1:
            raise RuntimeError(f"the joints' speed was not read for {steps} physics steps")
        pos = data(self.asset).joint_pos
        self._read_at, self._before = now, self._vel
        self._vel, self._pos = (pos - self._pos) / self.dt, pos.clone()

    @property
    def vel(self):
        self._follow()
        return self._vel

    @property
    def acc(self):
        self._follow()
        return (self._vel - self._before) / self.dt

    def restart(self, env_ids):
        """After a reset wrote the joints: that jump is no movement."""
        self._follow()
        d = data(self.asset)
        self._vel, self._before = self._vel.clone(), self._before.clone()
        self._pos[env_ids], self._vel[env_ids], self._before[env_ids] = d.joint_pos[env_ids], d.joint_vel[env_ids], d.joint_vel[env_ids]


def attach(asset, motion: JointMotion):
    """joint_vel() and joint_acc() of this asset, and every motor model that computes its own torque, read `motion` from now on."""
    from isaaclab.actuators import ImplicitActuator

    asset._lmg_motion = motion
    for name in asset.actuators:
        motor = asset.actuators[name]
        if isinstance(motor, ImplicitActuator):
            continue

        def compute(action, joint_pos, joint_vel, run=motor.compute, ids=motor.joint_indices):
            return run(action, joint_pos=joint_pos, joint_vel=motion.vel[:, ids])

        motor.compute = compute


def joint_vel(asset):
    motion = getattr(asset, "_lmg_motion", None)
    return data(asset).joint_vel if motion is None else motion.vel


def joint_acc(asset):
    motion = getattr(asset, "_lmg_motion", None)
    return data(asset).joint_acc if motion is None else motion.acc
