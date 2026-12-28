"""PhysX views whose get_coms() is served from a GPU copy taken after the startup events (bit-identical values).

Isaac Lab reads the bodies' centres of mass from PhysX through the CPU at every access: ArticulationData's
body_com_pose_b (behind body_link_lin_vel_w, at every sim timestamp) and the Imu at every update (5 a policy step),
each a host read and a host-to-device copy (phase 0, 2026-12-20: about 8 ms of a 150 ms step). In this env only
startup events write COMs (mdp.payload.add_hand_payload; the mass randomizations write masses), so after them the
COMs are constant and a cached copy returns the same numbers. A set_coms() through the proxy refreshes the copy.
"""

from __future__ import annotations

import torch

from locomanipulation_game.lab.view import is_new


class ComCachedView:
    """Forwards everything to a PhysX tensor view except get_coms(), answered from a cached device copy (a clone per
    call: callers convert the quaternion in place)."""

    def __init__(self, view, device):
        self._view = view
        self._device = device
        self._coms = view.get_coms().to(device)

    def get_coms(self) -> torch.Tensor:
        return self._coms.clone()

    def set_coms(self, *args, **kwargs):
        self._view.set_coms(*args, **kwargs)
        self._coms = self._view.get_coms().to(self._device)

    def __getattr__(self, name):
        return getattr(self._view, name)


def cache_coms(env) -> None:
    """After the startup events: the robot's ArticulationData and the scene's IMUs read COMs from a cached copy."""
    from isaaclab.sensors import Imu
    robot = env.scene["robot"]
    if is_new(robot.data):
        return  # 3.x keeps its state on the device; there is no such read
    robot.data._root_physx_view = ComCachedView(robot.data._root_physx_view, env.device)
    for sensor in env.scene.sensors.values():
        if isinstance(sensor, Imu):
            sensor._view = ComCachedView(sensor._view, env.device)
