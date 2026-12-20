"""Isaac Lab's contact sensor and IMU without the GPU->CPU sync on every data read (bit-identical data).

SensorBase refreshes lazily: every `.data` read calls _update_outdated_buffers(), whose `_is_outdated.nonzero()`
synchronizes with the GPU even when nothing is outdated (phase 0, 2026-12-20: 218 of a step's 834 syncs). Two facts,
both known on the CPU, make most of those reads free:

- After _update_outdated_buffers() no env is outdated, and only update() and reset() can make one outdated again. So
  a CPU flag (`_fresh`) set there and cleared by update() / reset() skips the repeat reads.
- A sensor whose update_period is at most the physics dt has every env due at every update(): each env's
  `timestamp - timestamp_last_update` is at least dt after update() adds dt (a reset zeroes both). So update() can
  refresh all envs by index range, without the nonzero. The once-per-policy-step self-contact sensors are not such a
  sensor and keep Isaac Lab's path (their resets desynchronize the envs' due steps).
"""

from __future__ import annotations

import torch
from isaaclab.sensors import ContactSensor, Imu


class _FreshMixin:
    _fresh = False
    _all_ids: torch.Tensor | None = None

    def _every_env_due(self, dt: float) -> bool:
        return self.cfg.update_period <= dt + 1e-9

    def update(self, dt: float, force_recompute: bool = False):
        self._fresh = False
        if self._every_env_due(dt) and (force_recompute or self._is_visualizing or self.cfg.history_length > 0):
            # SensorBase.update with the outdated set known to be every env
            self._timestamp += dt
            if self._all_ids is None:
                self._all_ids = torch.arange(self._num_envs, device=self._device)
            self._update_buffers_impl(self._all_ids)
            self._timestamp_last_update[:] = self._timestamp
            self._is_outdated[:] = False
            self._fresh = True
            return
        super().update(dt, force_recompute)

    def _update_outdated_buffers(self):
        if self._fresh:
            return
        super()._update_outdated_buffers()
        self._fresh = True

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._fresh = False


class FreshContactSensor(_FreshMixin, ContactSensor):
    """ContactSensor, its data refreshed without a GPU sync per read."""


class FreshImu(_FreshMixin, Imu):
    """Imu, its data refreshed without a GPU sync per read."""

    def update(self, dt: float, force_recompute: bool = False):
        self._dt = dt  # Imu.update's own first line (its finite-difference accelerations read it)
        super().update(dt, force_recompute)
