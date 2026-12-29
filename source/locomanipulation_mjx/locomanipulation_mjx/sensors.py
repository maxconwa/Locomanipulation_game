"""What the actors' sensors report: the torso IMU, the drivers' velocity low-pass and the encoders' noise. The models and
their reasons are main's (lowstate_imu.py, imu_filter.py, joint_noise.py); states are dicts of (N, ...) arrays."""
import math

import jax
import jax.numpy as jp
import numpy as np

from .maths import quat_apply_inverse, quat_from_euler, quat_mul

ZETA = 1.0 / math.sqrt(2.0)


def butter2(cutoff_hz: float, dt: float):
    """The exact zero-order-hold step of the 2nd-order Butterworth low-pass: x <- Ad x + Bd u, x = (y, y')."""
    from scipy.linalg import expm
    w = 2.0 * math.pi * cutoff_hz
    a, b = np.array([[0.0, 1.0], [-w * w, -2.0 * ZETA * w]]), np.array([0.0, w * w])
    ad = expm(a * dt)
    return ad, np.linalg.solve(a, (ad - np.eye(2)) @ b)


def lowpass_init(n, axes):
    return {"y": jp.zeros((n, axes)), "dy": jp.zeros((n, axes)), "fresh": jp.ones(n, bool)}


def lowpass(f, u, matrices):
    """One sample. A fresh filter starts at (u, 0). dy is kept times dt-free units, so float32 is enough."""
    ad, bd = matrices
    y = ad[0, 0] * f["y"] + ad[0, 1] * f["dy"] + bd[0] * u
    dy = ad[1, 0] * f["y"] + ad[1, 1] * f["dy"] + bd[1] * u
    new = f["fresh"][:, None]
    return {"y": jp.where(new, u, y), "dy": jp.where(new, 0.0, dy), "fresh": jp.zeros_like(f["fresh"])}


class Imu:
    """/lowstate's imu_state. sample() every physics step, gravity() once per policy step."""

    def __init__(self, cfg: dict, gyro_lowpass_hz: float, physics_dt: float, lead: float = 0.0):
        """lead: s, gravity's direction is turned on by the unfiltered gyro times this, as a deploy would for a late orientation."""
        self.cfg, self.dt, self.lead = cfg, physics_dt, lead
        self.depth = int(math.ceil(cfg["quat_lag_s"][1] / physics_dt)) + 1
        self.filter = butter2(gyro_lowpass_hz, physics_dt)

    def draw(self, key, n):
        """A fresh state per env, for its reset."""
        c, k = self.cfg, jax.random.split(key, 7)
        u = lambda i, lo, hi, *s: jax.random.uniform(k[i], (n, *s), minval=jp.asarray(lo), maxval=jp.asarray(hi))  # noqa: E731
        low, high = np.radians([c["quat_bias_deg"][a] for a in ("roll", "pitch", "yaw")]).T
        center, limit = np.array(c["gyro_bias_center"]), np.array(c["gyro_bias"])
        lag = jp.clip(jp.round(u(1, *c["quat_lag_s"]) / self.dt), 0, self.depth - 1).astype(jp.int32)
        return {"bias_quat": quat_from_euler(*jp.moveaxis(u(0, low, high, 3), -1, 0)), "lag": lag,
                "gyro_bias": u(2, center - limit, center + limit, 3), "vib_gain": u(3, *c["vibration_gain"]),
                "vib_hz": u(4, *c["vibration_hz"]), "vib_phase": u(5, 0.0, 2.0 * math.pi, 3), "time": jp.zeros(n),
                "hist": jp.zeros((n, self.depth, 4)), "gyro": lowpass_init(n, 3), **({"raw": jp.zeros((n, 3))} if self.lead else {})}

    def sample(self, s, quat_w, omega_b, target_rate, noise):
        """quat_w, omega_b: imu_link's; target_rate: rms change of the legs' targets (rad); noise: (N, 3) std normal."""
        c = self.cfg
        rolled = jp.concatenate([quat_w[:, None], s["hist"][:, :-1]], 1)
        hist = jp.where(s["gyro"]["fresh"][:, None, None], quat_w[:, None], rolled)
        wave = jp.sin(2.0 * math.pi * (s["vib_hz"] * s["time"])[:, None] + s["vib_phase"])
        std = c["vibration_per_target_rate"] * s["vib_gain"] * target_rate
        gyro = (omega_b + s["gyro_bias"] + c["gyro_noise"] * noise
                + math.sqrt(2.0) * std[:, None] * np.array(c["vibration_axes"]) * wave)
        return {**s, "hist": hist, "gyro": lowpass(s["gyro"], gyro, self.filter), "time": s["time"] + self.dt, **({"raw": gyro} if self.lead else {})}

    def gravity(self, s, noise):
        """Gravity's direction in the reported frame; noise: (N, 2) std normal."""
        q = quat_mul(s["hist"][jp.arange(noise.shape[0]), s["lag"]], s["bias_quat"])
        e = noise * math.radians(self.cfg["quat_noise_deg"])
        q = quat_mul(q, quat_from_euler(e[:, 0], e[:, 1], jp.zeros_like(e[:, 0])))
        g = quat_apply_inverse(q, jp.broadcast_to(jp.array([0.0, 0.0, -1.0]), (noise.shape[0], 3)))
        if self.lead:
            g = g - self.lead * jp.cross(s["raw"], g)
            g = g / jp.linalg.norm(g, axis=1, keepdims=True)
        return g
