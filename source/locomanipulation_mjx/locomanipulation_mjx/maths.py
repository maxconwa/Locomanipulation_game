"""Quaternions (w, x, y, z) and angles, batched over leading axes, as Isaac Lab's utils.math defines them."""
import jax.numpy as jp


def quat_apply(q, v):
    t = 2.0 * jp.cross(q[..., 1:], v)
    return v + q[..., :1] * t + jp.cross(q[..., 1:], t)


def quat_conj(q):
    return jp.concatenate([q[..., :1], -q[..., 1:]], -1)


def quat_apply_inverse(q, v):
    return quat_apply(quat_conj(q), v)


def yaw_quat(q):
    w, x, y, z = jp.moveaxis(q, -1, 0)
    half = 0.5 * jp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zero = jp.zeros_like(half)
    return jp.stack([jp.cos(half), zero, zero, jp.sin(half)], -1)
