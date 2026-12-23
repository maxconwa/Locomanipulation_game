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


def quat_mul(a, b):
    w1, x1, y1, z1 = jp.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = jp.moveaxis(b, -1, 0)
    return jp.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_unique(q):
    return jp.where(q[..., :1] < 0.0, -q, q)


def quat_from_euler(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (f(0.5 * a) for a in (roll, pitch, yaw) for f in (jp.cos, jp.sin))
    return jp.stack([cy * cr * cp + sy * sr * sp, cy * sr * cp - sy * cr * sp, cy * cr * sp + sy * sr * cp,
                     sy * cr * cp - cy * sr * sp], -1)


def roll_pitch(q):
    """In (-pi, pi] and [-pi/2, pi/2]."""
    w, x, y, z = jp.moveaxis(q, -1, 0)
    s = 2.0 * (w * y - z * x)
    return (jp.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)), jp.arcsin(jp.clip(s, -1.0, 1.0)))


def axis_angle(q):
    """Rotation vector, the short way round."""
    q = quat_unique(q)
    norm = jp.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    angle = 2.0 * jp.arctan2(norm, q[..., :1])
    small = norm < 1e-6
    return q[..., 1:] * jp.where(small, 2.0, angle / jp.where(small, 1.0, norm))


def relative(pos, quat, p, q):
    """The pose (p, q) in the frame (pos, quat)."""
    return quat_apply_inverse(quat, p - pos), quat_mul(quat_conj(quat), q)


def solve_spd(A, b):
    """x of A x = b for symmetric positive definite A (..., n, n), b (..., n), by an unrolled Cholesky: XLA fuses it,
    where jnp.linalg.solve calls the GPU's LU, slow for thousands of small systems. n is small (6, 12)."""
    n, floor = A.shape[-1], jp.finfo(A.dtype).tiny ** 0.5
    L = [[None] * n for _ in range(n)]
    inv = [None] * n
    for j in range(n):
        s = A[..., j, j]
        for k in range(j):
            s = s - L[j][k] * L[j][k]
        inv[j] = 1.0 / jp.sqrt(jp.maximum(s, floor))
        for i in range(j + 1, n):
            t = A[..., i, j]
            for k in range(j):
                t = t - L[i][k] * L[j][k]
            L[i][j] = t * inv[j]
    y = [None] * n
    for i in range(n):
        t = b[..., i]
        for k in range(i):
            t = t - L[i][k] * y[k]
        y[i] = t * inv[i]
    x = [None] * n
    for i in reversed(range(n)):
        t = y[i]
        for k in range(i + 1, n):
            t = t - L[k][i] * x[k]
        x[i] = t * inv[i]
    return jp.stack(x, -1)
