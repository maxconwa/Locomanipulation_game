"""The legs' velocity command (main's mdp/commands.py ModalVelocityCommand): its modes, the low-pass, the pose target and
heading hold, the tracking kernels' curriculum and the tracking metrics the warm start's gate reads.

The state is a dict of per-env arrays under "env" and shared ones under "all"."""
import jax
import jax.numpy as jp
import numpy as np

from .actuation import lowpass_gain
from .rewards import cycle_push

RINGS = ("all", "lin", "ang")


def yaw_of(q):
    return jp.arctan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))


def wrap(a):
    return jp.arctan2(jp.sin(a), jp.cos(a))


def where(mask, new, old):
    return jax.tree.map(lambda a, b: jp.where(mask.reshape((-1,) + (1,) * (b.ndim - 1)), a, b), new, old)


class VelocityCommand:
    def __init__(self, cfg: dict, step_dt: float):
        self.c = c = cfg["commands"]["base_velocity"]
        if c["heading_command"] or not c["pose_target"] or c["command_filter_tau"] <= 0:
            raise NotImplementedError("a heading command, no pose target or no command filter")
        self.dt, self.window = step_dt, max(int(round(cfg["gait_period"] / step_dt)), 1)
        self.alpha = lowpass_gain(c["command_filter_tau"], step_dt)
        self.settle = int(round(c["sport_settle_s"] / step_dt))
        self.stds = {"lin": np.array(c["lin_vel_stds"]), "ang": np.array(c["ang_vel_stds"])}

    def init(self, n: int) -> dict:
        z = lambda *s: jp.zeros((n, *s))  # noqa: E731
        ring = lambda: {"data": jp.zeros((self.c["sport_metric_samples"], 2)), "slot": jp.zeros((), jp.int32),  # noqa: E731
                        "filled": jp.zeros((), jp.int32)}
        cycle = lambda: {"samples": z(self.window, 3), "count": z()}  # noqa: E731
        return {"env": {"raw": z(3), "command": z(3), "left": z(), "stand": jp.zeros(n, bool), "fresh": jp.ones(n, bool),
                        "target": z(3), "vel": cycle(), "cmd": cycle(), "since": z(), "seg_steps": z(), "seg_xy": z(),
                        "seg_yaw": z(), "seg_cmd": z(3)},
                "all": {"stage": {k: jp.zeros((), jp.int32) for k in self.stds},
                        "counts": {k: jp.zeros(2) for k in self.stds}, "ring": {k: ring() for k in RINGS}}}

    # ------------------------------------------------------------ what the rewards read

    def std(self, s, key):
        return jp.asarray(self.stds[key])[s["all"]["stage"][key]]

    def _yaw_error(self, s, root_quat):
        return wrap(yaw_of(root_quat) - s["env"]["target"][:, 2])

    def pose_error(self, s, root_pos, root_quat):
        e = s["env"]
        return (jp.linalg.norm(root_pos[:, :2] - e["target"][:, :2], axis=1), jp.abs(self._yaw_error(s, root_quat)),
                e["stand"] & ~e["fresh"])

    def heading_error(self, s, root_quat):
        e, c = s["env"], self.c
        walk = ~e["stand"] & ~e["fresh"] & (jp.linalg.norm(e["raw"][:, :2], axis=1) >= c["heading_hold_min_speed"])
        return self._yaw_error(s, root_quat), walk & (jp.abs(e["raw"][:, 2]) <= c["heading_hold_max_wz"])

    # ------------------------------------------------------------ draws

    def draw(self, key, n, walked):
        """A new command per env: how long it lasts, (vx, vy, wz), and whether it is a stand."""
        c, k = self.c, jax.random.split(key, 8)
        low, high = np.array([c["ranges"][a] for a in ("lin_vel_x", "lin_vel_y", "ang_vel_z")]).T
        raw = jax.random.uniform(k[0], (n, 3), minval=low, maxval=high)
        left = jax.random.uniform(k[1], (n,), minval=c["resampling_time_range"][0], maxval=c["resampling_time_range"][1])
        stand = jax.random.uniform(k[2], (n,)) <= c["rel_standing_envs"]
        u, sign = jax.random.uniform(k[3], (n,)), jp.where(jax.random.bernoulli(k[4], 0.5, (n,)), 1.0, -1.0)
        size, edge = jax.random.uniform(k[5], (n,)), 0.0
        for axis, name in enumerate(("longitudinal", "lateral", "turn")):
            prob, (lo, hi) = c[f"pure_{name}_prob"], c[f"pure_{name}_speed"]
            one = (sign * (lo + (hi - lo) * size))[:, None] * np.eye(3)[axis]
            raw = jp.where(((u >= edge) & (u < edge + prob))[:, None], one, raw)
            edge += prob
        stop = walked & (jax.random.uniform(k[6], (n,)) < c["stop_after_walk_prob"])
        lo, hi = c["stop_time_range"]
        left = jp.where(stop, jax.random.uniform(k[7], (n,), minval=lo, maxval=hi), left)
        stand = stand | stop
        return {"left": left, "raw": jp.where(stand[:, None], 0.0, raw), "stand": stand}

    def _walked(self, e):
        return jp.linalg.norm(e["raw"], axis=1) > self.c["stop_after_walk_speed"]

    # ------------------------------------------------------------ the kernels' curriculum

    def _end_segments(self, s, mask, fell):
        """Judge the segments of the masked envs, then clear them; move a kernel's stage once enough are judged."""
        e, a, c = s["env"], s["all"], self.c
        had = mask & (e["seg_steps"] > 0)
        counts, stage = {}, {}
        for key, err, asked in (("lin", e["seg_xy"], jp.linalg.norm(e["seg_cmd"][:, :2], axis=1)),
                                ("ang", e["seg_yaw"], jp.abs(e["seg_cmd"][:, 2]))):
            judged = had & (asked >= c["min_cos_speed"])
            hit = judged & ~fell & (err / jp.maximum(e["seg_steps"], 1.0) < self.std(s, key))
            n = a["counts"][key] + jp.stack([hit.sum(), judged.sum()])
            full, share, old = n[1] >= c["kernel_window_segments"], n[0] / jp.maximum(n[1], 1.0), a["stage"][key]
            up = (share >= c["kernel_promote_share"]) & (old < len(self.stds[key]) - 1)
            down = ~up & (share < c["kernel_demote_share"]) & (old > 0)
            stage[key] = jp.where(full, old + up - down, old).astype(jp.int32)
            counts[key] = jp.where(full, 0.0, n)
        cleared = {k: jp.where(mask, 0.0, e[k]) for k in ("seg_steps", "seg_xy", "seg_yaw")}
        return {"env": {**e, **cleared}, "all": {**a, "counts": counts, "stage": stage}}

    # ------------------------------------------------------------ the tracking metrics

    def _ring_add(self, ring, rows, valid):
        """The valid rows appended in order: exactly main's ring, with a fixed-size write."""
        size, n = ring["data"].shape[0], valid.sum()
        at = jp.where(valid, (ring["slot"] + jp.cumsum(valid) - 1) % size, size)
        return {"data": ring["data"].at[at].set(rows, mode="drop"), "slot": ((ring["slot"] + n) % size).astype(jp.int32),
                "filled": jp.minimum(ring["filled"] + n, size).astype(jp.int32)}

    def _sample(self, s, vel, step):
        e, c = s["env"], self.c
        cmd = e["cmd"]["samples"].sum(1) / jp.maximum(e["cmd"]["count"], 1.0)[:, None]
        n = cmd.shape[0]
        valid = (e["cmd"]["count"] >= self.window) & (e["since"] >= self.settle)
        valid &= (jp.arange(n) + step) % c["sport_metric_stride"] == 0
        valid &= (jp.abs(cmd[:, :2]).max(1) > 0.05) | (jp.abs(cmd[:, 2]) > 0.05)
        speed, went, w, yaw = jp.linalg.norm(cmd[:, :2], axis=1), jp.linalg.norm(vel[:, :2], axis=1), cmd[:, 2], vel[:, 2]
        cos = (cmd[:, :2] * vel[:, :2]).sum(1) / (jp.maximum(speed, 1e-6) * jp.maximum(went, 1e-6))
        lin, ang, safe = valid & (speed >= 0.1), valid & (jp.abs(w) >= 0.1), jp.where(w == 0.0, 1.0, w)
        rows = {"all": (jp.stack([jp.linalg.norm(vel[:, :2] - cmd[:, :2], axis=1), jp.abs(yaw - w)], 1), valid),
                "lin": (jp.stack([cos, went / jp.maximum(speed, 1e-6)], 1), lin),
                "ang": (jp.stack([yaw / safe, (jp.sign(yaw) == jp.sign(w)).astype(vel.dtype)], 1), ang)}
        return {k: self._ring_add(s["all"]["ring"][k], *rows[k]) for k in RINGS}

    def metrics(self, s, min_samples: int = 2000) -> dict:
        """lin_err, ang_err, cos, speed_ratio, turn_ratio, turn_sense over the kept samples; nan with too few."""
        out = {}
        for key, names in (("all", ("lin_err", "ang_err")), ("lin", ("cos", "speed_ratio")), ("ang", ("turn_ratio", "turn_sense"))):
            r = s["all"]["ring"][key]
            kept, n = jp.arange(r["data"].shape[0]) < r["filled"], r["filled"]
            for col, name in enumerate(names):
                x = r["data"][:, col]
                if name in ("speed_ratio", "turn_ratio"):  # torch's median: the lower middle one
                    v = jp.sort(jp.where(kept, x, jp.inf))[jp.maximum(n - 1, 0) // 2]
                else:
                    v = jp.where(kept, x, 0.0).sum() / jp.maximum(n, 1)
                out[name] = jp.where(n < min_samples, jp.nan, v)
        return out

    # ------------------------------------------------------------ one policy step

    def step(self, s, root_pos, root_quat, vel, step, new):
        """After the physics (and the resets): the metrics, a new command where the time is up, the low-pass and the
        pose target. vel: (N, 3) the pelvis's vx, vy, wz in its frame; new: draw()'s, used where needed."""
        e = s["env"]
        mean, v = cycle_push(e["vel"], vel)
        _, cmd = cycle_push(e["cmd"], e["command"])
        e = {**e, "vel": v, "cmd": cmd, "seg_steps": e["seg_steps"] + 1.0, "since": e["since"] + 1.0,
             "seg_xy": e["seg_xy"] + jp.linalg.norm(e["command"][:, :2] - mean[:, :2], axis=1),
             "seg_yaw": e["seg_yaw"] + jp.abs(e["command"][:, 2] - mean[:, 2]), "seg_cmd": e["command"],
             "left": e["left"] - self.dt}
        s = {"env": e, "all": s["all"]}
        s["all"] = {**s["all"], "ring": self._sample(s, mean, step)}
        s = self._resample(s, e["left"] <= 0.0, jp.zeros_like(e["stand"]), new)
        e = s["env"]
        command = e["command"] + self.alpha * (e["raw"] - e["command"])
        t = jp.where(e["fresh"][:, None], jp.concatenate([root_pos[:, :2], yaw_of(root_quat)[:, None]], 1), e["target"])
        cos, sin = jp.cos(t[:, 2]), jp.sin(t[:, 2])
        t = t + self.dt * jp.stack([cos * command[:, 0] - sin * command[:, 1], sin * command[:, 0] + cos * command[:, 1],
                                    command[:, 2]], 1)
        return {"env": {**e, "command": command, "target": t, "fresh": jp.zeros_like(e["fresh"])}, "all": s["all"]}

    def _resample(self, s, mask, fell, new):
        s = self._end_segments(s, mask, fell)
        e = s["env"]
        return {"env": where(mask, {**e, **new, "since": jp.zeros_like(e["since"]), "fresh": jp.ones_like(e["fresh"])}, e),
                "all": s["all"]}

    def reset(self, s, done, fell, new):
        """New episodes where done; fell: those that ended in a fall. new: draw()'s with walked False."""
        s = self._resample(s, done, fell, new)
        e = s["env"]
        zero = {k: jax.tree.map(jp.zeros_like, e[k]) for k in ("vel", "cmd", "command")}
        return {"env": where(done, {**e, **zero}, e), "all": s["all"]}
