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


def ahead(pose, moved, dt=1.0):
    """pose (N, 3: x, y, yaw) after dt * `moved` (N, 3) in its own frame. In this order of products: main's, to the last bit."""
    cos, sin = jp.cos(pose[:, 2]), jp.sin(pose[:, 2])
    return pose + dt * jp.stack([cos * moved[:, 0] - sin * moved[:, 1], sin * moved[:, 0] + cos * moved[:, 1], moved[:, 2]], 1)


def to_target(pose, target, cap):
    """(N, 3) the way from pose to target in pose's frame: x, y, yaw. Cut at cap's distance (the direction stays) and angle."""
    d, cos, sin = target[:, :2] - pose[:, :2], jp.cos(pose[:, 2]), jp.sin(pose[:, 2])
    d = d * jp.minimum(cap["pos_cap"] / jp.maximum(jp.linalg.norm(d, axis=1), 1e-9), 1.0)[:, None]
    yaw = jp.clip(wrap(target[:, 2] - pose[:, 2]), -cap["yaw_cap"], cap["yaw_cap"])
    return jp.stack([cos * d[:, 0] + sin * d[:, 1], -sin * d[:, 0] + cos * d[:, 1], yaw], 1)


class VelocityCommand:
    def __init__(self, cfg: dict, step_dt: float):
        self.c = c = cfg["commands"]["base_velocity"]
        if c["heading_command"] or not c["pose_target"] or c["command_filter_tau"] <= 0:
            raise NotImplementedError("a heading command, no pose target or no command filter")
        self.dt, self.window = step_dt, max(int(round(cfg["gait_period"] / step_dt)), 1)
        self.alpha = lowpass_gain(c["command_filter_tau"], step_dt)
        self.settle = int(round(c["sport_settle_s"] / step_dt))
        self.short = cfg.get("short_moves")
        self.long = cfg.get("steady", {}).get("long_stands") and cfg["steady"]  # steady.py
        self.follows, self.fixed = None, False  # fixed: the kernels' stages stay (waypoint.py)
        self.stds = {"lin": np.array(c["lin_vel_stds"]), "ang": np.array(c["ang_vel_stds"])}

    def init(self, n: int) -> dict:
        z = lambda *s: jp.zeros((n, *s))  # noqa: E731
        ring = lambda: {"data": jp.zeros((self.c["sport_metric_samples"], 2)), "slot": jp.zeros((), jp.int32),  # noqa: E731
                        "filled": jp.zeros((), jp.int32)}
        cycle = lambda: {"samples": z(self.window, 3), "count": z()}  # noqa: E731
        more = {"long": jp.zeros(n, bool)} if self.long else {}
        if self.short:  # short: this command is a short move; hold: it is the stop after one, which keeps the move's target
            more = {"short": jp.zeros(n, bool), "hold": jp.zeros(n, bool)}
            if self.short["odometry"]:
                more["odom"] = {"past": z(self.short["odometry"]["delay_steps"][1] + 1, 3), "drift": z(3), "read": z(3), "target": z(3),
                                "delay": jp.zeros(n, jp.int32), "blind": jp.zeros(n, bool), "new": jp.ones(n, bool)}
        return {"env": {**more, "raw": z(3), "command": z(3), "left": z(), "stand": jp.zeros(n, bool), "fresh": jp.ones(n, bool),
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

    def target_error(self, s, root_pos, root_quat):
        """(N, 5) for the critic: the way to the target in the pelvis's horizontal frame (x, y, yaw), 1 where a target applies
        (a stand, a short move or its stop; else those four are 0), and the seconds left on the command."""
        e, cap = s["env"], self.short["distance"]
        on = (e["stand"] | e["short"]) & ~e["fresh"]
        pose = jp.concatenate([root_pos[:, :2], yaw_of(root_quat)[:, None]], 1)
        return jp.concatenate([to_target(pose, e["target"], cap) * on[:, None], on[:, None], jp.maximum(e["left"], 0.0)[:, None]], 1)

    def odometry(self, s):
        """(N, 3) for the legs' policy: the way to the target as the robot could know it. Both ends come from an odometry
        that reads the pose late, at its own rate, with noise and drift: the target starts at its reading, not at the pose."""
        e, o = s["env"], s["env"]["odom"]
        on = (e["stand"] | e["short"]) & ~e["fresh"] & ~o["blind"]
        return to_target(o["read"], o["target"], self.short["distance"]) * on[:, None]

    def _odometry(self, e, pose, moved, step, new):
        """One policy step of the odometry. moved: the target's own motion over the step, in its frame."""
        o, c, k = e["odom"], self.short["odometry"], new["odom"]
        o = where(o["new"], {**o, "past": jp.broadcast_to(pose[:, None], o["past"].shape), "drift": np.array(c["offset"]) * k["offset"], "read": pose,
                             "delay": k["delay"], "blind": k["blind"]}, o)
        past = jp.concatenate([pose[:, None], o["past"][:, :-1]], 1)
        stay = np.exp(-self.dt / c["offset_s"])
        drift = stay * o["drift"] + np.sqrt(1.0 - stay**2) * np.array(c["offset"]) * k["offset"]
        late = jp.take_along_axis(past, o["delay"][:, None, None], 1)[:, 0]
        due = o["new"] | ((jp.arange(pose.shape[0]) + step) % c["every"] == 0)
        read = jp.where(due[:, None], late + drift + np.array(c["noise"]) * k["noise"], o["read"])
        return {**o, "past": past, "drift": drift, "read": read, "target": ahead(jp.where(e["fresh"][:, None], read, o["target"]), moved),
                "new": jp.zeros_like(o["new"])}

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
        out = {"left": left, "raw": jp.where(stand[:, None], 0.0, raw), "stand": stand}
        if self.long:
            pick, size = jax.random.uniform(jax.random.fold_in(key, 1228), (2, n))
            lo, hi = self.long["long_s"]
            out["long"] = stand & (pick < self.long["long_stands"])
            out["left"] = jp.where(out["long"], lo + size * (hi - lo), left)
        return {**out, "short": self.draw_short(jax.random.fold_in(key, 77), n)} if self.short else out

    def draw_short(self, key, n):
        """A short move and its stop per env, and whether to take it: its own keys, so that draw()'s numbers stay the same."""
        c, k = self.short, jax.random.split(key, 14)
        u = lambda i, lo, hi: jax.random.uniform(k[i], (n,), minval=lo, maxval=hi)  # noqa: E731
        log = lambda i, r: jp.exp(u(i, np.log(r[0]), np.log(r[1])))  # noqa: E731
        turn, sign = u(0, 0.0, 1.0) < c["turn_share"], jp.where(u(1, 0.0, 1.0) < 0.5, 1.0, -1.0)
        free = u(2, -np.pi, np.pi)
        angle = jp.where(u(3, 0.0, 1.0) < c["axis_share"], jp.round(free / (np.pi / 4)) * (np.pi / 4), free)
        speed, yaw = u(4, *c["speed"]), jp.where(u(5, 0.0, 1.0) < c["yaw_share"], u(6, -c["yaw"], c["yaw"]), 0.0)
        walk = jp.stack([speed * jp.cos(angle), speed * jp.sin(angle), yaw], 1)
        spin = (sign * u(7, *c["turn_speed"]))[:, None] * np.eye(3)[2]
        out = {"take": u(8, 0.0, 1.0) < c["share"], "raw": jp.where(turn[:, None], spin, walk),
               "left": jp.where(turn, log(9, c["turn_length_s"]), log(10, c["length_s"])), "stop": u(11, *c["stop_s"])}
        if c["odometry"]:
            o, (a, b, d) = c["odometry"], jax.random.split(k[12], 3)
            out["odom"] = {"noise": jax.random.normal(a, (n, 3)), "offset": jax.random.normal(b, (n, 3)), "blind": u(13, 0.0, 1.0) < o["blind"],
                           "delay": jax.random.randint(d, (n,), o["delay_steps"][0], o["delay_steps"][1] + 1)}
        return out

    def _walked(self, e):
        return jp.linalg.norm(e["raw"], axis=1) > self.c["stop_after_walk_speed"]

    # ------------------------------------------------------------ the kernels' curriculum

    def _end_segments(self, s, mask, fell):
        """Judge the segments of the masked envs, then clear them; move a kernel's stage once enough are judged."""
        e, a, c = s["env"], s["all"], self.c
        had = mask & (e["seg_steps"] > 0)
        if self.short:  # standing still passes for a short slow move while the kernel is wide
            had &= ~e["short"]
        counts, stage = {}, {}
        for key, err, asked in (("lin", e["seg_xy"], jp.linalg.norm(e["seg_cmd"][:, :2], axis=1)),
                                ("ang", e["seg_yaw"], jp.abs(e["seg_cmd"][:, 2]))):
            judged = had & (asked >= c["min_cos_speed"])
            hit = judged & ~fell & (err / jp.maximum(e["seg_steps"], 1.0) < self.std(s, key))
            if self.follows:  # target.py: standing still is no hit, however slow the walk asked for
                judged &= asked >= self.follows[key]
                i = ("lin", "ang").index(key)
                hit &= judged & (e["seg_done"][:, i] >= self.follows["share"] * e["seg_want"][:, i])
            n = a["counts"][key] + jp.stack([hit.sum(), judged.sum()])
            full, share, old = n[1] >= c["kernel_window_segments"], n[0] / jp.maximum(n[1], 1.0), a["stage"][key]
            if self.follows and key == "lin":  # sideways is asked for less: judged apart too, the lower share counts
                side = judged & (e["seg_axes"][:, 1] > e["seg_axes"][:, 0])
                m = a["counts"]["side"] + jp.stack([(hit & side).sum(), side.sum()])
                share = jp.where(m[1] >= self.follows["side_count"], jp.minimum(share, m[0] / jp.maximum(m[1], 1.0)), share)
                counts["side"] = jp.where(full, 0.0, m)
            up = (share >= c["kernel_promote_share"]) & (old < len(self.stds[key]) - 1)
            down = ~up & (share < c["kernel_demote_share"]) & (old > 0)
            stage[key] = jp.where(full, old + up - down, old).astype(jp.int32) if not self.fixed else old
            counts[key] = jp.where(full, 0.0, n)
        cleared = {k: jp.where(mask, 0.0, e[k]) for k in ("seg_steps", "seg_xy", "seg_yaw")}
        if self.follows:
            cleared.update({k: e[k] * ~mask[:, None] for k in ("seg_axes", "seg_done", "seg_want")})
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
        if self.short:
            valid &= ~e["short"]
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

    def step(self, s, root_pos, root_quat, vel, step, new, practice=False):
        """After the physics (and the resets): the metrics, a new command where the time is up, the low-pass and the
        pose target. vel: (N, 3) the pelvis's vx, vy, wz in its frame; new: draw()'s, used where needed; practice: short
        moves are on."""
        new = dict(new)
        extra = new.pop("short", None)
        e = s["env"]
        mean, v = cycle_push(e["vel"], vel)
        _, cmd = cycle_push(e["cmd"], e["command"])
        e = {**e, "vel": v, "cmd": cmd, "seg_steps": e["seg_steps"] + 1.0, "since": e["since"] + 1.0,
             "seg_xy": e["seg_xy"] + jp.linalg.norm(e["command"][:, :2] - mean[:, :2], axis=1),
             "seg_yaw": e["seg_yaw"] + jp.abs(e["command"][:, 2] - mean[:, 2]), "seg_cmd": e["command"],
             "left": e["left"] - self.dt}
        s = {"env": e, "all": s["all"]}
        s["all"] = {**s["all"], "ring": self._sample(s, mean, step)}
        s = self._resample(s, e["left"] <= 0.0, jp.zeros_like(e["stand"]), new, extra, practice)
        e = s["env"]
        command = e["command"] + self.alpha * (e["raw"] - e["command"])
        pose = jp.concatenate([root_pos[:, :2], yaw_of(root_quat)[:, None]], 1)
        t = ahead(jp.where(e["fresh"][:, None], pose, e["target"]), command, self.dt)
        if "odom" in e:
            e = {**e, "odom": self._odometry(e, pose, self.dt * command, step, extra)}
        return {"env": {**e, "command": command, "target": t, "fresh": jp.zeros_like(e["fresh"])}, "all": s["all"]}

    def _resample(self, s, mask, fell, new, extra=None, practice=False):
        """extra: draw_short()'s, None at an episode's start: its first command is an ordinary one."""
        s = self._end_segments(s, mask, fell)
        e, fresh = s["env"], jp.ones_like(s["env"]["fresh"])
        if self.short:
            stop = e["short"] if extra is not None else jp.zeros_like(fresh)  # a short move has ended
            take = practice & extra["take"] & ~new["stand"] & ~stop if extra is not None else jp.zeros_like(fresh)
            if extra is not None:
                new = where(take, {"left": extra["left"], "raw": extra["raw"], "stand": new["stand"]}, new)
                new = where(stop, {"left": extra["stop"], "raw": jp.zeros_like(new["raw"]), "stand": jp.ones_like(stop)}, new)
            new, fresh = {**new, "short": take, "hold": stop}, ~stop
        return {"env": where(mask, {**e, **new, "since": jp.zeros_like(e["since"]), "fresh": fresh}, e),
                "all": s["all"]}

    def reset(self, s, done, fell, new):
        """New episodes where done; fell: those that ended in a fall. new: draw()'s with walked False."""
        s = self._resample(s, done, fell, {k: v for k, v in new.items() if k != "short"})
        e = s["env"]
        zero = {k: jax.tree.map(jp.zeros_like, e[k]) for k in ("vel", "cmd", "command")}
        if "odom" in e:
            zero["odom"] = {**e["odom"], "new": jp.ones_like(e["fresh"])}
        return {"env": where(done, {**e, **zero}, e), "all": s["all"]}
