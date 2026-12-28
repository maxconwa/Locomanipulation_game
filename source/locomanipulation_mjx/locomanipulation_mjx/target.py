"""Training for walking to a target (x, y, heading) on the floor (train.py --target). The default is none of it: cfg then has
no "target" key and nothing here is used.

The legs' policy sees the way to the target in the hand goals' stance frame and two speed limits, not a velocity command
(mdp/target_law.py: the frame, the speeds, the inputs). The law's speed is the env's "command": the gait clock, the rewards,
the arms and the critic go on reading that one. It comes from the simulated odometry, never from the true pose.

Two frames: the odometry's is the world shifted by a slow error (x, y, heading). A target is put on the floor where the
odometry says it is; the rewards use that place less the error at that moment, so the policy is paid for what it can know."""
import copy

import jax
import jax.numpy as jp
import numpy as np

from .rewards import cycle_push, feet_fz, standing, term
from .shared import task
from .velocity import VelocityCommand, where, wrap, yaw_of
from .velocity import ahead as moved_on

L, C = task("mdp/target_law"), task("mdp/target_carry")
MIRROR = [1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]  # target_law.inputs of the mirrored robot
STILL, SHORT, LONG, TURN, ROUTE = range(5)
TARGET = dict(
    start_steps=0, ramp_steps=10000,                      # after the warm start's end: every kind of target; target_closeness ramps in
    warm_shares=(0.25, 0.0, 0.5, 0.25, 0.0),              # stand here, short, long, turn on the spot, route
    shares=(0.05, 0.35, 0.25, 0.15, 0.20), cancel_share=0.08,  # cancel: "stop here" while still under way
    warm_long_m=(1.0, 5.0), short_m=(0.03, 0.6), long_m=(0.6, 5.0), axis_share=0.5, own_heading_share=0.5, turn_rad=(0.1, np.pi),
    points=(3, 8), leg_m=(0.5, 1.5), bend_rad=np.pi / 2, next_m=(0.3, 0.6),
    band=4.0, band_steps=40000,                           # "arrived" starts this many times wider and narrows to the law's own over these steps after the warm start
    speed=(0.1, 0.5), turn_speed=(0.2, 1.0), hold_s=(2.0, 6.0), late=2.0,  # late: times the nominal time under way, then the target is replaced
    # a stretch moves a kernel only if at least this much was asked on average (m/s, rad/s), and counts as a hit only if at least
    # this share of it was done over the whole stretch, along what was asked (the sway of each step averages out): else corrections at .15 rad/s let a robot that never turns narrow the turn's kernel to its last stage
    kernel_follows=dict(lin=0.1, ang=0.2, share=0.5, side_count=100),  # side_count: stretches mostly sideways in a window, from which on they count apart
    kernel_window_segments=7000)                          # one walk to a target is judged where velocity commands gave about three stretches
ODOMETRY = dict(every=(3, 10), delay_steps=(2, 15), noise=(0.005, 0.005, 0.005), offset=(0.01, 0.01, 0.01), offset_s=5.0)
# every: policy steps between readings, per episode (33 to 10 Hz). Measured on the real robot over 15 bags: 30 Hz (7 bags 10 Hz),
# delay median 16 to 37 ms, at most 125 ms, noise 1 to 2 mm standing. The offset's size is assumed; real drift that turns the
# position or grows with the way walked is not simulated.


def apply(cfg: dict) -> dict:
    if cfg.get("short_moves"):
        raise ValueError("short moves or targets, not both")
    cfg = copy.deepcopy(cfg)
    here = lambda f, **p: {"func": f"locomanipulation_mjx.target:{f}", "params": p}  # noqa: E731
    seen = lambda f: {**here(f), "func": f"locomanipulation_mjx.observations:{f}", "modifiers": None, "noise": None, "clip": None, "scale": None,  # noqa: E731
                      "history_length": 0, "flatten_history_dim": True}
    cfg["target"] = {**copy.deepcopy(TARGET), "odometry": copy.deepcopy(ODOMETRY)}
    legs, obs = cfg["rewards"]["legs"], cfg["observations"]
    cfg["commands"]["base_velocity"]["kernel_window_segments"] = TARGET["kernel_window_segments"]
    for name in ("track_lin_vel_xy", "track_ang_vel_z"):
        p = legs[name]["params"]
        legs[name] = {**legs[name], **here("track_asked_cycle_exp", command_name=p["command_name"], component=p["component"], still=dict(lin=0.05, ang=0.1))}
    legs["pose_target_linear"] = {**legs["pose_target_linear"], "weight": 6.0, **here("target_closeness", pos_cap=0.6, yaw_cap=0.5, yaw_scale=legs["pose_target_linear"]["params"]["yaw_scale"])}
    legs["pelvis_still_standing"] = {**legs["pose_target"], "weight": 1.0, **here("pelvis_still_standing_exp", command_name="base_velocity", std=0.03)}
    del obs["legs"]["velocity_commands"]
    obs["legs"]["target"], obs["critic"]["target_distance"] = seen("target_way"), seen("target_distance")  # both last
    return cfg


# ---------------------------------------------------------------- rewards

@term(memory=lambda L, p: {"samples": np.zeros((L.window, 6 if p["component"] == "lin_xy" else 2)), "count": np.zeros(())})
def track_asked_cycle_exp(s, L, m, command_name, component, still, wide=None):
    """main's track_velocity_cycle_exp with the asked speed also as its mean over the cycle (it changes all the time), times the share of
    it that is done, along it: 1 for the asked speed, 0 for standing, less than 0 the other way, however little is asked for.
    lin_xy where only a turn is asked for (the target far and beside or behind the robot): the share of the turn instead. Else a robot is
    paid in full for standing there and loses that by turning to the target (the runs of 24 Dec 2026).
    wide (share, std): that share of the pay under a wider kernel, only while a walk is asked for. Under the narrow one alone a robot that walks
    away earns next to nothing less than one that stands, for both are far from the asked speed (robot 58, 25 Dec 2026)."""
    lin = component == "lin_xy"
    both, m = cycle_push(m, jp.concatenate([s.root_vel_b[:, :2], s.command[:, :2], s.root_omega_b[:, 2:3], s.command[:, 2:3]] if lin else [s.root_omega_b[:, 2:3], s.command[:, 2:3]], 1))

    def done(mean, asked, least):
        size = jp.square(asked).sum(1)
        return jp.where(size >= least**2, jp.clip((mean * asked).sum(1) / jp.maximum(size, 1e-9), -1.0, 1.0), 1.0), size >= least**2
    mean, asked = (both[:, :2], both[:, 2:4]) if lin else (both[:, :1], both[:, 1:2])
    share, on = done(mean, asked, still["lin" if lin else "ang"])
    if lin:
        share = jp.where(on, share, done(both[:, 4:5], both[:, 5:6], still["ang"])[0])
    off = jp.square(asked - mean).sum(1)
    pay = jp.exp(-off / (s.lin_vel_std if lin else s.ang_vel_std) ** 2)
    if wide:
        pay = jp.where(on, (1.0 - wide["share"]) * pay + wide["share"] * jp.exp(-off / wide["std"] ** 2), pay)
    return pay * share, m


@term
def target_closeness(s, L, command_name=None, pos_cap=0.6, yaw_cap=0.5, yaw_scale=0.458):
    """0 from pos_cap on, rising linearly to the target, whether walking or standing; the heading (the one the law wants)
    counts as far as the position is right. No step at pos_cap: coming closer always pays."""
    near = 1.0 - jp.minimum(s.pose_error[0], pos_cap) / pos_cap
    return s.change * (pos_cap * near + yaw_scale * (yaw_cap - jp.minimum(jp.abs(s.heading_error[0]), yaw_cap)) * near)


@term
def pelvis_still_standing_exp(s, L, command_name, std):
    return jp.exp(-jp.square(s.root_vel_w[:, :2]).sum(1) / std**2) * standing(s, L)


def _stood(s, L, m):
    """s for which nothing has been asked of the robot without a break."""
    return jp.where(standing(s, L), m["stood"] + L.step_dt, 0.0)


@term(memory=lambda L, p: {"samples": np.zeros((L.window, 1)), "count": np.zeros(()), "stood": np.zeros(())})
def pelvis_turning_standing(s, L, m, std, after):
    """waypoint.py's: 0 for a robot that keeps its heading, towards 1 the faster it turns. The mean rate over a gait cycle: swaying to and fro is
    free. Only after `after` s of standing, a cycle or more: the last correction at a target is a step and may turn."""
    rate, ring = cycle_push(m, s.root_omega_b[:, 2:3])
    stood = _stood(s, L, m)
    return (1.0 - jp.exp(-jp.square(rate[:, 0] / std))) * (stood > after), {**ring, "stood": stood}


@term(memory=lambda L, p: {"stood": np.zeros(())})
def foot_lifted_standing(s, L, m, least, after):
    """waypoint.py's: 1 while a foot carries less than `least` N, after `after` s of standing."""
    stood = _stood(s, L, m)
    return (feet_fz(s) < least).any(1) * (stood > after), {"stood": stood}


# ---------------------------------------------------------------- the command

def new_at(key, n, r):
    return jax.random.uniform(jax.random.fold_in(key, 82), (n,), minval=r[0], maxval=r[1])


class TargetCommand(VelocityCommand):
    """Its state's "env" has the parent's fields where others read them: command (the law's speed), raw (before the limits on
    its change), stand (arrived), target (the floor pose the rewards use), fresh (a new episode: no target yet)."""

    def __init__(self, cfg, step_dt):
        super().__init__(cfg, step_dt)
        self.follows = cfg["target"]["kernel_follows"]
        self.t, self.o, self.eps, self.K = cfg["target"], cfg["target"]["odometry"], cfg["zero_cmd_eps"], cfg["target"]["points"][1]
        # waypoint.py's; else none
        law = self.t.get("law") or {}
        self.law, self.final, self.near = {k: law[k] for k in ("gain", "slowest", "near") if k in law}, {k: law[k] for k in ("tries", "final", "reopen") if k in law}, law.get("near") or (L.STOP, L.START, L.STOP_TURN, L.START_TURN)
        self.carry, self.faults, self.fixed = self.t.get("carry"), self.t.get("faults"), self.t.get("kernels_fixed", False)
        self.losing, self.slow, self.plain = self.t.get("losing"), self.o.get("slow"), self.t.get("plain")
        self.longest = max(self.o["delay_steps"][1], self.slow["delay_steps"][1] if self.slow else 0)

    def init(self, n):
        s, z = super().init(n), lambda *x: jp.zeros((n, *x))
        no = jp.zeros(n, bool)
        s["env"] |= {
            "on": jp.zeros((n, 2), bool), "limits": jp.ones((n, 2)) * jp.array([0.5, 1.0]), "way": z(3), "ahead": z(),  # ahead: the route after this point
            "points": z(self.K, 2), "end": z(), "count": jp.ones(n, jp.int32), "at": jp.zeros(n, jp.int32), "next": z(), "shift": z(3),
            "age": z(), "deadline": z(), "hold": z(), "cancel": z(), "wait": no, "kind": jp.zeros(n, jp.int32),
            "odom": {"past": z(self.longest + 1, 3), "offset": z(3), "read": z(3), "yaw": z(), "due": jp.zeros(n, jp.int32),
                     "every": jp.ones(n, jp.int32), "delay": jp.zeros(n, jp.int32)},
            "width": jp.ones((n, 2)) * 100.0, "been": no, "ended": no, "missed": no, "lost": no, "restart": no, "arrived": no, "miss": z(2), "follow": z(3, 3), "seg_axes": z(2), "seg_done": z(2), "seg_want": z(2)}
        if self.faults:
            s["env"]["odom"]["blind"] = z()  # s without a reading still to come
        if self.final:
            s["env"] |= {"tried": z(), "quiet": z(), "off": z(), "reopened": no}
        if self.carry:
            s["env"]["carry"] = {**C.none(n, jp), "around": z()}
        if self.losing:
            s["env"] |= {"lose": z(), "without": no}  # when the target is taken away; whether there is none now
        if self.plain:
            s["env"] |= {"plain": no, "speed": z(3), "take": z()}  # driven by a plain speed, that speed, and when one takes over from a target
        s["all"]["counts"]["side"] = jp.zeros_like(s["all"]["counts"]["lin"])
        return s

    # ------------------------------------------------------------ what the rewards and the observations read

    def _true_way(self, e, root_pos, root_quat):
        return L.way(jp.concatenate([root_pos[:, :2], yaw_of(root_quat)[:, None]], 1), e["target"], xp=jp)

    def pose_error(self, s, root_pos, root_quat):
        """With a plain speed the place counts while it stands, as in main; walking it has none to be at."""
        dist, yaw, active = super().pose_error(s, root_pos, root_quat)
        if self.plain:
            walks = s["env"]["plain"] & ~s["env"]["stand"]
            dist, yaw = jp.where(walks, 0.0, dist), jp.where(walks, 0.0, yaw)
        return dist, yaw, active

    def heading_error(self, s, root_quat, root_pos=None):
        e = s["env"]
        error = L.turn_wanted(self._true_way(e, root_pos, root_quat), e["ahead"], jp)[0]
        going = ~e["stand"] & ~e["fresh"] & (jp.linalg.norm(e["raw"][:, :2], axis=1) >= self.c["heading_hold_min_speed"])
        going &= jp.abs(e["raw"][:, 2]) <= self.c["heading_hold_max_wz"]
        if self.plain:  # main's: the heading its speeds add up to, where it walks straight on or stands
            error = jp.where(e["plain"], self._yaw_error(s, root_quat) * (going | e["stand"]), error)
        return error, going

    def target_error(self, s, root_pos, root_quat):
        """(N, 10) for the critic: the policy's 8 inputs from the true pose, arrived, and the time on this target over its limit; with waypoint.py's carry its force too."""
        e = s["env"]
        seen = L.inputs(self._true_way(e, root_pos, root_quat) * ~e["fresh"][:, None], e["limits"], jp)
        if self.plain:  # standing at a plain speed of 0: the way back to its place, which the policy isn't told; the limits stay 0
            back = seen * jp.array([1.0] * 6 + [0.0] * 2) * e["stand"][:, None]
            seen = jp.where(e["plain"][:, None], back, seen)
        hidden = [C.force(e["carry"], jp)] if self.carry else []
        return jp.concatenate([seen, e["stand"][:, None], jp.minimum(e["age"] / jp.maximum(e["deadline"], 1.0), 1.0)[:, None], *hidden], 1)

    def carried(self, s):
        """(N, 2) the hidden force after a stop, forward and left, as a share of the weight."""
        return C.force(s["env"]["carry"], jp)

    def odometry(self, s):
        e = s["env"]
        seen = L.inputs(e["way"], e["limits"], jp)
        if self.plain:  # a lost target is then the same as a plain speed of 0
            none = e["plain"] | e["without"] if self.losing else e["plain"]
            seen = jp.where(none[:, None], L.nothing(none.shape[0], jp), seen)
        return seen

    # ------------------------------------------------------------ draws

    def draw(self, key, n, walked):
        t, o, k = self.t, self.o, jax.random.split(key, 24)
        u = lambda i, r, *shape: jax.random.uniform(k[i], (n, *shape), minval=r[0], maxval=r[1])  # noqa: E731
        whole = lambda i, r: jax.random.randint(k[i], (n,), r[0], r[1] + 1)  # noqa: E731
        any_way, sign = u(0, (-np.pi, np.pi)), jp.where(u(1, (0, 1)) < 0.5, 1.0, -1.0)
        bearing = jp.where(u(2, (0, 1)) < t["axis_share"], jp.round(any_way / (np.pi / 4)) * (np.pi / 4), any_way)
        own = u(3, (-np.pi, np.pi)) * (u(4, (0, 1)) < t["own_heading_share"])
        single = lambda d, yaw: jp.stack([d * jp.cos(bearing), d * jp.sin(bearing), yaw], 1)  # noqa: E731
        size, zero = u(5, (0, 1)), jp.zeros(n)
        log = jp.exp(np.log(t["short_m"][0]) + size * np.log(t["short_m"][1] / t["short_m"][0]))
        rel = jp.stack([jp.zeros((n, 3)), single(log, 0.15 * own * (u(6, (0, 1)) < 0.5)), single(t["long_m"][0] + size * (t["long_m"][1] - t["long_m"][0]), own),
                        single(zero, sign * (t["turn_rad"][0] + size * (t["turn_rad"][1] - t["turn_rad"][0])))], 1)
        warm = single(t["warm_long_m"][0] + size * (t["warm_long_m"][1] - t["warm_long_m"][0]), own)
        # a route: legs with a bend between two of them; the points after its last one repeat it
        count = whole(7, t["points"])
        there = jp.arange(self.K) < count[:, None]
        bends = u(8, (-t["bend_rad"], t["bend_rad"]), self.K) * there
        heading = jp.cumsum(bends, 1)
        legs = (u(9, t["leg_m"], self.K) * there)[..., None] * jp.stack([jp.cos(heading), jp.sin(heading)], -1)
        more, extra = {}, jax.random.split(jax.random.fold_in(key, 78), 9) if self.faults or self.carry else None  # keys of their own: the numbers above stay the same
        v = lambda i, r=(0.0, 1.0), *shape: jax.random.uniform(extra[i], (n, *shape), minval=r[0], maxval=r[1])  # noqa: E731
        if self.faults:
            f, a, r = self.faults, v(0, (-np.pi, np.pi)), v(1, self.faults["jump_m"])
            more["faults"] = {"drop": v(2) < f["drop_rate"] * self.dt, "drop_s": v(3, f["drop_s"]), "jump": v(4) < f["jump_rate"] * self.dt, "start_jump": v(5) < f["start_jump"],
                              "by": jp.stack([r * jp.cos(a), r * jp.sin(a), 0.0 * r], 1)}
        if self.carry:
            more["carry"] = {"episode": v(6), "u": v(7, (0.0, 1.0), 4), "normal": jax.random.normal(extra[8], (n, 2))}
        own = jax.random.split(jax.random.fold_in(key, 79), 5)  # as above
        if self.losing:
            f, w = self.losing, lambda i, r: jax.random.uniform(own[i], (n,), minval=r[0], maxval=r[1])  # noqa: E731
            more["losing"] = {"on": w(0, (0.0, 1.0)) < f["share"], "at": w(1, f["at"]), "hold": w(2, f["hold_s"])}
        if self.plain:
            chance = jax.random.uniform(jax.random.fold_in(key, 81), (4, n))
            more["plain"] = {**super().draw(jax.random.fold_in(key, 80), n, walked), "starts": chance[0] < self.plain["share"], "leaves": chance[1] < self.plain["leaves"],
                             "comes": chance[2] < self.plain["comes"], "takes": chance[3] < self.plain["takes"], "at": new_at(key, n, self.plain["at"])}
        hold = u(14, t["hold_s"])
        if t.get("stands"):  # a share of the targets is held for much longer
            pick, size = jax.random.uniform(jax.random.fold_in(key, 83), (2, n))
            low, high = t["stands"]["hold_s"]
            hold = jp.where(pick < t["stands"]["share"], low + size * (high - low), hold)
        delay = whole(21, o["delay_steps"])
        if self.slow:  # some episodes with readings that come much later
            low, high = self.slow["delay_steps"]
            delay = jp.where(jax.random.uniform(own[3], (n,)) < self.slow["share"], jax.random.randint(own[4], (n,), low, high + 1), delay)
        return {**more, "rel": rel, "warm_long": warm, "route": jp.cumsum(legs, 1), "route_end": wrap(heading[:, -1]), "count": count, "pick": u(10, (0, 1)),
                "limits": jp.stack([u(11, t["speed"]), u(12, t["turn_speed"])], 1), "next": u(13, t["next_m"]), "hold": hold,
                "wait": u(15, self.c["resampling_time_range"]), "cancels": u(16, (0, 1)) < t["cancel_share"], "cancel": u(17, (0.1, 0.9)),
                "odom": {"noise": jax.random.normal(k[18], (n, 3)), "offset": jax.random.normal(k[19], (n, 3)), "every": whole(20, o["every"]),
                         "delay": delay, "phase": whole(22, (0, o["every"][1]))}}

    # ------------------------------------------------------------ one policy step

    def _read(self, e, pose, new, faults=None):
        """The odometry's reading after this step; a new episode starts with a fresh one."""
        o, c = e["odom"], self.o
        first = {"past": jp.broadcast_to(pose[:, None], o["past"].shape), "offset": np.array(c["offset"]) * new["offset"], "every": new["every"],
                 "delay": new["delay"], "due": jp.zeros_like(o["due"])}
        o = where(e["fresh"], {**o, **first}, o)
        past = jp.concatenate([pose[:, None], o["past"][:, :-1]], 1)
        stay = np.exp(-self.dt / c["offset_s"])
        offset = jp.where(e["fresh"][:, None], o["offset"], stay * o["offset"] + np.sqrt(1.0 - stay**2) * np.array(c["offset"]) * new["offset"])
        late, due = jp.take_along_axis(past, o["delay"][:, None, None], 1)[:, 0], o["due"] <= 0
        if faults:  # a dropout: what is due comes when it is over
            blind = jp.where(e["fresh"], 0.0, jp.where(faults["drop"] & (o["blind"] <= 0.0), faults["drop_s"], jp.maximum(o["blind"] - self.dt, 0.0)))
            o, due = {**o, "blind": blind}, due & (blind <= 0.0)
        wait = jp.where(e["fresh"], new["phase"] % o["every"], o["every"] - 1)
        return {**o, "past": past, "offset": offset, "read": jp.where(due[:, None], late + offset + np.array(c["noise"]) * new["noise"], o["read"]),
                "yaw": jp.where(due, late[:, 2], o["yaw"]), "due": jp.where(due, wait, o["due"] - 1)}

    def _jump(self, o, faults, given):
        """A jump of the readings. It comes after a target given in this step was put on the floor, so it shifts the readings against
        that target and can't be lost with the old one. From then on it is part of the slow error, which forgets it; in a dropout it shows with the next reading."""
        by = faults["by"] * (faults["jump"] | (given & faults["start_jump"]))[:, None]
        return {**o, "offset": o["offset"] + by, "read": o["read"] + by * (o["blind"] <= 0.0)[:, None]}

    def _new_target(self, e, here, new, stop, practice):
        """here: the robot's stance frame in the odometry's. stop: "stay here" instead of the drawn target."""
        n, t, K = here.shape[0], self.t, self.K
        edges = jp.where(practice, jp.cumsum(jp.array(t["shares"])), jp.cumsum(jp.array(t["warm_shares"])))
        kind = jp.minimum((new["pick"][:, None] >= edges).sum(1), ROUTE).astype(jp.int32)
        kind = jp.where(stop, STILL, kind)
        rel = jp.take_along_axis(new["rel"], jp.minimum(kind, TURN)[:, None, None], 1)[:, 0]
        rel = jp.where(((kind == LONG) & ~practice)[:, None], new["warm_long"], rel)
        rel = jp.where((kind == STILL)[:, None], L.stay(e["command"], jp), rel)
        route = kind == ROUTE
        points = jp.where(route[:, None, None], new["route"], rel[:, None, :2])
        count = jp.where(route, new["count"], 1)
        length = jp.linalg.norm(jp.diff(points, axis=1), axis=2).sum(1)
        bends = jp.where(route, 1.5 * count, 0.0)  # s, on top: slowing at each corner
        nominal = L.nominal(jp.concatenate([points[:, 0], jp.where(route, 0.0, rel[:, 2])[:, None]], 1), new["limits"], length, jp, **self.law) + bends
        cos, sin = jp.cos(here[:, 2])[:, None], jp.sin(here[:, 2])[:, None]
        floor = here[:, None, :2] + jp.stack([cos * points[..., 0] - sin * points[..., 1], sin * points[..., 0] + cos * points[..., 1]], -1)
        assert floor.shape == (n, K, 2)
        # "arrived" may be wider early on, but never more than a third of the way or turn asked for: else a short move is over at birth
        far, turn = jp.linalg.norm(points[:, 0], axis=1) + length, jp.abs(rel[:, 2])
        more = {"lose": jp.where(practice & new["losing"]["on"] & ~stop, new["losing"]["at"] * nominal, jp.inf), "without": jp.zeros(n, bool)} if self.losing else {}
        if self.plain:
            more["take"] = jp.where(practice & new["plain"]["takes"] & ~stop, new["plain"]["at"] * nominal, jp.inf)
        width = jp.stack([jp.where((kind == STILL) | (kind == TURN), 100.0, far / 3.0 / self.near[0]), jp.where(kind == TURN, turn / 3.0 / self.near[2], 100.0)], 1)
        return {**more, "width": jp.maximum(width, 1.0), "been": jp.zeros(n, bool), "points": floor, "end": wrap(here[:, 2] + jp.where(route, new["route_end"], rel[:, 2])), "count": count, "at": jp.zeros(n, jp.int32),
                "next": new["next"], "limits": new["limits"], "shift": e["odom"]["offset"], "age": jp.zeros(n), "deadline": t["late"] * nominal,
                "hold": jp.where(e["wait"] | (kind == STILL), new["wait"], new["hold"]), "kind": kind, "on": jp.broadcast_to((kind != STILL)[:, None], (n, 2)),
                "cancel": jp.where(practice & new["cancels"] & ~stop, new["cancel"] * nominal, jp.inf), "since": jp.zeros(n)}

    def step(self, s, root_pos, root_quat, vel, step, new, practice=False, band=1.0):
        """After the physics and the resets, in this order: the metrics of the speed asked until now, the reading, a new target
        where one is due, the next point of a route, the way there, the speed asked from now on."""
        e, dt = s["env"], self.dt
        mean, v = cycle_push(e["vel"], vel)
        asked, cmd = cycle_push(e["cmd"], e["command"])
        # for the log, forwards, sideways and turning apart, where enough is asked: how much is asked, how much of it is done, and whether the right way
        on3 = jp.abs(asked) >= jp.array([self.follows["lin"], self.follows["lin"], self.follows["ang"]])
        follow = jp.stack([jp.abs(asked), mean * jp.sign(asked), (mean * asked > 0.0).astype(mean.dtype)], 1) * on3[:, None]
        moving = (jp.linalg.norm(e["command"], axis=1) >= self.eps).astype(mean.dtype)
        size = jp.stack([jp.linalg.norm(e["command"][:, :2], axis=1), jp.zeros_like(moving), jp.abs(e["command"][:, 2])], 1)
        e = {**e, "follow": follow, "vel": v, "cmd": cmd, "seg_steps": e["seg_steps"] + moving, "since": e["since"] + 1.0, "seg_cmd": e["seg_cmd"] + size * moving[:, None],
             "seg_done": e["seg_done"] + moving[:, None] * jp.stack([(mean * asked)[:, :2].sum(1), (mean * asked)[:, 2]], 1),
             "seg_want": e["seg_want"] + moving[:, None] * jp.stack([jp.square(asked[:, :2]).sum(1), jp.square(asked[:, 2])], 1),
             "seg_axes": e["seg_axes"] + jp.abs(e["command"][:, :2]) * moving[:, None],
             "seg_xy": e["seg_xy"] + moving * jp.linalg.norm(asked[:, :2] - mean[:, :2], axis=1),
             "seg_yaw": e["seg_yaw"] + moving * jp.abs(asked[:, 2] - mean[:, 2]), "age": e["age"] + dt * ~e["stand"], "hold": e["hold"] - dt * (e["stand"] | e["plain"] if self.plain else e["stand"])}
        s = {"env": e, "all": {**s["all"], "ring": self._sample({"env": e, "all": s["all"]}, mean, step)}}
        pose = jp.concatenate([root_pos[:, :2], yaw_of(root_quat)[:, None]], 1)
        e = {**e, "odom": self._read(e, pose, new["odom"], new.get("faults"))}
        read = e["odom"]["read"]
        here = jp.concatenate([read[:, :2], (read[:, 2] + wrap(pose[:, 2] - e["odom"]["yaw"]))[:, None]], 1)
        # -- the target
        old = ~e["fresh"]
        ended, missed = old & (e["stand"] | e["plain"] if self.plain else e["stand"]) & (e["hold"] <= 0.0), old & ~e["stand"] & (e["age"] > e["deadline"])
        stop = old & ~e["stand"] & ~missed & (e["age"] > e["cancel"])
        if self.plain:
            take = old & ~e["stand"] & ~e["plain"] & ~missed & ~stop & (e["age"] > e["take"])
        if self.losing:
            lose = old & ~e["stand"] & ~missed & ~stop & (e["age"] > e["lose"])
            if self.plain:
                lose &= ~take
            stop, limits = stop | lose, e["limits"]  # the rewards count from "stay here", where braking ends; the policy sees nothing of it
        way = self._true_way(e, root_pos, root_quat)
        miss = jp.stack([jp.linalg.norm(way[:, :2], axis=1), jp.abs(way[:, 2])], 1)
        due = e["fresh"] | ended | missed | stop
        if self.plain:  # which kind of command the next one is; at the pre-pose starts none is plain
            k = new["plain"]
            plain = jp.where(e["fresh"], k["starts"] & ~e["wait"], jp.where(e["plain"], ~k["leaves"], k["comes"] & ~stop) | take) & practice
            due |= take
        real, been = e["kind"] != STILL, e["been"]  # "stay here" is all but free: not counted
        e = where(due, {**e, **self._new_target(e, here, new, stop | (e["fresh"] & e["wait"]), practice)}, e)
        if self.losing:
            e = {**e, "without": jp.where(due, lose, e["without"]), "limits": jp.where(lose[:, None], limits, e["limits"]), "hold": jp.where(lose, new["losing"]["hold"], e["hold"])}
        if self.plain:
            now, inf = due & plain, jp.inf
            e = {**e, "plain": jp.where(due, plain, e["plain"]), "speed": jp.where(now[:, None], k["raw"], e["speed"]), "hold": jp.where(now, k["left"], e["hold"]),
                 "kind": jp.where(now, STILL, e["kind"]), **{x: jp.where(now, inf, e[x]) for x in ("deadline", "cancel", "take", *(["lose"] if self.losing else []))}}
        if self.faults:
            e = {**e, "odom": self._jump(e["odom"], new["faults"], due)}
            here = here.at[:, :2].set(e["odom"]["read"][:, :2])
        rows = jp.arange(pose.shape[0])
        near = jp.linalg.norm(e["points"][rows, e["at"]] - here[:, :2], axis=1) < e["next"]
        at = e["at"] + (near & (e["at"] < e["count"] - 1))
        legs = jp.diff(e["points"], axis=1)
        ahead = (jp.linalg.norm(legs, axis=2) * (jp.arange(self.K - 1) >= at[:, None])).sum(1)
        last, leg = at >= e["count"] - 1, legs[rows, jp.minimum(at, self.K - 2)]
        yaw = jp.where(last, e["end"], jp.arctan2(leg[:, 1], jp.where(last, 1.0, leg[:, 0])))
        target = jp.concatenate([e["points"][rows, at], yaw[:, None]], 1)
        # -- the way there and the speed
        way = L.way(here, target, xp=jp)
        raw, on = L.wanted(way, ahead, e["on"], e["limits"], jp, jp.minimum(e["width"], band), **self.law)
        if self.losing:  # as GOLEM's walk_target.py in its states "lost" and "strayed": a way of 0, no speed, the limits as they were
            none = e["without"][:, None]
            way, raw, on = jp.where(none, 0.0, way), jp.where(none, 0.0, raw), on & ~none
        if self.plain:
            none = e["plain"][:, None]
            way, on, ahead = jp.where(none, 0.0, way), on & ~none, jp.where(e["plain"], 0.0, ahead)
        if self.final:  # as evals/common/target_walk.py: out of corrections, or arrived for so long that the move is over
            stood, (off, off_turn, off_s) = s["env"]["stand"] & ~due, self.final["reopen"]
            over = stood & (e["quiet"] >= self.final["final"] - 1e-4)
            away = jp.where(over & ((jp.linalg.norm(way[:, :2], axis=1) > off) | (jp.abs(way[:, 2]) > off_turn)), e["off"] + dt, 0.0)
            again = away >= off_s - 1e-4
            rest = (stood & ~again & (over | (e["tried"] >= self.final["tries"])))[:, None]
            raw, on = jp.where(rest, 0.0, raw), on & ~rest
            e = {**e, "off": jp.where(again, 0.0, away), "reopened": again, "tried": jp.where(due | again, 0.0, e["tried"] + (stood & on.any(1))), "quiet": jp.where(on.any(1), 0.0, jp.where(due, 0.0, e["quiet"]) + dt)}
        command, arrived = L.follow(e["command"], raw, dt, jp), ~on.any(1)
        target = target - e["shift"]
        if self.plain:  # main's: the speed through its low-pass; the place is where that speed takes it from here
            raw = jp.where(none, e["speed"], raw)
            command = jp.where(none, e["command"] + self.alpha * (raw - e["command"]), command)
            target = jp.where(none, moved_on(jp.where(due[:, None], pose, s["env"]["target"]), command, dt), target)
            arrived = jp.where(e["plain"], (e["speed"] == 0.0).all(1), arrived)
        if self.carry:
            c, k = e["carry"], new["carry"]
            c = {**c, "around": jp.where(s["env"]["fresh"], C.episode(self.carry, k["episode"], k["normal"][:, 0], jp), c["around"])}
            stop = (raw == 0.0).all(1) & (e["raw"] != 0.0).any(1)
            e = {**e, "carry": {**c, **C.step(self.carry, c, stop, c["around"], k["u"], k["normal"][:, 1], dt, jp)}}
        e = {**e, "at": at, "ahead": ahead, "way": way, "on": on, "raw": raw, "command": command, "stand": arrived,
             "target": target, "been": e["been"] | arrived, "ended": ended & real, "missed": missed & real, "lost": missed & real & been, "miss": miss, "arrived": arrived & (due | ~s["env"]["stand"]),
             "restart": ~arrived & ~due & s["env"]["stand"], "fresh": jp.zeros_like(due), "wait": jp.zeros_like(due)}
        if self.losing:
            e["arrived"] = e["arrived"] & ~e["without"]
        if self.plain:
            e["arrived"] = e["arrived"] & ~e["plain"]
        # -- a stretch of walking is judged when it ends, by the speeds asked during it
        count = jp.maximum(e["seg_steps"], 1.0)[:, None]
        judged = self._end_segments({"env": {**e, "seg_cmd": e["seg_cmd"] / count}, "all": s["all"]}, e["arrived"] | due, jp.zeros_like(due))
        clear = (e["arrived"] | due)[:, None]
        return {"env": {**judged["env"], "seg_cmd": jp.where(clear, 0.0, e["seg_cmd"])}, "all": judged["all"]}

    def reset(self, s, done, fell, new):
        """New episodes where done: the next step() gives them their reading and target. new is not used."""
        e = s["env"]
        count = jp.maximum(e["seg_steps"], 1.0)[:, None]
        s = self._end_segments({"env": {**e, "seg_cmd": e["seg_cmd"] / count}, "all": s["all"]}, done, fell)
        e = {**s["env"], "seg_cmd": e["seg_cmd"]}
        zero = {k: jax.tree.map(jp.zeros_like, e[k]) for k in ("vel", "cmd", "command", "raw", "way", "since", "seg_cmd", "age", "stand", "wait", "ahead", "on")}
        if self.carry:
            zero["carry"] = {**C.none(done.shape[0], jp), "around": jp.zeros_like(e["age"])}
        return {"env": where(done, {**e, **zero, "fresh": jp.ones_like(e["fresh"])}, e), "all": s["all"]}
