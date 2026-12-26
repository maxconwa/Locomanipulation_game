"""The arms' wrist goals (main's mdp/commands.py ArmTargetsCommand): draws from the reachable pool, segment moves, the goal
curriculum, the goals riding on the stance frame, and their joint solutions.

Main draws for however many envs need a goal; here a step serves at most `slots` envs, new episodes first, and the rest
wait a step on what they have (a new episode on the rest pose). Two differences follow from drawing inside the step, both
of one step: a new episode's goal starts with age 0 where main's has 0.01 s, and a queue longer than the slots waits.

The pool is main's own file (arm_goal_pool.pt), built by main's code."""
import jax
import jax.numpy as jp
import numpy as np

from .kinematics import Arms, matrix_from_quat, mv
from .maths import quat_apply, quat_mul, quat_unique, relative, yaw_quat
from .velocity import where


def apply(pos, quat, pose):
    """(pos, quat) o pose for (N, 3), (N, 4), (N, 2, 7)."""
    return jp.concatenate([pos[:, None] + quat_apply(quat[:, None], pose[..., :3]),
                           quat_mul(jp.broadcast_to(quat[:, None], pose[..., 3:].shape), pose[..., 3:])], -1)


def to_frame(pos, quat, pose):
    """(pos, quat)^-1 o pose, qw >= 0."""
    p, q = relative(pos[:, None], jp.broadcast_to(quat[:, None], pose[..., 3:].shape), pose[..., :3], pose[..., 3:])
    return jp.concatenate([p, quat_unique(q)], -1)


def rotation_angle(a, b):
    """The angle between two orientations (quat_error_magnitude)."""
    q = quat_mul(a, b * jp.array([1.0, -1, -1, -1], b.dtype))
    return 2.0 * jp.arctan2(jp.linalg.norm(q[..., 1:], axis=-1), jp.abs(q[..., 0]))


class ArmGoals:
    def __init__(self, cfg: dict, pool: dict, soft_limits: dict, default_q: np.ndarray, step_dt: float, slots: int = 96,
                 arms: Arms | None = None):
        """pool: main's file. soft_limits: joint -> (low, high), main's soft_joint_pos_limits. default_q: (15,)."""
        self.c = c = cfg["commands"]["arm_targets"]
        fixed = dict(arm_goal_prob=1.0, warm_start_goals=True, warm_start_goals_frozen=False, warm_start_torso_hold=True,
                     wait_for_release=True, draw_from_last=True, use_torso=True, curriculum=True, curriculum_fixed_level=0,
                     curriculum_standing_only=False, unified_roll_deg=180.0)
        other = {k: c[k] for k, v in fixed.items() if c[k] != v}
        if other or c["goal_widen"]["enabled"]:
            raise NotImplementedError(f"arm goals with {other or 'goal_widen'}")
        self.dt, self.slots, self.arms = step_dt, slots, arms or Arms()
        self.default = np.asarray(default_q, np.float64)
        names = [c["torso_joint_name"], *c["joint_names"][0], *c["joint_names"][1]]
        low, high = np.array([soft_limits[n] for n in names], np.float64).T
        low, high = low + c["joint_range_margin"], high - c["joint_range_margin"]
        for i, n in enumerate(names):
            low[i], high[i] = (c["solve_limit_overrides"] or {}).get(n, (low[i], high[i]))
            if n in (c["solve_clip"] or {}):
                low[i], high[i] = max(low[i], c["solve_clip"][n][0]), min(high[i], c["solve_clip"][n][1])
        self.low, self.high = low, high
        self._load(pool)

    def _load(self, pool):
        """Each arm's rows sorted by the torso angle they were reached with, and what decides whether one is eligible."""
        want = [*np.round(self.low, 6), *np.round(self.high, 6)]
        if not np.allclose(want, pool["settings"]["low"] + pool["settings"]["high"], atol=2e-6):
            raise ValueError("the goal pool was built with other joint limits")
        if pool["settings"].get("curriculum_raise", 0.0) != self.c["curriculum_raise"]:
            raise ValueError(f"the goal pool was built with curriculum_raise {pool['settings'].get('curriculum_raise', 0.0)}, the config has {self.c['curriculum_raise']}")
        c, a = self.c, lambda x: np.asarray(x.cpu())
        self.drops, self.rest = np.array(pool["drops"]), a(pool["rest_pose"]).astype(np.float64)
        rows = []
        for arm in range(2):
            order = np.argsort(a(pool["joints"][arm])[:, 0], kind="stable")
            pose, joints, mask = (a(pool[k][arm])[order] for k in ("poses", "joints", "masks"))
            R = np.asarray(matrix_from_quat(jp.asarray(pose[:, 3:])))
            up, approach = (np.degrees(np.arccos(np.clip(R[:, i, i], -1, 1))) for i in (2, 0))
            rows.append({"pose": pose, "joints": joints, "mask": mask.astype(np.int32), "torso": joints[:, 0],
                         "pinch_z": pose[:, 2] + (R @ self.arms.grasp_offset[arm])[:, 2], "angle": np.maximum(up, approach),
                         "pos": pose[:, :3] * [1.0, 1.0 if arm == 0 else -1.0, 1.0]})
        self.pool = {k: jp.asarray(np.stack([r[k] for r in rows]), jp.int32 if k == "mask" else None) for k in rows[0]}
        self.box = np.array(c["warm_start_goal_box"])

    # ------------------------------------------------------------ the pool

    def pinch_top(self, level):
        """The highest pinch point a goal may have at this level (m, stance frame)."""
        c = self.c
        return c["unified_pinch_z"][1] + (level - 1) / max(c["curriculum_levels"] - 1, 1) * c["curriculum_raise"]

    def eligible(self, level, scale):
        """(2, rows): what a goal may be drawn from at this curriculum level and warm-start scale (0 -> 1); and the
        pelvis drops allowed, as bits."""
        c, p = self.c, self.pool
        max_drop = (level - 1) / max(c["curriculum_levels"] - 1, 1) * c["curriculum_drop"]
        allowed = ((jp.asarray(self.drops) <= max_drop + 1e-6) * (1 << np.arange(len(self.drops)))).sum().astype(jp.int32)
        ok = (p["pinch_z"] >= c["unified_pinch_z"][0] - max_drop - 1e-6) & ((p["mask"] & allowed) != 0)
        if c["curriculum_raise"]:
            ok &= p["pinch_z"] <= self.pinch_top(level) + 1e-6
        full, mid = scale >= 1.0, float(np.clip(self.default[0], self.low[0], self.high[0]))
        tol = jp.maximum(c["warm_start_goal_torso_tol"], scale * max(self.high[0] - mid, mid - self.low[0]))
        keep = lambda ok, more: jp.where((ok & more).any(1, keepdims=True), ok & more, ok)  # noqa: E731
        ok = keep(ok, full | (jp.abs(p["torso"] - self.default[0]) <= tol))
        s = jp.minimum(jp.floor(scale * 100 + 1e-4), 100) / 100  # main's steps of 1 %
        cone = c["warm_start_goal_cone_deg"] + s * (180.0 - c["warm_start_goal_cone_deg"])
        low, high = self.box[:, 0], self.box[:, 1]
        inside = ((p["pos"] >= low - s * (low + 2.0)) & (p["pos"] <= high + s * (2.0 - high))).all(-1)
        return keep(ok, (s >= 1.0) | ((p["angle"] <= cone) & inside)), allowed

    def draw_pairs(self, key, ok, shape):
        """(2, *shape) sorted-pool rows: a lead arm's uniform among its eligible rows, the other's among those whose torso
        angle is within pair_torso_tol of it, the nearest one when none is (draw_torso_pairs)."""
        k, n = jax.random.split(key, 3), int(np.prod(shape))
        count = jp.cumsum(ok, 1)                                      # eligible rows up to and including each
        before = jp.concatenate([jp.zeros((2, 1), count.dtype), count], 1)  # and strictly before position i
        at = lambda arm, rank: jp.where(arm == 0, jp.searchsorted(count[0], rank, side="right"),  # noqa: E731
                                        jp.searchsorted(count[1], rank, side="right"))
        total, torso, tol = count[:, -1], self.pool["torso"], self.c["pair_torso_tol"]
        a = jax.random.randint(k[0], (n,), 0, 2)
        b = 1 - a
        draw = lambda u, m: jp.minimum((u * m).astype(jp.int32), jp.maximum(m - 1, 0))  # noqa: E731
        i = at(a, draw(jax.random.uniform(k[1], (n,)), total[a]))
        t = torso[a, i]
        rank = lambda x, side: before[b, jp.where(b == 0, jp.searchsorted(torso[0], x, side=side),  # noqa: E731
                                                  jp.searchsorted(torso[1], x, side=side))]
        lo, hi, here = rank(t - tol, "left"), rank(t + tol, "right"), rank(t, "left")
        above, below = at(b, jp.minimum(here, total[b] - 1)), at(b, jp.maximum(here - 1, 0))
        nearest = jp.where(jp.abs(torso[b, below] - t) < jp.abs(torso[b, above] - t), below, above)
        j = jp.where(hi > lo, at(b, lo + draw(jax.random.uniform(k[2], (n,)), hi - lo)), nearest)
        return jp.where(jp.arange(2)[:, None] == a, i, j).reshape(2, *shape)

    def _drop(self, mask):
        bits = (mask[..., None] >> np.arange(len(self.drops))) & 1
        return jp.where(bits.any(-1), jp.asarray(self.drops)[bits.argmax(-1)], 0.0)

    def bounds(self, scale):
        """The solves' joint bounds, the torso's range scaled about its default."""
        mid = np.clip(self.default[0], self.low[0], self.high[0])
        s, low, high = jp.clip(scale, 0.0, 1.0), jp.asarray(self.low), jp.asarray(self.high)
        return low.at[0].set(mid + s * (self.low[0] - mid)), high.at[0].set(mid + s * (self.high[0] - mid))

    # ------------------------------------------------------------ draws for a fixed number of envs

    def special(self, key, ok, k, m, r):
        """cfg["more"], for shares of the fresh goals: "near", pairs with both wrists behind x, all bands of height alike; "postures", given
        joint angles with some noise, no pelvis drop. r: the pairs drawn as always, which all other goals keep.
        -> the pairs, which goals are postures, and those postures' joints (k, m, 15)."""
        c, p, i = self.c["more"], self.pool, jax.random.split(jax.random.fold_in(key, 1), 5)
        u, near, post = jax.random.uniform(i[0], (m,)), c["near"], c["postures"]
        band = jp.where((u >= post["share"]) & (u < post["share"] + near["share"]), jax.random.randint(i[1], (m,), 0, len(near["heights"])), -1)
        for b, (low, high) in enumerate(near["heights"]):
            these = ok & (p["pos"][..., 0] < near["x"]) & (p["pos"][..., 2] >= low) & (p["pos"][..., 2] < high)
            these = jp.where(these.any(1).all(), these, ok)
            r = jp.where(band == b, self.draw_pairs(jax.random.fold_in(i[2], b), these, (k, m)), r)
        which = jax.random.choice(i[3], len(post["joints"]), (m,), p=jp.asarray(post["weights"]) / sum(post["weights"]))
        q = jp.asarray(post["joints"], p["joints"].dtype)[which] + post["noise"] * jax.random.normal(i[4], (k, m, 15), p["joints"].dtype)
        return r, u < post["share"], jp.clip(q, jp.asarray(self.low, q.dtype), jp.asarray(self.high, q.dtype))

    def fresh(self, key, m, level, scale):
        """m goals from the pool: poses in the stance frame (m, 2, 7), their joint solution (m, 15), pelvis drops (m,)."""
        ok, allowed = self.eligible(level, scale)
        k = self.c["pair_retries"] + 1
        r = self.draw_pairs(key, ok, (k, m))
        p, more = self.pool, self.c.get("more")
        if more:
            r, posture, own = self.special(key, ok, k, m, r)
        ja, jb = p["joints"][0][r[0]], p["joints"][1][r[1]]
        q = jp.concatenate([0.5 * (ja[..., :1] + jb[..., :1]), ja[..., 1:], jb[..., 1:]], -1)
        ma, mb = p["mask"][0][r[0]], p["mask"][1][r[1]]
        common = ma & mb & allowed
        if more:
            q, common = jp.where(posture[:, None], own, q), jp.where(posture, allowed & -allowed, common)
        good = ~self.arms.collides(q.reshape(k * m, 15)).reshape(k, m) & (common != 0)
        pick, col = jp.where(good.any(0), good.argmax(0), k - 1), jp.arange(m)
        r, both = r[:, pick, col], common[pick, col]
        drop = jp.where(both > 0, self._drop(both), jp.maximum(self._drop(ma[pick, col]), self._drop(mb[pick, col])))
        pose, q = jp.stack([p["pose"][0][r[0]], p["pose"][1][r[1]]], 1), q[pick, col]
        if more:
            pose = jp.where(posture[:, None, None], self.arms.wrists(q).astype(pose.dtype), pose)
            drop = jp.where(posture, 0.0, drop)
        return pose, q, drop

    def segments(self, key, goal, drop, seed, arms, low, high, level=1):
        """The goals (m, 2, 7; stance frame) moved by a short segment on the arms in arms (m, 2): the first of
        segment_tries candidates in the box and reached. -> goals, their solutions, whether one was found."""
        c, k = self.c, jax.random.split(key, 4)
        t, m, dt = c["segment_tries"], goal.shape[0], goal.dtype
        unit = lambda k: (lambda v: v / jp.linalg.norm(v, axis=-1, keepdims=True))(jax.random.normal(k, (t, m, 2, 3), dt))  # noqa: E731
        offset = jp.asarray(self.arms.grasp_offset, dt)
        pinch = goal[..., :3] + mv(matrix_from_quat(goal[..., 3:]), offset)
        pinch = pinch + unit(k[0]) * c["segment_max_dist"] * jax.random.uniform(k[1], (t, m, 2, 1), dt)
        half = 0.5 * c["segment_max_angle"] * jax.random.uniform(k[2], (t, m, 2, 1), dt)
        quat = quat_unique(quat_mul(jp.concatenate([jp.cos(half), unit(k[3]) * jp.sin(half)], -1),
                                    jp.broadcast_to(goal[..., 3:], (t, m, 2, 4))))
        R = matrix_from_quat(quat)
        moved = jp.concatenate([pinch - mv(R, offset), quat], -1)
        cand = jp.where(arms[None, :, :, None], moved, goal)
        x, y, z = pinch[..., 0], pinch[..., 1] * jp.array([1.0, -1.0], dt), pinch[..., 2]
        pitch = jp.degrees(jp.arcsin(jp.clip(-R[..., 2, 0], -1, 1)))
        heading = jp.abs(jp.degrees(jp.arctan2(R[..., 1, 0], R[..., 0, 0])))
        between = lambda v, r: (v >= r[0]) & (v <= r[1])  # noqa: E731
        inside = (between(x, c["unified_pinch_x"]) & between(y, c["unified_pinch_y"]) & between(pitch, c["unified_pitch_deg"])
                  & (z >= c["unified_pinch_z"][0] - drop[:, None] - 1e-6) & (z <= self.pinch_top(level))
                  & (heading <= c["unified_heading_deg"]))
        inside = (inside | ~arms).all(-1)
        flat = cand.at[..., 2].add(drop[:, None]).reshape(t * m, 2, 7)  # reached with the pelvis lowered by the drop
        q = self.arms.solve(flat, jp.tile(seed, (t, 1)), low, high, c["draw_solve_iters"], c["solve_damping"], c["solve_rot_weight"])
        pos, rot = self.arms.miss(q, flat)
        ok = ((pos < c["reach_check_pos_tol"]) & (rot < c["reach_check_rot_tol"])).all(1) & ~self.arms.collides(q)
        good = inside & ok.reshape(t, m)
        pick, col = good.argmax(0), jp.arange(m)
        return cand[pick, col], q.reshape(t, m, 15)[pick, col], good.any(0)

    # ------------------------------------------------------------ the state

    def init(self, n: int) -> dict:
        z, f = lambda *s: jp.zeros((n, *s)), jp.zeros(n, bool)  # noqa: E731
        rest = jp.broadcast_to(jp.asarray(self.rest, z().dtype), (n, 2, 7))
        return {"env": {"goal": rest, "goal_v": rest, "seed": jp.broadcast_to(jp.asarray(self.default, z().dtype), (n, 15)),
                        "seed_error": z(), "arm_mode": f, "held": f, "rest": f, "needs_legs": f, "z_offset": z(), "left": z(),
                        "waiting": ~f, "segment_ok": f, "segment": f, "walked": f, "age": z(), "hold": z(), "hold5": z(),
                        "reached": f, "reached5": f, "just_reached": f},
                "all": {"level": jp.ones((), jp.int32), "n": jp.zeros(5), "hit": jp.zeros(5),
                        # the last full window's reach: all, needing a crouch, not needing one, stood throughout, raised
                        "share": jp.full(5, jp.nan)}}

    def reset(self, s, done):
        """New episodes wait on the rest pose for this step's draw."""
        fresh = self.init(done.shape[0])["env"]
        return {"env": where(done, fresh, s["env"]), "all": s["all"]}

    def targets_w(self, e, root_pos, root_quat, ground):
        stance = root_pos.at[:, 2].set(ground + self.c["stance_height"])
        riding = (e["arm_mode"] & ~e["rest"])[:, None, None]
        return jp.where(riding, apply(stance, yaw_quat(root_quat), e["goal_v"]), apply(root_pos, root_quat, e["goal"]))

    def errors(self, s, root_pos, root_quat, ground, wrists):
        """(N, 2), (N, 2): the wrists' (N, 2, 7; world) distance and angle to the true targets."""
        t = self.targets_w(s["env"], root_pos, root_quat, ground)
        return jp.linalg.norm(wrists[..., :3] - t[..., :3], axis=-1), rotation_angle(wrists[..., 3:], t[..., 3:])

    def _judge(self, s, pos, rot, still, enabled):
        """The step's reach, and the goal curriculum on the goals that end with it."""
        c, e, a, dt = self.c, s["env"], s["all"], self.dt
        on = e["arm_mode"]
        within = lambda p, r: (pos < p).all(1) & (rot < r).all(1)  # noqa: E731
        hold = jp.where(within(c["reach_pos_tol"], c["reach_rot_tol"]) & on, e["hold"] + dt, 0.0)
        just = (hold >= c["reach_hold_s"]) & ~e["reached"] & on
        hold5 = jp.where(within(c["curriculum_reach_pos_tol"], c["curriculum_reach_rot_tol"]) & on, e["hold5"] + dt, 0.0)
        reached5 = e["reached5"] | ((hold5 >= c["curriculum_reach_hold_s"]) & on)
        walked = e["walked"] | (on & ~still)
        # judged once, on the step the time runs out: an env waiting for a slot has none left already
        ended = (e["left"] > 0.0) & (e["left"] - dt <= 0.0)
        counted = ended & on & ~e["rest"] & ~e["segment"]
        pinch = e["goal_v"][..., 2] + mv(matrix_from_quat(e["goal_v"][..., 3:]), jp.asarray(self.arms.grasp_offset, e["goal_v"].dtype))[..., 2]
        raised = (pinch > c["unified_pinch_z"][1] + 1e-6).any(1)  # only a curriculum_raise draws these
        kinds = jp.stack([counted, counted & e["needs_legs"], counted & ~e["needs_legs"], counted & ~walked, counted & raised])
        n, hit = a["n"] + kinds.sum(1), a["hit"] + (kinds & reached5).sum(1)
        judged = 2 if c["curriculum_judge_in_reach"] else 0
        full, share, level = n[judged] >= c["curriculum_window"], hit[judged] / jp.maximum(n[judged], 1.0), a["level"]
        up = enabled & (share >= c["curriculum_up"]) & (level < c["curriculum_levels"])
        down = enabled & ~up & (share < c["curriculum_down"]) & (level > 1)
        return ({**e, "hold": hold, "just_reached": just, "reached": e["reached"] | just, "hold5": hold5, "reached5": reached5,
                 "walked": walked, "age": e["age"] + dt, "left": e["left"] - dt},
                {"level": jp.where(full, level + up - down, level).astype(jp.int32), "n": jp.where(full, 0.0, n),
                 "hit": jp.where(full, 0.0, hit),
                 "share": jp.where(full, jp.where(n > 0, hit / jp.maximum(n, 1.0), jp.nan), a["share"])})

    def _serve(self, key, e, level, scale, hung, root_pos, root_quat, ground):
        """New goals for at most `slots` of the envs that are due."""
        c, k, m = self.c, jax.random.split(key, 5), self.slots
        due = ((e["left"] <= 0.0) | e["waiting"] | (e["held"] & ~hung))
        # the gantry still carries weight: the rest pose until it lets go
        hold = due & hung
        e = where(hold, {**self._blank(e), "held": jp.ones_like(due), "left": jp.full_like(e["left"], 1e6)}, e)
        due = due & ~hung
        order = due * (1.0 + e["waiting"]) + due * 1e-3 * jp.minimum(-jp.minimum(e["left"], 0.0), 100.0)
        _, at = jax.lax.top_k(order, m)
        pick = {x: v[at] for x, v in e.items()}
        low, high = self.bounds(scale)
        low, high = low.astype(pick["seed"].dtype), high.astype(pick["seed"].dtype)
        rest = jax.random.uniform(k[0], (m,)) < c["rest_goal_prob"]
        movable = pick["segment_ok"] & pick["arm_mode"] & ~pick["rest"] & ~pick["held"] & ~rest
        arms = (jax.random.uniform(k[1], (m, 2)) < c["segment_prob"]) & movable[:, None]
        seg_goal, seg_q, found = self.segments(k[2], pick["goal_v"], -pick["z_offset"], pick["seed"], arms, low, high, level)
        seg = arms.any(1) & found
        goal_v, start, drop = self.fresh(k[3], m, level, scale)
        goal_v = jp.where(seg[:, None, None], seg_goal, goal_v).astype(e["goal"].dtype)
        start = jp.where(seg[:, None], seg_q, start).astype(e["seed"].dtype)
        drop = jp.where(seg, -pick["z_offset"], jp.where(rest, 0.0, drop)).astype(e["left"].dtype)
        rest_pose, pos, quat = jp.asarray(self.rest, goal_v.dtype), root_pos[at], root_quat[at]
        stance = pos.at[:, 2].set(ground[at] + c["stance_height"])
        goal_v = jp.where(rest[:, None, None], rest_pose, goal_v)
        world = jp.where(rest[:, None, None], apply(pos, quat, goal_v), apply(stance, yaw_quat(quat), goal_v))
        goal = to_frame(pos, quat, world)
        default = jp.broadcast_to(jp.asarray(self.default, start.dtype), start.shape)
        seed = self.arms.solve_best(goal, jp.stack([start, pick["seed"], default]), low, high, c["draw_solve_iters"],
                                    c["solve_damping"], c["solve_rot_weight"])
        lo, hi = c["resampling_time_range"]
        new = {**self._blank(pick), "arm_mode": jp.ones(m, bool), "goal": goal, "goal_v": goal_v, "rest": rest,
               "seed": jp.where(rest[:, None], default, seed), "z_offset": -drop,
               "needs_legs": jp.where(seg, pick["needs_legs"], drop > 1e-6),
               "segment": seg, "segment_ok": ~rest, "left": jax.random.uniform(k[4], (m,), e["left"].dtype, lo, hi)}
        new = where(due[at], new, pick)
        return {x: v.at[at].set(new[x]) for x, v in e.items()}

    def _blank(self, e):
        """The rest pose, nothing reached."""
        return {**{x: jp.zeros_like(v) for x, v in e.items()},
                "goal": jp.broadcast_to(jp.asarray(self.rest, e["goal"].dtype), e["goal"].shape),
                "goal_v": jp.broadcast_to(jp.asarray(self.rest, e["goal"].dtype), e["goal"].shape),
                "seed": jp.broadcast_to(jp.asarray(self.default, e["seed"].dtype), e["seed"].shape)}

    def step(self, s, key, root_pos, root_quat, ground, wrists, still, hung, enabled, ramp, serve=None):
        """One policy step, after the physics and the resets. wrists: (N, 2, 7), world. still: the velocity command
        stands. hung: the pre-pose gantry carries weight. enabled: the warm start is over; ramp: its goal_ramp. serve:
        the tests' own draws in place of _serve."""
        pos, rot = self.errors(s, root_pos, root_quat, ground, wrists)
        e, a = self._judge(s, pos, rot, still, enabled)
        e = (serve or self._serve)(key, e, a["level"], ramp, hung, root_pos, root_quat, ground)
        on = e["arm_mode"] & ~e["rest"]
        goal = jp.where(on[:, None, None], to_frame(root_pos, root_quat, self.targets_w(e, root_pos, root_quat, ground)), e["goal"])
        low, high = (b.astype(e["seed"].dtype) for b in self.bounds(ramp))
        c = self.c
        seed = self.arms.solve(goal, e["seed"], low, high, c["step_solve_iters"], c["solve_damping"], c["solve_rot_weight"],
                               torso_weight=c["solve_torso_weight"], center=c["solve_torso_center_gain"])
        seed = jp.where(on[:, None], seed, e["seed"])
        error = jp.where(on, self.arms.miss(seed, goal)[0].max(1), 0.0)
        return {"env": {**e, "goal": goal, "seed": seed, "seed_error": error}, "all": a}
