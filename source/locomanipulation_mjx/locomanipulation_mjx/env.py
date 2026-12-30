"""LocoManip-Marl-Paper-v0 as one compiled step over all envs (main's locomanip_marl_env.py on Isaac Lab's DirectMARLEnv.step,
in its order): actions and delay, physics, falls and time-outs, the warm start's gate, rewards, resets, pushes, commands,
observations. Everything that changes lives in the state, a dict; `log` holds means over the envs."""
import re

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import warp
from mujoco import mjx

from . import actuation, bodies, config, contacts, model, observations, randomize, resets, rewards, safety, sensors, shared
from .arm_action import ArmAction
from .arm_goals import ArmGoals, to_frame
from .kinematics import Arms, main_kinematics
from .maths import quat_apply_inverse
from .target import TargetCommand
from .velocity import VelocityCommand, where, yaw_of

FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]
AGENTS = ("legs", "arms")
FORCE_BINS = np.r_[0.0, np.arange(1.0, 3002.0, 25.0), 1e9]  # N, for the log's percentiles
FRICTIONS = ("static", "dynamic", "stickslip")
SPEEDS = ("engine", "movement")
OTHER = {"legs": "arms", "arms": "legs"}


def ramp_between(warm, target, ramp):
    """main's ramped_delay_range: inclusive integer bounds."""
    lo, hi = (jp.round(w + ramp * (t - w)) for w, t in zip(warm or target, target))
    return jp.minimum(lo, hi).astype(jp.int32), jp.maximum(lo, hi).astype(jp.int32)


class Env:
    def __init__(self, pool: dict, n: int = 4096, seed: int = 42, hz: int = 100, colliders: str | None = None, slots: int = 96,
                 iterations: int = 20, ls_iterations: int = 30, ncon: int = 32, nccd: int = 32, njmax: int = 400, cfg: dict | None = None,
                 friction: str = "static", cone: str = "elliptic", impratio: float = 20.0, inner: int = 1, soles: str = "mesh",
                 speed_cap: bool = False, grippers: str = "mjcf", joint_speed: str = "engine"):
        # joint_speed: what motors, encoders, rewards, critic and safety check read. "movement" (main's one_joint_speed): how far the joint
        # moved in the last physics step over its time; "engine": MuJoCo's speed after the last of its `inner` steps
        assert joint_speed in SPEEDS
        self.moves = joint_speed == "movement"
        # friction: which of Isaac's two coefficients holds a foot. "stickslip": the static one until it slips, then the dynamic
        assert friction in FRICTIONS and (friction != "stickslip" or cone == "elliptic"), "stickslip reads the elliptic cone's state"
        self.friction = friction
        self.cfg = cfg = cfg or config.load(hz)
        self.n, self.dec, self.dt = n, cfg["decimation"], cfg["sim"]["dt"]
        self.step_dt = self.dt * self.dec
        self.m = m = model.training_spec(cfg, colliders, soles, grippers).compile()
        m.opt.iterations, m.opt.ls_iterations = iterations, ls_iterations
        # inner: MuJoCo steps per physics step with the torques held, as PhysX's TGS divides one among its iterations
        self.inner, m.opt.timestep = inner, self.dt / inner
        # as evals/mujoco/sim.py: with the pyramidal cone and impratio 1 a planted foot creeps
        m.opt.cone, m.opt.impratio = {"elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC, "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL}[cone], impratio
        joints = [m.joint(j).name for j in range(1, m.njnt)]
        motors, stops = actuation.nominal(cfg, joints), shared.asset("h1_2_limits").load_stops()
        # speed_cap: a joint's speed is cut to Isaac's limit (ankles 9, knees 14, hips 23 rad/s, ...) after each MuJoCo step
        self.speed_cap = jp.asarray(motors["speed"], jp.float32) if speed_cap else None
        hard = np.array([stops[j] for j in joints])
        share = [next((f for p, f in cfg["soft_joint_pos_limit_factors"].items() if re.fullmatch(p, j)),
                      cfg["scene"]["robot"]["soft_joint_pos_limit_factor"]) for j in joints]
        mid, half = hard.mean(1), 0.5 * (hard[:, 1] - hard[:, 0]) * np.array(share)
        soft = np.stack([mid - half, mid + half], 1)
        links = cfg["rewards"]["legs"]["self_collision"]["params"]["filter_link_names"]
        frames = [*rewards.WRISTS, "torso_link", *(f"{s}_{b}_link" for s in ("left", "right") for b in ("hip_roll", "knee", "ankle_pitch", "ankle_roll")), "pelvis"]
        self.fk = bodies.Bodies(m, frames)
        rates, stop = shared.literal("golem_safety", "GOLEM_RATES"), shared.asset("h1_2_limits").estop_range(stops)
        leg = cfg["actions"]["joint_pos"]
        default = np.array([next(v for p, v in cfg["scene"]["robot"]["init_state"]["joint_pos"].items() if re.fullmatch(p, j)) for j in joints])
        L = dict(joints=joints, bodies=frames, actions={k: cfg["actions"][k]["joint_names"] for k in ("joint_pos", "arm_pos")},
                 pairs=[(a, b) for i, a in enumerate(links) for b in links[i + 1:]], kp=motors["kp"], kd=motors["kd"], effort=motors["effort"],
                 default_q=default, soft_limits=soft, golem={j: (*stop[j], rates[j][0] * rates[j][2], rates[j][1] * rates[j][3]) for j in joints},
                 target_limits=np.zeros((12, 2)), step_dt=self.step_dt, gait_period=cfg["gait_period"], zero_cmd_eps=cfg["zero_cmd_eps"])
        self.legs = actuation.LegTargets(cfg, rewards.Layout(**L), hard)
        L["target_limits"] = np.stack([self.legs.low, self.legs.high], 1)
        self.L = L = rewards.Layout(**L)
        assert leg["joint_names"] == L.actions["joint_pos"] and cfg["possible_agents"] == list(AGENTS)
        self.arms = Arms(main_kinematics())
        self.arm = ArmAction(cfg, L, hard, self.arms)
        up = self.arm.i
        self.goals = ArmGoals(cfg, pool, {joints[i]: tuple(soft[i]) for i in up}, default[up], self.step_dt, min(slots, n), self.arms)
        self.targets = "target" in cfg  # target.py: the legs walk to targets
        self.velocity = (TargetCommand if self.targets else VelocityCommand)(cfg, self.step_dt)
        self.rewards = {a: rewards.Rewards(cfg, a, L) for a in AGENTS}
        self.shared_terms = {a: [self.rewards[a].names.index(t) for t in cfg["reward_share_terms"][a]] for a in AGENTS}
        self.groups = {g: observations.Group(cfg, g, L) for g in (*AGENTS, "critic")}
        self.imu = sensors.Imu(cfg["lowstate_imu"], cfg["gyro_lowpass_hz"], self.dt, cfg.get("steady", {}).get("imu_lead", 0.0))
        self.dq_filter = sensors.butter2(cfg["joint_vel_lowpass_hz"], self.dt)
        self.slow = np.unique(L.j(cfg["joint_vel_lowpass_joints"]))
        self.estop, self.drive = safety.Estop(cfg, L), actuation.HipRollDrive(cfg)
        self.hips, self.implicit = L.j(["left_hip_roll_joint", "right_hip_roll_joint"]), motors["implicit"]
        self.offset = np.array([next((r for p, r in cfg["encoder_offset_rad"].items() if re.fullmatch(p, j)), 0.0) for j in joints])
        self.contacts = contacts.Contacts(m, [model.mjcf_name(x) for x in links], [(model.mjcf_name(a), model.mjcf_name(b)) for a, b in L.pairs], FEET)
        self.motors, self.depth = randomize.MotorScales(cfg, L, motors["implicit"]), actuation.history_depth(cfg)
        # each env's own masses, payload and friction, drawn once
        fields, self.drawn = randomize.startup(cfg, m, n, seed, "dynamic" if friction == "dynamic" else "static")
        f32 = lambda x: jp.asarray(x, jp.float32)  # noqa: E731
        self.sliding = f32(self.drawn["sliding"])
        modes = warp.JaxCallableGraphMode  # one captured CUDA graph; the CPU has none
        base = mjx.put_model(m, impl="warp", graph_mode=modes.WARP_STAGED_EX if jax.default_backend() == "gpu" else modes.NONE)
        self.mx = base.tree_replace({k: f32(v) for k, v in fields.items()})
        self.axes = jax.tree.map(lambda _: None, base).tree_replace({k: 0 for k in fields})
        self.blank = mjx.make_data(m, impl="warp", naconmax=ncon * n, naccdmax=nccd * n, njmax=njmax)
        com = np.repeat(self.fk.com[None], n, 0)
        com[:, [frames.index(w) for w in rewards.WRISTS]] += self.drawn["com_shift"]
        self.com, self.njmax = f32(com), njmax
        self.start = resets.Resets(cfg, L, soft, self.fk, f32(fields["body_mass"].sum(1) * resets.GRAVITY))
        self.pushes = resets.Pushes(cfg, self.step_dt)
        self.shoves = resets.Shoves(cfg["steady"]["shove"], self.step_dt) if "shove" in cfg.get("steady", {}) else None
        self.wrist = [frames.index(w) for w in rewards.WRISTS]
        self.torso, self.pelvis = frames.index("torso_link"), frames.index("pelvis")
        self.push_bodies = [m.body(w).id for w in rewards.WRISTS]
        self.vstep = jax.vmap(mjx.step, in_axes=(self.axes, 0))
        self.step = self.jit(self._step, donate=(0,))

    # ------------------------------------------------------------ the large tables as inputs of the compiled functions

    def tables(self):
        """The per-env model fields, the goal pool: megabytes that would otherwise be written into every program."""
        t = {"mx": self.mx, "com": self.com, "weight": self.start.weight, "pool": self.goals.pool}
        return {**t, "sliding": self.sliding} if self.friction == "stickslip" else t

    def _use(self, t):
        self.mx, self.com, self.start.weight, self.goals.pool = t["mx"], t["com"], t["weight"], t["pool"]
        self.sliding = t.get("sliding", self.sliding)

    def jit(self, f, donate=()):
        """jax.jit(f) for an f that uses the env, its tables passed in at every call."""
        def run(tables, *args):
            mine = self.tables()
            self._use(tables)
            try:
                return f(*args)
            finally:
                self._use(mine)
        compiled = jax.jit(run, donate_argnums=tuple(i + 1 for i in donate))
        return lambda *args: compiled(self.tables(), *args)

    # ------------------------------------------------------------ schedules (the warm start)

    def _ramps(self, w):
        """(goal_ramp, action_accel_scale) at the step counter."""
        since = (w["step"] - w["enabled_at"]).astype(jp.float32)
        ramp = lambda steps: jp.where(w["enabled"], jp.clip(since / max(steps, 1), 0.0, 1.0), 0.0)  # noqa: E731
        floor = self.cfg["action_accel_warm_start_scale"]
        return ramp(self.cfg["commands"]["arm_targets"]["arm_goal_ramp_steps"]), floor + (1.0 - floor) * ramp(self.cfg["action_accel_ramp_steps"])

    def _practice(self, w):
        """short_moves.py, target.py: whether their moves are on, and how far their rewards are in."""
        c = self.cfg["target" if self.targets else "short_moves"]
        since = w["step"] - w["enabled_at"] - c["start_steps"]
        on = w["enabled"] & (since >= 0)
        if c["start_steps"] < 0:  # a smoke test: from step 0, whatever the warm start does
            since, on = w["step"], jp.ones((), bool)
        return on, jp.where(on, jp.clip(since.astype(jp.float32) / c["ramp_steps"], 0.0, 1.0), 0.0)

    def _gate(self, w, velocity):
        """Every warm_start_sport_every steps the tracking metrics against the thresholds; enough passes in a row end it."""
        c = self.cfg

        def check(w):
            m = self.velocity.metrics(velocity)
            ok = ((m["turn_sense"] >= c["warm_start_min_turn_sense"]) & (m["cos"] >= c["warm_start_min_sport_cos"])
                  & (m["ang_err"] <= c["warm_start_max_ang_err"]) & (m["lin_err"] <= c["warm_start_max_lin_err"]))
            return {**w, "streak": jp.where(ok, w["streak"] + 1, 0), "sport": {k: v.astype(jp.float32) for k, v in m.items()}}
        w = jax.lax.cond(w["step"] % c["warm_start_sport_every"] == 0, check, lambda w: w, w)
        deadline = c["warm_start_deadline_steps"]
        over = ~w["enabled"] & ((w["streak"] >= c["warm_start_sport_checks"]) | ((deadline > 0) & (w["step"] >= deadline)))
        return {**w, "enabled": w["enabled"] | over, "enabled_at": jp.where(over, w["step"], w["enabled_at"])}

    # ------------------------------------------------------------ resets

    def _episode(self, key, ramps):
        """A new episode for every env (used where one starts): its robot, motors, sensors, delays, lambdas."""
        n, k = self.n, jax.random.split(key, 8)
        qpos, qvel, gantry = self.start.draw(k[0], n)
        qpos, qvel = qpos.astype(jp.float32), qvel.astype(jp.float32)
        q, dq = qpos[:, 7:], qvel[:, 6:]
        c, d = self.cfg, self.cfg["hip_roll_drive"]
        lo, hi = ramp_between(c["action_delay_warm_start_range"], c["action_delay_range"], ramps[1])
        limit = jax.random.uniform(k[1], (n,), minval=c["episode_length_range_s"][0], maxval=c["episode_length_range_s"][1])
        held = jp.where(gantry["active"][:, None], self.L.default_q, q)  # the pre-pose's hold, else the measured pose
        return {"qpos": qpos, "qvel": qvel, "gantry": gantry, "motors": self.motors.draw(k[2], n), "imu": self.imu.draw(k[3], n),
                "dq_filter": sensors.lowpass_init(n, len(self.slow)), "t": jp.zeros(n, jp.int32),
                "limit": jp.minimum(jp.ceil(limit / self.step_dt), c["episode_length_s"] / self.step_dt).astype(jp.int32),
                "delay": jax.random.randint(k[4], (n,), lo, hi + 1), "history": jp.repeat(held[:, None], self.depth, 1),
                "encoder": self.offset * jax.random.uniform(k[5], (n, len(self.offset)), minval=-1.0, maxval=1.0),
                "legs_target": q[:, self.legs.i], "arm": self.arm.init(q[:, self.arm.i]), "prev_dq": dq,
                "rotor": {"pos": q[:, self.hips], "vel": dq[:, self.hips]},
                **({"moved": dq} if self.moves else {}),
                "rigid": jax.random.uniform(k[6], (n,)) < 1.0 - ramps[0] * (1.0 - d["rigid_prob"]),
                "smooth": jp.zeros((n, 27)), "smooth_prev": jp.zeros((n, 27)), "fresh": jp.ones(n, bool), "tripped": jp.zeros((n, 2), bool),
                "share": jax.random.uniform(k[7], (n, 2)) * self._span()[1] + self._span()[0], "pushes": self.pushes.init(n),
                **({"shoves": self.shoves.init(n)} if self.shoves else {}),
                "episode_return": jp.zeros((n, 2)), **({"slipping": jp.zeros((n, 2), jp.int32)} if self.friction == "stickslip" else {})}

    def _span(self):
        r = np.array([self.cfg["commands"]["reward_share"][f"lambda_{a}_range"] for a in AGENTS])
        return r[:, 0], r[:, 1] - r[:, 0]

    def init(self, key, over: bool = False, clock: dict | None = None, level: int = 1):
        """-> the state and the first observations, every env at a fresh start with its arm goal already drawn. over: past the
        warm start and its ramps (a trained policy's episodes). clock: a continued run's step, enabled, enabled_at and streak,
        so that the first episodes are drawn where its ramps stood; level: its arm goals' level."""
        n, k = self.n, jax.random.split(key, 6)
        cfg, u = self.cfg["hip_roll_drive"], lambda i, r: jax.random.uniform(k[i], (n, 2), minval=r[0], maxval=r[1])  # noqa: E731

        def first(k):
            w = {"step": jp.zeros((), jp.int32), "enabled": jp.full((), over), "enabled_at": jp.full((), -10**6 if over else 0, jp.int32), "streak": jp.zeros((), jp.int32),
                 "sport": {x: jp.full((), jp.nan, jp.float32) for x in ("lin_err", "ang_err", "cos", "speed_ratio", "turn_ratio", "turn_sense")}}
            w = {**w, **{x: jp.asarray(v, w[x].dtype) for x, v in (clock or {}).items()}}
            e = self._episode(k[0], self._ramps(w))
            data = jax.vmap(lambda q, v: self.blank.replace(qpos=q, qvel=v))(e.pop("qpos"), e.pop("qvel"))
            velocity = self.velocity.init(n)
            velocity = self.velocity.reset(velocity, jp.ones(n, bool), jp.zeros(n, bool), self.velocity.draw(k[1], n, jp.zeros(n, bool)))
            return {"data": data, "env": e, "velocity": velocity, "goals": self.goals.init(n), "warm": w,
                    "rewards": {a: self.rewards[a].init(n) for a in AGENTS}, "key": k[5],
                    "drive": {"inertia": u(2, cfg["rotor_inertia_range"]), "spring": u(3, cfg["stiffness_range"]), "damper": u(4, cfg["damping_range"])}}
        s = self.jit(first)(k)
        s["velocity"] = self._stand(s["velocity"], s["env"]["gantry"]["active"])

        def serve(s, key):
            links = self.fk(s["data"].qpos, s["data"].qvel, self.com)
            hung = self.start.share(s["env"]["gantry"], 0.0) > 0
            e = self.goals._serve(key, s["goals"]["env"], level, self._ramps(s["warm"])[0] if clock else 1.0 if over else 0.0, hung, links.pos[:, self.pelvis], links.quat[:, self.pelvis], jp.zeros(n))
            return {**s, "goals": {"env": e, "all": {**s["goals"]["all"], "level": jp.full_like(s["goals"]["all"]["level"], level)}}}
        serve = self.jit(serve)
        for i in range(-(-n // self.goals.slots) + 1):
            s = serve(s, jax.random.fold_in(k[5], i))
        s, out = self.jit(self._observe)(s)
        return s, out

    def _stand(self, v, mask):
        """main's ModalVelocityCommand.stand at the pre-pose starts: a zero command until the next one."""
        e = v["env"]
        z = jp.zeros_like
        more = {"wait": jp.ones_like(e["wait"])} if self.targets else {}
        return {"env": where(mask, {**e, "raw": z(e["raw"]), "command": z(e["command"]), "stand": jp.ones_like(e["stand"]), **more}, e), "all": v["all"]}

    # ------------------------------------------------------------ the step

    def _step(self, s, action, mean):
        """action: (N, 27) sampled, legs then arms, unclipped; mean: the policies' means (the legs' smoothness terms are
        charged on them). -> the state, and obs, reward streams, dones, log."""
        cfg, L, n, e = self.cfg, self.L, self.n, s["env"]
        key, k_reset, k_vel, k_vel2, k_goal, k_push, k_imu = jax.random.split(s["key"], 7)
        d, w = s["data"], s["warm"]
        ramp, accel = self._ramps(w)
        clip = cfg["clip_actions"]
        a = jp.clip(action, -clip, clip)
        moved = e.get("moved")
        q, dq = d.qpos[:, 7:], self._speed(d, moved)
        down = jp.broadcast_to(jp.array([0.0, 0.0, -1.0]), (n, 3))
        legs, beyond = self.legs(a[:, :12], q, dq)
        arm, arms = self.arm(e["arm"], a[:, 12:], s["goals"]["env"], q, dq, quat_apply_inverse(d.qpos[:, 3:7], down), ramp)
        rate = jp.sqrt(jp.square(legs - e["legs_target"]).mean(1))
        both = jp.zeros((n, 27)).at[:, self.legs.i].set(legs).at[:, self.arm.i].set(arms)
        history = actuation.push_targets(e["history"], both)
        # the outside forces, held over the policy step
        links, t = self.fk(d.qpos, d.qvel, self.com), e["t"] * self.step_dt
        hands = self.pushes.wrench(e["pushes"], links.pos[:, self.wrist], links.quat[:, self.wrist], self.com[:, self.wrist])
        xfrc = jp.zeros_like(d.xfrc_applied).at[:, self.m.body("torso_link").id].set(self.start.rope(e["gantry"], t, links))
        if self.targets and self.velocity.carry:
            c, yaw = self.velocity.carried(s["velocity"]), yaw_of(links.quat[:, self.pelvis])
            cos, sin = jp.cos(yaw), jp.sin(yaw)
            xfrc = xfrc.at[:, self.m.body("pelvis").id, :2].set(self.start.weight[:, None] * jp.stack([cos * c[:, 0] - sin * c[:, 1], sin * c[:, 0] + cos * c[:, 1]], 1))
        if self.shoves:
            xfrc = xfrc.at[:, self.m.body("pelvis").id, :2].add(self.shoves.on_pelvis(e["shoves"]))
        for i, b in enumerate(self.push_bodies):
            xfrc = xfrc.at[:, b].set(hands[:, i])
        drive = {**s["drive"], **e["rotor"], "rigid": e["rigid"]}
        imu, dq_filter, mo = e["imu"], e["dq_filter"], e["motors"]
        slipping = e.get("slipping")
        trips, feet, pairs, rows = {b: jp.zeros(n, bool) for b in AGENTS}, [], 0.0, 0
        cuts = []
        for k in range(self.dec):
            q, dq = d.qpos[:, 7:], self._speed(d, moved)
            if k > 0:
                imu, dq_filter = self._sample(imu, dq_filter, d, moved, drive, rate, jax.random.fold_in(k_imu, k))
            target = actuation.delayed(history, e["delay"], k, self.dec) - e["encoder"]
            tau = actuation.pd(target, q, dq, mo["kp"], mo["kd"], mo["effort"])
            h = self.hips
            drive, motor, spring = self.drive(drive, target[:, h], q[:, h], dq[:, h], mo["kp"][:, h], mo["kd"][:, h], mo["effort"][:, h])
            tau = tau.at[:, h].set(motor)
            ctrl = jp.where(self.implicit, target, tau).at[:, h].set(spring)
            d, seen = d.replace(ctrl=ctrl, xfrc_applied=xfrc), []
            for _ in range(self.inner):
                before = d.qpos
                if self.friction == "stickslip":  # as the last MuJoCo step left each foot
                    d = self.vstep(self.contacts.with_slip(self.mx, self.sliding, slipping), d)
                    slipping = self.contacts.slipping(d, slipping)
                else:
                    d = self.vstep(self.mx, d)
                if self.speed_cap is not None:
                    qpos, qvel, cut = actuation.cap_speed(before, d.qpos, d.qvel, self.speed_cap, self.dt / self.inner)
                    d = d.replace(qpos=qpos, qvel=qvel)
                    cuts.append(cut)
                seen.append(self.contacts(d, n))
                rows = jp.maximum(rows, d._impl.nefc.max())  # counts on past njmax, where the solver drops the rest
            foot, ground, pair = (sum(x) / self.inner for x in zip(*seen))
            if self.moves:
                moved = (d.qpos[:, 7:] - q) / self.dt
            feet.append(foot)
            pairs = jp.maximum(pairs, pair)
            hit = self.estop(d.qpos[:, 7:], self._speed(d, moved), target, e["fresh"] & (k == 0))
            trips = {b: trips[b] | hit[b] for b in AGENTS}
        # -- after the physics
        w, t = {**w, "step": w["step"] + 1}, e["t"] + 1
        fall = cfg["terminations"]["fell"]["params"]
        broken = ~(jp.isfinite(d.qpos).all(1) & jp.isfinite(d.qvel).all(1))
        hung = self.start.share(e["gantry"], t * self.step_dt) > 0
        fell = safety.fell(d.qpos[:, 3:7], ground, hung, fall["max_roll"], fall["max_pitch"]) | broken
        timeout = t >= e["limit"]
        done = fell | timeout
        w = self._gate(w, s["velocity"])
        ramp, accel = self._ramps(w)
        smooth = jp.concatenate([jp.clip(mean[:, :12], -clip, clip), a[:, 12:]], 1)
        assert cfg["smoothness_on_mean_action"] == ["legs"]
        e = {**e, "arm": arm, "t": t, "imu": imu, "dq_filter": dq_filter, **({"moved": moved} if self.moves else {})}
        state = self._state(d, e, s["velocity"], s["goals"], tau, target, jp.stack(feet, 1), pairs, t, accel, action, smooth, beyond, legs, w)
        own, track, terms, memory, new_trips, floor, v_sum = {}, {}, {}, {}, {}, {}, {}
        for i, b in enumerate(AGENTS):
            v, memory[b] = self.rewards[b](state, s["rewards"][b], fell)
            v = jp.where(broken[:, None], 0.0, v)
            new_trips[b] = trips[b] & ~e["tripped"][:, i]
            own[b] = jp.maximum(v.sum(1) * self.step_dt, 0.0) + cfg["termination_penalty"] * fell + cfg["golem_estop_penalty"] * new_trips[b]
            track[b] = jp.maximum(v[:, jp.array(self.shared_terms[b])].sum(1) * self.step_dt, 0.0)
            terms[b] = v.mean(0)
            v_sum[b] = v.sum(1)
            floor[b] = (v_sum[b] <= 0.0).mean()  # its step reward is cut to 0: the terms no longer count
        if self.targets and self.velocity.t.get("costs"):  # waypoint.py: beside the terms, so that the cut at 0 can't swallow them
            c, k = s["velocity"]["env"], self.velocity.t["costs"]
            is_late = ~c["stand"] & (c["age"] > c["deadline"] / self.velocity.t["late"])
            own["legs"] = own["legs"] - k["restart"] * (c["restart"] & ~c["reopened"]) - k["missed"] * c["missed"] - k["late"] * self.step_dt * is_late
        if self.velocity.short:
            c = s["velocity"]["env"]
            zero_floor = v_sum["legs"] <= 0.0
            step_log = {"moving": c["short"].mean(), "stopped": c["hold"].mean(), "fell": (fell & (c["short"] | c["hold"])).sum(),
                        "floor_stopped": (zero_floor & c["hold"]).mean(), "floor_moving": (zero_floor & c["short"]).mean(), "change": state.change}
        if self.targets:  # what a second of walking, of standing at the target and of being late earns the legs
            c = s["velocity"]["env"]
            late = ~c["stand"] & (c["age"] > c["deadline"] / self.velocity.t["late"])
            groups = {"walking": ~c["stand"] & ~late, "standing": c["stand"], "late": late}
            step_log = {**{f"share_{k}": m.mean() for k, m in groups.items()}, **{f"reward_{k}": (v_sum["legs"] * m).mean() for k, m in groups.items()},
                        "fell_walking": (fell & ~c["stand"]).sum(), "fell_standing": (fell & c["stand"]).sum(), "change": state.change}
            if self.velocity.carry:
                pushed = jp.abs(self.velocity.carried(s["velocity"])).max(1) > 0.0
                step_log.update(share_carried=pushed.mean(), fell_carried=(fell & pushed).sum())
            if self.velocity.losing:
                step_log.update(share_without=c["without"].mean(), fell_without=(fell & c["without"]).sum())
            if self.velocity.plain:
                step_log.update(share_plain=c["plain"].mean(), fell_plain=(fell & c["plain"]).sum())
        lam = self._lambdas(e["share"], ramp)
        reward = {b: own[b] + lam[b] * track[OTHER[b]] for b in AGENTS}
        size = jp.linalg.norm(state.foot_force, axis=-1).max(1)  # per foot, the step's peak
        walks = jp.linalg.norm(state.command, axis=1) >= L.zero_cmd_eps  # rewards.py standing()
        hands = lambda which: (state.pos_error.mean(1) * which).sum() / jp.maximum(which.sum(), 1)  # noqa: E731
        log = {"pos_error_standing": hands(~walks), "pos_error_walking": hands(walks), "terms": terms, "floor": floor, "down": size > 5.0, "fell": fell.mean(), "timeout": timeout.mean(), "broken": broken.sum(), "episode_s": (t * done).sum() * self.step_dt / jp.maximum(done.sum(), 1),
               "ended": done.sum(), "trip": {b: new_trips[b].mean() for b in AGENTS}, "reward": {b: reward[b].mean() for b in AGENTS},
               "pos_error": state.pos_error.mean(), "rot_error": state.rot_error.mean(), "contacts": d._impl.nacon.reshape(-1)[0] / n,
               "rows_max": rows, "foot_force_max": size.max(),
               "foot_force_counts": jp.histogram(size, bins=FORCE_BINS)[0], "command_speed": jp.linalg.norm(state.command[:, :2], axis=1).mean()}
        if cuts:
            cuts = jp.stack(cuts)  # (MuJoCo steps, N, 27)
            ankles = np.array([i for i, j in enumerate(L.joints) if "_ankle_" in j])
            log.update(speed_cap={"share_ankles": cuts[..., ankles].mean(), "share_all": cuts.mean()}, cut=cuts.any(0))
        # -- resets
        fresh = self._episode(k_reset, (ramp, accel))
        qpos, qvel = fresh.pop("qpos"), fresh.pop("qvel")
        bad = done[:, None]
        d = d.replace(qpos=jp.where(bad, qpos, d.qpos), qvel=jp.where(bad, qvel, d.qvel), qacc_warmstart=jp.where(bad, 0.0, d.qacc_warmstart))
        e = {**e, "history": history, "legs_target": legs, "prev_dq": self._speed(d, e.get("moved")), "rotor": {x: drive[x] for x in ("pos", "vel")},
             "smooth": smooth, "smooth_prev": e["smooth"], "fresh": jp.zeros(n, bool), "tripped": jp.stack([trips[b] for b in AGENTS], 1),
             "episode_return": e["episode_return"] + jp.stack([reward[b] for b in AGENTS], 1)}
        if self.friction == "stickslip":
            e["slipping"] = slipping
            log["slipping"] = ((slipping > 0) & log["down"]).sum() / jp.maximum(log["down"].sum(), 1)
        log["episode_return"] = (e["episode_return"] * done[:, None]).sum(0) / jp.maximum(done.sum(), 1)
        e = where(done, fresh, e)
        velocity = self.velocity.reset(s["velocity"], done, fell, self.velocity.draw(k_vel, n, jp.zeros(n, bool)))
        velocity = self._stand(velocity, done & e["gantry"]["active"])
        goals = self.goals.reset(s["goals"], done)
        g = goals["env"]
        e["pushes"] = self.pushes.step(e["pushes"], k_push, g["arm_mode"] & ~g["rest"])
        if self.shoves:
            e["shoves"] = self.shoves.step(e["shoves"], jax.random.fold_in(k_push, 1), self.start.share(e["gantry"], e["t"] * self.step_dt) <= 0, yaw_of(d.qpos[:, 3:7]))
        # -- the commands of the state observed now
        links = self.fk(d.qpos, d.qvel, self.com)
        p, quat = links.pos[:, self.pelvis], links.quat[:, self.pelvis]
        vel = jp.stack([*jp.moveaxis(quat_apply_inverse(quat, links.vel[:, self.pelvis]), -1, 0)[:2], quat_apply_inverse(quat, links.omega[:, self.pelvis])[:, 2]], 1)
        practice = ()
        if self.velocity.short:
            c, (dist, yaw, _) = velocity["env"], self.velocity.pose_error(velocity, p, quat)
            end = c["hold"] & (c["left"] - self.step_dt <= 0.0)  # a stop after a short move is over: where did it end?
            step_log.update(ended=end.sum(), miss=(dist * end).sum(), miss_yaw=(yaw * end).sum(), hit=((dist <= 0.04) & (yaw <= 0.08) & end).sum())
            log["short"], practice = step_log, (self._practice(w)[0],)
        if self.targets:
            t, since = self.velocity.t, jp.where(w["enabled"], w["step"] - w["enabled_at"], 0).astype(jp.float32)
            band = 1.0 + (t["band"] - 1.0) * (1.0 - jp.clip(since / t["band_steps"], 0.0, 1.0))
            practice = (self._practice(w)[0], band)
            step_log["band"] = band
        velocity = self.velocity.step(velocity, p, quat, vel, w["step"], self.velocity.draw(k_vel2, n, self.velocity._walked(velocity["env"])), *practice)
        if self.targets:
            c = velocity["env"]
            step_log.update({k: c[k].sum() for k in ("ended", "missed", "lost", "restart", "arrived")}, miss=(c["miss"][:, 0] * c["ended"]).sum(), miss_yaw=(c["miss"][:, 1] * c["ended"]).sum(),
                            hit=((c["miss"][:, 0] <= 0.04) & (c["miss"][:, 1] <= 0.08) & c["ended"]).sum(), between=((c["miss"][:, 0] > 0.04) & (c["miss"][:, 0] <= 0.06) & c["ended"]).sum())
            for i, k in enumerate(("forward", "sideways", "turn")):
                step_log.update({f"asked_{k}": c["follow"][:, 0, i].sum(), f"done_{k}": c["follow"][:, 1, i].sum(), f"right_{k}": c["follow"][:, 2, i].sum(), f"count_{k}": (c["follow"][:, 0, i] > 0).sum()})
            step_log["hits"] = {k: x for k, x in velocity["all"]["counts"].items()}  # this window's hits and stretches judged, so far
            log["target"] = step_log
        still = jp.linalg.norm(velocity["env"]["command"], axis=1) < L.zero_cmd_eps
        wrists = jp.concatenate([links.pos[:, self.wrist], links.quat[:, self.wrist]], -1)
        hung = self.start.share(e["gantry"], e["t"] * self.step_dt) > 0
        goals = self.goals.step(goals, k_goal, p, quat, jp.zeros(n), wrists, still, hung, w["enabled"], ramp)
        if self.velocity.long:  # steady.py: the first goals drawn in a long stand last until it ends
            g, v = goals["env"], velocity["env"]
            goals = {**goals, "env": {**g, "left": jp.where(v["long"] & (g["age"] <= 0.0) & ~g["waiting"] & ~g["held"], jp.maximum(g["left"], v["left"]), g["left"])}}
        g = goals["env"]
        late = g["waiting"] | (g["left"] <= 0.0)
        log.update(waiting=late.mean(), waiting_new=g["waiting"].mean(), waiting_max_s=(-jp.minimum(g["left"], 0.0)).max(where=late, initial=0.0),
                   level=goals["all"]["level"], enabled=w["enabled"], ramp=ramp, sport=w["sport"], stage=velocity["all"]["stage"])
        s = {**s, "data": d, "env": e, "velocity": velocity, "goals": goals, "warm": w,
             "rewards": {b: self.rewards[b].reset(memory[b], done) for b in AGENTS}, "key": key}
        s["rate"] = jp.where(done, 0.0, rate)
        s, out = self._observe(s)
        return s, {**out, "reward": reward, "own": own, "track": track, "lambda": lam, "terminated": fell, "timeout": timeout, "log": log}

    def _lambdas(self, share, ramp):
        ramped = self.cfg["reward_share_ramp_agents"]
        return {a: share[:, i] * (ramp if a in ramped else 1.0) for i, a in enumerate(AGENTS)}

    def _speed(self, d, moved):
        return moved if self.moves else d.qvel[:, 6:]

    def _reported(self, d, moved, drive):
        """The joints as the encoders read them, before their offsets: the rotors on the hip rolls."""
        q, dq, h = d.qpos[:, 7:], self._speed(d, moved), self.hips
        pos, vel = self.drive.reported(drive, q[:, h], dq[:, h])
        return q.at[:, h].set(pos), dq.at[:, h].set(vel)

    def _sample(self, imu, dq_filter, d, moved, rotor, rate, key):
        links = self.fk(d.qpos, d.qvel, self.com)
        quat = links.quat[:, self.torso]
        imu = self.imu.sample(imu, quat, quat_apply_inverse(quat, links.omega[:, self.torso]), rate, jax.random.normal(key, (self.n, 3)))
        return imu, sensors.lowpass(dq_filter, self._reported(d, moved, rotor)[1][:, self.slow], self.dq_filter)

    def _state(self, d, e, velocity, goals, tau, target, feet, pairs, t, accel, action, smooth, beyond, legs, w):
        """What the reward terms and the observations read."""
        n, p, links, dq = self.n, self.pelvis, self.fk(d.qpos, d.qvel, self.com), self._speed(d, e.get("moved"))
        quat, zero = links.quat[:, p], jp.zeros(n)
        g = goals["env"]
        wrists = jp.concatenate([links.pos[:, self.wrist], links.quat[:, self.wrist]], -1)
        pos, rot = self.goals.errors(goals, links.pos[:, p], quat, zero, wrists)
        rel = lambda v: quat_apply_inverse(quat, v)  # noqa: E731
        more = {"change": self._practice(w)[1], "target_error": self.velocity.target_error(velocity, links.pos[:, p], quat)} if self.velocity.short or self.targets else {}
        return rewards.State(
            **more,
            q=d.qpos[:, 7:], dq=dq, ddq=(dq - e["prev_dq"]) / self.step_dt, tau=tau, q_target=target,
            root_pos=links.pos[:, p], root_quat=quat, root_vel_w=links.vel[:, p], root_omega_w=links.omega[:, p], root_vel_b=rel(links.vel[:, p]),
            root_omega_b=rel(links.omega[:, p]), gravity_b=rel(jp.broadcast_to(jp.array([0.0, 0.0, -1.0]), (n, 3))),
            body_pos=links.pos, body_quat=links.quat, body_vel=links.vel, body_omega=links.omega, foot_force=feet, pair_force=pairs,
            ground=zero, time=t * self.step_dt, command=velocity["env"]["command"], lin_vel_std=self.velocity.std(velocity, "lin"),
            ang_vel_std=self.velocity.std(velocity, "ang"), pose_error=self.velocity.pose_error(velocity, links.pos[:, p], quat),
            heading_error=self.velocity.heading_error(velocity, quat, *([links.pos[:, p]] if self.targets else [])), pos_error=pos, rot_error=rot, arm_mode=g["arm_mode"], rest_goal=g["rest"],
            needs_legs=g["needs_legs"], just_reached=g["just_reached"], goal_age=g["age"], world_fixed=jp.zeros((n, 2), bool), action=action,
            smooth_action=smooth, smooth_prev=e["smooth"], beyond_bounds=beyond, legs_target=legs, residual=e["arm"]["residual"], accel_scale=accel)

    def _observe(self, s):
        """The last physics step's IMU sample and the three observation groups."""
        d, e, n, L = s["data"], s["env"], self.n, self.L
        k = jax.random.split(jax.random.fold_in(s["key"], 1), 5)
        rotor = {**e["rotor"], "rigid": e["rigid"]}
        imu, dq_filter = self._sample(e["imu"], e["dq_filter"], d, e.get("moved"), rotor, s.get("rate", jp.zeros(n)), k[0])
        s = {**s, "env": {**e, "imu": imu, "dq_filter": dq_filter}, "rate": s.get("rate", jp.zeros(n))}
        ramp, _ = self._ramps(s["warm"])
        zero, none = jp.zeros((n, 27)), jp.zeros((n, 1, 2, 3))
        state = self._state(d, e, s["velocity"], s["goals"], zero, zero, none, jp.zeros((n, len(L.pairs))), e["t"], 0.0, zero, zero, zero[:, :12], zero[:, :12], s["warm"])
        q, dq = self._reported(d, e.get("moved"), rotor)
        p, quat, g = state.root_pos, state.root_quat, s["goals"]["env"]
        o = observations.Readings(
            gyro=imu["gyro"]["y"], gravity=self.imu.gravity(imu, jax.random.normal(k[1], (n, 2))), joint_pos=q + e["encoder"],
            joint_vel=dq.at[:, self.slow].set(dq_filter["y"]), goal=g["goal"], true_goal=to_frame(p, quat, self.goals.targets_w(g, p, quat, jp.zeros(n))),
            applied={"joint_pos": self.legs.in_action_units(e["legs_target"]), "arm_pos": e["arm"]["residual"]},
            share={a: e["share"][:, i] for i, a in enumerate(AGENTS)},
            odometry=self.velocity.odometry(s["velocity"]) if "odom" in s["velocity"]["env"] else None)
        obs = {a: self.groups[a](state, o, k[2 + i]).astype(jp.float32) for i, a in enumerate((*AGENTS, "critic"))}
        return s, {"obs": obs, "lambda_next": self._lambdas(e["share"], ramp)}
