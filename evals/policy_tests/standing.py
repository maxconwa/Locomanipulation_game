"""Does a policy stand still? One robot per job in C MuJoCo (mujoco.py's CaseSim), a kick, then 40 s of standing.

    python -m evals.policy_tests.standing --export <dir> --out x.npz --test --seed 1 [--lead_ms 30] [--workers 20]     300 fresh robots
    python -m evals.policy_tests.standing --write_cases stand.npz --chain <a case file of cases.py> --test --seed 1     the same robots for isaac.py
    python -m evals.policy_tests.standing --judge <recording.npz> --cases_file stand.npz                               its recording, judged

Kicks: "arm" (a pair of hand goals at 3 s), "walk" (.35 m/s for 4 s, then stop), "push" (60 to 110 N on the pelvis for .3 s). Judged from 10 s after the kick to the end:
sways: the pitch rocks at least 1 deg peak to peak at .6 to 1.2 Hz, to the end. still: the pelvis moves less than 1 cm. isaac.py has no push on the pelvis: --write_cases leaves
those robots out. It also keeps what isaac.py can't set (ankle strength is set, softer contacts are not).
--grid, --focus, --late, --wide, --random: the searches of 28 December for what makes BEST sway; --cases: the robots of an earlier result."""
import argparse, collections, json, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
HZ, STAND = 100, 40.0
KEEP = ("pitch", "roll", "x", "y", "z", "tau_l", "tau_r", "q_l", "q_r", "foot_l", "foot_r", "leg_speed", "target_change", "load_l", "load_r", "fx_l", "fy_l", "fx_r", "fy_r",
        "pelvis_roll", "toes")   # minus: leaning to the left; plus: toes apart (deg)

# suspect: (middling value, the grid's other values, the random range)
S = {"pitch_bias": (0.0, (-1.25, .5, 1.0, 1.25, 1.5, 2.0), (-1.5, 1.5)),       # deg, the IMU's
     "delay_ms": (20.0, (10, 30, 40, 50, 60, 80), (10, 60)),                   # targets reach the motors late
     "imu_lag_ms": (2.0, (10, 20, 30, 50), (0, 40)),                           # the IMU's orientation is late
     "ankle_gain": (1.0, (.3, .5, .7, 1.3), (.4, 1.3)),                        # kp and kd of the ankle pitch
     "ankle_friction": (1.0, (0.0, 3.0, 6.0, 10.0), (0, 8)),                   # times the measured Coulomb friction, ankle pitch
     "leg_friction": (1.0, (0.0, 3.0, 5.0), (0, 4)),                           # the same, hips and knees
     "ankle_spring": (0.0, (2000, 1000, 500, 300), (0, 0)),                    # N m/rad between motor and foot; 0: rigid
     "contact_tc": (.02, (.01, .04, .07, .10), (.01, .08)),                    # s, solref: how soft foot and floor are
     "mu": (.7, (.3, 1.2), (.3, 1.2)),
     "torso_kg": (1.0, (-2.0, 4.0, 8.0), (-2, 6)),
     "hand_kg": (0.0, (1.0,), (0, 1))}
KICKS = ("arm", "walk", "none")
PUSH_S = .3   # "push": push_n N forward (or back) on the pelvis for this long, at 3 s


def mid(**kw):
    return {**{k: v[0] for k, v in S.items()}, "kick": "arm", "goal": 0, "seed": 0, **kw}


def grid():
    out = []
    for kick in KICKS:
        for r in range(3):
            out.append(mid(kick=kick, goal=r, seed=r, what="middle"))
            out += [mid(kick=kick, goal=r, seed=r, what=f"{k}={v}", **{k: float(v)}) for k, (_, vs, _) in S.items() for v in vs]
    return out


def focus():
    """What the real sway points to: something gives way below the ankle's encoder."""
    out = []
    for name, values in (("contact_tc", (.02, .03, .04, .05, .06, .08, .1)), ("ankle_spring", (2000., 1000., 500.))):
        for v in values:
            out += [mid(kick=k, goal=g, seed=g, pitch_bias=b, delay_ms=d, what=f"{name}={v:g} bias {b:g} delay {d:g}", **{name: v}) for b in (0., 1.25) for d in (20., 30.) for k, g in (("arm", 0), ("walk", 1))]
    return out


def wide(n, seed):
    """Every suspect far past what is likely, after a shove: is there any robot that rocks?"""
    r, out = np.random.default_rng([seed, 5]), []
    for i in range(n):
        c = {k: float(r.uniform(*v[2])) for k, v in S.items()}
        c.update(delay_ms=float(r.uniform(10, 90)), imu_lag_ms=float(r.uniform(0, 80)), pitch_bias=float(r.uniform(-2, 2)), ankle_gain=float(r.uniform(.3, 1.3)), contact_tc=float(np.exp(r.uniform(math.log(.02), math.log(.2)))),
                 ankle_spring=0.0 if r.random() < .5 else float(np.exp(r.uniform(math.log(150), math.log(2000)))), push_n=float(r.choice([-1, 1]) * r.uniform(40, 160)))
        out.append({**c, "kick": "push", "goal": 0, "seed": i, "what": "random"})
    return out


def late():
    """How late may orientation and targets be, for the middling robot and one with more ankle friction?"""
    return [mid(kick="push", push_n=p, delay_ms=float(d), imu_lag_ms=float(l), ankle_friction=f, what=f"imu {l} delay {d} friction {f:g}")
            for f in (1., 4.) for l in (2, 20, 30, 40, 60) for d in (20, 30, 40) for p in (60., -60., 110., -110.)]


def draw(n, seed):
    r, out = np.random.default_rng(seed), []
    for i in range(n):
        c = {k: float(r.uniform(*v[2])) for k, v in S.items()}
        c["ankle_spring"] = 0.0 if r.random() < .5 else float(np.exp(r.uniform(math.log(300), math.log(3000))))
        out.append({**c, "kick": KICKS[int(r.integers(3))], "goal": int(r.integers(1000)), "seed": i, "what": "random"})
    return out


def job(a):
    i, export, correction, s, dyn, lead, gyro_lag = a
    import mujoco, torch
    from evals.mujoco import runner as R
    from evals.mujoco.policy import actor, combined_settings
    from evals.mujoco.sim import ALL_NAMES
    from evals.policy_tests import cases as K, mujoco as P, navigation as V
    torch.set_num_threads(1); t0 = time.time()
    every = K.load(REPO / "evals/policy_tests/cases.npz"); n = len(every["test"])
    stands = np.flatnonzero(every["test"] == K.TESTS.index("moves"))   # goals within standing reach
    g = int(stands[s["goal"] % len(stands)]); c = {k: (v[g].copy() if v.ndim and len(v) == n else v) for k, v in every.items()}
    ank = [ALL_NAMES.index(f"{q}_ankle_pitch_joint") for q in ("left", "right")]
    legs = [j for j in range(12) if j not in ank]
    # the middling robot: every draw at its middle; then the suspects
    c.update(friction_static=np.full(3, s["mu"]), torso_kg=s["torso_kg"], arm_mass_scale=np.ones(14), payload_kg=np.full(2, s["hand_kg"]),
             gain=np.ones(27), strength=np.ones(27), encoder_rad=np.zeros(27), drive_J=np.full(2, .08), drive_k=np.full(2, 2000.), drive_c=np.full(2, 10.),
             drive_rigid=False, delay_s=s["delay_ms"] / 1e3, imu_bias_deg=np.array([0., s["pitch_bias"], 0.]), imu_lag_s=s["imu_lag_ms"] / 1e3,
             gyro_bias=np.array(s.get("gyro_bias", [0., 0., 0.])), vib_gain=1.0, vib_hz=22.0, vib_phase=np.zeros(3), start_z=.005, start_rp=np.zeros(2), start_vel=np.zeros(6),
             start_q=np.zeros(27), start_qd=np.zeros(27), push_n=np.zeros(3), push_from=-1, push_to=-1)
    c["coulomb_nm"], c["viscous_nms"] = dyn["coulomb"].copy(), dyn["viscous"].copy()
    c["coulomb_nm"][ank] *= s["ankle_friction"]; c["coulomb_nm"][legs] *= s["leg_friction"]; c["gain"][ank] = s["ankle_gain"]
    actors = {"legs": actor(export, "legs"), **({"arms": actor(export, "arms")} if correction else {})}
    sim = P.CaseSim(actors, combined_settings(export, export), c); m = sim.m
    feet = [m.body(f).id for f in P.FEET]
    for q in range(m.ngeom):
        if m.geom_bodyid[q] in feet:
            m.geom_solref[q] = [s["contact_tc"], 1.0]
    if s["ankle_spring"] > 0:   # the ankle pitch joins the hip rolls' series drive: rotor with the joint's armature, spring, light damper
        from evals.mujoco.drive import SeriesDrive
        old, d = sim.drive, SeriesDrive(ALL_NAMES, {"joints": [".*_hip_roll_joint", ".*_ankle_pitch_joint"], "J": .08, "k": 2000., "c": 10.})
        for p, j in enumerate(d.idx):
            if j in ank:
                d.J[p], d.k[p], d.c[p] = m.dof_armature[sim.vadr[j]], s["ankle_spring"], min(.01 * s["ankle_spring"], 5.0)
                m.dof_armature[sim.vadr[j]] = .01; b = sim.act_id[j]
                m.actuator_ctrlrange[b] = m.actuator_forcerange[b] = (-1e4, 1e4); m.jnt_actfrcrange[m.actuator_trnid[b, 0]] = (-1e4, 1e4)
        sim.drive = d; mujoco.mj_setConst(m, sim.d)
    line = None
    if gyro_lag:   # the whole gyro is late, for the policy and for the correction
        line = collections.deque(maxlen=int(round(gyro_lag / m.opt.timestep)) + 1)
        def late_gyro():
            line.append(P.CaseSim._raw_gyro(sim)); return line[0]
        sim._raw_gyro = late_gyro
    if lead:   # the deploy's side: gravity's direction turned on by the unfiltered gyro times `lead` s, before the policy reads it
        def corrected(plain=sim.imu):
            gyro, g = plain(); w = line[0] if line else P.CaseSim._raw_gyro(sim); g = g - lead * np.cross(w, g); return gyro, g / np.linalg.norm(g)
        sim.imu = corrected
    sim.start(np.random.default_rng([7, s["seed"]])); R.reset_actors(sim)
    k0 = 300; kick_end = 700 if s["kick"] == "walk" else 300; T = kick_end + int(STAND * HZ)
    rec, obs, fell = np.full((T, len(KEEP)), np.nan, np.float32), sim.observations(), -1
    for k in range(T):
        sim.vel_cmd = np.array([.35, 0., 0.]) if s["kick"] == "walk" and k0 <= k < kick_end else np.zeros(3)
        if s["kick"] == "arm" and k == k0:
            sim.set_arm_goal(c["goal_pose"], c["goal_q"], drop=float(c["goal_drop"])); obs = sim.observations()
        way = math.radians(s.get("push_deg", 0.0))   # 0: push_n forward
        sim.pelvis_force = s["push_n"] * np.array([math.cos(way), math.sin(way)]) if s["kick"] == "push" and k0 <= k < k0 + round(s.get("push_s", PUSH_S) * HZ) else None
        obs = sim.step(obs); d = sim.d; p, q = sim.root(); up = P.qrot(q, np.array([0., 0., 1.]))
        Rt = d.site_xmat[sim.imu_site].reshape(3, 3); f = [d.xmat[b].reshape(3, 3) for b in feet]
        rec[k] = [math.degrees(math.atan2(-Rt[2, 0], Rt[2, 2])), math.degrees(math.atan2(Rt[2, 1], Rt[2, 2])), *p, sim.last_tau[ank[0]], sim.last_tau[ank[1]],
                  *np.degrees(sim.measured_q_now()[ank]), *(math.degrees(math.asin(np.clip(-x[2, 0], -1, 1))) for x in f),
                  float(np.sqrt((d.qvel[sim.vadr[:12]] ** 2).mean())), sim.target_rate, *foot_loads(m, d, feet), *(v for b in feet for v in d.xpos[b][:2]),
                  float(V.roll(q)), float(V.toes(np.stack([np.r_[d.xpos[b], d.xquat[b]] for b in feet])))]
        if p[2] < P.FALL_HEIGHT or up[2] < math.cos(P.FALL_TILT):
            fell = k; break
    full = np.full((700 + int(STAND * HZ), len(KEEP)), np.nan, np.float32); full[:len(rec)] = rec
    return i, full, fell, kick_end, time.time() - t0


def foot_loads(m, d, feet):
    """N on each foot from the floor."""
    import mujoco
    out, f = [0.0, 0.0], np.zeros(6)
    for i, c in enumerate(d.contact[:d.ncon]):
        b = [m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]]
        if 0 in b and max(b) in feet:
            mujoco.mj_contactForce(m, d, i, f); out[feet.index(max(b))] += f[0]
    return out


def test(n=300, seed=2912):
    """Late readings, late targets, pitch errors, friction, soft floor, load; the three kicks in turn."""
    r, out = np.random.default_rng(seed), []
    for i in range(n):
        u = lambda a, b: float(r.uniform(a, b))
        out.append(dict(pitch_bias=u(-1.25, 1.25), imu_lag_ms=u(15, 40), delay_ms=u(15, 40), ankle_gain=u(.8, 1.2), ankle_friction=u(.5, 3), leg_friction=u(.5, 2), ankle_spring=0.0, contact_tc=u(.02, .04), mu=u(.5, 1.2),
                        torso_kg=u(-2, 4), hand_kg=u(0, 1), push_n=float(r.choice([-1, 1])) * u(60, 110), kick=("arm", "walk", "push")[i % 3], goal=int(r.integers(1000)), seed=i, what="random"))
    return out


def backward(n=200, seed=3106):
    """test()'s robots, every one shoved backwards, 70 to 115 N."""
    r = np.random.default_rng(seed + 1)
    return [{**x, "kick": "push", "push_n": -float(r.uniform(70, 115))} for x in test(n, seed)]


def light(n=200, seed=3110):
    """test()'s robots pushed as at work: 20 to 60 N on the pelvis from any side, half of them for .3 s and half for 2 s."""
    r = np.random.default_rng(seed + 1)
    return [{**x, "kick": "push", "push_n": float(r.uniform(20, 60)), "push_deg": float(r.uniform(-180, 180)), "push_s": (.3, 2.0)[i % 2]} for i, x in enumerate(test(n, seed))]


def judge(rec, fell, kick_end):
    """-> pitch peak to peak (deg) from 10 s after the kick, over the last 10 s, its frequency (Hz), share of that peak, pelvis peak to peak (cm) along its main axis."""
    if fell >= 0:
        return dict(fell=True, pp=np.nan, pp_end=np.nan, hz=np.nan, peak=np.nan, cm=np.nan, sways=False, still=False)
    x = rec[kick_end + 10 * HZ:kick_end + int(STAND * HZ)]; t = np.arange(len(x)) / HZ
    flat = lambda y: y - np.polyval(np.polyfit(t[:len(y)], y, 1), t[:len(y)])
    span = lambda y: float(np.ptp(np.percentile(y, [1, 99])))
    p, e = flat(x[:, 0]), flat(x[-10 * HZ:, 0])
    F, fr = np.abs(np.fft.rfft(p * np.hanning(len(p)), 1 << 15)) ** 2, np.fft.rfftfreq(1 << 15, 1 / HZ)
    k = (fr > .2) & (fr < 6); f0 = fr[k][F[k].argmax()]; near = k & (abs(fr - f0) < .1)
    w = np.c_[flat(x[:, 2]), flat(x[:, 3])]; w = w @ np.linalg.svd(w, full_matrices=False)[2][0]
    out = dict(fell=False, pp=span(p), pp_end=span(e), hz=float(f0), peak=float(F[near].sum() / F[k].sum()), cm=100 * span(w))
    if np.isfinite(rec[kick_end, 11]):   # C MuJoCo only: feet planted, how hard it works
        load, feet = x[:, 13:15], x[:, 15:19]
        out.update(planted=bool(load.min() > 5 and np.ptp(feet, 0).max() < .01), ankle_rms=float(np.sqrt((x[:, 5:7] ** 2).mean())), speed_rms=float(np.sqrt((x[:, 11] ** 2).mean())), change_rms=float(np.sqrt((x[:, 12] ** 2).mean())))
    out["sways"] = out["pp"] >= 1 and out["pp_end"] >= 1 and .6 <= f0 <= 1.2
    out["still"] = out["cm"] < 1.0
    out = {k: v.item() if hasattr(v, "item") else v for k, v in out.items()}
    return out


def write_cases(spec, chain, out):
    """The robots of spec as a case file of cases.py, whose layout and hand goals come from the file chain."""
    from evals.policy_tests import cases as K
    every = K.load(chain); n0 = len(every["test"]); stands = np.flatnonzero(every["test"] == K.TESTS.index("moves"))
    spec = [s for s in spec if s["kick"] in ("arm", "walk")]; n = len(spec); col = lambda k: np.array([s[k] for s in spec], float)
    rows = np.array([int(stands[s["goal"] % len(stands)]) for s in spec])
    c = {k: (v[rows].copy() if v.ndim and len(v) == n0 else v) for k, v in every.items()}
    names = [str(x) for x in c["joints"]]; ank = [names.index(f"{q}_ankle_pitch_joint") for q in ("left", "right")]; legs = [j for j in range(12) if j not in ank]
    walk = np.array([s["kick"] == "walk" for s in spec]); e = json.load(open(REPO / "source/locomanipulation_mjx/locomanipulation_mjx/data/paper_v0_100hz.json"))["events"]["joint_friction"]["params"]
    c.update(test=np.full(n, K.TESTS.index("walk")), command=np.where(walk[:, None], [[.35, 0., 0.]], 0.), on=np.full(n, 300), off=np.where(walk, 700, 301), goal_at=np.where(walk, -1, 300), direction=np.full(n, -1))
    c["end"] = np.where(walk, 700, 300) + int(STAND * HZ)
    zero = lambda *q: np.zeros((n, *q))
    c.update(friction_static=np.repeat(col("mu")[:, None], 3, 1), friction_dynamic=np.repeat(col("mu")[:, None], 3, 1), torso_kg=col("torso_kg"), arm_mass_scale=np.ones((n, 14)), payload_kg=np.repeat(col("hand_kg")[:, None], 2, 1),
             gain=np.ones((n, 27)), strength=np.ones((n, 27)), encoder_rad=zero(27), drive_J=np.full((n, 2), .08), drive_k=np.full((n, 2), 2000.), drive_c=np.full((n, 2), 10.), drive_rigid=np.zeros(n, bool),
             delay_s=np.round(col("delay_ms") / 10) / 100, delay_steps=np.round(col("delay_ms") / 10).astype(int), imu_bias_deg=np.c_[zero(), col("pitch_bias"), zero()], imu_lag_s=col("imu_lag_ms") / 1e3, gyro_bias=zero(3), vib_gain=np.ones(n),
             vib_hz=np.full(n, 22.), vib_phase=zero(3), start_z=np.full(n, .005), start_rp=zero(2), start_vel=zero(6), start_q=zero(27), start_qd=zero(27), push_from=np.full(n, -1), push_to=np.full(n, -1), push_n=zero(3))
    c["coulomb_nm"] = np.repeat([[e["coulomb_nm"][x] for x in names]], n, 0); c["viscous_nms"] = np.repeat([[e["viscous_nms"].get(x, 0.) for x in names]], n, 0)
    c["coulomb_nm"][:, ank] *= col("ankle_friction")[:, None]; c["coulomb_nm"][:, legs] *= col("leg_friction")[:, None]; c["gain"][:, ank] = col("ankle_gain")[:, None]
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in c.items()}); print(f"{out}: {K.digest(K.load(out))}, {n} robots")


def judge_recording(path, cases):
    """judge() on a recording of mujoco.py or isaac.py: the pelvis's pitch and place."""
    from evals.policy_tests import cases as K
    c, r = K.load(cases), K.load(path)
    if str(r["cases"]) != K.digest(c): raise SystemExit(f"{path}: recorded on other cases")
    got = []
    for i in range(len(c["end"])):
        p, end = r["pelvis"][i].astype(float), int(c["end"][i]); q = p[:, 3:]
        x = np.full((end, 13), np.nan); x[:, 0] = np.degrees(np.arcsin(np.clip(2 * (q[:end, 0] * q[:end, 2] - q[:end, 3] * q[:end, 1]), -1, 1))); x[:, 2:5] = p[:end, :3]
        got.append(judge(x, int(r["fell"][i]), end - int(STAND * HZ)))
    print(f"{path}: {len(got)} robots; falls {sum(j['fell'] for j in got)}, sway {sum(j['sways'] for j in got)}, still {sum(j['still'] for j in got)}")
    return got


def main():
    p = argparse.ArgumentParser(); p.add_argument("--export", type=Path); p.add_argument("--out", type=Path); p.add_argument("--write_cases", type=Path); p.add_argument("--chain", type=Path); p.add_argument("--judge", type=Path); p.add_argument("--cases_file", type=Path)
    p.add_argument("--grid", action="store_true"); p.add_argument("--focus", action="store_true"); p.add_argument("--late", action="store_true"); p.add_argument("--test", action="store_true"); p.add_argument("--backward", action="store_true", help="200 shoves backwards"); p.add_argument("--light", action="store_true", help="200 pushes of 20 to 60 N from any side"); p.add_argument("--wide", type=int, default=0); p.add_argument("--random", type=int, default=0); p.add_argument("--cases", type=Path); p.add_argument("--only_sways", action="store_true")
    p.add_argument("--seed", type=int, default=1); p.add_argument("--workers", type=int, default=20); p.add_argument("--correction", default="off", choices=("on", "off")); p.add_argument("--first", type=int); p.add_argument("--lead_ms", type=float, default=0.0, help="correct the pitch reading by the gyro times this"); p.add_argument("--gyro_lag_ms", type=float, default=0.0)
    a = p.parse_args()
    if a.judge: return judge_recording(a.judge, a.cases_file)
    if a.cases:
        z = np.load(a.cases, allow_pickle=False); spec = json.loads(str(z["spec"]))
        if a.only_sways: spec = [s for s, r in zip(spec, json.loads(str(z["judged"]))) if r["sways"]]
    else:
        spec = grid() if a.grid else focus() if a.focus else late() if a.late else backward(seed=a.seed) if a.backward else light(seed=a.seed) if a.light else test(seed=a.seed) if a.test else wide(a.wide, a.seed) if a.wide else draw(a.random, a.seed)
    spec = spec[:a.first] if a.first else spec
    if a.write_cases: return write_cases(spec, a.chain, a.write_cases)
    e = json.load(open(REPO / "source/locomanipulation_mjx/locomanipulation_mjx/data/paper_v0_100hz.json"))["events"]["joint_friction"]["params"]
    from evals.mujoco.sim import ALL_NAMES
    dyn = {"coulomb": np.array([e["coulomb_nm"][n] for n in ALL_NAMES]), "viscous": np.array([e["viscous_nms"].get(n, 0.) for n in ALL_NAMES])}
    t0, got = time.time(), []
    with Pool(a.workers, maxtasksperchild=3) as pool:
        for r in pool.imap_unordered(job, [(i, a.export.resolve(), a.correction == "on", s, dyn, a.lead_ms / 1e3, a.gyro_lag_ms / 1e3) for i, s in enumerate(spec)]):
            got.append(r)
            if len(got) % 50 == 0: print(f"{len(got)}/{len(spec)} {time.time() - t0:.0f} s", flush=True)
    got.sort(key=lambda r: r[0]); judged = [judge(r[1], r[2], r[3]) for r in got]
    np.savez_compressed(a.out, spec=json.dumps(spec), judged=json.dumps(judged), rec=np.stack([r[1] for r in got]), fell=[r[2] for r in got], kick_end=[r[3] for r in got])
    print(f"{len(spec)} robots, {time.time() - t0:.0f} s, one takes {np.median([r[4] for r in got]):.0f} s; falls {sum(j['fell'] for j in judged)}, sway {sum(j['sways'] for j in judged)}, still {sum(j['still'] for j in judged)}")


if __name__ == "__main__":
    main()
