"""Fit the series-elastic hip-roll drive (evals/mujoco/drive.py) to the robot's walking bags.

The 2026-11-27 fit (~/bags/coop150k_2026-11-24/analysis/drive20/fit_drive.py), refitted 2026-12-15 on the measured plant
(plant.py: GolemSysID's joint-dynamics table, hip rolls armature 0.01 / damping 0 / friction 0.2) with TABLE set.

Robot curves (walking, hip roll, both sides; robot_curves.json, from the bags by the `robot` command):
  Hq : the 500 Hz command (/lowcmd) -> the reported angle            (bags: sport good_bag_1/2, Coop s1/s2)
  Hv : the policy's target at its tick -> the reported velocity the node reads at that tick (loopgain.py's robot_side;
       100 Hz, carries the loop's phase)                             (bags: Coop s1/s2, FastEnv fe_1440/1445)
Sim curves: FastEnv60k walking the 11-24 run-1 Nav2 schedule in the eval sim of the time (StressMujoco: the 21 Hz
velocity lag, the drive), with a multisine added to both hip-roll targets at every policy step; each curve is
S(u,y)/S(u,x) with the injection u as the instrument (unbiased by the policy's own feedback). delay_ms delays the joint
targets; obs_delay_ms delays every joint's q and dq reading (all 27, not the IMU).

What it needs (env): REPO the eval code of 2026-12-14 (`git archive drive20`, 4e0f659: this file drives its
StressMujoco), FE FastEnv60k's export (GOLEM 4350f1a core_ws/src/lmg_deploy/policies/h12/, LFS-smudged), ANALYSIS the
bags' analysis folder (~/bags/coop150k_2026-11-24/analysis: gate_walk's Nav2 schedule, the bag loaders), TABLE the joint
dynamics yaml (unset: the MJCF's own joints, as the 2026-11-27 fit), OUT a tag for the grid's json.

    python walking_fit.py robot                    # the robot's curves -> robot_curves.json
    GRID='[[J..],[k..],[c..],[delay..],[obs..]]' python walking_fit.py grid robocasa [--jobs 12]
    python walking_fit.py eval robocasa J k c delay_ms [obs_delay_ms]
"""
import argparse, json, os, sys, itertools
from multiprocessing import Pool
import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.expanduser(os.environ.get("ANALYSIS", "~/bags/coop150k_2026-11-24/analysis"))
OUT = os.environ.get("OUT", "")  # grid output tag
TABLE = os.environ.get("TABLE", "")  # the measured joint-dynamics yaml: apply it to the plant
REPO = os.path.expanduser(os.environ.get("REPO", "~/drive20_tree"))
FE = os.path.expanduser(os.environ.get("FE", "~/export_60048"))
FREQS = np.arange(8.0, 37.0, 2.0)
FIT = (FREQS >= 10) & (FREQS <= 30)
HR = (2, 8)
FS = 500.0


def _xs(x, y, u, fs, nper):
    f, suy = signal.csd(u, y, fs, nperseg=nper); _, sux = signal.csd(u, x, fs, nperseg=nper)
    _, suu = signal.welch(u, fs, nperseg=nper); _, syy = signal.welch(y, fs, nperseg=nper)
    return f, suy, sux, suu, syy


def robot():
    sys.path.insert(0, ANALYSIS); sys.path.insert(0, os.path.join(ANALYSIS, "dr_audit"))
    os.chdir(ANALYSIS)
    sys.argv = ["x"]
    from offsets import load  # tolerant loader
    out = {"freqs": FREQS.tolist()}
    # Hq from the 500 Hz command
    Hs, Cs = [], []
    for name in ["sport/good_bag_1", "sport/good_bag_2", "s1", "s2"]:
        d, ev = load(name); t = d["ls_t"]
        if ev.get("nav_start"):
            m = np.zeros(len(t), bool)
            for a, b in zip(ev["nav_start"], ev["nav_end"]): m |= (t >= a + 0.5) & (t < b)
        else:
            m = np.convolve(np.abs(d["ls_dq"][:, :12]).mean(1), np.ones(500) / 500, "same") > 0.3
        ic = np.clip(np.searchsorted(d["lc_t"], t, "right") - 1, 0, None)
        for j in HR:
            x = d["lc_q"][ic][m, j].astype(float); y = d["ls_q"][m, j].astype(float)
            f, pxy = signal.csd(x, y, FS, nperseg=1024); _, pxx = signal.welch(x, FS, nperseg=1024); _, pyy = signal.welch(y, FS, nperseg=1024)
            H = pxy / pxx; C = abs(pxy) ** 2 / (pxx * pyy)
            Hs.append([complex(np.interp(fr, f, H.real), np.interp(fr, f, H.imag)) for fr in FREQS])
            Cs.append([float(np.interp(fr, f, C)) for fr in FREQS])
    Hs, Cs = np.array(Hs), np.array(Cs)
    w = np.clip(Cs, 1e-3, None)
    Hq = (Hs * w).sum(0) / w.sum(0)
    out["Hq"] = [[float(abs(h)), float(np.degrees(np.angle(h)))] for h in Hq]
    out["Hq_coh"] = Cs.mean(0).tolist()
    # Hv from loopgain.py's robot side
    import loopgain
    for tag, names in (("Hv_coop", ["s1", "s2"]), ("Hv_fe", ["fe_1440", "fe_1445"])):
        R = loopgain.robot_side(names)
        lg = np.array(loopgain.FREQS)
        out[tag] = {}
        for side in ("L", "R"):
            H = np.array(R[side]["H"])
            out[tag][side] = [[float(abs(np.interp(fr, lg, H.real) + 1j * np.interp(fr, lg, H.imag))),
                               float(np.degrees(np.angle(np.interp(fr, lg, H.real) + 1j * np.interp(fr, lg, H.imag))))]
                              if lg[0] <= fr <= lg[-1] else None for fr in FREQS]
    json.dump(out, open(os.path.join(HERE, "robot_curves.json"), "w"), indent=1)
    for i, fr in enumerate(FREQS):
        print(f"{fr:4.0f} Hz  Hq {out['Hq'][i][0]:.3f}/{out['Hq'][i][1]:+4.0f} (coh {out['Hq_coh'][i]:.2f})   "
              f"Hv coop L {out['Hv_coop']['L'][i]}  R {out['Hv_coop']['R'][i]}   fe R {out['Hv_fe']['R'][i]}")


def sim_curves(args):
    plant, J, k, c, delay, seed = args[:6]
    obs_delay = args[6] if len(args) > 6 else 0.0
    sys.path.insert(0, REPO)
    os.environ.setdefault("CL_ASSETS_DIR", "/home/max/Locomanipulation_game/third_party/CL_Assets")
    import torch
    torch.set_num_threads(1)
    import evals.deploy.stress_mujoco as SM
    from evals.mujoco.common import load_deploy_cfg
    from evals.mujoco.policy import Recurrent
    sys.path.insert(0, os.path.join(ANALYSIS, "dr_exp"))
    cwd = os.getcwd(); os.chdir(ANALYSIS)
    import gate_walk as GW  # the bag's Nav2 schedule (bag_cmd, TOTAL)
    os.chdir(cwd)
    dep = load_deploy_cfg(FE)
    act = {a: Recurrent(torch.jit.load(os.path.join(FE, f"{a}.pt"), map_location="cpu").eval()) for a in ("legs", "arms")}
    params = None if J <= 0 else {"joints": [".*_hip_roll_joint"], "J": J, "k": k, "c": c}
    f = dict(SM.NOMINAL, dq_lowpass_hz=21.0, delay_ms=delay, drive=False, obs_delay_ms=obs_delay)
    rng = np.random.default_rng(seed)

    class Sim(SM.StressMujoco):
        def __init__(s, *a, **kw):
            super().__init__(*a, **kw)
            if params is not None:
                from evals.mujoco.drive import SeriesDrive
                s.drive = SeriesDrive(SM.ALL_NAMES, params)
                for i in s.drive.idx:
                    s.m.dof_armature[s.vadr[i]] = 0.01
            if TABLE:
                sys.path.insert(0, HERE)
                from plant import apply_table
                apply_table(s.m, TABLE)

        def process_actions(s, a_l, a_a):
            super().process_actions(a_l, a_a)
            s.applied[list(HR)] += s.u_now
            s.x_now = s.applied[list(HR)].copy()

        def actuate(s, target):  # every physics substep: the command being sent and the reported angle
            s.rec5.append((s.u_now.copy(), s.x_now.copy(), s.reported_q()[list(HR)]))
            return super().actuate(target)

    sim = Sim(act, f, dep, plant, rng)
    sim.rec5, sim.u_now, sim.x_now = [], np.zeros(2), np.zeros(2)
    sim.reset(rng)
    DT = sim.policy_dt; n = int(GW.TOTAL / DT)
    ph = rng.uniform(0, 2 * np.pi, (2, len(FREQS)))
    amp = 0.008
    tt = np.arange(n) * DT
    U = np.stack([(amp * np.sin(2 * np.pi * FREQS[None] * tt[:, None] + ph[s][None])).sum(1) for s in range(2)], 1)
    obs = sim.observations()
    rec = {"u": [], "x": [], "dq": [], "walk": []}
    fell = False
    for kk in range(n):
        t = kk * DT
        sim.vel_cmd = GW.bag_cmd(t)
        dq_obs = sim.measured_dq()[list(HR)]
        sim.u_now = U[kk]
        sim.rec5_start = len(sim.rec5)
        obs = sim.step(obs)
        rec["u"].append(U[kk]); rec["x"].append(sim.x_now.copy()); rec["dq"].append(dq_obs)
        rec["walk"].append(any(a <= t < b for a, b in GW.WALK))
        if sim.d.qpos[2] < 0.55: fell = True; break
    R5 = np.array([np.concatenate(r) for r in sim.rec5])
    rec["u5"], rec["x5"], rec["th5"] = R5[:, 0:2], R5[:, 2:4], R5[:, 4:6]
    R = {k_: np.array(v) for k_, v in rec.items()}
    walk = R["walk"]; walk5 = np.repeat(walk, sim.substeps)[:len(R["th5"])]
    if walk.sum() < 600:  # fell (or never walked) before enough walking to estimate: unusable
        nan = np.full(len(FREQS), np.nan + 0j)
        return {"plant": plant, "J": J, "k": k, "c": c, "delay_ms": delay, "obs_delay_ms": obs_delay, "seed": seed, "fell": True,
                "Hq": nan, "Hv": nan, "track_mrad": float("nan")}
    Hq, Hv = [], []
    for s in range(2):
        f5, suy, sux, *_ = _xs(R["x5"][walk5, s], R["th5"][walk5, s], R["u5"][walk5, s], FS, 1024)
        Hq.append([complex(np.interp(fr, f5, (suy / sux).real), np.interp(fr, f5, (suy / sux).imag)) for fr in FREQS])
        f1, suy, sux, *_ = _xs(R["x"][walk, s], R["dq"][walk, s], R["u"][walk, s], 100.0, 256)
        Hv.append([complex(np.interp(fr, f1, (suy / sux).real), np.interp(fr, f1, (suy / sux).imag)) for fr in FREQS])
    # low-frequency tracking: hip roll reported angle against its command, 0.5-5 Hz, while walking
    b = signal.butter(2, [0.5 / 250, 5 / 250], "band", output="sos")
    err = signal.sosfiltfilt(b, (R["x5"] - R["th5"])[walk5], axis=0).std(0).mean()
    return {"plant": plant, "J": J, "k": k, "c": c, "delay_ms": delay, "obs_delay_ms": obs_delay, "seed": seed, "fell": fell,
            "Hq": np.mean(Hq, 0), "Hv": np.mean(Hv, 0), "track_mrad": float(1e3 * err)}


def score(res, rob):
    Hq_r = np.array([a * np.exp(1j * np.radians(p)) for a, p in rob["Hq"]])
    cx = lambda v: v[0] * np.exp(1j * np.radians(v[1])) if v else np.nan  # noqa: E731
    Hv_r = np.array([(cx(rob["Hv_coop"]["L"][i]) + cx(rob["Hv_coop"]["R"][i])) / 2 for i in range(len(FREQS))])
    e = 0.0
    w = np.where((FREQS >= 16) & (FREQS <= 24), 4.0, 1.0)  # where the policy's loop closes
    for Hs, Hr in ((res["Hq"], Hq_r), (res["Hv"], Hv_r)):
        ok = FIT & np.isfinite(Hr) & np.isfinite(Hs)
        lr = np.log(Hs[ok] / Hr[ok])
        e += float(np.sum(w[ok] * (lr.real ** 2 + lr.imag ** 2)) / np.sum(w[ok]))
    return e if np.isfinite(e) and not res["fell"] else float("inf")


def fmt(res, rob):
    s = []
    for i, fr in enumerate(FREQS):
        if fr in (10, 14, 16, 18, 20, 22, 24, 26, 30):
            hq, hv = res["Hq"][i], res["Hv"][i]
            s.append(f"{fr:.0f}: q {abs(hq):.3f}/{np.degrees(np.angle(hq)):+.0f} (robot {rob['Hq'][i][0]:.3f}/{rob['Hq'][i][1]:+.0f})"
                     f"  v {abs(hv):5.2f}/{np.degrees(np.angle(hv)):+4.0f} (robot L {rob['Hv_coop']['L'][i]} R {rob['Hv_coop']['R'][i]})")
    return "\n   ".join(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("rest", nargs="*")
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "robot":
        robot(); sys.exit()
    rob = json.load(open(os.path.join(HERE, "robot_curves.json")))
    if a.cmd == "grid":
        plant = a.rest[0]
        axes = json.loads(os.environ["GRID"]) if os.environ.get("GRID") else [(0.1, 0.2, 0.4, 0.8), (2000., 4000., 8000., 16000.),
                                                                              (0., 5., 15., 30.), (4., 8., 12.)]
        if len(axes) == 4:
            axes = axes + [[0.0]]
        grid = [(plant, J, k, c, dl, s, od) for J, k, c, dl, od in itertools.product(*axes) for s in range(a.seeds)]
        grid += [(plant, 0, 0, 0, dl, s, od) for dl in axes[3] for od in axes[4] for s in range(a.seeds)]  # rigid
        with Pool(a.jobs) as p:
            res = p.map(sim_curves, grid)
        merged = {}
        for r in res:  # the seeds of one parameter set averaged (complex)
            key = (r["J"], r["k"], r["c"], r["delay_ms"], r["obs_delay_ms"])
            m = merged.setdefault(key, {**r, "Hq": 0, "Hv": 0, "n": 0, "fell": False, "track_mrad": 0.0})
            m["Hq"] = m["Hq"] + r["Hq"]; m["Hv"] = m["Hv"] + r["Hv"]; m["n"] += 1
            m["fell"] |= r["fell"]; m["track_mrad"] += r["track_mrad"]
        res = []
        for m in merged.values():
            res.append({**m, "Hq": m["Hq"] / m["n"], "Hv": m["Hv"] / m["n"], "track_mrad": m["track_mrad"] / m["n"]})
        rows = []
        for r in res:
            rows.append({**{k_: r[k_] for k_ in ("J", "k", "c", "delay_ms", "obs_delay_ms", "seed", "fell", "track_mrad")}, "err": score(r, rob),
                         "Hq": [[float(abs(h)), float(np.degrees(np.angle(h)))] for h in r["Hq"]],
                         "Hv": [[float(abs(h)), float(np.degrees(np.angle(h)))] for h in r["Hv"]]})
        json.dump(rows, open(f"grid_{plant}{OUT}.json", "w"), indent=0)  # in the working directory
        rows.sort(key=lambda r: r["err"])
        for r in [r for r in rows if r["J"] == 0][:3] + rows[:8]:
            print(f"J {r['J']} k {r['k']:.0f} c {r['c']:.0f} delay {r['delay_ms']:.0f} obs {r['obs_delay_ms']:.0f}  err {r['err']:.3f} track {r['track_mrad']:.0f} mrad fell {r['fell']}")
    elif a.cmd == "eval":
        plant, J, k, c, dl = a.rest[0], *map(float, a.rest[1:5])
        od = float(a.rest[5]) if len(a.rest) > 5 else 0.0
        r = sim_curves((plant, J, k, c, dl, 0, od))
        print(f"err {score(r, rob):.3f}  track {r['track_mrad']:.0f} mrad  fell {r['fell']}\n   " + fmt(r, rob))
