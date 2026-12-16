"""Fit the hip-roll series drive (evals/mujoco/drive.py: J, k, c and the delay) to the hung robot's chirp and step bags.

The bags: golem_sys_id's joint_excite on the hanging H1-2, one hip roll on at kp 200 / kd 5 and every other motor off
(the 2026-12-16 SysID plan, item 4), converted by golem_sys_id/analysis/extract.py to npz (ls_t, ls_q, lc_t, lc_q, lc_kp,
lc_kd, lc_mode; 27 body slots in LowCmd's order, which is sim.ALL_NAMES's).

The sim replays each bag's own /lowcmd: the measured plant (plant.py) hung by its pelvis with contacts off, every joint
starting where the bag's first /lowstate has it (the pelvis welded to the world, contacts off); the excited hip roll through the drive (its rotor under the bag's kp,
kd and target, delay_ms late; the encoder on the rotor), the other joints passive (motors off: the plant's damping and
friction only). The sim's encoder angle is then compared with the bag's:
- chirp: the frequency response q / q_cmd in 2 Hz bins (log error; 16-24 Hz weighted x4, as the walking fit);
- step: the rms of sim - robot over the full-gain part, over the step amplitude.
On the hung robot only the total latency (command out to angle reported) shows; delay_ms here is that total.

    python -m evals.mujoco.drive_fit.hung_fit synth --mode chirp --out x.npz --J 0.08 --k 2000 --c 10 --delay 4
    python -m evals.mujoco.drive_fit.hung_fit eval  --bags a.npz b.npz --J 0.08 --k 2000 --c 10 --delay 4
    python -m evals.mujoco.drive_fit.hung_fit grid  --bags a.npz b.npz [--J ...] [--k ...] [--c ...] [--delay ...]
                                                    [--walking grid_robocasa.json] [--jobs 2] [--out grid_hung.json]

--walking joins walking_fit.py's grid (the same J, k, c, delay with no reading delay, or --obs_delay to pick one) and
ranks by the sum of both errors. Beside a training: --jobs 2 under taskset -c 16-23 nice -n 19.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
from scipy import signal

from evals.mujoco import common as C
from evals.mujoco.drive import SeriesDrive
from evals.mujoco.sim import ALL_NAMES, mjcf_path, with_pelvis_weld

from .plant import apply_table

TABLE = os.environ.get("JOINT_DYNAMICS", "/tmp/claude-1000/align/h1_2_joint_dynamics.yaml")
FS = 500.0
# --hang band: GOLEM's RoboCasa elastic band (golem_robocasa/h12_robot.py, mujoco_env.ElasticBand at 4c020ab): a rope
# hooked BAND_HOOK above torso_link's origin, k N/m and c N s/m on the hook point's whole velocity, never pushing down,
# its torque about the torso's centre of mass; anchored where the robot hangs at rest
BAND = {"body": "torso_link", "k": 1e4, "c": 2e3, "hook": (0.0, 0.0, 0.55)}
ONSET_S = 0.03  # s after each step edge in the onset metric
BAND_SETTLE_S = 3.0  # s with the joints held at the bag's first reading, the pelvis free, before the replay
BINS = np.arange(2.0, 25.0, 2.0)


def load_bag(path: str, joint: str | None = None) -> dict:
    """A joint_excite bag's arrays in seconds from its first /lowstate; joint: the excited one (else the slot with
    mode 1 and the largest kp)."""
    d = np.load(path)
    t0 = d["ls_t"][0]
    ts, tc = (d["ls_t"] - t0) / 1e9, (d["lc_t"] - t0) / 1e9
    if joint is None:
        slot = int(np.argmax((d["lc_kp"] * (d["lc_mode"] == 1)).max(0)))
    else:
        slot = ALL_NAMES.index(joint)
    return {"name": Path(path).stem, "joint": ALL_NAMES[slot], "slot": slot, "ts": ts, "q": d["ls_q"][:, slot].astype(float),
            "q0": d["ls_q"][0].astype(float), "tc": tc, "q_cmd": d["lc_q"][:, slot].astype(float),
            "kp": d["lc_kp"][:, slot].astype(float), "kd": d["lc_kd"][:, slot].astype(float),
            "chirp": "chirp" in Path(path).stem}


def build_model(mjcf: str | None = None, table: str | None = TABLE, hip_roll_only: bool = False,
                hip_roll_damping: float | None = None, hang: str = "weld") -> mujoco.MjModel:
    # hang weld: the pelvis welded to the world where qpos0 has it (resetting its qpos after each step alone would leave
    # the robot falling freely within the step, the legs weightless); band: the pelvis free, the band on the torso
    spec = mujoco.MjSpec.from_file(str(mjcf or mjcf_path(C.DEFAULT_ASSETS)))
    m = (with_pelvis_weld(spec) if hang == "weld" else spec).compile()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    if table == "mjcf":  # the MJCF's own joints (e.g. damping 10 before c47975e), the hip rolls' links at armature 0.01
        for side in ("left", "right"):
            m.dof_armature[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_hip_roll_joint")]] = 0.01
    else:
        apply_table(m, table, hip_roll_only=hip_roll_only)
    if hip_roll_damping is not None:  # the hip rolls' link damping as a fit variable
        for side in ("left", "right"):
            m.dof_damping[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_hip_roll_joint")]] = hip_roll_damping
    return m


def simulate(bag: dict, J: float, k: float, c: float, delay_ms: float, model: mujoco.MjModel,
             hang: str = "weld") -> np.ndarray:
    """The encoder angle of the bag's joint at its /lowstate times, the sim replaying its /lowcmd."""
    m = model
    d = mujoco.MjData(m)
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ALL_NAMES]
    qadr, vadr = np.array([m.jnt_qposadr[j] for j in jid]), np.array([m.jnt_dofadr[j] for j in jid])
    d.qpos[:7] = m.qpos0[:7]
    d.qpos[qadr] = bag["q0"]
    mujoco.mj_forward(m, d)
    band = hang == "band"  # the model from build_model(hang="band")
    if band:
        body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, BAND["body"])
        hook = np.array(BAND["hook"])
        sag = float(m.body_mass.sum()) * 9.81 / BAND["k"]
        anchor = d.xpos[body] + d.xmat[body].reshape(3, 3) @ hook + np.array([0.0, 0.0, sag])
        vel = np.zeros(6)

        def apply_band():
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, body, vel, 0)
            arm = d.xmat[body].reshape(3, 3) @ hook + d.xpos[body] - d.xipos[body]
            x, v = d.xipos[body] + arm, vel[3:] + np.cross(vel[:3], arm)
            f = -BAND["k"] * (x - anchor) - BAND["c"] * v
            f[2] = max(f[2], 0.0)
            d.xfrc_applied[body, :3], d.xfrc_applied[body, 3:] = f, np.cross(arm, f)

        for _ in range(int(BAND_SETTLE_S / m.opt.timestep)):  # hang at rest, the joints held at the first reading
            apply_band()
            mujoco.mj_step(m, d)
            d.qpos[qadr], d.qvel[vadr] = bag["q0"], 0.0
        mujoco.mj_forward(m, d)
    drive = SeriesDrive(ALL_NAMES, {"joints": [bag["joint"]], "J": J, "k": k, "c": c})
    drive.reset(d.qpos[qadr].copy(), d.qvel[vadr].copy())
    s, dof = bag["slot"], vadr[bag["slot"]]
    effort = np.full(len(ALL_NAMES), float(np.abs(m.jnt_actfrcrange[jid[s]]).max()))  # the MJCF's effort limit (200 N m)
    dt = m.opt.timestep
    n = int(np.ceil(bag["ts"][-1] / dt)) + 1
    t_sim = np.arange(n) * dt
    # the command each physics step sees: the latest /lowcmd at t - delay
    ic = np.clip(np.searchsorted(bag["tc"], t_sim - delay_ms / 1000.0, "right") - 1, 0, None)
    target, kp, kd = np.zeros(len(ALL_NAMES)), np.zeros(len(ALL_NAMES)), np.zeros(len(ALL_NAMES))
    enc = np.zeros(len(ALL_NAMES))
    th = np.zeros(n)
    d.ctrl[:] = 0.0
    for i in range(n):
        target[s], kp[s], kd[s] = bag["q_cmd"][ic[i]], bag["kp"][ic[i]], bag["kd"][ic[i]]
        q, qd = d.qpos[qadr], d.qvel[vadr]
        spring = drive.step(target, q, qd, kp, kd, effort, enc, dt)
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[dof] = spring[0]
        if band:
            apply_band()
        mujoco.mj_step(m, d)
        th[i] = drive.th[0]
    return np.interp(bag["ts"], t_sim, th)


def full_gain(bag: dict) -> np.ndarray:
    """The /lowstate samples where the excited joint's kp is at its run value (past the ramp, before the ramp down)."""
    kp = np.interp(bag["ts"], bag["tc"], bag["kp"])
    return kp >= 0.999 * bag["kp"].max()


def response(bag: dict, q: np.ndarray) -> np.ndarray:
    """q / q_cmd per BINS (complex), over the full-gain part, from the cross spectrum with the command as input."""
    m = full_gain(bag)
    tu = np.arange(bag["ts"][m][0], bag["ts"][m][-1], 1 / FS)
    u = np.interp(tu, bag["tc"], bag["q_cmd"])
    y = np.interp(tu, bag["ts"], q)
    u, y = u - u.mean(), y - y.mean()
    f, puy = signal.csd(u, y, FS, nperseg=1024)
    _, puu = signal.welch(u, FS, nperseg=1024)
    H = puy / puu
    return np.array([complex(np.interp(b, f, H.real), np.interp(b, f, H.imag)) for b in BINS])


def score_bag(bag: dict, q_sim: np.ndarray) -> dict:
    if bag["chirp"]:
        Hs, Hr = response(bag, q_sim), response(bag, bag["q"])
        w = np.where((BINS >= 16) & (BINS <= 24), 4.0, 1.0)
        lr = np.log(Hs / Hr)
        err = float(np.sum(w * (lr.real ** 2 + lr.imag ** 2)) / np.sum(w))
        i20 = int(np.argmin(abs(BINS - 20)))
        return {"bag": bag["name"], "kind": "chirp", "err": err,
                "sim_20Hz": [float(abs(Hs[i20])), float(np.degrees(np.angle(Hs[i20])))],
                "robot_20Hz": [float(abs(Hr[i20])), float(np.degrees(np.angle(Hr[i20])))],
                "H_sim": [[float(abs(h)), float(np.degrees(np.angle(h)))] for h in Hs],
                "H_robot": [[float(abs(h)), float(np.degrees(np.angle(h)))] for h in Hr]}
    m = full_gain(bag)
    amp = max(np.ptp(np.interp(bag["ts"][m], bag["tc"], bag["q_cmd"])) / 2, 1e-3)
    err = float(np.sqrt(np.mean((q_sim[m] - bag["q"][m]) ** 2)) / amp)
    # the onset: the first ONSET_S after each target edge, where the rotor starts at kp step / J after the delay, so
    # J and the delay show apart (the chirp alone trades one for the other)
    edges = bag["tc"][1:][np.abs(np.diff(bag["q_cmd"])) > 0.2 * amp]
    w = np.zeros(len(bag["ts"]), bool)
    for t0 in edges:
        w |= (bag["ts"] >= t0 - 0.004) & (bag["ts"] < t0 + ONSET_S)
    onset = float(np.sqrt(np.mean((q_sim[w] - bag["q"][w]) ** 2))) if w.any() else float("nan")
    return {"bag": bag["name"], "kind": "step", "err": err, "onset_mrad": 1e3 * onset, "onset": onset / amp}


def evaluate(args) -> dict:
    paths, J, k, c, delay, mjcf, hip_roll_only, table, link_d, hang, onset_w = args
    model = build_model(mjcf, table, hip_roll_only, link_d, hang)
    rows = []
    for p in paths:
        bag = load_bag(p)
        rows.append(score_bag(bag, simulate(bag, J, k, c, delay, model, hang)))
    err = float(np.mean([r["err"] for r in rows]))
    onsets = [r["onset"] for r in rows if r["kind"] == "step"]
    if onset_w and onsets:  # the step onsets' rms over the step amplitude, weighted in
        err += onset_w * float(np.mean(onsets))
    return {"J": J, "k": k, "c": c, "delay_ms": delay, "hip_roll_damping": link_d, "err": err, "bags": rows}


def synth(a) -> None:
    """A fake joint_excite bag from the sim itself (known J, k, c, delay): the fit should find them again."""
    p = {"ramp_s": 1.0, "move_s": 1.0, "hold_s": 1.5, "cycles": 3, "f0": 1.0, "f1": 25.0, "duration_s": 20.0,
         "amplitude": 0.018 if a.mode == "chirp" else 0.05}
    run = p["duration_s"] if a.mode == "chirp" else 4 * p["cycles"] * p["hold_s"]
    total = 2 * (p["ramp_s"] + p["move_s"]) + run
    tc = np.arange(0.0, total, 1 / FS)
    slot = ALL_NAMES.index(a.joint)
    q0 = np.zeros(len(ALL_NAMES))
    q_cmd, kp = np.full(len(tc), q0[slot]), np.full(len(tc), a.kp)
    kp[tc < p["ramp_s"]] = a.kp * tc[tc < p["ramp_s"]] / p["ramp_s"]
    end = total - p["ramp_s"]
    kp[tc >= end] = a.kp * (1 - (tc[tc >= end] - end) / p["ramp_s"])
    tr = tc - p["ramp_s"] - p["move_s"]
    on = (tr >= 0) & (tr < run)
    if a.mode == "chirp":
        rate = (p["f1"] - p["f0"]) / p["duration_s"]
        q_cmd[on] += p["amplitude"] * np.sin(2 * np.pi * (p["f0"] * tr[on] + 0.5 * rate * tr[on] ** 2))
    else:
        q_cmd[on] += p["amplitude"] * np.array([1.0, 0.0, -1.0, 0.0])[(tr[on] // p["hold_s"]).astype(int) % 4]
    lc = {"lc_q": np.zeros((len(tc), 27)), "lc_kp": np.zeros((len(tc), 27)), "lc_kd": np.zeros((len(tc), 27)),
          "lc_mode": np.zeros((len(tc), 27), int)}
    lc["lc_q"][:, slot], lc["lc_kp"][:, slot], lc["lc_kd"][:, slot], lc["lc_mode"][:, slot] = q_cmd, kp, a.kd, 1
    ts = tc + 0.0005
    bag = {"name": "synth", "joint": a.joint, "slot": slot, "ts": ts, "q": np.zeros(len(ts)), "q0": q0, "tc": tc,
           "q_cmd": q_cmd, "kp": kp, "kd": np.full(len(tc), a.kd), "chirp": a.mode == "chirp"}
    q = simulate(bag, a.J, a.k, a.c, a.delay, build_model(a.mjcf, a.plant, a.mjcf is not None, None, a.hang), a.hang)
    q += np.random.default_rng(0).normal(0, a.noise, len(q))
    ls_q = np.tile(q0, (len(ts), 1))
    ls_q[:, slot] = q
    np.savez(a.out, ls_t=(ts * 1e9).astype(np.int64), ls_q=ls_q, lc_t=(tc * 1e9).astype(np.int64), **lc)
    print(f"wrote {a.out}: {a.mode} {a.joint} J {a.J} k {a.k} c {a.c} delay {a.delay} ms, noise {a.noise} rad")


def show(r: dict) -> str:
    s = f"J {r['J']:.3f} k {r['k']:.0f} c {r['c']:.1f} delay {r['delay_ms']:.0f} ms"
    if r.get("hip_roll_damping") is not None:
        s += f" link damping {r['hip_roll_damping']:g}"
    s += f"  hung err {r['err']:.3f}"
    if "walk_err" in r:
        s += f"  walking err {r['walk_err']:.3f}  sum {r['sum']:.3f}"
    for b in r["bags"]:
        s += f"\n    {b['bag']}: {b['kind']} {b['err']:.3f}"
        if b["kind"] == "step":
            s += f"  onset {b['onset_mrad']:.2f} mrad rms"
        if b["kind"] == "chirp":
            s += f"  20 Hz sim {b['sim_20Hz'][0]:.3f}/{b['sim_20Hz'][1]:+.0f}  robot {b['robot_20Hz'][0]:.3f}/{b['robot_20Hz'][1]:+.0f}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "eval", "grid"])
    ap.add_argument("--bags", nargs="*", default=[])
    ap.add_argument("--J", type=float, nargs="*", default=[0.03, 0.05, 0.08, 0.12, 0.18])
    ap.add_argument("--k", type=float, nargs="*", default=[1000, 1500, 2000, 3000, 4500, 7000])
    ap.add_argument("--c", type=float, nargs="*", default=[0, 5, 10, 15, 20, 30, 45])
    ap.add_argument("--delay", type=float, nargs="*", default=[2, 4, 6, 8, 10, 12])
    ap.add_argument("--mjcf", default=None, help="an MJCF that carries the table already (CL_Assets c47975e+): "
                                                 "only the hip rolls' line is applied")
    ap.add_argument("--plant", default=TABLE, help="the joint-dynamics yaml (default: GolemSysID's table), or 'mjcf': the "
                                                   "MJCF's own joints, the hip rolls' links at armature 0.01")
    ap.add_argument("--hip_roll_damping", type=float, nargs="*", default=[None],
                    help="the hip rolls' link damping (a grid axis); default: the plant's")
    ap.add_argument("--hang", default="weld", choices=["weld", "band"],
                    help="weld: the pelvis welded to the world (a rigid gantry); band: GOLEM's RoboCasa elastic band")
    ap.add_argument("--onset_weight", type=float, default=0.0,
                    help="add this times the steps' onset error (the first 30 ms after each edge, over the step's "
                         "amplitude) to the ranking: separates J from the delay (try 1)")
    ap.add_argument("--walking", default=None, help="walking_fit.py's grid json to join")
    ap.add_argument("--obs_delay", type=float, default=0.0, help="the walking rows' reading delay to join on")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="grid_hung.json")
    # synth only
    ap.add_argument("--mode", choices=["chirp", "step"], default="chirp")
    ap.add_argument("--joint", default="left_hip_roll_joint")
    ap.add_argument("--kp", type=float, default=200.0)
    ap.add_argument("--kd", type=float, default=5.0)
    ap.add_argument("--noise", type=float, default=2e-4)
    a = ap.parse_args()
    hro = a.mjcf is not None
    if a.cmd == "synth":
        a.J, a.k, a.c, a.delay = a.J[0], a.k[0], a.c[0], a.delay[0]
        synth(a)
        return
    if a.cmd == "eval":
        print(show(evaluate((a.bags, a.J[0], a.k[0], a.c[0], a.delay[0], a.mjcf, hro, a.plant, a.hip_roll_damping[0], a.hang, a.onset_weight))))
        return
    grid = [(a.bags, J, k, c, dl, a.mjcf, hro, a.plant, hd, a.hang, a.onset_weight)
            for J, k, c, dl, hd in itertools.product(a.J, a.k, a.c, a.delay, a.hip_roll_damping)]
    with Pool(a.jobs) as p:
        rows = p.map(evaluate, grid)
    if a.walking:
        walk = {(r["J"], r["k"], r["c"], r["delay_ms"]): r["err"] for r in json.load(open(a.walking))
                if abs(r.get("obs_delay_ms", 0.0) - a.obs_delay) < 1e-6}
        for r in rows:
            w = walk.get((r["J"], r["k"], r["c"], r["delay_ms"]))
            if w is not None:
                r["walk_err"], r["sum"] = w, w + r["err"]
    json.dump(rows, open(a.out, "w"), indent=0)
    key = "sum" if any("sum" in r for r in rows) else "err"
    rows = sorted([r for r in rows if key in r], key=lambda r: r[key])
    for r in rows[:8]:
        print(show(r))


if __name__ == "__main__":
    main()
