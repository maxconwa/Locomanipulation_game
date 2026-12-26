"""The legs scorecard, whatever ran it (Isaac or MuJoCo): the velocity commands (scripted segments, program(); or
drawn from the training distribution, sampled_program()), and the scoring of the recorded series.

program(): every env stands SETTLE_S, then runs its own shuffled sequence of segments, each followed by GAP_S of zero
command:
  step   a command held HOLD_S: each axis alone (vx +-0.2/0.4/0.6, vy +-0.15/0.25, wz +-0.2/0.35/0.5) and 8
         combinations, written for the baseline's ranges (vx +-0.7, vy +-0.3, wz +-0.5) and scaled per axis to the
         run's own (a run on sport mode's 0.55 / 0.54 / 0.97 gets vx 0.16-0.47, vy 0.27-0.45, wz 0.39-0.97)
  flick  the sport-mode operator's stick: PULSE_S pulses at the axis's full value (the run's range edge), one every
         U(0.3, 0.5) s, for FLICK_S; per axis and sign
  small  a command of norm U(0.05, 0.15) over (vx, vy, wz) in a random direction, held HOLD_S
Each segment type gets the same number of slots over all envs. sampled_program(): every env stands SETTLE_S, then
holds one command after another, each drawn as training draws them (kind "sampled").

The backend records per policy step: the pelvis velocity in the yaw frame and the yaw rate, the 12 leg angles (LowCmd
order), the torso's roll and pitch, e-stop trips, the feet's world heights and contacts (if it can), and the step of
the env's first fall. compute() resamples to 100 Hz (commands held, the rest interpolated), cuts each env at its fall,
and scores: against sport mode (the lag-allowed command, while stepping: legs_metrics.score), and against the command
the policy sees (the command through the env's low-pass, over the whole program: legs_metrics.command_tracking), with
the fall rate, the share of envs that fell.
"""

from __future__ import annotations

import numpy as np

from . import legs_metrics as lm
from . import sportmode as S
from .scorecard import Row, num

SETTLE_S, HOLD_S, FLICK_S, GAP_S = 2.0, 4.0, 5.0, 2.0
PULSE_S, PULSE_EVERY = 0.15, (0.3, 0.5)
BASE_FULL = (0.7, 0.3, 0.5)  # the baseline's range edges, which STEPS are written for
COMMAND_TAU = 0.5  # s: the env's low-pass on the command the policy sees (ModalVelocityCommandCfg.command_filter_tau)
KINDS = ("step", "flick", "small", "sampled")
STEPS = ([(s * v, 0.0, 0.0) for v in (0.2, 0.4, 0.6) for s in (1, -1)]
         + [(0.0, s * v, 0.0) for v in (0.15, 0.25) for s in (1, -1)]
         + [(0.0, 0.0, s * v) for v in (0.2, 0.35, 0.5) for s in (1, -1)]
         + [(0.4, 0.0, 0.3), (0.4, 0.0, -0.3), (0.3, 0.2, 0.0), (0.3, -0.2, 0.0), (-0.3, 0.0, 0.3),
            (-0.3, 0.0, -0.3), (0.3, 0.15, 0.3), (0.3, -0.15, -0.3)])
FLICKS = [(axis, sign) for axis in range(3) for sign in (1.0, -1.0)]
N_SMALL = 12


def program(num_envs: int, per_env: int, dt: float, rng: np.random.Generator, full: tuple[float, float, float]):
    """(commands (N, T, 3), kind index (N, T): -1 settle, -2 after the env's own program, else KINDS' index, the
    segment's gap included). full: the run's range edge per axis; the steps are scaled by full / BASE_FULL."""
    scale = np.asarray(full) / np.asarray(BASE_FULL)
    types = ([("step", tuple(np.asarray(c) * scale)) for c in STEPS] + [("flick", f) for f in FLICKS]
             + [("small", None)] * N_SMALL)
    slots = [types[i % len(types)] for i in range(num_envs * per_env)]
    rng.shuffle(slots)
    seqs = []
    for e in range(num_envs):
        cmd, kind = [np.zeros((int(round(SETTLE_S / dt)), 3))], [np.full(int(round(SETTLE_S / dt)), -1)]
        for name, spec in slots[e * per_env:(e + 1) * per_env]:
            if name == "step" or name == "small":
                if name == "small":
                    d = rng.normal(size=3)
                    spec = d / np.linalg.norm(d) * rng.uniform(0.05, 0.15)
                n = int(round(HOLD_S / dt))
                seg = np.tile(np.asarray(spec, float), (n, 1))
            else:
                axis, sign = spec
                n = int(round(FLICK_S / dt))
                seg, t = np.zeros((n, 3)), 0.0
                while t < FLICK_S:
                    a, b = int(round(t / dt)), int(round((t + PULSE_S) / dt))
                    seg[a:min(b, n), axis] = sign * full[axis]
                    t += rng.uniform(*PULSE_EVERY)
            gap = int(round(GAP_S / dt))
            cmd += [seg, np.zeros((gap, 3))]
            kind += [np.full(n + gap, KINDS.index(name))]
        seqs.append((np.concatenate(cmd), np.concatenate(kind)))
    T = max(len(c) for c, _ in seqs)
    cmds = np.zeros((num_envs, T, 3))
    kinds = np.full((num_envs, T), -2)
    for e, (c, k) in enumerate(seqs):
        cmds[e, :len(c)], kinds[e, :len(k)] = c, k
    return cmds, kinds


def moving_command(rng: np.random.Generator, command: dict) -> np.ndarray:
    """One moving command (vx, vy, wz) as training draws it (mdp.ModalVelocityCommand; command: the env cfg's
    commands.base_velocity as a dict): a walk along x, along y or a turn in place (pure_*_prob, speeds in
    pure_*_speed, random sign), else uniform over ranges."""
    ranges = command["ranges"]
    c, u, edge = np.zeros(3), rng.random(), 0.0
    for axis, name in enumerate(("longitudinal", "lateral", "turn")):
        prob = float(command[f"pure_{name}_prob"])
        if edge <= u < edge + prob:
            c[axis] = rng.choice((-1.0, 1.0)) * rng.uniform(*command[f"pure_{name}_speed"])
            return c
        edge += prob
    box = np.array([ranges["lin_vel_x"], ranges["lin_vel_y"], ranges["ang_vel_z"]], float)
    return rng.uniform(box[:, 0], box[:, 1])


def walking_commands(n: int, rng: np.random.Generator, command: dict, min_norm: float = 0.1) -> np.ndarray:
    """(n, 3): moving commands as training draws them (moving_command), drawn again while the norm over (vx, vy, wz)
    is under min_norm: every one is a walk, well clear of the env's stand/walk gate."""
    out = np.zeros((n, 3))
    for i in range(n):
        while np.linalg.norm(out[i]) < min_norm:
            out[i] = moving_command(rng, command)
    return out


def training_commands(n: int, rng: np.random.Generator, command: dict) -> np.ndarray:
    """(n, 3): commands as training draws them one after another, stands included (sampled_program's draw): a stand
    (the zero command) with probability rel_standing_envs, else a moving command (moving_command); after a walk,
    with probability stop_after_walk_prob, a stand."""
    out, walked = np.zeros((n, 3)), False
    for i in range(n):
        if walked and rng.random() < float(command["stop_after_walk_prob"]):
            pass
        elif rng.random() >= float(command["rel_standing_envs"]):
            out[i] = moving_command(rng, command)
        walked = bool(np.linalg.norm(out[i]) > float(command["stop_after_walk_speed"]))
    return out


def sampled_program(num_envs: int, per_env: int, dt: float, rng: np.random.Generator, command: dict):
    """program()'s (commands, kind index) with every command drawn from the training distribution
    (mdp.ModalVelocityCommand; command: the env cfg's commands.base_velocity as a dict): per env per_env commands,
    each a stand with probability rel_standing_envs, else a moving command (moving_command); held for
    U(resampling_time_range); after a walk, with probability stop_after_walk_prob, a stand held for
    U(stop_time_range) instead. No gaps: kind "sampled"."""
    settle = int(round(SETTLE_S / dt))
    seqs = []
    for _ in range(num_envs):
        cmd, kind, walked = [np.zeros((settle, 3))], [np.full(settle, -1)], False
        for _ in range(per_env):
            hold = rng.uniform(*command["resampling_time_range"])
            c = np.zeros(3)
            if walked and rng.random() < float(command["stop_after_walk_prob"]):
                hold = rng.uniform(*command["stop_time_range"])
            elif rng.random() >= float(command["rel_standing_envs"]):
                c = moving_command(rng, command)
            walked = bool(np.linalg.norm(c) > float(command["stop_after_walk_speed"]))
            n = int(round(hold / dt))
            cmd.append(np.tile(c, (n, 1)))
            kind.append(np.full(n, KINDS.index("sampled")))
        seqs.append((np.concatenate(cmd), np.concatenate(kind)))
    T = max(len(c) for c, _ in seqs)
    cmds = np.zeros((num_envs, T, 3))
    kinds = np.full((num_envs, T), -2)
    for e, (c, k) in enumerate(seqs):
        cmds[e, :len(c)], kinds[e, :len(k)] = c, k
    return cmds, kinds


def to_100hz(x: np.ndarray, dt: float, hold: bool, n: int, offset: float) -> np.ndarray:
    """(T, ...) samples at times offset + k dt -> n samples at 0.01 s steps: held (the latest sample) or linear."""
    t_src = offset + np.arange(len(x)) * dt
    t = np.arange(n) * S.DT
    if hold:
        k = np.clip(np.searchsorted(t_src, t + 1e-9, side="right") - 1, 0, len(x) - 1)
        return x[k]
    flat = x.reshape(len(x), -1).astype(float)
    out = np.stack([np.interp(t, t_src, flat[:, j]) for j in range(flat.shape[1])], 1)
    return out.reshape((n,) + x.shape[1:])


def compute(cmds: np.ndarray, kinds: np.ndarray, rec: dict, fell_at: np.ndarray, dt: float, gait_period: float,
            estop: np.ndarray | None = None, command_tau: float = COMMAND_TAU) -> dict:
    """Score a recording. cmds (N, T, 3) and kinds (N, T) from program() or sampled_program(); rec: (N, T, ...)
    arrays "vel" (3), "q" (12), "rp" (2), and optionally "foot_z" (2) and "contact" (2, bool); fell_at (N,): the step
    of each env's first fall (T: none); estop (N, T) bool or None (not measured). dt: the policy step; gait_period: the run's stride
    (the averaging window); command_tau: the env's command low-pass (s; 0: none), for the error against the command
    the policy sees."""
    N, T = cmds.shape[:2]
    rp_all = np.unwrap(rec["rp"].astype(float), axis=1)
    has_feet = "foot_z" in rec and "contact" in rec
    series = []
    for e in range(N):
        end = int(fell_at[e])                   # steps 0..end-1 are valid (the fall step's state is the reset's)
        if end < 2 * int(round(1.0 / dt)):
            continue
        n = int(end * dt / S.DT)
        s = dict(cmd=to_100hz(cmds[e, :end], dt, True, n, 0.0),
                 kind=to_100hz(kinds[e, :end], dt, True, n, 0.0),
                 vel=to_100hz(rec["vel"][e, :end], dt, False, n, dt),
                 q=to_100hz(rec["q"][e, :end], dt, False, n, dt),
                 rp=to_100hz(rp_all[e, :end], dt, False, n, dt),
                 estop=to_100hz(estop[e, :end], dt, True, n, dt) if estop is not None else np.full(n, np.nan))
        if has_feet:
            s["foot_z"] = to_100hz(rec["foot_z"][e, :end], dt, False, n, dt)
            s["contact"] = to_100hz(rec["contact"][e, :end].astype(bool), dt, True, n, dt)
        series.append(s)
    if not series:
        raise SystemExit("[evals] legs scorecard: every env fell within its first 2 s: nothing to score")
    masks = [S.stepping(s["q"]) for s in series]
    cmds100, vels100 = [s["cmd"] for s in series], [s["vel"] for s in series]
    stride = int(round(gait_period / S.DT))
    subsets = {kind: [s["kind"] == i for s in series] for i, kind in enumerate(KINDS)}
    res = lm.score(cmds100, vels100, masks, stride, subsets=subsets)
    # against the command the policy sees, over the whole program (standing commands and gaps included, the settle
    # and what follows the env's own program left out), and the same on the commanded samples alone
    seen = [np.stack([S.lpf(c[:, a], command_tau) for a in range(3)], 1) for c in cmds100]
    in_program = [s["kind"] >= 0 for s in series]
    res["command_tracking"] = dict(
        lm.command_tracking(seen, vels100, in_program, stride), command_tau=command_tau,
        while_commanded=lm.command_tracking(seen, vels100, [p & lm.commanded(c) for p, c in zip(in_program, cmds100)],
                                            stride))
    commanded = [lm.commanded(c) for c in cmds100]
    small = subsets["small"]

    def seconds(ms):
        return float(sum(m.sum() for m in ms) * S.DT)

    feet_masks = [m & c for m, c in zip(masks, commanded)]
    res.update(
        num_envs=N, policy_dt=dt, gait_period=gait_period,
        seconds_valid=seconds([np.ones(len(c), bool) for c in cmds100]), seconds_stepping=seconds(masks),
        seconds_commanded=seconds(commanded),
        commanded_not_stepping_share=seconds([c & ~m for c, m in zip(commanded, masks)]) / max(seconds(commanded), 1e-9),
        small_not_stepping_share=seconds([c & s & ~m for c, s, m in zip(commanded, small, masks)])
        / max(seconds([c & s for c, s in zip(commanded, small)]), 1e-9),
        falls=int((fell_at < T).sum()), fall_rate=float((fell_at < T).mean()),
        falls_by_kind={name: int(sum(1 for e in range(N) if fell_at[e] < T and kinds[e, fell_at[e]] == i))
                       for i, name in enumerate(("after_program", "settle") + KINDS, start=-2)},
        falls_per_min=float((fell_at < T).sum() / (np.minimum(fell_at, T).sum() * dt / 60)),
        estop_share=float(np.mean([s["estop"].mean() for s in series])) if series else float("nan"),
        gait=lm.stride_stats([s["q"][:, [3, 9]] for s in series], masks),
        tilt=lm.tilt_stats([s["rp"] for s in series], masks),
        feet=lm.foot_stats([s["q"] for s in series], [s["rp"] for s in series], feet_masks,
                           [s["foot_z"] for s in series] if has_feet else None,
                           [s["contact"] for s in series] if has_feet else None),
    )
    return res


def rows(res: dict) -> list[Row]:
    """The scorecard's rows (scorecard.Row) from compute()'s result, or from an older scorecard json (missing
    metrics are NaN)."""
    lag, ref = res.get("tracking_vs_lagged", {}), S.SPORT_REF
    out = []
    sec = "Tracking: the lag-allowed command, while stepping"
    for key, label, sport, target, sense in S.TARGETS:
        out.append(Row(sec, key, label, num(lag.get(key)), sport, target, sense))
    out += [Row(sec, "lin_err_p95", "Linear velocity error, p95 (m/s)", num(lag.get("lin_err_p95")), 0.221),
            Row(sec, "ang_err_p95", "Angular velocity error, p95 (rad/s)", num(lag.get("ang_err_p95")), 0.122)]
    sec = "The command the policy sees, the whole program: stride-mean velocity error; falls"
    seen = res.get("command_tracking", {})
    falls, envs = num(res.get("falls")), num(res.get("num_envs"))
    out += [Row(sec, "cmd_lin_err_mean", "Linear velocity error vs the command the policy sees, mean (m/s)",
                num(seen.get("lin_err_mean"))),
            Row(sec, "cmd_ang_err_mean", "Angular velocity error vs the command the policy sees, mean (rad/s)",
                num(seen.get("ang_err_mean"))),
            Row(sec, "fall_rate", "Fall rate: envs that fell, share", num(res.get("fall_rate", falls / envs))),
            Row(sec, "falls", "Envs that fell", falls, digits=0)]
    sec = "Response fit per axis"
    for axis, fit in res.get("response", {}).items():
        out += [Row(sec, f"{axis}_gain", f"{axis} gain", num(fit.get("gain"))),
                Row(sec, f"{axis}_delay", f"{axis} delay (s)", num(fit.get("delay")), digits=2),
                Row(sec, f"{axis}_tau", f"{axis} tau (s)", num(fit.get("tau")), digits=2),
                Row(sec, f"{axis}_bias", f"{axis} bias", num(fit.get("bias")))]
    g, b, f = res.get("gait", {}), res.get("tilt", {}), res.get("feet", {})
    sec = "Gait and feet (while commanded and stepping)"
    out += [Row(sec, "stride_T_median", "Stride period, median (s)", num(g.get("stride_T_median")), ref["stride_T_median"]),
            Row(sec, "stride_T_iqr", "Stride period, IQR (s)", num(g.get("stride_T_iqr")), ref["stride_T_iqr"]),
            Row(sec, "steps_per_s", "Steps per second (knee peaks)", num(f.get("steps_per_s")), ref["steps_per_s"], digits=2),
            Row(sec, "clearance_median_cm", "Swing clearance at the knee peak, median (cm)",
                num(f.get("clearance_median_cm")), ref["clearance_median_cm"], digits=1),
            Row(sec, "clearance_p10_cm", "Swing clearance at the knee peak, p10 (cm)",
                num(f.get("clearance_p10_cm")), ref["clearance_p10_cm"], digits=1),
            Row(sec, "stride_dz_median_cm", "Ankle height difference per stride, median (cm)",
                num(f.get("stride_dz_median_cm")), ref["stride_dz_median_cm"], digits=1),
            Row(sec, "stride_dz_p90_cm", "Ankle height difference per stride, p90 (cm)",
                num(f.get("stride_dz_p90_cm")), ref["stride_dz_p90_cm"], digits=1),
            Row(sec, "knee_swing_median", "Knee swing per stride, median (rad)", num(f.get("knee_swing_median")),
                ref["knee_swing_median"], digits=2),
            Row(sec, "knee_peak_median", "Knee swing peak, median (rad)", num(f.get("knee_peak_median")),
                ref["knee_peak_median"], digits=2),
            Row(sec, "air_share", "Foot in the air, share of foot-time", num(f.get("air_share"))),
            Row(sec, "double_support_share", "Both feet down, share of time", num(f.get("double_support_share"))),
            Row(sec, "air_phases_per_s", "Air phases per second", num(f.get("air_phases_per_s")), digits=2),
            Row(sec, "air_phase_s_median", "Air phase duration, median (s)", num(f.get("air_phase_s_median"))),
            Row(sec, "air_lift_median_cm", "Peak lift per air phase, median (cm)", num(f.get("air_lift_median_cm")), digits=1),
            Row(sec, "air_lift_p90_cm", "Peak lift per air phase, p90 (cm)", num(f.get("air_lift_p90_cm")), digits=1)]
    sec = "Posture and safety"
    mujoco = res.get("backend") == "mujoco"  # no e-stop model there; results up to 12-24 store 0 for it
    out += [Row(sec, "roll_sd_deg", "Torso roll sd while stepping (deg)", num(b.get("roll_sd_deg")), ref["roll_sd_deg"], digits=2),
            Row(sec, "pitch_sd_deg", "Torso pitch sd while stepping (deg)", num(b.get("pitch_sd_deg")), ref["pitch_sd_deg"], digits=2),
            Row(sec, "falls_per_min", "Falls per env-minute", num(res.get("falls_per_min"))),
            Row(sec, "estop_share", "GOLEM e-stop trips, share of steps" + (" (not measured in MuJoCo)" if mujoco else ""),
                num(None if mujoco else res.get("estop_share")), digits=4),
            Row(sec, "commanded_not_stepping_share", "Commanded but not stepping, share",
                num(res.get("commanded_not_stepping_share"))),
            Row(sec, "small_not_stepping_share", "Small commands not stepped, share",
                num(res.get("small_not_stepping_share")))]
    sec = "By segment kind"
    for kind, t in res.get("subsets", {}).items():
        if "lin_err_mean" not in t:  # a kind the program did not run
            continue
        for key, label in (("cos_v_mean", "cos v"), ("turn_sign_agree", "turn sense"), ("lin_err_mean", "lin err"),
                           ("ang_err_mean", "ang err"), ("speed_ratio_median", "speed ratio"),
                           ("turn_ratio_median", "turn ratio")):
            out.append(Row(sec, f"{kind}.{key}", f"{kind}: {label}", num(t.get(key))))
    for r in res.get("coupled_rows", []):
        out.append(Row(**r))
    return out


def header(res: dict) -> str:
    full = res.get("full", [float("nan")] * 3)
    other = res.get("other_policy")
    lines = [f"# Legs scorecard ({res.get('backend', 'isaac')}): {res.get('run')} @ {res.get('step')}", "",
             f"{res['num_envs']} envs, {res['seconds_valid']:.0f} s of valid data, {res['seconds_stepping']:.0f} s"
             f" stepping; policy {1 / res['policy_dt']:.0f} Hz, {'sampled' if res.get('stochastic') else 'mean'}"
             f" actions, stride window {res['stride_samples'] * S.DT:.2f} s. Scored against the lag-allowed command"
             f" (no creep correction). Commands: "
             + ("drawn from the training distribution (sampled_program)" if res.get("training_commands") else
                "the scripted segments (program)")
             + f", the run's ranges: full stick vx {full[0]:g}, vy {full[1]:g}, wz {full[2]:g}. Reference: sport mode"
             f" (the H1-2 Sport Mode Walking Report).",
             f"Arms: {other if other else 'held at 0 rad (no arms policy)'}.",
             f"Falls: {res['falls']} of {res['num_envs']} envs (fall rate {res['falls'] / res['num_envs']:.3f}; by the"
             f" segment they fell in: "
             f"{', '.join(f'{k} {v}' for k, v in res['falls_by_kind'].items())})."]
    if res.get("code_commit"):
        lines.append(f"Code {res['code_commit']}, conditions {res.get('conditions_hash')}.")
    return "\n".join(lines)


def footer(res: dict) -> str:
    return f"Run overrides: `{' '.join(res.get('overrides', [])) or '(none)'}`"


# the comparison plots' panels (row keys), direction and turn sense first
PLOT_KEYS = ["cos_v_mean", "turn_sign_agree", "lin_err_mean", "ang_err_mean", "speed_ratio_median",
             "turn_ratio_median", "cmd_lin_err_mean", "cmd_ang_err_mean", "fall_rate", "falls_per_min", "stride_T_median", "steps_per_s", "clearance_median_cm",
             "stride_dz_median_cm", "knee_swing_median", "air_share", "roll_sd_deg", "pitch_sd_deg",
             "commanded_not_stepping_share"]
TRAIN_PANELS = [("Metrics/sport/cos", "Training: direction cos"), ("Metrics/sport/turn_sense", "Training: turn sense"),
                ("Metrics/sport/lin_err", "Training: linear error (m/s)"),
                ("Metrics/sport/ang_err", "Training: angular error (rad/s)"),
                ("Reward / Total reward (mean)", "Total reward per episode"),
                ("Episode / Total timesteps (mean)", "Episode length (steps)"),
                ("Episode_Termination/fell", "Episodes ending in a fall"),
                ("Policy / Standard deviation (legs)", "Legs policy action std")]
