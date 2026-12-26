"""Walking to a target (x, y, heading): the cases, one file that both simulators read, and the target, law and odometry that
waypoints_mujoco.py and waypoints_isaac.py step for every robot.

    python -m evals.policy_tests.waypoints_mujoco --export <dir> --out m.npz
    python -m evals.policy_tests.waypoints_isaac  --checkpoint <pt> --out i.npz --headless
    python -m evals.policy_tests.score_waypoints --out <base> BEST=best_m.npz,best_i.npz NEW=m.npz,i.npz

One robot per row, one target each, given at `at` (2 s of standing first) in the stance frame of that moment.

GROUPS (which targets)                                       SETS (which robots)
  near   240: 5 to 35 cm    `by` = 1.3 x the law's            varied     drawn as training draws them, never changed again:
  mid    120: .35 to 1.5 m  generous nominal time + 3 s                  near, mid, far and turn meet the 240 robots of the turns
  far    120: 1.5 to 4 m    after `at`; end 4 s later                    test (seed 2513), hands the 200 of the hands test (2515)
  turn   240: the turns test's own turns, rate x time         one_model  the same rows on one model: friction 1, no payload, motors
  hands  200: the hands test's own short walks and turns,                and masses as in the model, targets 10 ms late; the starts,
         speed x time; `hands_at`, 4 s after the velocity                hand goals and the odometry's errors are varied's
         command would have ended, a new pair of hand goals,  readings   64 of one_model's walks, four times: the position reading
         then 10 s                                                       stops, comes late, jumps, runs away (FAULTS)
near, mid, far: bearings all round, every second one with a heading change. turn and hands keep the earlier tests' robots, hand
goals and clocks (`end`), so their numbers can stand beside the recorded ones (score_waypoints.py). For them `by` is the end of the
stop. `twin`: one_model's row with the same target. The odometry's errors follow from the seed and the twin's number alone.

A policy trained on targets sees the law's inputs (its legs' last input, "target"), with or without the law's speed as its
"velocity_commands" beside them; one trained on velocity commands gets only that speed (--gain, --slowest, --lowpass: its own, where the law has no PICKED).
The law, its thresholds and when a move is over are the run's own: prepare() takes its target_law.py and target_walk.py as they are, with
everything in target_law.PICKED (walk_settings: all of it or a stop, for both kinds of policy), and
stops where they lack something, disagree with the run's settings or (check_limits) refuse a case's limits. Noticing a failed reading is the robot's rule (LOSS). What the robot does
then is this test's own choice: the target becomes the place it stands on (way 0), so the law's speed runs down to 0, until the next
target."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path

import numpy as np

from evals.common import target_walk as W
from evals.policy_tests import cases as K

FILE = Path(__file__).with_name("waypoints.npz")
GROUPS, SETS = ("near", "mid", "far", "turn", "hands"), ("one_model", "varied", "readings")
KINDS = ("fine", "none", "late", "jump", "runaway")
SETTLE_S, STAND_S, HANDS_S = 2.0, 4.0, 10.0
LOSS = dict(lost_s=0.3, lost_speed=1.5, lost_step=0.05, window_s=0.5, window_speed=1.0)   # evals/deploy/move_target.LOSS, short_moves.FAULTS
SETTINGS = {"odometry": W.ODOMETRY, "not_in_law": [], "walk": dict(gain=1.0, slowest=1.0, lowpass_s=0.0)}   # prepare() fills them in; walk: what TargetWalk is given


def files_of(walk) -> dict:
    """The law's files as loaded: target_walk.py, target_law.py and any other target_*.py it takes from beside that one (target_carry.py)."""
    more = {Path(m.__file__).stem: Path(m.__file__) for m in vars(walk).values() if inspect.ismodule(m) and Path(getattr(m, "__file__", None) or "").stem.startswith("target_")}
    more.pop("target_law", None)
    return {"law": Path(walk.L.__file__), "walk": Path(walk.__file__), "others": more}


FILES = {**files_of(W), "waypoints": Path(__file__)}


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- the run's own law

LAW = "source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/mdp/target_law.py"
WALK = "evals/common/target_walk.py"
NEEDS = {   # what this file calls or reads; README.md says what each must be
    "law": ("wrap", "place", "follow", "INPUTS"),
    "walk": ("L", "ODOMETRY", "TargetWalk"),
    "TargetWalk": ("give", "step", "seen", "_reading", "_normal", "n", "dt", "o", "alpha", "past", "read", "at_yaw", "offset", "due", "every", "delay",
                   "command", "way", "on", "arrived", "target")}
# the keys of env.yaml's "target" at b32ea48 that only training's draws and rewards use
TRAINING = {"start_steps", "ramp_steps", "warm_shares", "shares", "cancel_share", "warm_long_m", "short_m", "long_m", "axis_share", "own_heading_share", "turn_rad", "points", "leg_m",
            "bend_rad", "next_m", "band", "band_steps", "speed", "turn_speed", "hold_s", "late", "kernel_window_segments"}


def use_code(folder) -> None:
    """The run's own target_walk.py and the target_law.py it loads itself, from a checkout (or a copy of the two at the same places)."""
    global W, Walk
    folder = Path(folder).resolve()
    for f in (LAW, WALK):
        if not (folder / f).is_file():
            raise SystemExit(f"--law-from {folder}: no {f}")
    spec = importlib.util.spec_from_file_location("lmg_target_walk_run", folder / WALK)
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    Walk = type("Walk", (Failing, W.TargetWalk), {})
    FILES.update(files_of(W))
    if FILES["law"].resolve() != folder / LAW:
        raise SystemExit(f"{folder / WALK} takes its law from {FILES['law']}")


def walk_settings(a, sees_target: bool, target: dict | None) -> dict:
    """What TargetWalk is given besides the case. A law with PICKED: all of PICKED, for either kind of policy, for the class's own defaults are another
    law. gain and slowest are factors on the law file's GAIN and SLOWEST; they are passed here and nowhere else. Training writes what it used into env.yaml,
    target: law: under PICKED's names: a policy that sees its target must have them all there, with PICKED's values. The command line may repeat gain
    and slowest, not change them. A law without PICKED: --gain, --slowest, --lowpass or 1, 1, 0."""
    asked = {k: getattr(a, k) for k in ("gain", "slowest") if getattr(a, k) is not None}
    if sees_target and (asked or a.lowpass or a.settings):
        raise SystemExit("--gain, --slowest, --lowpass and --settings are for policies trained on velocity commands; this one sees its target")
    picked, plain = getattr(W.L, "PICKED", None), lambda v: [plain(x) for x in v] if isinstance(v, (list, tuple)) else v
    if picked is None:
        return {"gain": 1.0, "slowest": 1.0, **asked, "lowpass_s": a.lowpass}
    takes = set(inspect.signature(W.TargetWalk).parameters)
    if not isinstance(picked, dict) or not {"gain", "slowest"} <= set(picked) or set(picked) - takes:
        raise SystemExit(f"target_law.PICKED can't be passed to TargetWalk: {picked}")
    theirs = {k: v for k, v in ((target or {}).get("law") or {}).items() if k in picked}
    if target and set(theirs) != set(picked):
        raise SystemExit(f"the run's settings (target: law:) lack {sorted(set(picked) - set(theirs))} of the law's PICKED")
    for whose, x in (("the run's settings", theirs), ("the command line", asked)):
        wrong = [f"{k}: {v} in {whose}, {picked[k]} in target_law.PICKED" for k, v in x.items() if plain(v) != plain(picked[k])]
        if wrong:
            raise SystemExit("not the law's PICKED:\n  " + "\n  ".join(wrong))
    if getattr(a, "hold", False) and not (sees_target and getattr(a, "once", False)):
        raise SystemExit("--hold goes with --once, for a policy that sees its target")
    if getattr(a, "once", False):
        if sees_target and not getattr(a, "hold", False):
            raise SystemExit("--once alone is for policies trained on velocity commands; this one was trained with the law's corrections (--once --hold: a test)")
        picked = {**picked, "tries": 0, "reopen": None}
    aim = getattr(a, "aim", None) or (target or {}).get("aim")   # m forward, m left, in the target's own frame: where it walks to instead
    return {**picked, **({"aim": tuple(map(float, aim))} if aim else {}), "lowpass_s": a.lowpass}


def numbers(x=None, name="") -> dict:
    """The law's own settings, as its file has them: every number in its upper-case names, tables included -> {"NAME" or "TABLE.key": value}."""
    if x is None:
        return {k: v for n, y in vars(W.L).items() if n.isupper() for k, v in numbers(y, n).items()} if not name else {name: None}
    if isinstance(x, dict):
        return {k: v for n, y in x.items() for k, v in numbers(y, f"{name}.{n}" if name else str(n)).items()}
    return {name: list(x) if isinstance(x, tuple) else x} if isinstance(x, (int, float, str, list, tuple)) else {}


def layout(terms, short_moves=None) -> bool:
    """The legs' inputs: velocity_commands, or target as the last one, with or without velocity_commands. -> whether it sees its target."""
    terms = list(terms)
    if short_moves or {"target_odometry", "target_mode"} & set(terms):
        raise SystemExit("a run of the short moves reads its own distance: it has no place in the waypoint cases")
    if "target" in terms[:-1] or not {"target", "velocity_commands"} & set(terms):
        raise SystemExit(f"the legs' inputs must have velocity_commands, or target as the last one (with or without velocity_commands): {terms}")
    return terms[-1] == "target"


def follows(terms) -> str:
    return " and ".join(t for t in ("target", "velocity_commands") if t in terms)


def read_target(path) -> dict | None:
    """The "target" key of a run's env.yaml or an export's export.yaml."""
    from evals.mujoco.common import _yaml_load_any
    return _yaml_load_any(Path(path).read_text()).get("target")


def prepare(a, sees_target: bool, target: dict | None) -> None:
    """Before the first Walks, in every process: the run's own law and settings, taken as they are. target: the "target" key of the
    policy's settings; a policy trained on velocity commands has none and takes --settings'."""
    if a.law_from:
        use_code(a.law_from)
    if sees_target:
        if not target:
            raise SystemExit('the policy sees its target, but its settings have no "target" key')
    elif a.settings:
        target = read_target(a.settings)
        if not target:
            raise SystemExit(f'{a.settings}: no "target" key')
    missing = [f"target_law.py: {k}" for k in NEEDS["law"] if not hasattr(W.L, k)] + [f"target_walk.py: {k}" for k in NEEDS["walk"] if not hasattr(W, k)]
    if not missing:
        SETTINGS["walk"], SETTINGS["hold"] = walk_settings(a, sees_target, target), getattr(a, "hold", False)
        SETTINGS["let_go"], SETTINGS["let_go_still"] = getattr(a, "let_go", None), getattr(a, "let_go_still", False)
        try:
            one = ask([[0.5, 1.0]])
        except Exception as e:   # noqa: BLE001   whatever another version of it raises
            raise SystemExit(f"target_walk.py's TargetWalk can't be used as README.md says: {type(e).__name__}: {e}") from e
        missing = [f"TargetWalk: {k}" for k in NEEDS["TargetWalk"] if not hasattr(one, k)]
        if not missing and one.seen().shape != (1, W.L.INPUTS):
            missing = [f"TargetWalk.seen(): {one.seen().shape}, not (N, INPUTS = {W.L.INPUTS})"]
    if missing:
        raise SystemExit("the run's law lacks what the runners need (README.md):\n  " + "\n  ".join(missing))
    odometry = (target or {}).get("odometry") or W.ODOMETRY
    if set(odometry) != set(W.ODOMETRY):
        raise SystemExit(f"the settings' odometry has {sorted(odometry)}, target_walk.py knows {sorted(W.ODOMETRY)}")
    if odometry["delay_steps"][1] + 60 >= Failing.MOST_LATE:
        raise SystemExit(f"the odometry's delay of up to {odometry['delay_steps'][1]} steps is longer than this test keeps poses for")
    SETTINGS.update(odometry=odometry, not_in_law=compare({k: v for k, v in (target or {}).items() if k != "odometry"}))
    same_as_theirs(a)


def compare(target: dict) -> list[str]:
    """The run's settings against the law file, by name: a different number stops the runner, and so does a setting of TargetWalk's that
    isn't its default and would not be passed. PICKED's own: walk_settings. -> the names the law file doesn't have."""
    law, wrong, rest, picked = {}, [], [], getattr(W.L, "PICKED", {})
    default = {k: p.default for k, p in inspect.signature(W.TargetWalk).parameters.items() if p.default is not p.empty}
    for k, v in numbers().items():
        if k.startswith("PICKED."):
            continue
        law.setdefault(k.split(".")[-1].lower(), []).append(v)
    for k, v in numbers(target, "").items() if target else ():
        last = k.split(".")[-1].lower()
        if last in TRAINING or k in {f"law.{p}" for p in picked} or k == "aim":   # aim: walk_settings passes it
            continue
        if k.startswith("carry") or last in picked:   # the pushes' numbers have names of the law's; PICKED's names count under law: only
            rest.append(k)
        elif picked and last in default:
            if v != (list(default[last]) if isinstance(default[last], tuple) else default[last]):
                wrong.append(f"{k}: {v} in the settings, a setting of TargetWalk's that PICKED doesn't have")
        elif last not in law:
            rest.append(k)
        elif v not in law[last]:
            wrong.append(f"{k}: {v} in the settings, {law[last][0]} in target_law.py")
    if wrong:
        raise SystemExit("the run's settings are not those of the law file:\n  " + "\n  ".join(wrong))
    return sorted(rest)


def ask(limits):
    """TargetWalk with one target 1 m ahead for a robot per row of limits, one step on."""
    n = len(limits)
    w, pose = W.TargetWalk(W.ODOMETRY, K.DT, np.arange(n), 0, points=2, **SETTINGS["walk"]), np.zeros((n, 3))
    w.give(pose, np.tile([[[1.0, 0.0]]], (n, 1, 1)), 0.0, np.ones(n, int), np.array(limits, float), who=np.ones(n, bool))
    w.step(pose)
    return w


def check_limits(c: dict, rows) -> None:
    """Stop where the law refuses a case's limits: it raises, changes them, or asks for no step towards a target 1 m away."""
    bad = []
    for x in np.unique(c["limits"][rows], axis=0):
        try:
            w = ask([x])
            why = "it asks for no step" if w.arrived.any() else f"it makes {np.round(w.limits[0], 3).tolist()} of them" if not np.allclose(getattr(w, "limits", x), x) else ""
        except (Exception, SystemExit) as e:   # noqa: BLE001
            why = f"{type(e).__name__}: {e}"
        if why:
            bad.append(f"{x.round(3).tolist()} m/s, rad/s in {int((c['limits'][rows] == x).all(1).sum())} rows: {why}")
    if bad:
        raise SystemExit("the law refuses limits of these cases:\n  " + "\n  ".join(bad))


def same_as_theirs(a) -> None:
    """Without a fault, Walk must give the run's own TargetWalk bit for bit: it has its own _reading, and theirs may have changed. The robots walk, stand
    and are then carried off .36 m, so that arriving, the end of a move and starting again are all in it."""
    n, both = 6, []
    rel = np.random.default_rng(5).uniform(-0.6, 0.6, (n, 3))
    for kind in (W.TargetWalk, Walk):
        w, pose, v, seen = kind(SETTINGS["odometry"], K.DT, np.arange(n), 7, points=2, **SETTINGS["walk"]), np.zeros((n, 3)), np.zeros((n, 3)), []
        w.give(pose, rel[:, None, :2], rel[:, 2], np.ones(n, int), np.tile([0.5, 1.0], (n, 1)))
        for k in range(1500):
            w.step(pose)
            v = v + K.DT / 0.3 * (w.command - v)
            pose = W.L.place(pose, K.DT * v) + (900 <= k < 990) * np.array([0.004, 0.0, 0.0])
            seen.append(np.c_[w.seen(), w.command, w.arrived, w.read])
        both.append(np.array(seen))
    if not np.array_equal(*both):
        raise SystemExit("target_walk.py's _reading or step is not the one this test's failing readings were written for: Failing in waypoints.py has to follow it")


# ---------------------------------------------------------------- the case file

def load(path=FILE) -> dict:
    """The file, one row per case for every key of rows_of. In the file each robot is there once: robot_* (a row per robot),
    model_* (the one model), row_robot; the second hand goals beside the hands test's robots."""
    f = K.load(path)
    row = {k[4:]: v for k, v in f.items() if k.startswith("row_")}
    c = {k: v for k, v in f.items() if not k.startswith(("row_", "robot_", "model_", "hands_"))}
    c |= {k: v.astype(int) if v.dtype.kind in "iu" else v for k, v in row.items()}
    n, varied = len(c["robot"]), c["set"] == SETS.index("varied")
    for k in [k[6:] for k in f if k.startswith("robot_")]:
        x = f[f"robot_{k}"][c["robot"]]
        if f"model_{k}" in f:
            x = np.where(varied.reshape((-1,) + (1,) * (x.ndim - 1)), x, f[f"model_{k}"])
        c[k] = x
    second = np.maximum(c["robot"] - (len(f["robot_torso_kg"]) - len(f["hands_drop"])), 0)
    for k in ("pose", "q", "drop"):
        c[f"hands_{k}"] = f[f"hands_{k}"][second]
    c |= {"row": np.arange(n), "goal_at": np.zeros(n, int), "digest": np.array(K.digest(f))}
    return c


def rows_of(c: dict) -> dict:
    """The keys with one row per case."""
    whole = ("trip_low", "trip_high", "trip_dq", "trip_tau", "joints", "payload_offset")
    return {k: v for k, v in c.items() if v.ndim and k not in whole}


def take(c: dict, rows) -> dict:
    """Only these rows; `row` keeps their numbers in the file."""
    own = rows_of(c)
    return {k: v[rows] if k in own else v for k, v in c.items()}


def cells(c: dict) -> np.ndarray:
    """(rows,) what belongs together: a set's group, or a kind of failing reading."""
    return c["set"] * 10 + np.where(c["set"] == 2, c["fault"], c["group"])


GATE = {"near": 120, "turn": 60, "hands": 120}   # the small gate's rows: the first of each group, on one model and on varied robots


def choose(c: dict, sets=None, groups=None, few: int | None = None, gate=False) -> np.ndarray:
    """The rows of these sets and groups (the readings have no group: they come with their set); few: a trial of so many, spread; gate: GATE's."""
    if gate:
        rows = np.sort(np.concatenate([np.flatnonzero((c["set"] == s) & (c["group"] == GROUPS.index(g)))[:n] for s in (0, 1) for g, n in GATE.items()]))
        return rows if not few else rows[np.linspace(0, len(rows) - 1, few).round().astype(int)]
    keep = np.isin(c["set"], [SETS.index(s) for s in sets or SETS])
    if groups:
        keep &= (c["set"] == 2) & (sets is not None and "readings" in sets) | (c["set"] != 2) & np.isin(c["group"], [GROUPS.index(g) for g in groups])
    rows = np.flatnonzero(keep)
    if few:
        key = cells(c)[rows]
        turn = sum(np.where(key == x, np.cumsum(key == x), 0) for x in np.unique(key))   # one of each first
        rows = np.sort(rows[np.argsort(turn, kind="stable")[:few]])
    return rows


# ---------------------------------------------------------------- the target, the law and the odometry while a robot runs

class Failing:
    """In front of TargetWalk (Walk, below): one whose readings can fail once after a target, and the robot's rule for noticing it (LOSS, by the
    readings' time stamps; it judges a healthy reading too). Without a fault bit-equal to TargetWalk. What it keeps is called bad_* or noticed,
    names TargetWalk must not have (its own `quiet` says when a move is over)."""

    MOST_LATE = 128   # steps of poses kept

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        n, theirs = self.n, set(dir(self)) - set(dir(Failing))
        self.bad_kind, self.bad_wait, self.bad_extra, self.bad_push = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros((n, 2))
        self.bad_bias, self.bad_age, self.bad_k = np.zeros((n, 2)), self.delay.copy(), 0
        self.noticed, self.bad_silent = np.zeros(n, bool), np.zeros(n)
        self.bad_stamp, self.bad_window, self.bad_window_stamp = np.zeros(n), None, np.zeros(n)
        clash = [k for k in theirs if k.startswith("bad_") or k == "noticed"] + [k for k in ("fail", "_notice", "MOST_LATE") if hasattr(W.TargetWalk, k)]
        if set(clash) - {"bad_reading"}:
            raise SystemExit(f"TargetWalk has names of this test's own: {clash}")

    def fail(self, who, kind, at, late, push):
        """For the robots in who (N,): what happens to the reading `at` (N,) steps from now. push (N, 2): m, or m/s."""
        self.bad_kind, self.bad_wait, self.bad_extra = (np.where(who, new, old) for new, old in ((kind, self.bad_kind), (at, self.bad_wait), (late, self.bad_extra)))
        self.bad_push = np.where(who[:, None], push, self.bad_push)

    def _reading(self, pose):
        o, first, rows = self.o, self.past is None, np.arange(self.n)
        if first:
            self.past = np.repeat(pose[:, None], self.MOST_LATE, 1)
        else:
            self.past = np.concatenate([pose[:, None], self.past[:, :-1]], 1)
            stay = math.exp(-self.dt / o["offset_s"])
            self.offset = stay * self.offset + math.sqrt(1.0 - stay**2) * self._normal() * o["offset"]
        on, begins = (self.bad_kind > 0) & (self.bad_wait <= 0), (self.bad_kind > 0) & (self.bad_wait == 0)
        self.bad_wait = self.bad_wait - 1
        self.bad_bias = self.bad_bias + (begins & (self.bad_kind == 3))[:, None] * self.bad_push + (on & (self.bad_kind == 4))[:, None] * self.bad_push * self.dt
        want = self.delay + on * (self.bad_kind == 2) * self.bad_extra     # the stream pauses until it is this much behind, no reading goes back in time
        self.bad_age = np.minimum(self.bad_age + 1, want)
        late = self.past[rows, self.bad_age]
        due = ((self.due <= 0) | first)
        new = late + self.offset + self._normal() * o["noise"]
        new[:, :2] += self.bad_bias
        got = due & ~(on & (self.bad_kind == 1)) & ~(self.bad_age < want)
        got = self._notice(got, new, first)
        self.read = np.where(got[:, None], new, self.read)
        self.at_yaw = np.where(got, late[:, 2], self.at_yaw)
        self.due = np.where(self.due <= 0, self.every - 1, self.due - 1)
        self.bad_k += 1

    def _notice(self, got, new, first):
        """move_target.MoveTarget._read, for N robots. A reading older than lost_s counts as none. -> the readings used."""
        f, half, stamp = LOSS, 0.5 * self.dt, (self.bad_k - self.bad_age) * self.dt
        self.bad_silent = self.bad_silent + self.dt
        fresh = got & (self.bad_age * self.dt <= f["lost_s"] + 1e-9)
        if first:
            self.bad_window, self.bad_window_stamp, self.bad_stamp = new.copy(), stamp, stamp
        far = lambda a: np.linalg.norm(new[:, :2] - a[:, :2], axis=1)  # noqa: E731
        leap = far(self.read) > f["lost_speed"] * (stamp - self.bad_stamp) + f["lost_step"]
        away = far(self.bad_window) > f["window_speed"] * (stamp - self.bad_window_stamp) + f["lost_step"]
        if not first:
            self.noticed = self.noticed | (fresh & (leap | away)) | (~fresh & (self.bad_silent > f["lost_s"] + half))
        renew = fresh & (stamp - self.bad_window_stamp > f["window_s"] + half)
        self.bad_window, self.bad_window_stamp = np.where(renew[:, None], new, self.bad_window), np.where(renew, stamp, self.bad_window_stamp)
        self.bad_stamp, self.bad_silent = np.where(fresh, stamp, self.bad_stamp), np.where(fresh, 0.0, self.bad_silent)
        return fresh

    def give(self, pose, *a, who=None, **k):
        super().give(pose, *a, who=who, **k)
        self.noticed = self.noticed & ~(np.ones(self.n, bool) if who is None else who)

    def step(self, pose):
        before = self.command.copy()
        super().step(pose)
        if self.noticed.any():
            still = np.zeros_like(before)
            down = W.L.follow(before, still, self.dt) if self.alpha is None else before * (1.0 - self.alpha)
            lost = self.noticed[:, None]
            self.command, self.way, self.on = np.where(lost, down, self.command), np.where(lost, 0.0, self.way), np.where(lost, False, self.on)
            self.arrived = self.arrived | self.noticed


Walk = type("Walk", (Failing, W.TargetWalk), {})


class Holding:
    """In front of Walk: from the step a target counts as reached the legs' inputs "target" keep that step's values, until the next target."""

    def give(self, pose, *args, who=None, **kw):
        super().give(pose, *args, who=who, **kw)
        who = np.ones(self.n, bool) if who is None else who
        old = getattr(self, "held", np.zeros(self.n, bool))
        self.held, self.kept = np.where(who, False, old), getattr(self, "kept", np.zeros((self.n, W.L.INPUTS)))

    def step(self, pose):
        super().step(pose)
        new = self.arrived & ~self.held
        self.kept, self.held = np.where(new[:, None], super().seen(), self.kept), self.held | new

    def seen(self):
        return np.where(self.held[:, None], self.kept, super().seen())


class LettingGo:
    """In front of Walk: the way to the target grew by more than SETTINGS["let_go"] m over its smallest value while the robot walks (from the target, a
    correction or the reopening on): the target is given up for "stay here", as the node's stop() does it, without corrections there; or, with
    SETTINGS["let_go_still"], for nothing at all, as after a lost reading: a way of 0 and no speed, wherever it drifts to. strayed: that has happened."""

    def give(self, pose, *args, who=None, **kw):
        super().give(pose, *args, who=who, **kw)
        who = np.ones(self.n, bool) if who is None else who
        z = np.zeros(self.n)
        self.least, self.strayed = np.where(who, np.inf, getattr(self, "least", z)), np.where(who, False, getattr(self, "strayed", z > 0))

    def step(self, pose):
        stood = self.arrived.copy()
        super().step(pose)
        far = np.linalg.norm(self.way[:, :2], axis=1)
        self.least = np.where(stood | self.arrived, far, np.minimum(self.least, far))
        now = ~self.strayed & ~self.arrived & (far > self.least + SETTINGS["let_go"])
        if now.any() and SETTINGS.get("let_go_still"):
            self.strayed, self.noticed = self.strayed | now, self.noticed | now
        elif now.any():
            stay = W.L.stay(self.command)
            gone, asked = self.strayed | now, self.asked
            self.give(pose, stay[:, None, :2], stay[:, 2], np.ones(self.n, int), self.limits, who=now)
            self.strayed, self.asked = gone, asked
            self.restarts = np.where(now, int(min(self.tries, 1e6)), self.restarts)


class Walks:
    """The cases' targets for the robots in `rows`, stepped by either simulator: before(k, pose) ahead of policy step k's
    action, walk.step(pose) once its physics are done (mujoco's sim calls it itself), then now(). pose (N, 3): true x, y, heading."""

    def __init__(self, c: dict, rows):
        rows = np.atleast_1d(rows)
        self.c = {k: v[rows] for k, v in rows_of(c).items()}
        front = [k for k, on in ((LettingGo, SETTINGS.get("let_go")), (Holding, SETTINGS.get("hold"))) if on]
        kind = type("Walk", (*front, Walk), {}) if front else Walk
        self.walk = kind(SETTINGS["odometry"], K.DT, self.c["twin"], int(c["seed"]), points=2, **SETTINGS["walk"])
        self.floor, self.given = np.full((len(rows), 3), np.nan), np.zeros(len(rows), bool)   # floor: where the odometry put the target, on the true floor

    def begin(self, pose):
        """Before the first observation: "stay here"."""
        n = len(pose)
        self.walk.give(pose, np.zeros((n, 1, 2)), 0.0, np.ones(n, int), np.tile([0.5, 1.0], (n, 1)))

    def before(self, k: int, pose) -> None:
        c, who = self.c, self.c["at"] == k
        if who.any():
            self.walk.give(pose, c["rel"][:, None, :2], c["rel"][:, 2], np.ones(len(who), int), c["limits"], who=who)
            self.walk.fail(who, c["fault"], c["fault_at"], c["fault_late"], c["fault_push"])
            self.given = self.given | who

    def now(self) -> dict:
        """What the recording keeps of this step: the law's speed, arrived (its clock stands), lost: 1 the reading noticed as lost, 2 the target given up (--let-go)."""
        w = self.walk
        self.floor = np.where(np.isnan(self.floor) & self.given[:, None], w.target, self.floor)
        return {"seen": w.command, "arrived": w.arrived & ~w.noticed, "lost": np.where(getattr(w, "strayed", False), 2, w.noticed)}


# ---------------------------------------------------------------- the recording, the same from both simulators

RECORDED = {"pelvis": (5, np.float32), "seen": (3, np.float16), "feet": (0, np.float16), "hands": (2, np.float32), "arrived": (0, np.uint8), "lost": (0, np.uint8), "trip": (0, np.uint8)}
# pelvis: x, y, z, heading, lean; seen: the law's speed; feet: the less loaded foot, N; hands: how far each wrist truly is from its goal, m, as the 400 cases have it; trip: past a limit of the safety layer


def tape(shape) -> dict:
    return {k: np.zeros((*shape, size) if size else tuple(shape), t) for k, (size, t) in RECORDED.items()}


def pelvis_row(p, q) -> np.ndarray:
    """(..., 5) of positions (..., 3) and quaternions (..., 4: w x y z)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    w, x, y, z = np.moveaxis(q, -1, 0)
    lean = np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))
    return np.concatenate([p, np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))[..., None], lean[..., None]], -1)


def save(out, c: dict, rows, tapes: dict, steps, fell, floor, **said) -> None:
    """tapes: key -> a list, one array per row. The rows one after the other: row i's steps are first[i] to first[i] + steps[i]."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    steps = np.asarray(steps, int)
    flat = {k: np.concatenate([x[:s] for x, s in zip(v, steps)]) for k, v in tapes.items()}
    np.savez_compressed(out, **flat, case=np.asarray(rows), steps=steps, first=np.r_[0, np.cumsum(steps)[:-1]], fell=np.asarray(fell), floor=floor, cases=str(c["digest"]), **said)


def add_arguments(p) -> None:
    p.add_argument("--cases", type=Path, default=FILE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sets", nargs="+", choices=SETS)
    p.add_argument("--groups", nargs="+", choices=GROUPS)
    p.add_argument("--few", type=int, help="A trial: so many rows, spread over the groups (score_waypoints --trial).")
    p.add_argument("--gate", action="store_true", help="The small gate's rows (GATE), nothing else.")
    p.add_argument("--correction", choices=["on", "off"], default="off", help="off, as the recorded tests: the learned arm correction at 0.")
    for name, value in (("gain", None), ("slowest", None), ("lowpass", 0.0)):
        p.add_argument(f"--{name}", type=float, default=value, help="For a policy trained on velocity commands and a law without PICKED (one with: the same values or none).")
    p.add_argument("--once", action="store_true", help="For a policy trained on velocity commands: the law lets go at the first arrival, no correction, no reopening.")
    p.add_argument("--hold", action="store_true", help="With --once, a test for a policy that sees its target: once a target counts as reached its inputs keep that step's values until the next one.")
    p.add_argument("--let-go", type=float, help="m: a target is given up for \"stay here\" once the way to it grew by more than this over its smallest value while the robot walks.")
    p.add_argument("--let-go-still", action="store_true", help="With --let-go: no target at all from then on (a way of 0, no speed), as after a lost reading.")
    p.add_argument("--aim", type=float, nargs=2, help="m forward, m left in the target's own frame: walk to there, for a policy that always stands beside. The test judges by the target itself.")
    p.add_argument("--law-from", type=Path, help="A checkout with the run's own target_law.py and target_walk.py, if it isn't this one.")
    p.add_argument("--settings", type=Path, help="For a policy trained on velocity commands: the env.yaml or export.yaml whose target settings (odometry) it is tested with.")


def said(a) -> dict:
    """What a result says about how it was made."""
    code = Path(__file__).resolve().parents[2] / "COMMIT"   # a frozen copy's own note of what it is
    return {"walk": json.dumps({**SETTINGS["walk"], **({"hold": True} if SETTINGS.get("hold") else {}), **({"let_go": SETTINGS["let_go"], "let_go_still": bool(SETTINGS.get("let_go_still"))} if SETTINGS.get("let_go") else {})}, sort_keys=True), "picked": hasattr(W.L, "PICKED"), "correction": a.correction, "colliders": a.colliders, "law": json.dumps(numbers()), "not_in_law": ", ".join(SETTINGS["not_in_law"]),
            "odometry": json.dumps(SETTINGS["odometry"], sort_keys=True), "code": code.read_text().strip() if code.is_file() else "",
            **{f"sha_{k}": sha(FILES[k]) for k in ("law", "walk", "waypoints")}, "sha_others": ", ".join(f"{k} {sha(p)}" for k, p in sorted(FILES["others"].items()))}
