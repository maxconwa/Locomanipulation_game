"""The pinned eval conditions, stamped into every scorecard so plots only join points taken the same way.

DEFAULTS holds, per backend and body, what the scorecards run with unless a flag overrides it. stamp() records the
conditions, a hash of them (the plots join points with equal hashes) and the code's commit (not hashed: the env's
code changes between runs, the eval doesn't).
"""

from __future__ import annotations

import hashlib
import json
import subprocess

from .outputs import REPO

# the actuator overrides for nominal motors (Isaac hydra syntax): their gains and strength, and no encoder offsets
NOMINAL_MOTORS = ["env.events.actuator_scales.params.gain_range=[1.0,1.0]",
                  "env.events.actuator_scales.params.strength_range=[1.0,1.0]",
                  "env.events.actuator_scales.params.joint_gain_ranges=null",
                  "env.encoder_offset_rad=null"]

DEFAULTS = {
    ("isaac", "legs"): dict(num_envs=84, segments_per_env=6, seed=7, motors="nominal", actions="mean"),
    ("isaac", "arms"): dict(num_envs=64, goals=8, seed=7, motors="run", actions="mean", level=10),
    # the paper's MuJoCo evaluations: 1000 commands (125 robots x 8) and 1000 goals per phase (125 robots x 8)
    ("mujoco", "legs"): dict(num_envs=125, segments_per_env=8, seed=7, plant="isaac", actions="mean"),
    ("mujoco", "arms"): dict(num_envs=125, goals=8, seed=7, plant="isaac", actions="mean"),
}


def commit() -> str:
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def conditions_hash(conditions: dict) -> str:
    return hashlib.sha1(json.dumps(conditions, sort_keys=True, default=str).encode()).hexdigest()[:10]


def stamp(backend: str, body: str, **conditions) -> dict:
    """{"conditions", "conditions_hash", "code_commit"} for a result dict. A MuJoCo result's conditions name its version."""
    c = dict(backend=backend, body=body, **conditions)
    if backend == "mujoco":
        from evals.mujoco.version import MUJOCO
        c["mujoco"] = MUJOCO
    return {"conditions": c, "conditions_hash": conditions_hash(c), "code_commit": commit()}


def reward_share(text: str) -> dict:
    """--reward_share: `v` (both agents' lambda at v) or `L/A` (lambda_legs L, lambda_arms A), each in [0, 1]."""
    parts = [float(x) for x in str(text).split("/")]
    if len(parts) == 1:
        parts *= 2
    if len(parts) != 2 or not all(0.0 <= v <= 1.0 for v in parts):
        raise ValueError(f"--reward_share {text!r}: `v` or `legs/arms`, each in [0, 1]")
    return {"legs": parts[0], "arms": parts[1]}


def drive_condition(drive: str) -> dict:
    """The conditions entry of --drive: {"drive": "on"} with GOLEM's hip-roll drive model (evals/mujoco/drive.py),
    nothing with rigid joints (so a rigid result's conditions are as before the option)."""
    return {"drive": "on"} if drive == "on" else {}


def drive_suffix(drive: str) -> str:
    """The file-name suffix of --drive: _drive with the hip-roll drive model, nothing with rigid joints."""
    return "_drive" if drive == "on" else ""


def add_drive_argument(p):
    """--drive on|off, the MuJoCo evals' hip-roll drive model (GOLEM's sim's default) or rigid joints."""
    p.add_argument("--drive", default="off", choices=["on", "off"],
                   help="on: the robot's hip-roll drive (evals/mujoco/drive.py: a rotor carrying the PD, a gear spring,"
                        " the encoder on the rotor, the targets 4 ms late; GOLEM's sim has the same drive, with 4-16 ms drawn per reset); off: rigid joints.")


def obs_delay_condition(ms: float) -> dict:
    """The conditions entry of --obs_delay_ms: {"obs_delay_ms": v} when set, nothing at 0 (results as before the option)."""
    return {"obs_delay_ms": float(ms)} if ms else {}


def obs_delay_suffix(ms: float) -> str:
    """The file-name suffix of --obs_delay_ms: _obs<v>ms when set, nothing at 0."""
    return f"_obs{float(ms):g}ms" if ms else ""


def add_obs_delay_argument(p):
    """--obs_delay_ms, the MuJoCo evals' joint-reading latency."""
    p.add_argument("--obs_delay_ms", type=float, default=0.0,
                   help="every joint's q and dq reading (the policy's and the controllers', not the motors' own PD) this"
                        " many ms late: the robot stack's latency from a /lowstate sample to its command (the hip-roll"
                        " drive's walking fit wants about 4-6 ms with the drive's 4 ms target delay). Default 0: none.")


def colliders_condition(colliders: str) -> dict:
    """The conditions entry of the robot's colliders: {"colliders": "full"} when every link collides
    (assets/h1_2_colliders.py), nothing with each simulator's "old" ones (so the results from before 2026-12-22 keep
    their conditions)."""
    return {} if colliders == "old" else {"colliders": colliders}


def colliders_suffix(colliders: str) -> str:
    """The MuJoCo evals' file-name suffix: _full, nothing with the "old" colliders (the files from before 2026-12-22)."""
    return "" if colliders == "old" else f"_{colliders}"


def colliders_override_suffix(argv: list[str]) -> str:
    """The Isaac scorecards' file-name suffix when env.colliders=<v> is on the command line: _colliders_<v>, nothing with
    the run's own."""
    values = [x.split("=", 1)[1] for x in argv if x.lstrip("+~").startswith("env.colliders=")]
    return f"_colliders_{values[-1]}" if values else ""


OLDER_PLANT = {"feet": "mesh", "one_friction": False, "one_joint_speed": False}  # run_files.py's


def plant_condition(cfg) -> dict:
    """The conditions entries of the feet's shape, the friction and the joint speed an Isaac eval ran with: nothing for the ones all runs from before
    2026-12-28 had, so that their results keep their conditions."""
    return {k: getattr(cfg, k) for k, old in OLDER_PLANT.items() if getattr(cfg, k) != old}


def plant_override_suffix(argv: list[str]) -> str:
    """The Isaac scorecards' file-name suffix when one of these is on the command line: _<key>_<value> each."""
    given = dict(x.lstrip("+~").removeprefix("env.").split("=", 1) for x in argv if x.lstrip("+~").startswith(tuple(f"env.{k}=" for k in OLDER_PLANT)))
    return "".join(f"_{k}_{given[k]}" for k in OLDER_PLANT if k in given)


def reward_share_suffix(share: dict | None) -> str:
    """The file-name suffix of a pinned reward share: _share<v> when both are equal, else _share<L>-<A> (legs-arms)."""
    if share is None:
        return ""
    if share["legs"] == share["arms"]:
        return f"_share{share['legs']:g}"
    return f"_share{share['legs']:g}-{share['arms']:g}"
