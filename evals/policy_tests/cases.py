"""The policy tests' cases: one file that both simulators read, so a policy meets the same robots, commands, hand goals and
pushes in Isaac and in MuJoCo.

    python -m evals.policy_tests.cases --run <run dir> --export <its MuJoCo export> --out cases.npz [--seed 2026]

Four tests of PER_TEST cases, one robot each (400 robots, one rollout):
  walk        a velocity command as training draws them (stands included), the arms at their rest pose
  reach       a pair of hand goals from the export's pool, standing
  reach_walk  a moving command as training draws them, then a pair of hand goals WALK_LEAD_S later
  moves       a command held 0.7 to 4 s, then zero for STOP_S (get_steps.py's directions and speeds), holding one hand goal
Every case starts with SETTLE_S of zero command from training's standing reset. Goals and commands are held as long as
training holds them (4 to 8 s). The hand goals come from the whole pool (the goal curriculum's last level); training's
rest goals (10 %) and small goal moves (25 %) are left out.

The robots: training's own draws (the run's params/env.yaml), as absolute values or as offsets from the nominal robot.
Simplified: training draws friction per collider, here one per foot and one for the rest of the body. Yaw and position at
the start are 0. Motors PhysX integrates itself (Isaac's implicit ones) keep their nominal gains, as in training.

digest(cases) names the file: every result records it, and only results with the same one are compared."""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from pathlib import Path

import numpy as np

TESTS = ("walk", "reach", "reach_walk", "moves")
PER_TEST = 100
DT = 0.01            # s: the policy step the tapes are written at
SETTLE_S = 2.0       # s of zero command first
WALK_LEAD_S = 1.0    # s a walking goal's command runs before the goal
STOP_S = 3.0         # s of zero command after a short move
MOVE_HOLD_S = (0.7, 4.0)
LEVEL = 10


def digest(cases: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(cases):
        h.update(k.encode())
        h.update(np.ascontiguousarray(cases[k]).tobytes())
    return h.hexdigest()[:16]


def load(path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def read_env(run: Path) -> dict:
    """params/env.yaml as plain dicts and lists."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def any_tag(loader, suffix, node):
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        return loader.construct_scalar(node)

    Loader.add_multi_constructor("tag:yaml.org,2002:python/", any_tag)
    Loader.add_multi_constructor("!", any_tag)
    return yaml.load((run / "params" / "env.yaml").read_text(), Loader=Loader)


def by_name(names, table, default):
    return np.array([next((v for p, v in table.items() if re.fullmatch(p, n)), default) for n in names], float)


def robots(cfg: dict, names: list[str], n: int, rng: np.random.Generator) -> dict:
    """What training varies between robots, (n, ...) each; joints in names' order."""
    e = {k: v["params"] for k, v in cfg["events"].items() if isinstance(v, dict)}
    j, u = len(names), lambda r, *s: rng.uniform(r[0], r[1], (n, *s))
    out = {}
    p = e["physics_material"]
    static = u(p["static_friction_range"], 3)      # left foot, right foot, the rest
    out["friction_static"] = static
    out["friction_dynamic"] = np.minimum(static, u(p["dynamic_friction_range"], 3))
    out["torso_kg"] = u(e["add_torso_mass"]["mass_distribution_params"])
    out["arm_mass_scale"] = u(e["arm_link_mass"]["mass_distribution_params"], 14)
    p = e["hand_payload"]
    out["payload_kg"] = u(p["mass_range"], 2) * (rng.random((n, 2)) >= p["zero_prob"])
    out["payload_offset"] = np.array(p["offset"], float)
    p = e["joint_friction"]
    out["coulomb_nm"] = np.array([p["coulomb_nm"][x] for x in names]) * u(p["scale_range"], j)
    out["viscous_nms"] = np.array([p["viscous_nms"].get(x, 0.0) for x in names]) * u(p["scale_range"], j)
    p = e["actuator_scales"]
    low = by_name(names, {k: v[0] for k, v in p["joint_gain_ranges"].items()}, p["gain_range"][0])
    high = by_name(names, {k: v[1] for k, v in p["joint_gain_ranges"].items()}, p["gain_range"][1])
    out["gain"] = low + (high - low) * rng.random((n, j))
    out["strength"] = u(p["strength_range"], j)
    # the joints whose motors PhysX integrates itself (the light wrist joints at 100 Hz) are not varied
    for group in cfg["scene"]["robot"]["actuators"].values():
        if "Implicit" in str(group.get("class_type")):
            for i, name in enumerate(names):
                if any(re.fullmatch(x, name) for x in group["joint_names_expr"]):
                    out["gain"][:, i] = out["strength"][:, i] = 1.0
    span = by_name(names, cfg["encoder_offset_rad"], 0.0)
    out["encoder_rad"] = span * rng.uniform(-1, 1, (n, j))
    d = cfg["hip_roll_drive"]
    if not d["enabled"]:
        raise SystemExit("the cases need a run trained with the hip-roll drive")
    out["drive_J"], out["drive_k"], out["drive_c"] = (u(d[f"{k}_range"], 2) for k in ("rotor_inertia", "stiffness", "damping"))
    out["drive_rigid"] = rng.random(n) < d["rigid_prob"]
    low, high = cfg["action_delay_range"]
    out["delay_steps"] = rng.integers(low, high + 1, n)    # physics steps of cfg sim.dt
    out["delay_s"] = out["delay_steps"] * float(cfg["sim"]["dt"])
    i = cfg["lowstate_imu"]
    out["imu_bias_deg"] = np.stack([u(i["quat_bias_deg"][k]) for k in ("roll", "pitch", "yaw")], 1)
    out["imu_lag_s"] = u(i["quat_lag_s"])
    out["gyro_bias"] = np.array(i["gyro_bias_center"]) + np.array(i["gyro_bias"]) * rng.uniform(-1, 1, (n, 3))
    out["vib_gain"], out["vib_hz"], out["vib_phase"] = u(i["vibration_gain"]), u(i["vibration_hz"]), u((0, 2 * math.pi), 3)
    # the start: offsets from the default standing pose (reset_base, reset_joints)
    p = e["reset_base"]
    out["start_z"] = u(p["pose_range"]["z"])
    out["start_rp"] = np.stack([u(p["pose_range"][k]) for k in ("roll", "pitch")], 1)
    out["start_vel"] = np.stack([u(p["velocity_range"][k]) for k in ("x", "y", "z", "roll", "pitch", "yaw")], 1)
    p = e["reset_joints"]
    out["start_q"], out["start_qd"] = u(p["position_range"], j), u(p["velocity_range"], j)
    return out


def push(cfg: dict, start: np.ndarray, end: np.ndarray, rng: np.random.Generator) -> dict:
    """At most one push on a hand per case while its goal is held (training's wrist_contact: rate_per_min a minute): the
    first step, the last, the arm and the force in the world (N)."""
    p, n = cfg["events"]["wrist_contact"]["params"], len(start)
    out = {"push_from": np.full(n, -1), "push_to": np.full(n, -1), "push_arm": rng.integers(0, 2, n), "push_n": np.zeros((n, 3))}
    for i in np.flatnonzero(start >= 0):
        wait = rng.exponential(60.0 / p["rate_per_min"])
        k = start[i] + int(wait / DT)
        if k >= end[i]:
            continue
        cone = math.cos(math.radians(p["down_cone_deg"]))
        down = rng.random() < p["down_prob"]
        cz = -rng.uniform(cone, 1.0) if down else rng.uniform(-1.0, 1.0)
        phi, sz = rng.uniform(0, 2 * math.pi), math.sqrt(1.0 - cz * cz)
        out["push_n"][i] = np.array([sz * math.cos(phi), sz * math.sin(phi), cz]) * rng.uniform(*p["force_range"])
        out["push_from"][i] = k
        out["push_to"][i] = min(end[i], k + int(rng.uniform(*p["duration_range"]) / DT))
    return out


def build(run: Path, export: Path, seed: int) -> dict:
    from evals.common import legs_scorecard as L
    from evals.mujoco.legs.get_steps import DIRECTIONS, SPEEDS
    from evals.mujoco.policy import combined_settings
    from evals.mujoco.runner import GoalPool
    from evals.mujoco.sim import ALL_NAMES, HL

    from evals.deploy.stress_mujoco import safety_estop_limits
    cfg, settings = read_env(run), combined_settings(export, export)
    if abs(float(settings["control_dt"]) - DT) > 1e-9:
        raise SystemExit(f"the tapes are for a {1 / DT:g} Hz policy, the export runs at {1 / float(settings['control_dt']):g}")
    streams = dict(zip(("commands", "goals", "robots", "pushes"), np.random.SeedSequence(seed).spawn(4)))
    rng = {k: np.random.default_rng(s) for k, s in streams.items()}
    n, sampler = PER_TEST * len(TESTS), settings["command_sampler"]
    test = np.repeat(np.arange(len(TESTS)), PER_TEST)
    steps = lambda s: int(round(s / DT))  # noqa: E731
    settle, lead = steps(SETTLE_S), steps(WALK_LEAD_S)
    command, on, off, end = np.zeros((n, 3)), np.full(n, settle), np.zeros(n, int), np.zeros(n, int)
    goal_at = np.full(n, -1)
    r = rng["commands"]
    draws = L.training_commands(PER_TEST, r, {**sampler, "stop_after_walk_prob": 0.0})
    walks = L.walking_commands(PER_TEST, r, sampler)
    grid = [(d, s) for d in DIRECTIONS for s in range(len(SPEEDS))]
    grid = [grid[i % len(grid)] for i in range(PER_TEST)]
    direction = np.full(n, -1)
    for i in range(n):
        name, k = TESTS[test[i]], i % PER_TEST
        hold = steps(r.uniform(*sampler["resampling_time_range"]))
        if name == "walk":
            command[i], end[i] = draws[k], settle + hold
        elif name == "reach":
            goal_at[i], end[i] = settle, settle + hold
        elif name == "reach_walk":
            command[i], goal_at[i], end[i] = walks[k], settle + lead, settle + lead + hold
        else:
            d, s = grid[k]
            command[i] = np.array(DIRECTIONS[d], float) * (SPEEDS[s][0], SPEEDS[s][0], SPEEDS[s][1])
            direction[i] = list(DIRECTIONS).index(d)
            hold = steps(r.uniform(*MOVE_HOLD_S))
            goal_at[i], end[i] = 0, settle + hold + steps(STOP_S)
        off[i] = settle + hold if name == "moves" else end[i]
    out = {"test": test, "command": command, "on": on, "off": off, "end": end, "goal_at": goal_at, "direction": direction}
    # hand goals: the short moves' within standing reach, as get_steps.py's
    pool, g = GoalPool(settings), rng["goals"]
    out["goal_pose"], out["goal_q"], out["goal_drop"] = np.zeros((n, 2, 7)), np.zeros((n, 15)), np.zeros(n)
    out["goal_pose"][..., 3] = 1.0
    standing = [(m & 1) != 0 for m in pool.masks]
    for i in np.flatnonzero(goal_at >= 0):
        moves = TESTS[test[i]] == "moves"
        out["goal_pose"][i], out["goal_q"][i] = pool.draw(g, 1 if moves else LEVEL, standing if moves else None)
        out["goal_drop"][i] = pool.drop
    out.update(robots(cfg, ALL_NAMES, n, rng["robots"]))
    out.update(push(cfg, np.where(test == TESTS.index("moves"), -1, goal_at), end, rng["pushes"]))
    # GOLEM's safety layer: the reported angles' range, and the largest reported speed and motor torque
    safety, span = safety_estop_limits(), HL.estop_range(HL.load_stops())
    out["trip_low"], out["trip_high"] = (np.array([span[x][i] for x in ALL_NAMES], float) for i in (0, 1))
    out["trip_dq"], out["trip_tau"] = safety["velocity"], safety["torque"]
    out["joints"] = np.array(ALL_NAMES)
    out["seed"] = np.array(seed)
    return {k: np.asarray(v) for k, v in out.items()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="The run whose settings the cases are drawn from.")
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: the cases are drawn once; give another name")
    c = build(a.run, a.export, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **c)
    c = load(a.out)
    print(f"{a.out}: {digest(c)}, {len(c['test'])} cases, longest {c['end'].max() * DT:.1f} s")
    for i, name in enumerate(TESTS):
        m = c["test"] == i
        print(f"  {name}: {int((np.abs(c['command'][m]).sum(1) == 0).sum())} stands, {int((c['goal_drop'][m] > 1e-6).sum())}"
              f" goals that need the legs, {int((c['push_from'][m] >= 0).sum())} pushes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
