"""Skill replay in MuJoCo: a cheap acceptance test of the arms (and legs) on a sequence of skill-like wrist goals,
without GOLEM's sim. Each goal of the sequence is held for its own time, one after another from a single reset, as
GOLEM's skills hand the controller one pose after another, and scored per goal.

    python -m evals.mujoco.arms.get_skill_replay --checkpoint <run>/checkpoints/agent_<N>.pt
        [--goals synthetic|<skill_goals.npz>] [--mode pinned,free] [--residual on,0] [--episodes 8]
        [--plant robocasa|isaac] [--arms left|right|both] [--workers 8] [--seed 7] [--out <base>]
        real skills: [--seq left_only] [--controller upper_ik] [--timing holds|reactive] [--all_goals]

--mode    pinned: the pelvis welded at the stance height, the legs at their default pose (the arms alone);
          free: the pelvis free, the checkpoint's own legs policy standing (zero velocity command).
--residual on: the arms policy (base controller + its residual); 0: no arms actor, the base controller alone (the
          IK trajectory, gravity offset and integral of mdp.IKPostureArmAction). The two together separate the
          policy's error from the base controller's; each goal's IK error (the joint solution's own wrist error,
          sim.seed_error) separates the base controller's from the solve's.

Goals:
  synthetic  (stance frame: the pelvis's xy and yaw at stance_height over the floor, as training's arm goals)
             GOLEM's own postures first (LEAD: prep, staging_right, staging_left and golem_skills' H12_LMG_PREP, from
             skill_postures.yaml beside this file: golem_upper_ik's named configs by lmg_deploy's kinematics), then
             a left-arm pick and place at a TABLE_Z table: pre-grasp -> grasp -> lift -> carry -> place -> retreat,
             the right arm held at H12_LMG_PREP, held HOLDS_S (6-45 s in all); each episode moves the object and the
             place spot by up to --jitter m. Built from pinch points (<arm>_grasp_frame) and approach angles
             (synthetic_goals).
  <npz>      the real skills: the goals golem_skills sent in GOLEM's sim (skill_goals.npz, extract_goals.py: one row
             per /grasp_frame_target goal, pos_pelvis (N, 2, 3) each arm's grasp-frame position in the pelvis frame,
             NaN for an arm not in the goal, quat_pelvis (N, 2, 4) its orientation, NaN when not logged; run, seq,
             controller, goal_idx, phase, tag, hold, timeout, success; a v2 "reached" flag is used over "success"
             when present). One episode per run of --seq from --controller (default left_only, upper_ik: the runs
             whose skills got through their sequences), its goals in goal_idx order, only the reached ones
             (--all_goals: every goal). Each goal is in the pelvis frame as it is when the goal is sent, and is kept
             in the stance frame from then on (lmg_deploy's request_arm_goal); an arm not in a goal keeps its arm
             command. An orientation not logged (v1) is assumed (--assumed_quat): a posture goal's (tag "posture '<name>'")
             from skill_postures.yaml when it names one there; else carry (default): the arm's last commanded
             orientation (prep's at the start: a segmented move keeps the hand's orientation), or h12prep:
             H12_LMG_PREP's for that arm (ASSUMED_QUAT). The pos15 criterion (15 mm, no rotation) shows how much
             the reach rate rides on the assumption.
             --timing holds (default): each goal held its recorded hold (send to the next send), the next goal sent
             then, reached only within it; reactive: as the skills wait, the next goal once the goal is reached
             (deploy criterion) or at its own recorded timeout. Scored per phase.
--lead auto|on|off: LEAD before the goals (auto: for synthetic only; the real runs start at prep themselves).

Each new goal's joint solution (--seed_solve): pool (default), as lmg_deploy's Controller.request_arm_goal (GOLEM
lmg_deploy/paper-15dof): draw_iters iterations from the current solution with each targeted arm's joints, and the
torso, started at the goal pool's row nearest its goal (the torso at their mean), an arm targeted when its pose
changes from the last goal; warm: from the current solution, falling back to the multi-start solve when that leaves
the wrist more than IK_FALLBACK_M off.

--solve_margin m: the arm command's solve range moved to the joints' soft limits less m (the export's is less
joint_range_margin, 0.1 in training: the solve limits ArmTargetsCommand and lmg_deploy share); evaluation only, the
policy never trained with it.

--draw_from_last: each goal's solve also from the last solution and the default angles, the best kept
(ArmKinematics.solve_best, arm_ik.solve.draw_from_last: on for exports that have it), for an export from before it.

--drive on|off: the robot's hip-roll drive (evals/mujoco/drive.py; GOLEM's sim's default) or rigid joints.

--gravity_scale k: the base controller's gravity offset (mdp.IKPostureArmAction._gravity_offset) times k, evaluation
only: how much a better gravity model would leave the integral to do.

--integral_gain g / --integral_leak_s / --integral_clamp: mdp.IKPostureArmAction's pose-error integral overridden
(gain per policy step; 0 freezes it at 0), evaluation only.

Per goal, on the scored arms (synthetic: --arms, default both; real skills: the arms in the goal, as GOLEM's GoalJudge
judges every targeted arm), all errors on the grasp frame (the pinch point, <arm>_grasp_frame: the export's ee_frames plus the grasp offset, as lmg_deploy):
  reached_<c>    lmg_deploy's GoalJudge: every scored grasp frame within criterion c's tolerance continuously for
                 REACH_SETTLE_S, within the skill's timeout of the goal (synthetic: --timeout, 6 s; real
                 skills: the goal's own recorded timeout and, with --timing holds, its hold); c in REACH_CRITERIA: deploy (15 mm /
                 0.1 rad, GRASP_DEFAULTS in marl_deploy_node.py), posture (the skills' 30 mm / 0.15 rad) and
                 pos15 (15 mm, the orientation not judged)
  t_<c>_s        the time from the goal to that verdict (GoalJudge's: the end of the first REACH_SETTLE_S inside),
                 over the whole hold (None: never), so a late reach shows beside the timeout
  settle_s       the time from the goal after which the pinch point stays within SETTLE_POS_M and the wrist within
                 SETTLE_ROT_RAD of the goal to the goal's end (None: never)
  final_mm/deg   the pinch position and wrist rotation error, median over the goal's last FINAL_S
  jitter_mm      the pinch point's RMS deviation from its JITTER_WINDOW_S moving average over the goal's second half
  overshoot_mm   the largest pinch position error after the first entry into 15 mm / 0.1 rad (None: no entry)
  joint_err_mrad per upper-body joint, the measured angle less the trajectory's target (ik_q, before the gravity
                 offset, integral and residual), mean over the goal's last FINAL_S: what the PD leaves; grav_mrad the
                 gravity offset and integral_mrad the integral applied at the goal's end
  wobble_rms_mm  the pinch point's RMS deviation from its mean over the goal's second half (the slow sway jitter
                 leaves out); wobble_pp_mm the peak to peak of its position error there (the worse scored arm)
  ik_mm          the joint solution's own wrist error at the goal's end (the worse arm; the solve, not the tracking)
  torso_max_deg  max |torso_joint| over the goal; torso_pp_deg its peak to peak
  ankle_margin_deg  the smallest distance of either ankle roll to its target clip (export target_limits)
  clip_margin_deg   the smallest distance of any joint (all 27) to its target clip (export target_limits; negative: past
                    it), and clip_margin_joint the joint it was on
  estop_margin_deg  the same to GOLEM's position e-stop (h1_2_limits.estop_range of the measured stops: 1 deg outside
                    the clip on the legs and torso, ~4.8 on the arms, whose targets sit ARM_TARGET_MIN_INSET inside), and
                    estop_margin_joint
  fell           the robot fell during it (free only); the episode ends there and its later goals are not scored
  t_traj_s       the time from the goal to the base controller's trajectory at its posture (every upper-body
                 joint within arrived_tol of the clipped joint solution: mdp.IKPostureArmAction's trajectory half of
                 "arrived"); t_arrived_s to its whole arrived flag (that and the solution within arrived_reach_tol
                 of the command, which gates the integral and the freeze); t_ik_s to the solution within
                 arrived_reach_tol; t_in_deploy_s to the first sample inside 15 mm / 0.1 rad (t_deploy_s: GoalJudge's
                 verdict, the first 0.5 s window inside). None: not within the goal's time (censored)

Writes logs/evals/<run>/mujoco/arms/skill_replay_<N>[_<goals>][_<plant>][_drive][_full].{json,md}: per (mode, residual) a per-goal
(synthetic) or per-phase (real skills) table over the episodes, and every episode's per-goal record. CPU only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root
from evals.common import conditions as C  # noqa: E402
from evals.common import outputs, runs  # noqa: E402
from evals.mujoco import colliders as COL  # noqa: E402

TABLE_Z = 0.85          # m: the table top above the floor
OBJECT_GRASP_Z = 0.04   # m: the pinch point above the table top at the grasp (a ~8 cm object held at mid height)
# the synthetic sequence: name, the left pinch point in the stance frame relative to the object (x, y) or absolute
# (prep), its height above the table top, the approach pitch below horizontal (deg) and heading (deg, + toward the
# left), and the hold (s)
OBJECT_XY, PLACE_XY = (0.42, 0.18), (0.40, 0.32)
HOLDS_S = {"pre_grasp": 8.0, "grasp": 10.0, "lift": 6.0, "carry": 12.0, "place": 10.0, "retreat": 6.0}
APPROACH_PITCH_DEG = 30.0
POSTURES_YAML = Path(__file__).with_name("skill_postures.yaml")
LEAD = (("prep", 45.0), ("staging_right", 10.0), ("staging_left", 10.0), ("golem_skills_H12_LMG_PREP", 20.0))
HOLD_POSTURE = "golem_skills_H12_LMG_PREP"  # the right arm's pose through the synthetic pick and place
REACH_CRITERIA = {"deploy": (0.015, 0.1), "posture": (0.03, 0.15), "pos15": (0.015, math.inf)}  # (m, rad)
REACH_SETTLE_S, SKILL_TIMEOUT_S = 0.5, 6.0
IK_FALLBACK_M = 0.01
SETTLE_POS_M, SETTLE_ROT_RAD = 0.02, 0.1
FINAL_S, JITTER_WINDOW_S = 1.0, 0.5
ARMS = {"left": (0,), "right": (1,), "both": (0, 1)}
ASSUMED_QUAT = "golem_skills_H12_LMG_PREP"  # the posture whose orientation a real goal without one gets


def rot_zyx(heading_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """The wrist's rotation: its x axis (the approach) at heading (about z) and pitch below horizontal, rolled."""
    h, p, r = (math.radians(v) for v in (heading_deg, pitch_deg, roll_deg))
    rz = np.array([[math.cos(h), -math.sin(h), 0], [math.sin(h), math.cos(h), 0], [0, 0, 1]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return rz @ ry @ rx


def mat_quat(R: np.ndarray) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).reshape(9))
    return q if q[0] >= 0 else -q


def wrist_from_pinch(pinch: np.ndarray, R: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """(7,) the wrist pose whose pinch point (offset in the wrist frame) is at pinch with rotation R."""
    return np.r_[pinch - R @ offset, mat_quat(R)]


def posture_goals(path: Path = POSTURES_YAML) -> dict[str, np.ndarray]:
    """name -> (2, 7) the named posture's wrist poses in the stance frame (skill_postures.yaml's wrist_stance)."""
    import yaml
    data = yaml.safe_load(open(path))["postures"]
    return {n: np.array([p["left"]["wrist_stance"], p["right"]["wrist_stance"]], float) for n, p in data.items()}


def lead_goals() -> list[dict]:
    postures = posture_goals()
    return [{"name": n, "poses": postures[n].copy(), "hold_s": h} for n, h in LEAD]


def synthetic_goals(offsets: np.ndarray, stance_height: float, rng: np.random.Generator | None,
                    jitter: float) -> list[dict]:
    """The left-arm pick and place (module doc), the right arm at HOLD_POSTURE; the object and the place spot moved by
    up to jitter (m)."""
    rest_b = posture_goals()[HOLD_POSTURE]
    j = (lambda: rng.uniform(-jitter, jitter, 2)) if rng is not None and jitter > 0 else (lambda: np.zeros(2))
    obj, place = np.array(OBJECT_XY) + j(), np.array(PLACE_XY) + j()
    z = lambda above: TABLE_Z + above - stance_height  # noqa: E731  (a height above the floor, in the stance frame)
    grasp_z, back = OBJECT_GRASP_Z, 0.10  # the pre-grasp: back along the approach, up
    c = math.cos(math.radians(APPROACH_PITCH_DEG))
    # name: (pinch xyz, heading, pitch)
    spec = {
        "pre_grasp": (np.r_[obj[0] - back * c, obj[1], z(grasp_z + 0.08)], 0.0, APPROACH_PITCH_DEG),
        "grasp": (np.r_[obj, z(grasp_z)], 0.0, APPROACH_PITCH_DEG),
        "lift": (np.r_[obj, z(grasp_z + 0.15)], 0.0, APPROACH_PITCH_DEG),
        "carry": (np.r_[place, z(grasp_z + 0.15)], 20.0, APPROACH_PITCH_DEG),
        "place": (np.r_[place, z(grasp_z + 0.005)], 20.0, APPROACH_PITCH_DEG),
        "retreat": (np.r_[place[0] - back * c, place[1], z(grasp_z + 0.10)], 20.0, APPROACH_PITCH_DEG),
    }
    goals = []
    for name, (pinch, heading, pitch) in spec.items():
        poses = rest_b.copy()
        poses[0] = wrist_from_pinch(pinch, rot_zyx(heading, pitch), offsets[0])
        goals.append({"name": name, "poses": poses, "hold_s": HOLDS_S[name]})
    return goals


def posture_quats(path: Path = POSTURES_YAML) -> dict[str, np.ndarray]:
    """name -> (2, 4) the named posture's grasp-frame orientations (the wrist's) in the pelvis frame (the stance
    frame's where the yaml has no pelvis-frame pose: golem_skills' H12_LMG_PREP; the two agree on an upright pelvis)."""
    import yaml
    data = yaml.safe_load(open(path))["postures"]
    pick = lambda arm: np.asarray(arm.get("grasp_pelvis", arm["grasp_stance"])[3:], float)  # noqa: E731
    return {n: np.stack([pick(p["left"]), pick(p["right"])]) for n, p in data.items()}


def of_controller(data, controller: str) -> np.ndarray:
    """(N,) the rows recorded with controller; v2 (bagged golem_upper_ik runs only) has no controller column."""
    if "controller" in data.files:
        return data["controller"] == controller
    if controller != "upper_ik":
        raise SystemExit(f"this skill_goals.npz has only upper_ik runs (no controller column), not {controller!r}")
    return np.ones(len(data["run"]), bool)


def skill_runs(path: str, controller: str, seq: str) -> list[str]:
    """The runs of seq from controller in the npz, in their number's order."""
    data = np.load(path, allow_pickle=True)
    names = sorted(set(data["run"][of_controller(data, controller) & (data["seq"] == seq)].tolist()),
                   key=lambda r: (len(r), r))
    if not names:
        raise SystemExit(f"{path}: no run of seq {seq!r} from controller {controller!r}")
    return names


def hold_of(data, i: int) -> float:
    """Goal i's recorded hold (send to the next send); a run's last goal has none: its settle, else its timeout."""
    for key in ("hold", "settle", "timeout"):
        v = float(data[key][i])
        if np.isfinite(v):
            return v
    raise ValueError(f"goal {i}: no hold, settle or timeout")


def skill_goals(path: str, run: str, controller: str, offsets: np.ndarray, all_goals: bool = False,
                assumed_quat: str = "carry") -> list[dict]:
    """The real skills' goals of one run (module doc): per goal its wrist poses (2, 7) in the pelvis frame at the send
    (NaN rows: the arms not in it), the arms in it, its phase, tag, hold and timeout."""
    import mujoco
    data = np.load(path, allow_pickle=True)
    rows = np.flatnonzero((data["run"] == run) & of_controller(data, controller))
    rows = rows[np.argsort(data["goal_idx"][rows])]
    reached = data["reached"] if "reached" in data.files else data["success"]
    postures, quats = posture_quats(), data["quat_pelvis"]
    last = postures["prep"].copy()  # each arm's last commanded orientation
    goals = []
    for i in rows:
        if not all_goals and not bool(reached[i]):
            continue
        tag = str(data["tag"][i])
        name = tag.split("'")[1].replace(" ", "_") if tag.startswith("posture '") else None
        poses = np.full((2, 7), np.nan)
        arms = tuple(a for a in range(2) if np.isfinite(data["pos_pelvis"][i, a]).all())
        for a in arms:
            q = quats[i, a]
            assumed = not np.isfinite(q).all()
            if assumed:
                q = (postures[name][a] if name in postures else
                     last[a] if assumed_quat == "carry" else postures[ASSUMED_QUAT][a])
            q = q / np.linalg.norm(q)
            last[a] = q
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, q)
            poses[a] = np.r_[data["pos_pelvis"][i, a] - R.reshape(3, 3) @ offsets[a], q]
        goals.append({"name": f"{int(data['goal_idx'][i])}:{data['phase'][i]}", "phase": str(data["phase"][i]),
                      "tag": tag, "frame": "pelvis", "poses": poses, "arms": arms,
                      "hold_s": hold_of(data, i), "timeout_s": float(data["timeout"][i]),
                      "recorded_reached": bool(reached[i]), "quat_assumed": bool(any(not np.isfinite(quats[i, a]).all() for a in arms))})
    return goals


def moving_average(x: np.ndarray, n: int) -> np.ndarray:
    """x (T, 3) averaged over a centred window of n samples (edges: the samples there are)."""
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    lo = np.clip(np.arange(len(x)) - n // 2, 0, len(x))
    hi = np.clip(np.arange(len(x)) + n // 2 + 1, 0, len(x))
    return (c[hi] - c[lo]) / (hi - lo)[:, None]


def first_time(flags: np.ndarray, dt: float):
    """s from the goal to the first True sample (the step's end), None when none."""
    hit = np.flatnonzero(flags)
    return round(float((hit[0] + 1) * dt), 3) if len(hit) else None


def score_goal(pos_err, rot_err, pinch, torso, ankle_margin, ik_err, scored, dt, fell,
               timeout: float = SKILL_TIMEOUT_S, traj_at=None, ik_tol: float | None = None,
               margins: dict | None = None) -> dict:
    """One goal's record (module doc) from its per-step arrays: pos_err, rot_err (T, 2), pinch (T, 2, 3), torso (T,),
    ankle_margin (T,), ik_err (T,); margins {kind: (margin (T,), joint name (T,))}, kind clip / estop: every joint's
    smallest margin to that range and the joint it is on."""
    T = len(pos_err)
    if T == 0:
        return {"fell": True, "steps": 0, **{f"reached_{c}": False for c in REACH_CRITERIA}}
    s = list(scored)
    inside = (pos_err[:, s] < SETTLE_POS_M).all(1) & (rot_err[:, s] < SETTLE_ROT_RAD).all(1)
    settle = None
    if inside[-1] and not fell:
        out = np.flatnonzero(~inside)
        settle = round(float((out[-1] + 1) * dt if len(out) else 0.0), 3)
    reach = {}
    need = max(1, int(round(REACH_SETTLE_S / dt)))
    for c, (tol_m, tol_rad) in REACH_CRITERIA.items():
        ok = (pos_err[:, s] < tol_m).all(1) & (rot_err[:, s] < tol_rad).all(1)
        run = np.convolve(ok.astype(int), np.ones(need, int), "valid")  # samples inside in each window
        hit = np.flatnonzero(run == need)
        t = round(float((hit[0] + need) * dt), 3) if len(hit) else None
        reach[f"t_{c}_s"] = t
        reach[f"reached_{c}"] = t is not None and t <= timeout + 1e-9
    tol_m, tol_rad = REACH_CRITERIA["deploy"]
    reach["t_in_deploy_s"] = first_time((pos_err[:, s] < tol_m).all(1) & (rot_err[:, s] < tol_rad).all(1), dt)
    if traj_at is not None:
        ik_ok = ik_err < ik_tol
        reach.update(t_traj_s=first_time(traj_at, dt), t_ik_s=first_time(ik_ok, dt),
                     t_arrived_s=first_time(traj_at & ik_ok, dt))
    last = max(1, int(round(FINAL_S / dt)))
    half = pinch[T // 2:]
    jit = []
    for a in s:
        if len(half) >= 2:
            dev = half[:, a] - moving_average(half[:, a], max(1, int(round(JITTER_WINDOW_S / dt))))
            jit.append(float(np.sqrt((np.linalg.norm(dev, axis=1) ** 2).mean())))
    wob, wpp = [], []
    for a in s:
        if len(half) >= 2:
            wob.append(float(np.sqrt((np.linalg.norm(half[:, a] - half[:, a].mean(0), axis=1) ** 2).mean())))
            e = pos_err[T // 2:, a]
            wpp.append(float(e.max() - e.min()))
    entry = np.flatnonzero((pos_err[:, s] < tol_m).all(1) & (rot_err[:, s] < tol_rad).all(1))
    reach["overshoot_mm"] = round(1e3 * float(pos_err[entry[0]:, s].max()), 2) if len(entry) else None
    reach.update(wobble_rms_mm=round(1e3 * max(wob), 3) if wob else None,
                 wobble_pp_mm=round(1e3 * max(wpp), 3) if wpp else None)
    return {"steps": T, "fell": bool(fell), **reach, "settle_s": settle,
            "final_mm": round(1e3 * float(np.median(pos_err[-last:, s].max(1))), 2),
            "final_deg": round(math.degrees(float(np.median(rot_err[-last:, s].max(1)))), 2),
            "jitter_mm": round(1e3 * max(jit), 3) if jit else None,
            "ik_mm": round(1e3 * float(ik_err[-1]), 2),
            "torso_max_deg": round(math.degrees(float(np.abs(torso).max())), 2),
            "torso_pp_deg": round(math.degrees(float(torso.max() - torso.min())), 2),
            "ankle_margin_deg": round(math.degrees(float(ankle_margin.min())), 2),
            **{k: v for kind, (m, j) in (margins or {}).items() for k, v in (
                (f"{kind}_margin_deg", round(math.degrees(float(m.min())), 2)),
                (f"{kind}_margin_joint", str(j[int(np.argmin(m))])))}}


def nearest_pool_row(pool, arm: int, goal: np.ndarray, rot_weight: float) -> np.ndarray:
    """lmg_deploy's Controller._nearest_pool_row: the arm's pool row [torso, the arm's 7] nearest goal (7, stance
    frame): squared position distance plus (rot_weight x rotation angle)^2, the angle squared from 8 (1 - |q . q_row|)."""
    poses, joints = pool.poses[arm], pool.joints[arm]
    d = ((poses[:, :3] - goal[:3]) ** 2).sum(1) + rot_weight ** 2 * 8.0 * (1.0 - np.abs(poses[:, 3:] @ goal[3:]))
    return joints[int(np.argmin(d))]


def send_goal(sim, goal: dict, pool, rot_weight: float, last_poses):
    """Send one goal to the sim's arm command as lmg_deploy does (module doc): a pelvis-frame goal (the real skills')
    kept in the stance frame from now on, an arm not in it keeping its command; the joint solution seeded from the
    goal pool's nearest rows (pool: a runner.GoalPool) or, pool None, warm from the current one with the multi-start
    fallback. Returns (the goal with its stance-frame poses, the seeding used, the poses for the next call's
    last_poses)."""
    from evals.mujoco.sim import apply, relative, yaw_only
    current = np.asarray(sim.seed_q, float).copy()
    if goal.get("frame") == "pelvis":
        p_, q_ = sim.root()
        stance = (sim.stance_pos(), yaw_only(q_))
        poses = sim.goal_v.copy()
        for a_ in goal["arms"]:
            poses[a_] = relative(*stance, apply(p_, q_, goal["poses"][a_]))
        goal = dict(goal, poses=poses)
    if pool is not None:
        poses = np.asarray(goal["poses"], float)
        targeted = (list(goal["arms"]) if "arms" in goal else
                    [a_ for a_ in range(2) if last_poses is None or not np.allclose(poses[a_], last_poses[a_])])
        start = current.copy()
        if targeted:
            unit = lambda x: np.r_[x[:3], x[3:] / np.linalg.norm(x[3:])]  # noqa: E731
            rows = [nearest_pool_row(pool, a_, unit(poses[a_]), rot_weight) for a_ in targeted]
            for a_, row in zip(targeted, rows):
                start[1 + 7 * a_:8 + 7 * a_] = row[1:]
            start[0] = float(np.mean([row[0] for row in rows]))
        sim.set_arm_goal(poses, start)
        solve = "pool:" + "".join("LR"[a_] for a_ in targeted)
    else:
        sim.set_arm_goal(goal["poses"], current)
        solve = "warm"
    last_poses = np.asarray(goal["poses"], float)
    if pool is None and sim.seed_error > IK_FALLBACK_M:
        warm = (sim.seed_q.copy(), sim.seed_error)
        sim.set_arm_goal(goal["poses"], None)
        solve = "multistart"
        if sim.seed_error > warm[1]:  # keep the better of the two
            sim.set_arm_goal(goal["poses"], current)
            solve = "warm"
    return goal, solve, last_poses


def job(spec):
    """One episode: a reset, then every goal of the sequence in turn. Returns its per-goal records."""
    import torch

    from evals.mujoco import runner as R
    from evals.mujoco.sim import TORSO, qconj, qmul, qrot
    torch.set_num_threads(1)
    (e, settings, export, mode, residual, plant, goals_src, arms, seed, jitter, lead, timeout, seed_solve,
     real, drive) = spec
    pinned = mode == "pinned"
    sim = R.make_sim(settings, None if pinned else export, export if residual == "on" else None, plant, pinned=pinned,
                     drive=drive)
    gscale = float(settings["arm_ik"].get("gravity_scale", 1.0))
    if gscale != 1.0:  # evaluation only: the gravity offset scaled
        unscaled = sim._gravity_offset
        sim._gravity_offset = lambda R_pelvis: gscale * unscaled(R_pelvis)
    rng = np.random.default_rng(seed + e)
    offsets = sim._kin.grasp_offset.numpy().astype(float)
    if goals_src == "synthetic":
        goals = synthetic_goals(offsets, sim.stance_height, np.random.default_rng(seed + 1000 + e), jitter)
    else:
        goals = skill_goals(goals_src, real["runs"][e], real["controller"], offsets, real["all_goals"],
                            real["assumed_quat"])
    goals = (lead_goals() if lead else []) + goals
    from evals.mujoco.sim import ALL_NAMES
    ankles = [ALL_NAMES.index(n) for n in ("left_ankle_roll_joint", "right_ankle_roll_joint")]
    lim = settings["target_limits"]
    ank_lo = np.array([lim[ALL_NAMES[i]][0] for i in ankles])
    ank_hi = np.array([lim[ALL_NAMES[i]][1] for i in ankles])
    from evals.mujoco.sim import HL
    estop = HL.estop_range(HL.load_stops())
    # per kind, the joints with that range (ALL_NAMES indices) and its bounds: the target clip, GOLEM's e-stop
    ranges = {}
    for kind, table in (("clip", lim), ("estop", estop)):
        idx = [i for i, n in enumerate(ALL_NAMES) if n in table]
        ranges[kind] = (idx, np.array([table[ALL_NAMES[i]][0] for i in idx]),
                        np.array([table[ALL_NAMES[i]][1] for i in idx]))

    def pinch_w(poses_w):
        return np.stack([poses_w[a, :3] + qrot(poses_w[a, 3:], offsets[a]) for a in range(2)])

    pool = R.GoalPool(settings) if seed_solve == "pool" else None
    if pool is not None and pool.joints[0].shape[1] != 8:
        raise SystemExit("--seed_solve pool needs a 15-DoF goal pool (torso + arm per row)")
    rot_weight = float(settings["arm_ik"]["solve"]["rot_weight"])
    sim.reset(rng)
    R.reset_actors(sim)
    obs = sim.observations()
    records, fell = [], False
    last_poses = None
    for goal in goals:
        group = goal.get("phase", goal["name"])
        if fell:
            records.append({"name": goal["name"], "group": group, "hold_s": goal["hold_s"], "fell": True, "steps": 0,
                            "skipped": True, **{f"reached_{c}": False for c in REACH_CRITERIA}})
            continue
        goal, solve, last_poses = send_goal(sim, goal, pool, rot_weight, last_poses)
        scored = goal.get("arms", arms)
        ik_at_set = sim.seed_error
        obs = sim.observations()
        reactive = real is not None and real["timing"] == "reactive" and "timeout_s" in goal
        if real is not None and "timeout_s" in goal:
            goal_timeout = goal["timeout_s"] if reactive else min(goal["timeout_s"], goal["hold_s"])
            steps = int(round((goal["timeout_s"] if reactive else goal["hold_s"]) / sim.policy_dt))
        else:
            goal_timeout = timeout
            steps = int(round(goal["hold_s"] / sim.policy_dt))
        steps = max(steps, 1)
        tol_m, tol_rad = REACH_CRITERIA["deploy"]
        need, inside = max(1, int(round(REACH_SETTLE_S / sim.policy_dt))), 0
        pos_err, rot_err = np.zeros((steps, 2)), np.zeros((steps, 2))
        pinch, torso = np.zeros((steps, 2, 3)), np.zeros(steps)
        ankle, ik = np.zeros(steps), np.zeros(steps)
        margins = {kind: (np.zeros(steps), np.empty(steps, dtype=object)) for kind in ranges}
        traj_at = np.zeros(steps, bool)
        jerr = np.zeros((steps, sim.n_up))
        c_ik = settings["arm_ik"]
        up = sim.up_idx
        k = 0
        for k in range(steps):
            obs = sim.step(obs)
            if not pinned and R.fell(sim):
                fell = True
                break
            tw = sim.targets_w()
            cur = np.stack([np.r_[sim.d.xpos[w], sim.d.xquat[w]] for w in sim.wrists])
            pt, pc = pinch_w(tw), pinch_w(cur)
            pos_err[k] = np.linalg.norm(pt - pc, axis=1)
            rot_err[k] = [2 * math.acos(min(1.0, abs(qmul(tw[a, 3:], qconj(cur[a, 3:]))[0]))) for a in range(2)]
            pinch[k] = pc
            q = sim.d.qpos[sim.qadr]
            torso[k] = q[TORSO]
            ankle[k] = np.minimum(q[ankles] - ank_lo, ank_hi - q[ankles]).min()
            for kind, (idx, lo_, hi_) in ranges.items():
                m_ = np.minimum(q[idx] - lo_, hi_ - q[idx])
                margins[kind][0][k], margins[kind][1][k] = m_.min(), ALL_NAMES[idx[int(np.argmin(m_))]]
            ik[k] = sim.seed_error
            # the trajectory half of IKPostureArmAction's arrived, on the state the step left (the posture as the
            # next step clips it)
            posture = np.clip(sim.seed_q, sim.lower[up] + c_ik["limit_margin"], sim.upper[up] - c_ik["limit_margin"])
            traj_at[k] = np.abs(sim.ik_q - posture).max() < c_ik["arrived_tol"]
            jerr[k] = q[up] - sim.ik_q
            if reactive:  # the skills send the next goal once GoalJudge says reached
                s_ = list(scored)
                inside = inside + 1 if ((pos_err[k, s_] < tol_m).all() and (rot_err[k, s_] < tol_rad).all()) else 0
                if inside >= need:
                    break
        n = k if fell else k + 1
        rec = score_goal(pos_err[:n], rot_err[:n], pinch[:n], torso[:n], ankle[:n], ik[:n], scored, sim.policy_dt,
                         fell, goal_timeout, traj_at[:n], c_ik["arrived_reach_tol"],
                         {kind: (m[:n], j[:n]) for kind, (m, j) in margins.items()})
        last_n = max(1, min(n, int(round(FINAL_S / sim.policy_dt))))
        import mujoco as _mj
        R_p = np.zeros(9)
        _mj.mju_quat2Mat(R_p, sim.root()[1])
        rec.update(joint_err_mrad=np.round(1e3 * jerr[max(0, n - last_n):n].mean(0), 2).tolist() if n else None,
                   grav_mrad=np.round(1e3 * sim._gravity_offset(R_p.reshape(3, 3)), 2).tolist(),
                   integral_mrad=np.round(1e3 * sim.integral, 2).tolist())
        rec.update(name=goal["name"], group=group, hold_s=goal["hold_s"], held_s=round(n * sim.policy_dt, 3),
                   solve=solve, ik_at_set_mm=round(1e3 * ik_at_set, 2), arms=list(scored),
                   **{k_: goal[k_] for k_ in ("tag", "timeout_s", "recorded_reached", "quat_assumed") if k_ in goal})
        records.append(rec)
    return e, records


def summarize(episodes: list[list[dict]]) -> list[dict]:
    """Per goal group (synthetic: each goal; real skills: each phase) over the episodes, then all goals: how many
    were reached and how fast, settled, the means of the final errors, jitter and IK error, the worst torso angle and
    ankle margin, the falls."""
    groups = list(dict.fromkeys(r.get("group", r["name"]) for ep in episodes for r in ep))
    every = [r for ep in episodes for r in ep]
    rows = []
    for g in groups + (["all"] if len(groups) > 1 else []):
        recs = every if g == "all" else [r for r in every if r.get("group", r["name"]) == g]
        run = [r for r in recs if r.get("steps", 0) > 0]
        settled = [r["settle_s"] for r in run if r.get("settle_s") is not None]
        mean = lambda k: round(float(np.mean([r[k] for r in run if r.get(k) is not None])), 2) if run else None  # noqa: E731
        rows.append({
            "goal": g, "hold_s": round(float(np.nanmedian([r["hold_s"] for r in recs])), 2), "episodes": len(recs),
            "scored": len(run),
            **{k: v for c in REACH_CRITERIA for k, v in (
                (f"reached_{c}", sum(bool(r.get(f"reached_{c}")) for r in recs)),
                (f"t_{c}_s_median", (lambda ts: round(float(np.median(ts)), 2) if ts else None)(
                    [r[f"t_{c}_s"] for r in run if r.get(f"t_{c}_s") is not None])))},
            "settled": len(settled), "settle_s_median": round(float(np.median(settled)), 2) if settled else None,
            "final_mm": mean("final_mm"), "final_deg": mean("final_deg"), "jitter_mm": mean("jitter_mm"),
            "wobble_rms_mm": mean("wobble_rms_mm"), "wobble_pp_mm": mean("wobble_pp_mm"),
            "ik_mm": mean("ik_mm"),
            "torso_max_deg": round(max(r["torso_max_deg"] for r in run), 2) if run else None,
            "torso_pp_deg": round(max(r["torso_pp_deg"] for r in run), 2) if run else None,
            "ankle_margin_deg": round(min(r["ankle_margin_deg"] for r in run), 2) if run else None,
            **{k: v for kind in ("clip", "estop") for k, v in (lambda m: (
                (f"{kind}_margin_deg", m[f"{kind}_margin_deg"] if m else None),
                (f"{kind}_margin_joint", m[f"{kind}_margin_joint"] if m else None)))(
                min((r for r in run if r.get(f"{kind}_margin_deg") is not None),
                    key=lambda r, kind=kind: r[f"{kind}_margin_deg"], default=None))},
            "falls": sum(bool(r.get("fell")) and not r.get("skipped") for r in recs),
            "skipped": sum(bool(r.get("skipped")) for r in recs)})
    return rows


TIMING = (("t_traj_s", "a: trajectory at posture"), ("t_arrived_s", "arrived flag"), ("t_ik_s", "solve within reach tol"),
          ("t_in_deploy_s", "b: first in 15mm/0.1"), ("t_deploy_s", "c: GoalJudge reached"))


def timing_table(episodes: list[list[dict]]) -> str:
    """Per phase (then all): median and p90 (s) of each timing event over the goals that had it within their time,
    with how many did (n/goals), and of b - a over the goals that had both."""
    every = [r for ep in episodes for r in ep if r.get("steps", 0) > 0]
    groups = list(dict.fromkeys(r.get("group", r["name"]) for r in every))
    cols = [label for _, label in TIMING] + ["b - a"]
    lines = ["| phase | goals | " + " | ".join(f"{c}: med / p90 (n)" for c in cols) + " |",
             "|" + "|".join(["---"] * (len(cols) + 2)) + "|"]

    def cell(vals, n):
        if not vals:
            return f"- (0/{n})"
        return f"{np.median(vals):.2f} / {np.percentile(vals, 90):.2f} ({len(vals)}/{n})"
    for g in groups + ["all"]:
        recs = every if g == "all" else [r for r in every if r.get("group", r["name"]) == g]
        row = [cell([r[k] for r in recs if r.get(k) is not None], len(recs)) for k, _ in TIMING]
        both = [r["t_in_deploy_s"] - r["t_traj_s"] for r in recs
                if r.get("t_in_deploy_s") is not None and r.get("t_traj_s") is not None]
        row.append(cell(both, len(recs)))
        lines.append(f"| {g} | {len(recs)} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def table(rows: list[dict]) -> str:
    head = ("| goal | hold s (med) | reached 15mm/0.1 | t (med) s | reached 30mm/0.15 | t (med) s |"
            " reached 15mm (pos only) | settled 2cm/0.1 |"
            " settle s (med) | final mm | final deg | jitter mm | wobble RMS mm | wobble p-p mm | IK mm | max torso deg | torso p-p deg |"
            " min ankle-roll margin deg | min margin deg to clip / e-stop (joint) | falls |")
    lines = [head, "|" + "|".join(["---"] * (head.count("|") - 1)) + "|"]
    f = lambda v: "-" if v is None else f"{v:g}" if isinstance(v, (int, float)) else str(v)  # noqa: E731
    for r in rows:
        lines.append("| " + " | ".join([r["goal"], f(r["hold_s"]), f"{r['reached_deploy']}/{r['episodes']}",
                                        f(r["t_deploy_s_median"]), f"{r['reached_posture']}/{r['episodes']}",
                                        f(r["t_posture_s_median"]), f"{r['reached_pos15']}/{r['episodes']}",
                                        f"{r['settled']}/{r['scored']}",
                                        f(r["settle_s_median"]), f(r["final_mm"]), f(r["final_deg"]),
                                        f(r["jitter_mm"]), f(r["wobble_rms_mm"]), f(r["wobble_pp_mm"]),
                                        f(r["ik_mm"]), f(r["torso_max_deg"]),
                                        f(r["torso_pp_deg"]), f(r["ankle_margin_deg"]),
                                        f"{f(r.get('clip_margin_deg'))} ({r.get('clip_margin_joint') or '-'}) / "
                                        f"{f(r.get('estop_margin_deg'))} ({r.get('estop_margin_joint') or '-'})",
                                        f"{r['falls']}" + (f" (+{r['skipped']} after a fall)" if r["skipped"] else "")])
                     + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--goals", default="synthetic", help="synthetic, or a skill_goals.npz (module doc).")
    p.add_argument("--mode", default="pinned,free", help="pinned, free, or both (comma-separated).")
    p.add_argument("--residual", default="on,0", help="on (the arms policy), 0 (the base controller alone), or both.")
    p.add_argument("--episodes", type=int, default=None,
                   help="Synthetic: episodes (default 8); real skills: the first N runs (default all).")
    p.add_argument("--jitter", type=float, default=0.03, help="Synthetic: m the object and place spot move by.")
    p.add_argument("--arms", default="both", choices=list(ARMS), help="The arms scored (GoalJudge: every targeted).")
    p.add_argument("--seed_solve", default="pool", choices=["pool", "warm"],
                   help="How a new goal's joint solution starts (module doc): pool (lmg_deploy's) or warm.")
    p.add_argument("--lead", default="auto", choices=["auto", "on", "off"],
                   help="GOLEM's postures (LEAD) first (auto: synthetic only).")
    p.add_argument("--seq", default="left_only", help="Real skills: the sequence whose runs are replayed.")
    p.add_argument("--controller", default="upper_ik", help="Real skills: the controller the runs were recorded with.")
    p.add_argument("--timing", default="holds", choices=["holds", "reactive"],
                   help="Real skills: each goal its recorded hold, or until reached / its timeout (module doc).")
    p.add_argument("--all_goals", action="store_true", help="Real skills: the unreached goals too.")
    p.add_argument("--assumed_quat", default="carry", choices=["carry", "h12prep"],
                   help="Real skills: the orientation of a goal that has none logged (module doc).")
    p.add_argument("--timeout", type=float, default=SKILL_TIMEOUT_S, help="s: the skill's timeout for reached_*.")
    p.add_argument("--draw_from_last", type=int, default=None, choices=[0, 1],
                   help="Override the export's arm_ik.solve.draw_from_last (best of three solve starts).")
    C.add_drive_argument(p)
    p.add_argument("--gravity_scale", type=float, default=None, help="The gravity offset times this (module doc).")
    p.add_argument("--posture_hold_mm", type=float, default=None,
                   help="Evaluation only: the arm command's per-step solve kept unless it improves the wrist error by"
                        " more than this (sim.MarlMujoco._update_arm_command).")
    p.add_argument("--draw_torso_gate_deg", type=float, default=None,
                   help="Evaluation only: a new goal's draw keeps the best start whose torso stays within this of the"
                        " last solution's, unless one farther costs --draw_torso_gate_mm less (sim._gated_draw).")
    p.add_argument("--draw_torso_gate_mm", type=float, default=20.0)
    p.add_argument("--torso_solve_cap_deg", type=float, default=None,
                   help="Evaluation only: the arm command's torso solve range within +- this.")
    p.add_argument("--posture_torso_rate", type=float, default=None,
                   help="Evaluation only: the arm command's torso solution slewed at most this (rad/s) per step.")
    p.add_argument("--integral_gain", type=float, default=None, help="The pose-error integral's gain per step.")
    p.add_argument("--integral_leak_s", type=float, default=None, help="The pose-error integral's leak time (s).")
    p.add_argument("--integral_clamp", type=float, default=None, help="The pose-error integral's clamp (rad).")
    p.add_argument("--solve_margin", type=float, default=None,
                   help="rad: the solve range at the soft limits less this (default: the export's, module doc).")
    p.add_argument("--plant", default="robocasa", choices=["robocasa", "isaac"],
                   help="The MJCF's joint dynamics (robocasa, as GOLEM's sim) or training's armatures without joint friction (isaac).")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--out")
    COL.add_argument(p)
    a = p.parse_args()

    from evals.mujoco.policy import combined_settings, export_for
    checkpoint = os.path.abspath(a.checkpoint)
    run_dir = runs.run_dir_of(checkpoint)
    export = export_for(checkpoint, outputs.eval_dir(runs.name(run_dir), "mujoco", "exports"))
    settings = combined_settings(export, export)
    integral_override = {k: v for k, v in (("gain", a.integral_gain), ("leak_s", a.integral_leak_s),
                                           ("clamp", a.integral_clamp)) if v is not None}
    settings["arm_ik"]["integral"].update(integral_override)
    if a.gravity_scale is not None:
        settings["arm_ik"]["gravity_scale"] = a.gravity_scale
    if a.posture_hold_mm is not None:
        settings["arm_ik"]["posture_hold_m"] = a.posture_hold_mm / 1000.0
    if a.posture_torso_rate is not None:
        settings["arm_ik"]["posture_torso_rate"] = a.posture_torso_rate
    if a.draw_torso_gate_deg is not None:
        settings["arm_ik"]["draw_torso_gate_rad"] = math.radians(a.draw_torso_gate_deg)
        settings["arm_ik"]["draw_torso_gate_m"] = a.draw_torso_gate_mm / 1000.0
    if a.torso_solve_cap_deg is not None:
        settings["arm_ik"]["torso_solve_cap"] = math.radians(a.torso_solve_cap_deg)
    if a.draw_from_last is not None:
        settings["arm_ik"]["solve"]["draw_from_last"] = bool(a.draw_from_last)
    if a.solve_margin is not None:  # the soft limits less the new margin, from the export's range
        solve = settings["arm_ik"]["solve"]
        shift = float(solve["joint_range_margin"]) - a.solve_margin
        solve["low"] = [v - shift for v in solve["low"]]
        solve["high"] = [v + shift for v in solve["high"]]
        solve["joint_range_margin"] = a.solve_margin
    arms = ARMS[a.arms]
    synthetic = a.goals == "synthetic"
    if synthetic and a.episodes is None:
        a.episodes = 8
    real = None
    if not synthetic:
        names = skill_runs(a.goals, a.controller, a.seq)[:a.episodes] if a.episodes else skill_runs(
            a.goals, a.controller, a.seq)
        real = {"runs": names, "controller": a.controller, "timing": a.timing, "all_goals": a.all_goals,
                "assumed_quat": a.assumed_quat}
        a.episodes = len(names)
    lead = a.lead == "on" or (a.lead == "auto" and synthetic)
    tag = "" if synthetic else (f"_{Path(a.goals).stem}_{a.seq}_{a.controller}_{a.timing}"
                                + ("_all" if a.all_goals else "")
                                + ("" if a.assumed_quat == "carry" else f"_{a.assumed_quat}"))
    tag += "" if a.solve_margin is None else f"_margin{a.solve_margin:g}"
    tag += "" if a.draw_from_last is None else f"_dfl{a.draw_from_last}"
    tag += "" if a.gravity_scale is None else f"_grav{a.gravity_scale:g}"
    tag += "" if a.posture_hold_mm is None else f"_hold{a.posture_hold_mm:g}mm"
    tag += "" if a.posture_torso_rate is None else f"_torsorate{a.posture_torso_rate:g}"
    tag += "" if a.draw_torso_gate_deg is None else f"_drawgate{a.draw_torso_gate_deg:g}deg{a.draw_torso_gate_mm:g}mm"
    tag += "" if a.torso_solve_cap_deg is None else f"_torsocap{a.torso_solve_cap_deg:g}"
    tag += C.drive_suffix(a.drive) + C.colliders_suffix(a.colliders)
    tag += "".join(f"_int{k.replace('_s', '')}{v:g}" for k, v in integral_override.items())
    base = a.out or str(outputs.base(runs.name(run_dir), "mujoco", "arms", "skill_replay", runs.step_of(checkpoint),
                                     tag + ("" if a.plant == "robocasa" else f"_{a.plant}")
                                     + ("" if a.seed_solve == "pool" else f"_{a.seed_solve}")))
    modes, residuals = a.mode.split(","), a.residual.split(",")
    res = {"checkpoint": checkpoint, "export": str(export), "goals": a.goals, "plant": a.plant, "episodes": a.episodes,
           "arms_scored": [("left", "right")[i] for i in arms], "seed": a.seed, "jitter_m": a.jitter,
           "lead": [n for n, _ in LEAD] if lead else None,
           "real_skills": real, "timeout_s": a.timeout, "seed_solve": a.seed_solve,
           "solve_margin": a.solve_margin, "integral": settings["arm_ik"]["integral"],
           "draw_from_last": bool(settings["arm_ik"]["solve"].get("draw_from_last", False)),
           "gravity_scale": float(settings["arm_ik"].get("gravity_scale", 1.0)), "drive": a.drive,
           "colliders": a.colliders, "posture_hold_mm": a.posture_hold_mm, "posture_torso_rate": a.posture_torso_rate,
           "draw_torso_gate_deg": a.draw_torso_gate_deg, "draw_torso_gate_mm": a.draw_torso_gate_mm,
           "torso_solve_cap_deg": a.torso_solve_cap_deg,
           "reach_criteria": {c: {"pos_m": m, "rot_rad": r, "settle_s": REACH_SETTLE_S}
                              for c, (m, r) in REACH_CRITERIA.items()},
           "settle_band": {"pos_m": SETTLE_POS_M, "rot_rad": SETTLE_ROT_RAD}, "results": {}}
    md = [f"# Skill replay: {runs.name(run_dir)} step {runs.step_of(checkpoint)}", "",
          f"Goals {a.goals}" + ("" if synthetic else f" ({a.seq} runs from {a.controller}, timing {a.timing},"
                                 f" {'all' if a.all_goals else 'reached'} goals; orientations assumed where not logged)")
          + f", plant {a.plant}, hip-roll drive {a.drive}, seed solve {a.seed_solve}, {a.episodes} episodes each, scored arm(s)"
          + (f" {res['arms_scored']}" if synthetic else " in each goal") + " on the grasp frame;"
          f" reached: GoalJudge, within the tolerance for {REACH_SETTLE_S:g} s inside the "
          + (f"{a.timeout:g} s timeout" if synthetic else "goal's own timeout" + (" and hold" if a.timing == "holds" else ""))
          + " (t: the median time to it over the whole hold, reached or late); settle band"
          f" {100 * SETTLE_POS_M:g} cm / {SETTLE_ROT_RAD:g} rad on the pinch point; ankle margin to the target clip"
          " range (export target_limits).", ""]
    for mode in modes:
        for residual in residuals:
            specs = [(e, settings, str(export), mode, residual, a.plant, a.goals, arms, a.seed, a.jitter,
                      lead, a.timeout, a.seed_solve, real, a.drive)
                     for e in range(a.episodes)]
            print(f"[evals] skill replay: {mode}, residual {residual}, {a.episodes} episodes", flush=True)
            with Pool(min(a.workers, a.episodes)) as pool:
                episodes = [r for _, r in sorted(pool.map(job, specs), key=lambda x: x[0])]
            rows = summarize(episodes)
            key = f"{mode}_residual_{residual}"
            res["results"][key] = {"per_goal": rows, "episodes": episodes}
            md += [f"## {mode}, residual {residual}" + (" (the base controller alone)" if residual == "0" else ""), "",
                   table(rows), "", "Timing (s from the send; censored at the goal's end):", "",
                   timing_table(episodes), ""]
            print("\n".join(md[-7:]), flush=True)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    json.dump(res, open(base + ".json", "w"), indent=1)
    open(base + ".md", "w").write("\n".join(md) + "\n")
    print(f"[evals] wrote {base}.json / .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
