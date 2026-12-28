"""Training for walking to a target from a policy that already walks (train.py --waypoint --start_from <agent_N.pt>). Built on
target.py, whose rewards, targets and odometry it keeps; without the option nothing here is used. What is different:

- the legs keep their speed input, which is the law's own speed, and get the 8 target inputs after all others. With their
  weights at zero (ppo.widen) the policy starts as exactly the one it came from, driven by the law;
- the law runs at the settings picked for such a policy (target_law.PICKED): corrections and the end of a move included;
- in a part of the episodes a hidden force carries the robot on at every stop (mdp/target_carry.py); only the critic sees it;
- readings drop out and jump; walking again after arriving, being late and missing a target cost something;
- every kind of target from step 0, "arrived" as narrow as the law's, the tracking kernels stay where the start left them;
- at first only the critics learn, then the legs too, with a small, capped rate, little exploration noise and no entropy bonus.
  The arms' actor and every scaler stay as they are for the whole run."""
import copy
import json
import math

import jax.numpy as jp
import numpy as np

from . import target
from .shared import task
from .target import MIRROR, TARGET, L

C = task("mdp/target_carry")
FLOOR = L.least(L.PICKED["slowest"])  # m/s, rad/s: no limit is drawn under them
RANGES = dict(speed=(FLOOR[0], 0.5), turn_speed=(FLOOR[1], 1.0), start_steps=-1, ramp_steps=1, band=1.0, band_steps=1)
# per second; start_jump: the chance of a jump in the very step a target is given, after it was put on the floor. How often is assumed.
FAULTS = dict(drop_rate=0.1, drop_s=(0.0, 0.5), jump_rate=0.05, jump_m=(0.0, 0.05), start_jump=0.05)
# --lost_targets: in this share of the targets the robot loses it under way, at a share of the nominal time, and stands without one for hold_s: what
# GOLEM's controller does after a lost or impossible reading. As long as a look sweep (22 s): without a target and with the arms moving agent_80016 stands
# worse than a policy trained on speeds (LMG 4090, PhysX, 25 Dec 2026: 26 of 120 robots moved over 10 cm, 10 there). --slow_readings: this share of the episodes with readings this late (steps): one real
# recording in nine had them 141 ms later than its quickest one at 95 %, 205 ms at most.
LOSING, SLOW = dict(at=(0.1, 0.9), hold_s=(2.0, 20.0)), dict(delay_steps=(15, 25))
# --plain_speeds: this share of the time the robot is driven by a plain speed, drawn and low-passed as in main (paid by the terms of this training), and the 8
# target inputs are 0 (target_law.nothing). leaves: the chance that a target follows a speed. PLAIN_S, TARGET_S: s, how long each lasts on average
# (a target: 11.6 for a point that does what it is asked, about 17 in the full run of 25 Dec 2026).
# INTERRUPTS: of the changes from a target to a speed, the share that comes while it is still under way, at a share of the nominal time.
PLAIN, PLAIN_S, TARGET_S, INTERRUPTS = dict(leaves=0.25, at=(0.1, 0.9)), 6.0, 14.0, 1.0 / 3.0


# --step_targets: this share of the targets are steps of 5 to 35 cm, as the block skills ask for at the table; the others keep their proportions and
# begin where the steps end. Without it .35 of them are 3 to 60 cm.
STEPS = dict(short_m=(0.05, 0.35), long_m=(0.35, TARGET["long_m"][1]))
# --long_stands: this share of the targets is held this long instead of 2 to 6 s. The hand goals go on, a new one every 4 to 8 s.
STANDS = dict(hold_s=(6.0, 20.0))
# --standing_costs TURN LIFT: per second of turning the pelvis (its mean rate over a gait cycle, rad/s, against std) and of a foot off the ground
# (under `least` N, as score_waypoints.LIFTED_N), once nothing has been asked for `after` s.
STANDING = dict(turn=dict(std=0.05, after=1.0), lift=dict(least=5.0, after=1.0))


def plain(share: float, target_s: float = TARGET_S) -> dict:
    """The chances at a new command that give `share` of the time, where a target lasts target_s on average."""
    comes = PLAIN["leaves"] * share / (1.0 - share) * target_s / PLAIN_S
    return {**copy.deepcopy(PLAIN), "share": share, "comes": comes * (1.0 - INTERRUPTS), "takes": comes * INTERRUPTS}


# In units of the reward: per restart, per missed target, per second under way beyond the nominal time. What pays, from the rates measured with
# the start here (standing 13.32, late 10.35, walking 9.69 a second, before these costs), averaged over whole targets of 2 to 12 s under way, held
# for 4 s: without a cost for being late, arriving at once is only .1 to .4 a second ahead of arriving just before the deadline, and no cost for
# a missed target changes that, for such a robot misses none. 2.3 is the least that puts it 1.0 ahead; never arriving is then at least 1.7
# behind, so a missed target needs no cost of its own. Two restarts per target are 2.1 behind at 2 s, .8 at 12 s.
COSTS = dict(restart=1.0, missed=0.0, late=2.3)
STILL_STD = 0.06                      # m/s, pelvis_still_standing's: at 5 cm/s of sway .03 no longer pulls
WIDE_STD = 0.5                        # m/s, of the walking pay's second kernel (--wide_kernel)
LEARN = dict(critic_only_steps=960, legs_lr=1e-4, max_lr=5e-4, min_lr=1e-5, critic_lr=1e-3, legs_std=0.30)
# More hand goals like those of the block skills (--hand_goals), as shares of the fresh ones; joints: torso, left arm, right arm. The postures are
# golem_upper_ik's named ones (GOLEM bd19e194, config/h12/robot.yaml); "prep" is held on every walk to the table. Of today's draws under .2 % have
# both wrists within 15 cm of any of them, and 4 % have both behind x = .10 m (200,000 draws, 25 Dec 2026).
PREP, STAGE = (0.7, 0.35, 0.0, -0.7, 0.0, 0.0, 0.0), (-1.0597, 0.8747, -1.5802, -0.5551, -2.4575, -0.0036, 1.1771)
PREP_R, STAGE_R = (0.7, -0.35, 0.0, -0.7, 0.0, 0.0, 0.0), (-1.0597, -0.8747, 1.5802, -0.5551, 2.4575, -0.0036, -1.1669)
# back: the rearmost of the look sweeps' postures, held while the robot stands at its target (measured in the stacking skill's recordings, LMG 4090)
BACK = (0.0, 1.2405, 0.5077, 0.0716, -0.4088, -0.2355, -0.2041, -0.3924, 1.2508, -0.5094, -0.0827, -0.4321, 0.2348, -0.1935, 0.4004)
HAND_GOALS = dict(postures=dict(weights=(2, 1, 1, 1, 1), noise=0.05,  # prep, staging right, staging left, home, back; rad
                                joints=((0.0, *PREP, *PREP_R), (0.0, *PREP, *STAGE_R), (0.0, *STAGE, *PREP_R), (0.0,) * 15, BACK)),
                  near=dict(x=0.10, heights=((-9.0, 0.0), (0.0, 0.3), (0.3, 9.0))))
LEAST_STD = 0.05                      # of a new input's scaler


def apply(cfg: dict, carry: bool = True, wide: float = 0.0, hand_goals=(0.0, 0.0), lost: float = 0.0, slow: float = 0.0, plain_speeds: float = 0.0, steps: float = 0.0,
          long_stands: float = 0.0, standing_costs=(0.0, 0.0), tilt: float = 0.0, arms_off: bool = False, late: float | None = None, **learn) -> dict:
    old_inputs = copy.deepcopy(cfg["observations"]["legs"])
    cfg = target.apply(cfg)
    cfg["observations"]["legs"] = {**old_inputs, "target": cfg["observations"]["legs"]["target"]}  # the old ones in their old places, the new one last
    cfg["target"].update({**copy.deepcopy(RANGES), "law": copy.deepcopy(L.PICKED), "faults": dict(FAULTS), "costs": dict(COSTS), "kernels_fixed": True})
    if carry:
        cfg["target"]["carry"] = copy.deepcopy(C.CARRY)
    cfg["rewards"]["legs"]["pelvis_still_standing"]["params"]["std"] = STILL_STD
    if wide:
        cfg["rewards"]["legs"]["track_lin_vel_xy"]["params"]["wide"] = dict(share=wide, std=WIDE_STD)
    if lost:
        cfg["target"]["losing"] = {**LOSING, "share": lost}
    if slow:
        cfg["target"]["odometry"]["slow"] = {**SLOW, "share": slow}
    if steps:
        still, short, *rest = cfg["target"]["shares"]
        if not 0.0 < steps < 1.0 - still:
            raise ValueError(f"steps: a share between 0 and {1.0 - still}")
        cfg["target"].update({**copy.deepcopy(STEPS), "shares": (still, steps, *(x * (1.0 - still - steps) / sum(rest) for x in rest))})
    if long_stands:
        cfg["target"]["stands"] = {**STANDS, "share": long_stands}
    for name, func, cost, params in (("pelvis_turning_standing", "pelvis_turning_standing", standing_costs[0], STANDING["turn"]), ("foot_lifted_standing", "foot_lifted_standing", standing_costs[1], STANDING["lift"])):
        if cost:
            cfg["rewards"]["legs"][name] = {**cfg["rewards"]["legs"]["pelvis_still_standing"], "func": f"locomanipulation_mjx.target:{func}", "weight": -cost, "params": dict(params)}
    if tilt:  # deg; how far off the reported pitch may be, never less than before
        low, high = cfg["lowstate_imu"]["quat_bias_deg"]["pitch"]
        cfg["lowstate_imu"]["quat_bias_deg"]["pitch"] = [min(low, -tilt), max(high, tilt)]
    if arms_off:  # their learned correction stays 0, as BEST is deployed; the policy still acts, and the base controller moves the arms
        cfg["actions"]["arm_pos"]["residual_integrate_gain"] = 0.0
    if late is not None:
        cfg["target"]["costs"]["late"] = late
    if plain_speeds:
        longer = long_stands * (sum(STANDS["hold_s"]) - sum(cfg["target"]["hold_s"])) / 2.0
        cfg["target"]["plain"] = plain(plain_speeds, TARGET_S + longer)
        cfg["target"]["law"]["none"] = "zeros"  # goes into the export: its inputs without a target are target_law.nothing. A loader that doesn't know it refuses it there
    if any(hand_goals):
        cfg["commands"]["arm_targets"]["more"] = {k: {**copy.deepcopy(HAND_GOALS[k]), "share": x} for k, x in zip(("postures", "near"), hand_goals)}
    cfg["waypoint"] = w = {**LEARN, **learn}
    agent = cfg["agent"]["agent"]
    agent["learning_rate_scheduler_kwargs"]["legs"].update(min_lr=min(w["min_lr"], w["legs_lr"]), max_lr=w["max_lr"])
    agent["entropy_loss_scale"] = {**agent["entropy_loss_scale"], "legs": 0.0}
    low, high = {**cfg["agent"]["log_std_bounds"], **cfg["policy_log_std_bounds"]}["legs"]
    cfg["policy_log_std_bounds"]["legs"] = [low, min(high, math.log(w["legs_std"]))]
    return cfg


def clock_of(old: dict, ramps_over: bool = False) -> dict:
    """The new run's clock: step 0, the warm start over for as long as it was in the run it starts from, so that the ramps go on where they stood.
    ramps_over (--ramps_over): old has no clock, a run of Isaac's, and whoever starts this run has checked in its log that every ramp had ended."""
    if ramps_over:
        if "enabled_at" in old:
            raise ValueError("--ramps_over is for a checkpoint without a clock; this one has its own")
        if not old.get("enabled"):
            raise ValueError("--ramps_over: the warm start wasn't over in that checkpoint")
        return {"step": 0, "enabled": True, "enabled_at": -10**6, "streak": 0}
    if not old.get("enabled") or "enabled_at" not in old:
        raise ValueError("--start_from takes a checkpoint from after the warm start, with its clock in curriculum/")
    return {"step": 0, "enabled": True, "enabled_at": old["enabled_at"] - old["step"], "streak": old["streak"]}


def begin(s: dict, cfg: dict) -> dict:
    """The learner's state at the start, from ppo.widen's: the legs' noise under its limit, their rate."""
    w, (low, high) = cfg["waypoint"], cfg["policy_log_std_bounds"]["legs"]
    legs = s["legs"]
    policy = {**legs["params"]["policy"], "log_std": jp.clip(legs["params"]["policy"]["log_std"], low, high)}
    return {**s, "legs": {**legs, "params": {**legs["params"], "policy": policy}, "lr": jp.full_like(legs["lr"], w["legs_lr"])}}


# Mean and standard deviation of the new inputs, for their scalers, which never change after. The policy's 8 (target_law.inputs); the critic's 12:
# the same from the true pose, arrived, the share of the time gone, the hidden force forward and left. The means of what changes its sign
# in the mirror (y, y, the sine, the force to the left; measured -.034, -.003, -.004, 0) are set to 0.
MEASURED_WITH = "agent_79152 driven by the law in this training env, noise and hidden force included: train.py --measure, seed 42, 128 robots, 3,024 steps, 25 Dec 2026"
LEGS = dict(mean=[0.4014, 0.0, 0.0675, 0.0, 0.0, 0.6787, 0.3499, 0.6496], std=[0.6287, 0.3817, 0.1273, 0.0852, 0.4957, 0.5418, 0.0860, 0.1983])
CRITIC = dict(mean=[0.3923, 0.0, 0.0670, 0.0, 0.0, 0.6789, 0.3499, 0.6496, 0.1268, 0.3201, 0.0027, 0.0],
              std=[0.6258, 0.3804, 0.1279, 0.0854, 0.4957, 0.5414, 0.0860, 0.1983, 0.3328, 0.2511, 0.0181, 0.0063])


def measured(inputs: dict, with_: str) -> dict:
    """What --measure writes for --scalers. inputs: legs and critic, each (mean, mean of the square) per new input. As above, the means of what
    changes its sign in the mirror are 0, and the spread is then the one about 0."""
    out, signs = {"measured_with": with_}, [*MIRROR, 1.0, 1.0, 1.0, -1.0]
    for k, (mean, square) in inputs.items():
        mean = np.where(np.array(signs[:len(mean)]) < 0, 0.0, mean)
        out[k] = {"mean": mean.tolist(), "std": np.sqrt(np.maximum(square - mean**2, 0.0)).tolist()}
    return out


def ahead(walking: float, standing: float, late: float, cost: float, hold: float, way: float) -> float:
    """By how much a second, averaged over a whole target, a robot that arrives after `way` s is paid more than one that arrives at the deadline, twice
    as late: the sum COSTS rests on. walking, standing, late: the legs' terms per second as --measure prints them, before the cost."""
    return (way * walking + hold * standing) / (way + hold) - (way * walking + way * (late - cost) + hold * standing) / (2.0 * way + hold)


def scalers(cfg: dict, new: dict | None = None) -> dict:
    """new: measured()'s, instead of the numbers above."""
    n = L.INPUTS + 2 + 2 * bool(cfg["target"].get("carry"))
    legs, critic = (new["legs"], new["critic"]) if new else (LEGS, CRITIC)
    if new and (len(legs["mean"]) != L.INPUTS or len(critic["mean"]) < n):
        raise ValueError(f"scalers for {len(legs['mean'])} and {len(critic['mean'])} new inputs, this run has {L.INPUTS} and {n}")
    made = lambda x, n: {"mean": np.array(x["mean"][:n]), "var": np.maximum(x["std"][:n], LEAST_STD) ** 2}  # noqa: E731
    return {"legs": made(legs, L.INPUTS), "critic": made(critic, n)}


# ---------------------------------------------------------------- when train.py stops by itself. past: a dict per rollout, step: its last

def _mean(past, key, after, to):
    """Over the rollouts that end in (after, to]; nan with none."""
    x = [r[key] for r in past if after < r["step"] <= to]
    return float(np.mean(x)) if x else math.nan


def too_many_falls(past, start, limit) -> str:
    """Why to stop, or "". The first 5,000 steps count only for the limit of 1.0: all episodes start at once there."""
    at = past[-1]["step"]
    few, many = (_mean(past, "falls", at - n, at) for n in (500, 1000))
    if (at - start >= 500 and few > 1.0) or (at - start >= 6000 and many > limit):
        return f"falls per robot-minute: {few:.2f} over 500 steps, {many:.2f} over 1,000 (limits 1.0 and {limit})"
    return ""


def too_many_rows(most, njmax) -> str:
    """Why to stop, or "": past njmax contacts are dropped without an error."""
    return f"{int(most)} constraint rows in one robot, room for {njmax}: go on with a larger --njmax" if most > 0.95 * njmax else ""


def reference(past) -> list:
    """What fading() compares with: the rollouts of steps 5,000 to 10,000."""
    return [r for r in past if 5000 < r["step"] <= 10000]


def history(file, start) -> list:
    """`past` of the run that is continued, up to the checkpoint; [] where it kept none (before 26 Dec 2026)."""
    return [r for r in json.loads(file.read_text()) if r["step"] <= start] if file.exists() else []


def plant(line: str) -> str:
    """The physics line of params/backend.txt without what only sizes the buffers."""
    return line.strip().split(", arm goal slots")[0]


def physics_of(file) -> str:
    """plant() of a run's params/backend.txt; "" where it names none."""
    lines = file.read_text().splitlines() if file.exists() else []
    return next((plant(x) for x in lines if x.startswith("physics ")), "")


def fading(past) -> str:
    """Why to stop, or "": from step 30,000 on the last 5,000 steps against steps 5,000 to 10,000, at least two of three worse."""
    at = past[-1]["step"]
    if at < 30000:
        return ""
    now, then = ({k: _mean(past, k, *r) for k in ("reward", "lin_err", "falls", "cos", "action_change")} for r in ((at - 5000, at), (5000, 10000)))
    worse = [now["reward"] < 0.95 * then["reward"], now["lin_err"] > 1.10 * then["lin_err"], now["falls"] > 1.35 * then["falls"]]
    return "" if sum(worse) < 2 else "slowly worse: " + ", ".join(f"{k} {then[k]:.4f} -> {now[k]:.4f}" for k in now)
