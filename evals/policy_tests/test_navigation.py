"""navigation.py's score on made-up robots: one that does exactly what it is told, one that turns at a third and slips sideways."""
import math

import numpy as np

from evals.policy_tests import cases as K
from evals.policy_tests import navigation as N


def world(share_turn=1.0, slip=0.0, share_way=1.0):
    kind = np.repeat(np.arange(4), 8)
    n, cmd, hold = len(kind), np.zeros((len(kind), 3)), np.array([20.0, 8.0, 1.5, 3.0])[kind]
    way = np.array(N.WAYS, float)
    way /= np.linalg.norm(way, axis=1)[:, None]
    sign = np.where(np.arange(8) % 2, 1.0, -1.0)
    cmd[:8, :2], cmd[8:16, 2], cmd[16:24, :2], cmd[24:, 2] = 0.4 * way, 0.5 * sign, 0.2 * way, 0.4 * sign
    on = np.full(n, 200)
    off = on + np.round(hold / K.DT).astype(int)
    c = {"kind": kind, "command": cmd, "on": on, "off": off, "end": off + 300}
    pelvis = np.full((n, c["end"].max(), 7), np.nan, np.float32)
    for i in range(n):
        t = np.clip((np.arange(c["end"][i]) - (on[i] - 1)) * K.DT, 0, hold[i])
        yaw = 0.7 + share_turn * cmd[i, 2] * t      # every robot starts turned by .7 rad
        d = cmd[i, :2] * share_way + slip * np.array([-cmd[i, 1], cmd[i, 0]])
        x = np.stack([math.cos(0.7) * d[0] - math.sin(0.7) * d[1], math.sin(0.7) * d[0] + math.cos(0.7) * d[1]]) * t[:, None]
        pelvis[i, :len(t)] = np.c_[x, np.full(len(t), 0.98), np.cos(yaw / 2), 0 * t, 0 * t, np.sin(yaw / 2)]
    return {"pelvis": pelvis, "fell": np.full(n, -1), "cases": K.digest(c)}, c


def test_a_perfect_robot():
    s = N.score(*world())
    assert s["falls"] == 0 and abs(s["long"]["share_of_way"] - 1) < 1e-3 and s["long"]["sideways_cm_per_m"] < 0.05 and s["long"]["speed_error"] < 1e-3
    assert abs(s["turning_left"]["share"] - 1) < 1e-3 and abs(s["turning_right"]["share"] - 1) < 1e-3
    assert s["short"]["miss_cm"] < 0.05 and s["spot_miss_deg"] < 0.05 and s["spot_left"]["wrong_way"] == 0 and s["spot_left"]["of"] == 4


def test_a_bad_one_and_a_fall():
    rec, c = world(share_turn=-0.33, slip=0.1, share_way=0.8)
    rec["fell"][0] = 250
    s = N.score(rec, c)
    assert s["falls_by_kind"] == {"long": 1, "turning": 0, "short": 0, "spot": 0}
    assert abs(s["long"]["share_of_way"] - 0.8) < 1e-3 and abs(s["long"]["sideways_cm_per_m"] - 10) < 0.05
    assert abs(s["turning_left"]["share"] + 0.33) < 1e-2 and s["spot_right"]["wrong_way"] == 4
    assert abs(s["short"]["miss_cm"] - 30 * math.hypot(0.2, 0.1)) < 0.05 and abs(s["spot_miss_deg"] - math.degrees(1.2 * 1.33)) < 0.1
    N.table([s], ["x"])


def test_a_lean_and_the_angle_between_the_feet():
    rec, c = world()
    s = N.score(rec, c)
    assert s["roll_before"].startswith(("+0.0", "-0.0")) and s["toes_after"] == "not measured"      # a recording from before the feet were kept
    half = lambda deg: math.radians(deg) / 2  # noqa: E731
    # 3 deg to the left (minus about the axis ahead), after the turn to .7 rad: q = yaw * roll
    y, r = 0.35, half(-3.0)
    lean = [math.cos(y) * math.cos(r), math.cos(y) * math.sin(r), math.sin(y) * math.sin(r), math.sin(y) * math.cos(r)]
    rec["pelvis"][:, :200, 3:] = lean
    feet = np.zeros((*rec["pelvis"].shape[:2], 2, 7))
    for k, deg in enumerate((172.0 + 10.0, 172.0 - 2.0)):       # across the half turn
        feet[:, :, k, 3], feet[:, :, k, 6] = math.cos(half(deg)), math.sin(half(deg))
    rec["feet"] = feet
    s = N.score(rec, c)
    assert s["roll_before"] == "-3.0 [-3.0, -3.0]" and s["toes_before"] == s["toes_after"] == "+12.0 [+12.0, +12.0]"
    assert "-3.0 [-3.0, -3.0]" in N.table([s], ["x"])
