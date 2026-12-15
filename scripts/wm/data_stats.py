"""Behaviour statistics of a collected world-model dataset (wm/collect.py's chunks). No Isaac.

    python scripts/wm/data_stats.py /home/max/wm_data/phase1_policy_v2 [--chunks 20]

Prints: the command's walk / stand shares (base_velocity.mode) and the share of steps actually moving (pelvis speed
over 0.1 m/s), episode lengths at their ends (falls vs time-outs, from d), the velocity tracking on walk commands (cos
between the low-passed command and the pelvis's xy velocity in its heading frame, and the speed ratio), the arm goals
(share of steps in an arm goal, goals reached), the golem trip rates, and the per-env noise split (deterministic envs:
a == the noise-free mean the env received, a_mean, on the legs).
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                                "locomanipulation_game"))
from wm.schema import Schema  # noqa: E402


def quat_rotate_inverse_yaw(q, v):
    """v (world xy) in the heading frame of quaternion q (w, x, y, z)."""
    yaw = torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--chunks", type=int, default=20)
    a = ap.parse_args()
    S = Schema.from_json(open(os.path.join(a.data, "schema.json")).read())
    g = {x.name: x for x in S.state_groups}
    col = lambda name: g[name].start  # noqa: E731
    cmd = "env.command_manager._terms[base_velocity]."
    arm = "env.command_manager._terms[arm_targets]."
    files = sorted(f for f in os.listdir(a.data) if f.startswith("chunk_"))[: a.chunks]
    acc = {k: 0.0 for k in ("steps", "walk", "stand", "moving", "walk_moving", "arm_goal", "reached_new", "cos_n",
                            "cos_sum", "ratio_sum", "trip_legs", "trip_arms")}
    lens, ends_fall, ends_timeout = [], 0, 0
    d_names = S.done_terms
    i_fell = d_names.index("fell")
    timeout_cols = [d_names.index(n) for n in S.meta.get("time_out_terms", []) if n in d_names]
    det_envs = None
    for f in files:
        c = torch.load(os.path.join(a.data, f))
        s = c["s"]
        T, N, _ = s.shape
        mode = s[..., col(cmd + "mode")]
        q = s[..., g["physics/root_quat_w"].start:g["physics/root_quat_w"].start + 4]
        v = s[..., g["physics/root_lin_vel_w"].start:g["physics/root_lin_vel_w"].start + 2]
        vb = quat_rotate_inverse_yaw(q, v)
        cf = s[..., g[cmd + "vel_command_filtered"].start:g[cmd + "vel_command_filtered"].start + 3]
        speed = vb.norm(dim=-1)
        acc["steps"] += T * N
        walk = mode < 0.5
        acc["walk"] += float(walk.sum())
        acc["stand"] += float((~walk).sum())
        acc["moving"] += float((speed > 0.1).sum())
        acc["walk_moving"] += float((walk & (speed > 0.1)).sum())
        moving_cmd = walk & (cf[..., :2].norm(dim=-1) > 0.1)
        cos = torch.nn.functional.cosine_similarity(cf[..., :2], vb, dim=-1)
        acc["cos_n"] += float(moving_cmd.sum())
        acc["cos_sum"] += float(cos[moving_cmd].sum())
        acc["ratio_sum"] += float((speed / cf[..., :2].norm(dim=-1).clamp(min=1e-3))[moving_cmd].sum())
        am = s[..., col(arm + "arm_mode")] > 0.5
        rest = s[..., col(arm + "rest_goal")] > 0.5
        acc["arm_goal"] += float((am & ~rest).sum())
        reached = s[..., col(arm + "goal_reached")] > 0.5
        acc["reached_new"] += float((reached[1:] & ~reached[:-1] & ~c["reset"][:-1]).sum())
        gl = c["golem"]
        acc["trip_legs"] += float(((gl[..., 0] > 0) | (gl[..., 1] > 1) | (gl[..., 2] > 1)).sum())
        acc["trip_arms"] += float(((gl[..., 3] > 0) | (gl[..., 4] > 1) | (gl[..., 5] > 1)).sum())
        el = s[..., col("env.episode_length_buf")]
        rs = c["reset"]
        lens.append((el[rs] + 1) * S.step_dt)
        ends_fall += int((c["d"][..., i_fell] > 0)[rs].sum())
        if timeout_cols:
            ends_timeout += int((c["d"][..., timeout_cols].amax(-1) > 0)[rs].sum())
        legs = S.action_dims[S.meta["possible_agents"][0]]
        det = ((c["a"][..., :legs] - c["a_mean"][..., :legs]).abs().amax(-1) < 1e-6).float().mean(0)
        det_envs = det if det_envs is None else det_envs + det
    L = torch.cat(lens) if lens else torch.zeros(0)
    n = acc["steps"]
    out = {
        "steps": int(n),
        "command_walk_share": acc["walk"] / n, "command_stand_share": acc["stand"] / n,
        "moving_share (pelvis > 0.1 m/s)": acc["moving"] / n,
        "moving_share_on_walk_commands": acc["walk_moving"] / max(acc["walk"], 1),
        "tracking_cos_on_walks (|cmd| > 0.1)": acc["cos_sum"] / max(acc["cos_n"], 1),
        "speed_ratio_on_walks": acc["ratio_sum"] / max(acc["cos_n"], 1),
        "arm_goal_share (not rest)": acc["arm_goal"] / n,
        "arm_goals_reached_per_1000_env_steps": 1000 * acc["reached_new"] / n,
        "trip_rate_legs": acc["trip_legs"] / n, "trip_rate_arms": acc["trip_arms"] / n,
        "episodes_ended": int(len(L)), "ended_by_fall": ends_fall, "ended_by_time_out": ends_timeout,
        "episode_len_s_at_end": {"mean": float(L.mean()) if len(L) else None,
                                 "median": float(L.median()) if len(L) else None,
                                 "p90": float(L.quantile(0.9)) if len(L) else None},
        "deterministic_env_share (legs a == a_mean)": float((det_envs / len(files) > 0.99).float().mean())
        if det_envs is not None else None,
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
