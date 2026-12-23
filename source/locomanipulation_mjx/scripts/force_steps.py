"""Put the state record_steps.py saved from Isaac into this env before every step, take the step with Isaac's actions, and
compare what comes out: the next state, motor targets, torques, every observation and every reward term. Nominal plant.

    python force_steps.py steps.npz --pool <run>/arm_goal_pool.pt [--inner 4 --soles points] [--level 1 --lin 5 --ang 6]

Each filter runs on from this env's own past (its inputs are Isaac's states), so the first `--skip` steps are left out; steps
with a new command or arm goal in Isaac are too (the draws differ)."""
import argparse

import jax
import jax.numpy as jp
import numpy as np
import torch

from locomanipulation_mjx import config
from locomanipulation_mjx.env import AGENTS, Env

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--pool", required=True)
ap.add_argument("--inner", type=int, default=1)
ap.add_argument("--soles", default="mesh", choices=["mesh", "points"])
ap.add_argument("--skip", type=int, default=50)
ap.add_argument("--level", type=int, default=1)
ap.add_argument("--lin", type=int, default=5)
ap.add_argument("--ang", type=int, default=6)
ap.add_argument("--out", default=None, help="save both sides' arrays (.npz)")
a = ap.parse_args()
Z, cfg, off = np.load(a.npz), config.load(100), {"friction", "mass", "payload", "joint_friction", "gains", "encoder", "imu", "obs_noise", "prepose", "pushes", "drive"}
e = cfg["events"]
one = lambda name, **kw: e[name]["params"].update(kw)  # noqa: E731
if "friction" in off:
    one("physics_material", static_friction_range=[0.8, 0.8], dynamic_friction_range=[0.8, 0.8])
if "mass" in off:
    one("add_torso_mass", mass_distribution_params=[0.0, 0.0])
    one("arm_link_mass", mass_distribution_params=[1.0, 1.0])
if "payload" in off:
    one("hand_payload", zero_prob=1.0)
if "joint_friction" in off:
    one("joint_friction", scale_range=[1.0, 1.0])
if "gains" in off:
    one("actuator_scales", gain_range=[1.0, 1.0], strength_range=[1.0, 1.0], joint_gain_ranges={})
if "encoder" in off:
    cfg["encoder_offset_rad"] = {k: 0.0 for k in cfg["encoder_offset_rad"]}
if "imu" in off:
    z = [0.0, 0.0]
    cfg["lowstate_imu"].update(gyro_bias=[0.0] * 3, gyro_bias_center=[0.0] * 3, gyro_noise=0.0, quat_noise_deg=0.0, vibration_per_target_rate=0.0,
                               quat_bias_deg={k: z for k in ("roll", "pitch", "yaw")})
if "obs_noise" in off:
    for g in ("legs", "arms"):
        for t in cfg["observations"][g].values():
            if isinstance(t, dict):
                t["noise"] = None
if "prepose" in off:
    one("prepose", prob=0.0)
if "pushes" in off:
    one("wrist_contact", rate_per_min=0.0)
cfg["hip_roll_drive"]["rigid_prob"] = 1.0

SIZES = {"legs": (3, 3, 3, 14, 27, 27, 2, 2, 12, 1), "arms": (3, 3, 3, 14, 27, 27, 15, 14, 12, 1), "critic": (3, 3, 3, 3, 14, 27, 27, 2, 2, 12, 15, 14, 12, 1, 2)}

I = {k: Z[k] for k in Z.files if not k.startswith("start/")}
T, N = I["done"].shape
env = Env(torch.load(a.pool, map_location="cpu", weights_only=False), N, seed=0, cfg=cfg, slots=N, inner=a.inner, soles=a.soles)
joints = [list(I["joints"]).index(j) for j in env.L.joints]
S, _ = env.init(jax.random.PRNGKey(0), over=True)
VEL, ARM, IK, LEG = "command.base_velocity/", "command.arm_targets/", "action.arm_pos/", "action.joint_pos/"
GOALS = {"goal": "believed_b", "goal_v": "goal_v", "seed": "seed_q", "seed_error": "seed_error", "arm_mode": "arm_mode", "held": "held", "rest": "rest_goal",
         "needs_legs": "needs_legs", "z_offset": "z_offset", "left": "time_left", "segment_ok": "segment_ok", "segment": "segment_goal", "walked": "walked",
         "age": "goal_age", "hold": "hold_time", "hold5": "hold5", "reached": "goal_reached", "reached5": "reached5", "just_reached": "just_reached"}
VELOCITY = {"raw": "vel_command_b", "command": "vel_command_filtered", "left": "time_left", "fresh": "_pose_fresh"}
ARMS = {"residual": "_residual", "target": "_ik_q", "velocity": "_traj_v", "integral": "_integral", "frozen": "_frozen", "settled": "_settled_steps"}


def like(old, new):
    new = np.asarray(new).astype(old.dtype)
    assert new.shape == old.shape, (new.shape, old.shape)
    return jp.asarray(new)


def quat_rotate_inverse(q, v):
    w, u = q[:, :1], -q[:, 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def charged(t):
    """The actions step t's smoothness terms are charged on: the legs' means, the arms' sampled ones (smoothness_on_mean_action)."""
    return np.concatenate([I["mean_actions/action"][t][:, :12], np.clip(I["action/arms"][t], -cfg["clip_actions"], cfg["clip_actions"])], 1)


def forced(S, t):
    """S with Isaac's state before step t: the physics state, and what its terms held after step t - 1."""
    root, vel = I["before/root"][t], I["before/vel"][t]
    com = np.asarray(env.com)[:, env.pelvis]  # its velocity is the centre of mass's, qvel's the frame's
    u = np.broadcast_to(com, (N, 3))
    w, r = root[:, 3:4], root[:, 4:]
    x = 2.0 * np.cross(r, u)
    arm_w = u + w * x + np.cross(r, x)
    qpos = np.concatenate([root, I["before/q"][t][:, joints]], 1)
    qvel = np.concatenate([vel[:, :3] - np.cross(vel[:, 3:], arm_w), quat_rotate_inverse(root[:, 3:], vel[:, 3:]), I["before/dq"][t][:, joints]], 1)
    E, V, G = dict(S["env"]), dict(S["velocity"]["env"]), dict(S["goals"]["env"])
    p = t - 1
    for k, name in GOALS.items():
        G[k] = like(G[k], I[ARM + name][p])
    G["waiting"] = jp.zeros_like(G["waiting"])
    for k, name in VELOCITY.items():
        V[k] = like(V[k], I[VEL + name][p])
    V["stand"] = like(V["stand"], I[VEL + "mode"][p] == 1)  # as Isaac's pose terms; is_standing_env is compared below
    pose = I[VEL + "pose_target"][p].copy()  # Isaac's x and y are in the world, the port's relative to the env's origin
    pose[:, :2] = pose[:, :2] - I["env_origins"][:, :2] if "env_origins" in I else np.asarray(V["target"])[:, :2]
    V["target"] = like(V["target"], pose)
    E["arm"] = {k: like(E["arm"][k], I[IK + name][p]) for k, name in ARMS.items()}
    past = [np.zeros((N, 27), np.float32) for _ in range(env.depth)]
    for i in range(env.depth):
        past[i][:, env.legs.i], past[i][:, env.arm.i] = I[LEG + "_applied"][max(p - i, 0)], I[IK + "_applied"][max(p - i, 0)]
    E.update(history=like(E["history"], np.stack(past, 1)), legs_target=like(E["legs_target"], I[LEG + "_applied"][p]), delay=like(E["delay"], I["env/_delay_steps"][p]),
             t=like(E["t"], I["env/episode_length_buf"][p]), limit=like(E["limit"], I["env/episode_limit"][p]), share=like(E["share"], I["command.reward_share/lambdas"][p]),
             prev_dq=like(E["prev_dq"], I["before/dq"][t][:, joints]), smooth=like(E["smooth"], charged(p)),
             smooth_prev=like(E["smooth_prev"], charged(max(p - 1, 0))), fresh=jp.zeros_like(E["fresh"]))
    level = {"stage": {"lin": jp.full((), a.lin, jp.int32), "ang": jp.full((), a.ang, jp.int32)}}
    d = S["data"].replace(qpos=like(S["data"].qpos, qpos), qvel=like(S["data"].qvel, qvel))
    return {**S, "data": d, "env": E, "velocity": {"env": V, "all": {**S["velocity"]["all"], **level}},
            "goals": {"env": G, "all": {**S["goals"]["all"], "level": jp.full((), a.level, jp.int32)}}}


terms = {}
for b in AGENTS:  # the terms per env, which the log only holds the mean of
    whole = env.rewards[b]

    def kept(state, memory, fell, whole=whole, b=b):
        v, m = whole(state, memory, fell)
        terms[b] = v
        return v, m
    kept.init, kept.reset, kept.names = whole.init, whole.reset, whole.names
    env.rewards[b] = kept


def step(S, action, mean):
    S, out = env._step(S, action, mean)
    d = S["data"]
    return S, {**{f"obs/{g}": out["obs"][g] for g in out["obs"]}, **{f"terms/{b}": terms[b] for b in AGENTS}, **{f"reward/{b}": out["reward"][b] for b in AGENTS},
               "qpos": d.qpos, "dq": d.qvel[:, 6:], "applied": S["env"]["history"][:, 0], "residual": S["env"]["arm"]["residual"], "seed": S["goals"]["env"]["seed"]}


step, rows = env.jit(step), []
for t in range(1, T):
    act, mean = (jp.asarray(np.concatenate([I[f"{k}/legs"][t], I[f"{k}/arms"][t]], 1)) for k in ("action", "mean"))
    S, out = step(forced(S, t), act, mean)
    rows.append(jax.device_get(out))
ours = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
applied = np.zeros((T - 1, N, 27), np.float32)
applied[..., env.legs.i], applied[..., env.arm.i] = I[LEG + "_applied"][1:], I[IK + "_applied"][1:]
isaac = {**{k: I[k][1:] for k in ours if k in I}, "qpos": np.concatenate([I["after/root"], I["after/q"][..., joints]], 2)[1:], "dq": I["after/dq"][1:][..., joints],
         "applied": applied, "residual": I[IK + "_residual"][1:], "seed": I[ARM + "seed_q"][1:]}
new = lambda k: np.diff(I[k], axis=0) != 0  # noqa: E731
keep = ~(new(VEL + "command_counter") | new(ARM + "command_counter") | I["done"][1:])
keep[: a.skip] = False
print(f"mode == 1 differs from is_standing_env in {((I[VEL + 'mode'] == 1) != I[VEL + 'is_standing_env'].astype(bool)).sum()} of {T * N} env steps"
      + ("" if "env_origins" in I else "; no env_origins in the file: the pose target's x and y are not Isaac's"))
print(f"{keep.sum()} env steps compared; gap: rms of (port - Isaac), its mean, against Isaac's spread")


def line(name, x, y):
    x, y = x[keep].astype(np.float64), y[keep].astype(np.float64)
    gap, spread = x - y, max(float(y.std(0).mean()), 1e-9)
    rms = float(np.sqrt((gap ** 2).mean()))
    print(f"{'!!' if rms > 0.05 * spread + 1e-5 else '  '} {name:34s} rms {rms:.5f}  mean {gap.mean():+.5f}  Isaac's spread {spread:.5f}  ratio {rms / spread:.3f}"
          + (f"  worst column {int(np.sqrt((gap ** 2).mean(0)).argmax())}" if gap.ndim > 1 and gap.shape[1] > 1 else ""))


for k in ("applied", "residual", "seed", "dq"):
    line(k, ours[k], isaac[k])
line("pelvis position", ours["qpos"][..., :3], isaac["qpos"][..., :3])
line("joints", ours["qpos"][..., 7:], isaac["qpos"][..., 7:])
for g in ("legs", "arms", "critic"):
    s = {k: v for k, v in cfg["observations"][g].items() if isinstance(v, dict)}
    at = 0
    for k, n in zip(s, SIZES[g]):
        line(f"obs {g}: {k}", ours[f"obs/{g}"][..., at:at + n], isaac[f"obs/{g}"][..., at:at + n])
        at += n
    assert at == ours[f"obs/{g}"].shape[-1] == isaac[f"obs/{g}"].shape[-1], (g, at)
for b in AGENTS:
    names, theirs = list(env.rewards[b].names), list(I[f"names/{b}"])
    for i, k in enumerate(names):
        line(f"reward {b}: {k}", ours[f"terms/{b}"][..., i], isaac[f"terms/{b}"][..., theirs.index(k)])
    line(f"reward {b}, summed", ours[f"reward/{b}"], isaac[f"reward/{b}"])
if a.out:
    np.savez_compressed(a.out, keep=keep, **{f"port/{k}": v for k, v in ours.items()}, **{f"isaac/{k}": v for k, v in isaac.items()})
