"""Run a checkpoint here with parts of the task switched off or changed, on the CPU or GPU, to find what makes it behave
unlike in Isaac Lab. Prints the tracking metrics and the terms that show jitter.

    python probe_policy.py --checkpoint <run>/checkpoints/agent_124800.pt --off friction noise drive [--hz 500] [--seeds 0 1 2]

--off: friction (one value, 0.8), mass, payload, joint_friction, gains, encoder, imu, obs_noise, prepose, pushes, drive
(rigid hip rolls), sampling (mean actions); or all. --delay LOW HIGH in physics steps."""
import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import torch

from locomanipulation_mjx import config, ppo
from locomanipulation_mjx.env import FRICTIONS, Env
from locomanipulation_mjx.maths import quat_apply_inverse
from locomanipulation_mjx.safety import roll_pitch

PARTS = ("friction", "mass", "payload", "joint_friction", "gains", "encoder", "imu", "obs_noise", "prepose", "pushes", "drive", "sampling")
ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True, type=Path)
ap.add_argument("--off", nargs="*", default=[], choices=[*PARTS, "all"])
ap.add_argument("--on", nargs="*", default=[], choices=PARTS, help="with --off all: these stay on")
ap.add_argument("--hz", type=int, default=100)
ap.add_argument("--delay", type=int, nargs=2, default=None)
ap.add_argument("--iterations", type=int, default=20)
ap.add_argument("--friction", default="static", choices=FRICTIONS)
ap.add_argument("--cone", default="elliptic", choices=["elliptic", "pyramidal"])
ap.add_argument("--impratio", type=float, default=20.0)
ap.add_argument("--inner", type=int, default=1, help="MuJoCo steps per physics step, the torques held")
ap.add_argument("--soles", default="mesh", choices=["mesh", "points"], help="what the floor meets under the feet")
ap.add_argument("--speed_cap", action="store_true", help="joint speed cut to Isaac's limits after each MuJoCo step (no reaction on the other joints)")
ap.add_argument("--grippers", default="mjcf", choices=["mjcf", "isaac"], help="whose gripper masses: the MJCF's, 0.51 kg a hand, or the ones Isaac trains with, 0.45")
ap.add_argument("--stale_hips", action="store_true", help="the rigid hip rolls read one physics step late, as before 79c610b")
ap.add_argument("--dump", default=None, help="per robot and step: height, roll, pitch, command, velocity (.npz), and every term's mean")
ap.add_argument("--one_plant", action="store_true", help="compile once: every seed on the first seed's startup draws (nothing lost where they are off)")
ap.add_argument("--envs", type=int, default=64)
ap.add_argument("--warmup", type=int, default=400)
ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--seeds", type=int, nargs="*", default=[0])
a = ap.parse_args()
off = (set(PARTS) if "all" in a.off else set(a.off)) - set(a.on)
cfg = config.load(100)
e, dec = cfg["events"], a.hz // 100
assert dec * 100 == a.hz
if dec > 1:  # main's sync_physics_rate, from its times in ms
    cfg["sim"]["dt"], cfg["decimation"] = 1.0 / a.hz, dec
    cfg["action_delay_range"] = [round(8 * a.hz / 1000), round(28 * a.hz / 1000)]
    cfg["rewards"]["legs"]["feet_contact_forces"]["params"]["window"] = max(1, min(dec, round(0.006 * a.hz)))
    cfg["scene"]["robot"]["actuators"]["arms"]["joint_names_expr"] += cfg["scene"]["robot"]["actuators"].pop("arms_implicit")["joint_names_expr"]
    cfg["scene"]["robot"]["actuators"]["arms"]["armature"].update({"left_wrist_roll_joint": 0.0045, "right_wrist_roll_joint": 0.0054})
if a.delay:
    cfg["action_delay_range"] = a.delay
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
cfg["hip_roll_drive"]["rigid_prob"] = 1.0 if "drive" in off else cfg["hip_roll_drive"]["rigid_prob"]

run, at = a.checkpoint.parents[1], int(a.checkpoint.stem.split("_")[1])
state = torch.load(run / f"curriculum/state_{at}.pt", map_location="cpu", weights_only=False)["env_state"]
modules, pool = (torch.load(p, map_location="cpu", weights_only=False) for p in (a.checkpoint, run / "arm_goal_pool.pt"))
held = lambda: ({k: jp.full((), int(state["base_velocity"][f"{k}_kernel_stage"]), jp.int32) for k in ("lin", "ang")},  # noqa: E731
                jp.full((), int(state["arm_targets"]["curriculum_level"]), jp.int32))
SHOW = ("ang_vel_xy_standing", "standing_ankle_vel", "standing_action_rate", "feet_impact_vel", "action_accel", "feet_swing_height_tracking")
rows, env = [], None
for seed in a.seeds:
    t0, fresh = time.time(), env is None or not a.one_plant
    env = env if not fresh else Env(pool, a.envs, seed=seed, cfg=cfg, slots=min(96, max(8, a.envs // 4)), iterations=a.iterations, friction=a.friction, cone=a.cone, impratio=a.impratio, inner=a.inner, soles=a.soles, speed_cap=a.speed_cap, grippers=a.grippers)
    if a.stale_hips:
        env.drive.reported = lambda s, q, dq: (s["pos"], s["vel"])
    # the ramps are over from the first draw: the drive's share, the delays
    S, out = env.init(jax.random.PRNGKey(seed), over=True)
    S["velocity"]["all"]["stage"], S["goals"]["all"]["level"] = held()
    obs = out["obs"]
    learner = ppo.Learner(cfg, {k: v.shape[1] for k, v in obs.items()}, {"legs": 12, "arms": 15}, a.envs)
    s = jax.tree.map(lambda x: x.astype(jp.float32), ppo.from_torch(learner.init(jax.random.PRNGKey(0)), modules))
    memory = learner.memory()

    last = {}
    if a.dump:  # the wrists' errors per robot, which the log only holds the mean of
        errors = env.goals.errors if fresh else errors

        def kept(*args):
            last["pos"], last["rot"] = errors(*args)
            return last["pos"], last["rot"]
        env.goals.errors = kept

    def step(S, s, memory, obs, key):
        act, new = learner.act(s, obs, memory, None if "sampling" in off else key)
        S, out = env._step(S, act["action"], act["mean"])
        S["velocity"]["all"]["stage"], S["goals"]["all"]["level"] = held()
        log = out["log"]
        if a.dump:
            d, p = S["data"], env.L.bodies.index("pelvis")
            links = env.fk(d.qpos, d.qvel, env.com)
            quat = links.quat[:, p]
            roll, pitch = roll_pitch(quat)
            log = {**log, "robot": dict(height=d.qpos[:, 2], roll=roll, pitch=pitch, cmd=S["velocity"]["env"]["command"][:, :3], q=d.qpos[:, 7:],
                                        vel_b=quat_apply_inverse(quat, links.vel[:, p])[:, :2], yaw_rate=quat_apply_inverse(quat, links.omega[:, p])[:, 2],
                                        fell=out["terminated"], dq=d.qvel[:, 6:], residual=S["env"]["arm"]["residual"], pos=last["pos"], rot=last["rot"],
                                        arm_mode=S["goals"]["env"]["arm_mode"], rest=S["goals"]["env"]["rest"], age=S["goals"]["env"]["age"], held=S["goals"]["env"]["held"],
                                        legs=S["goals"]["env"]["needs_legs"])}
        return S, jax.tree.map(lambda x: x * ~(out["terminated"] | out["timeout"])[:, None], new), out["obs"], log
    if fresh:
        compiled = env.jit(step, donate=(0,))
    logs = []
    early = None
    for i in range(a.warmup + a.steps):
        if i == a.warmup:  # the tracking metrics start here too, as in Isaac's recordings
            ring = S["velocity"]["all"]["ring"]
            early = {k: float(v) for k, v in env.velocity.metrics(S["velocity"], 1).items()}, {k: int(r["filled"]) for k, r in ring.items()}
            S["velocity"]["all"]["ring"] = jax.tree.map(jp.zeros_like, ring)
        S, memory, obs, log = compiled(S, s, memory, obs, jax.random.PRNGKey(10**6 * (seed + 1) + i))
        if i == 0:
            t1 = time.time()
        if i >= a.warmup:
            logs.append(log)
    logs = jax.device_get(logs)
    if a.dump:
        np.savez_compressed(f"{a.dump}_{seed}.npz", joints=env.L.joints, **{k: np.stack([x["robot"][k] for x in logs]) for k in logs[0]["robot"]},
                            **{f"terms_{b}": np.mean([x["terms"][b] for x in logs], 0) for b in ("legs", "arms")}, **{f"names_{b}": env.rewards[b].names for b in ("legs", "arms")})
    m, names = {k: float(v) for k, v in env.velocity.metrics(S["velocity"], 300).items()}, env.rewards["legs"].names
    n = {k: int(r["filled"]) for k, r in S["velocity"]["all"]["ring"].items()}
    whole = {k: (early[0][k] * early[1][g] + m[k] * n[g]) / max(early[1][g] + n[g], 1) if early[1][g] else m[k] for k, g in (("cos", "lin"), ("lin_err", "all"))} if early else m
    rows.append([m["cos"], m["lin_err"], m["ang_err"], m["speed_ratio"], m["turn_sense"], 100 * np.mean([x["fell"] for x in logs]), 100 * np.mean([x["pos_error"] for x in logs]),
                 *(np.mean([x["terms"]["legs"][names.index(k)] for x in logs]) for k in SHOW)])
    print(f"  seed {seed}: cos {m['cos']:.3f} lin_err {m['lin_err']:.3f}, warm-up included {whole['cos']:.3f} {whole['lin_err']:.3f} ({time.time() - t0:.0f} s, {t1 - t0:.0f} to the first step)", flush=True)
r = np.array(rows)
print(f"[PROBE] off={sorted(off) if off != set(PARTS) else 'all'} hz={a.hz} delay={cfg['action_delay_range']} it={a.iterations} {a.friction} {a.cone} {a.impratio:g} inner={a.inner} soles={a.soles} speed_cap={a.speed_cap} grippers={a.grippers} stale_hips={a.stale_hips} envs={a.envs} seeds={len(a.seeds)}: "
      + ", ".join(f"{k} {v:.3f}+-{sd:.3f}" for k, v, sd in zip(("cos", "lin_err", "ang_err", "speed_ratio", "turn", "falls%", "wrist_cm", *SHOW), r.mean(0), r.std(0))), flush=True)
