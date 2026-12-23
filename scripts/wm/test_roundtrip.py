"""State round trip: is the spec's state s (with xi) everything the env's next step depends on? Headless, noise off,
pushes off.

    python scripts/wm/test_roundtrip.py --headless --integral_off [--num_envs 256 --rounds 5 --horizon 8 --out <dir>]
    python scripts/wm/roundtrip_table.py <out>/roundtrip.json [--step 8] [--rewards]

Each round, at a time T of a random-action rollout:
1. the whole env is snapshotted: every per-env tensor discovery finds (wm/env_hooks.walk), every python scalar and
   torch.Generator of the walked objects, the articulation's PhysX state and the CUDA RNG state;
2. reference: the env steps `horizon` steps with a fixed action sequence;
3. baseline (rewind): the snapshot restored, the same steps again. Same env, same RNG: what differs is PhysX's own
   (its solver / contact warm-start caches, which a state write resets) -- the floor;
4. copy: the snapshot restored, then for pairs (source -> destination env) the source's s and xi written into the
   destination through the spec (WMRecorder.set_path, the transforms inverted; physics through write_*_to_sim; the
   PhysX masses, inertias, COMs and materials through the PhysX view), the destination given the source's actions.
   What differs between the two = state the spec misses (or does not write);
5. copy-all: the same, also copying every denied / static per-env tensor (less the world-frame PhysX caches, env
   origins and index constants), into two destinations per source: copy close to copy-all = nothing the spec denies
   is state; destination vs destination ("floor_x") is PhysX's own floor across envs (each keeps its own contact
   warm-start history), the floor the copy is judged against.
Writing state leaves PhysX's Jacobians and link velocities stale until the next simulate (sim.forward updates poses
only): the arms' pose-error integral reads the Jacobian, a gantry's rope the link velocities, so --integral_off and
sources / destinations off any gantry keep that artifact out (the env's own resets have it too).
Sources are drawn from three kinds of envs: upright early in the episode, tilted / contact-heavy, mid arm goal.
Compared per s group (and r, o) at step 1 and step `horizon`, |diff| over the group's per-dim one-step delta std (from
the warm-up), max and mean over dims and pairs; a pair counts up to its first reset or mid-episode command draw.
Writes <out>/roundtrip.json and roundtrip.txt.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="LocoManip-Marl-Paper-v0")
parser.add_argument("--env", nargs="*", default=[], help="Env cfg overrides key=value (e.g. smoothness_on_mean_action=[]).")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--rounds", type=int, default=4)
parser.add_argument("--horizon", type=int, default=8)
parser.add_argument("--warmup", type=int, default=120)
parser.add_argument("--gap", type=int, default=60, help="Steps between rounds.")
parser.add_argument("--pairs", type=int, default=16, help="Sources per kind and round.")
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--out", default="/home/max/wm_data/roundtrip")
parser.add_argument("--mix", choices=["kinds", "random"], default="kinds",
                    help="Sources per kind of env, or uniformly among the envs (the rollout's own state mix).")
parser.add_argument("--dump", default=None, help="Also save the raw s, o, r of every compared pair (floor_nmse.py).")
parser.add_argument("--std_max", type=float, default=0.25)
parser.add_argument("--calm_share", type=float, default=0.0)
parser.add_argument("--integral_off", action="store_true",
                    help="The arms' pose-error integral off (test only): its Jacobian is stale right after a write.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402

import torch  # noqa: E402

from isaaclab.utils.math import euler_xyz_from_quat  # noqa: E402
from locomanipulation_game.wm import env_hooks  # noqa: E402
from locomanipulation_game.wm.collect import RandomPolicy, make_env  # noqa: E402
from locomanipulation_game.wm.env_hooks import WMRecorder  # noqa: E402

SCALARS = (bool, int, float)
# copy_all leaves these out: caches recomputed from the PhysX state (world frame), the PhysX CPU copies
RECOMPUTED = re.compile(r"(robot|_articulations\[robot\])\._data\._|_wrench_composer\._composed|^env\._physx_props"
                        r"|env_origins"  # (an env's origin is where it is, not its state)
                        r"|_ALL_INDICES|_ALL_ENV_INDICES|\._env_ids$")  # index constants (arange over envs)


def snapshot(env):
    """The whole env: tensors (all envs), python scalars and generators of the walked objects, PhysX state, RNG."""
    tensors, objects = env_hooks.walk(env)
    snap = {"tensors": {p: t.clone() for p, t in tensors.items()}, "scalars": [], "gens": []}
    for obj in objects.values():
        attrs = getattr(obj, "__dict__", None)
        if not attrs:
            continue
        for k, v in attrs.items():
            if type(v) in SCALARS:
                snap["scalars"].append((obj, k, v))
            elif isinstance(v, torch.Generator):
                snap["gens"].append((v, v.get_state()))
    data = env.scene["robot"].data
    snap["physics"] = (data.root_link_pose_w.clone(), data.root_com_vel_w.clone(), data.joint_pos.clone(),
                       data.joint_vel.clone())
    snap["rng"] = (torch.cuda.get_rng_state(), torch.get_rng_state())
    return snap


def restore(env, snap):
    """Put the env back to a snapshot (all envs)."""
    tensors, _ = env_hooks.walk(env)
    for p, saved in snap["tensors"].items():
        t = tensors.get(p)
        if t is not None and t.shape == saved.shape:
            t.copy_(saved)
        else:  # rebound to a new shape or gone: put the saved tensor back on its owner
            tokens = env_hooks.parse_path(p)
            try:
                owner = env_hooks.resolve(env, tokens[:-1])
            except (AttributeError, KeyError, IndexError, TypeError):
                continue  # its owner is gone (a cache, rebuilt on demand)
            kind, key = tokens[-1]
            if kind == "attr":
                setattr(owner, key, saved.clone())
            elif kind == "key" and isinstance(owner, (dict, list)):
                owner[key] = saved.clone()
    for obj, k, v in snap["scalars"]:
        setattr(obj, k, v)
    for gen, state in snap["gens"]:
        gen.set_state(state)
    robot = env.scene["robot"]
    pose, vel, q, dq = snap["physics"]
    robot.write_root_link_pose_to_sim(pose)
    robot.write_root_com_velocity_to_sim(vel)
    robot.write_joint_state_to_sim(q, dq)
    torch.cuda.set_rng_state(snap["rng"][0])
    torch.set_rng_state(snap["rng"][1])
    refresh(env)


def refresh(env):
    """After state writes (the write_*_to_sim calls put them in PhysX): update the kinematics (link poses), drop the
    arm command's error cache. Not scene.write_data_to_sim: it runs the actuator models, which advances the hip-roll
    rotors by a physics step. PhysX does not refresh its Jacobians and link velocities here (only a simulate does):
    a written env's first step reads stale ones (see --integral_off, the prepose exclusion)."""
    env.sim.forward()
    env.command_manager.get_term("arm_targets").invalidate_errors()


def copy_physx(env, src, dst):
    """The PhysX-held per-env properties (masses, inertias, COMs, materials) of src written into dst."""
    view = env.scene["robot"].root_physx_view
    idx = dst.cpu()
    for get, put in ((view.get_masses, view.set_masses), (view.get_inertias, view.set_inertias),
                     (view.get_coms, view.set_coms), (view.get_material_properties, view.set_material_properties)):
        values = get().clone()
        values[idx] = values[src.cpu()]
        put(values, idx)


def copy_state(env, rec, src, dst, everything: bool):
    """Write src's spec s and xi into dst (everything: also every other discovered per-env tensor, raw)."""
    phys = env_hooks.physics_state(env)
    values = {p: rec._get(p)[src].clone() for p in rec.state_paths + rec.xi_paths if p.startswith("env")}
    physics = {p: t[src].clone() for p, t in phys.items()}
    raw = {}
    if everything:  # less what the step recomputes from the physics state (world-frame caches)
        spec_paths = set(values)
        for p, t in env_hooks.discover(env).items():
            if p not in spec_paths and not RECOMPUTED.search(p):
                raw[p] = t[src.to(t.device)].clone()
    copy_physx(env, src, dst)
    for p, v in values.items():
        rec.set_path(p, dst, v)
    tensors = env_hooks.discover(env)
    for p, v in raw.items():
        t = tensors.get(p)
        if t is not None and t.shape[1:] == v.shape[1:]:
            t[dst.to(t.device)] = v.to(t.dtype)
    rec.write_physics(dst, physics)
    if env.encoder_joint_vel is not None:  # not in s: the joints' positions, or the next reading would hold the jump
        env._encoder_last_pos[dst] = physics["physics/joint_pos"].to(env._encoder_last_pos.dtype)
    refresh(env)


def pre_copy_check(env, rec, src, dst):
    """Right after a copy, before any step: what still differs between source and destination (should be float
    noise): the s groups, and the physics-derived quantities the next step's controllers read."""
    robot, origins = env.scene["robot"], env.scene.env_origins
    data = robot.data
    s = rec._gather(rec.state_paths)
    worst = []
    for g in rec.schema.state_groups:
        d = (s[dst, g.start:g.start + g.size] - s[src, g.start:g.start + g.size]).abs().max().item()
        if d > 0:
            worst.append((d, g.name))
    worst.sort(reverse=True)
    print("[WM] pre-step copy check, s groups differing:", worst[:12], flush=True)
    pose = data.body_link_pose_w.clone()
    pose[..., :3] -= origins.unsqueeze(1)
    jac = robot.root_physx_view.get_jacobians()
    checks = {"body_link_pose (rel origin)": pose, "body_com_vel_w": data.body_com_vel_w,
              "projected_gravity_b": data.projected_gravity_b, "jacobians": jac,
              "root_com_vel_w": data.root_com_vel_w, "joint_pos": data.joint_pos, "joint_vel": data.joint_vel}
    print("[WM] pre-step copy check, physics-derived max |dst - src|:",
          {k: float((v[dst] - v[src]).abs().max()) for k, v in checks.items()}, flush=True)


def run(env, rec, actions):
    """Step through the action sequence; per step s, r, o, exo flags and resets (all envs)."""
    out = {"s": [], "r": [], "o": [], "flag": [], "reset": []}
    flags = [g.start for g in rec.schema.exo_groups if g.name.endswith("/resampled")]
    for a in actions:
        env.step({k: v.clone() for k, v in a.items()})
        last = rec.last
        out["s"].append(rec._gather(rec.state_paths))
        out["r"].append(last["r"])
        out["o"].append(last["o"])
        out["flag"].append(last["exo"][:, flags].amax(dim=1) > 0)
        out["reset"].append(last["reset"])
    return {k: torch.stack(v) for k, v in out.items()}


def kinds(env):
    """Candidate source envs per kind (bool masks)."""
    data = env.scene["robot"].data
    roll, pitch, _ = euler_xyz_from_quat(data.root_quat_w)
    tilt = torch.maximum(torch.atan2(torch.sin(roll), torch.cos(roll)).abs(),
                         torch.atan2(torch.sin(pitch), torch.cos(pitch)).abs())
    arm = env.command_manager.get_term("arm_targets")
    early = env.episode_length_buf < 60
    free = env.support_share() <= 0.0  # a gantry's rope reads the link velocities, stale right after a write
    return {k: v & free for k, v in {
        "upright_early": early & (tilt < 0.15),
        "tilted_contact": (tilt > 0.35) & (tilt < 0.75),
        "mid_arm_goal": arm.arm_mode & ~arm.rest_goal & ~arm.held & (tilt < 0.3),
    }.items()}


def main():
    env = make_env(args_cli.task, overrides=args_cli.env, num_envs=args_cli.num_envs, seed=args_cli.seed, noise_off=True, training=False,
                   cache_dir="/home/max/wm_data/cache")
    obs, _ = env.reset()
    if args_cli.integral_off:
        env.action_manager.get_term("arm_pos").cfg.integral_gain = 0.0
    rec = WMRecorder(env, xi_mode="raw")
    schema = rec.schema
    gen = torch.Generator(device=env.device).manual_seed(args_cli.seed)
    policy = RandomPolicy(env, std_min=0.02, std_max=args_cli.std_max, rho=0.8, generator=gen,
                          rho_max=0.95 if args_cli.mix == "random" else None, calm_share=args_cli.calm_share,
                          calm_max=0.08)
    # per-dim one-step delta std of s, o and r over the warm-up (non-reset envs): the normaliser
    ds = {k: [0.0, 0.0] for k in ("s", "o", "r")}
    count, prev = 0, None
    for t in range(args_cli.warmup):
        obs = env.step(policy(obs))[0]
        last = rec.last
        cur = {"s": rec._gather(rec.state_paths), "o": last["o"], "r": last["r"]}
        if prev is not None:
            keep = ~prev_reset
            for k in ds:
                d = (cur[k] - prev[k])[keep].double()
                ds[k][0] = ds[k][0] + d.sum(0)
                ds[k][1] = ds[k][1] + d.square().sum(0)
            count += int(keep.sum())
        prev, prev_reset = cur, last["reset"]
        policy.on_done(last["reset"])
    std = {k: (v[1] / count - (v[0] / count) ** 2).clamp(min=0).sqrt().float() for k, v in ds.items()}
    groups = {"s": [(g.name, g.start, g.size) for g in schema.state_groups],
              "o": [(f"o/{n}", st, sz) for n, (st, sz) in schema.obs_groups.items()],
              "r": [(f"r/{n}", i, 1) for i, n in enumerate(schema.reward_terms)]}
    results = {}  # (mode, kind, key, step) -> list of (n_pairs, max, mean, rawmax) per group
    acc = {}

    def compare(mode, kind, ref_src, out_dst, step, valid):
        if valid.sum() == 0:
            return
        for key in ("s", "o", "r"):
            diff = (out_dst[key][step][valid] - ref_src[key][step][valid]).abs()
            norm = diff / std[key].clamp(min=1e-6)
            for name, start, size in groups[key]:
                sl = slice(start, start + size)
                k = (mode, kind, name, step)
                a = acc.setdefault(k, {"n": 0, "max": 0.0, "sum": 0.0, "cnt": 0, "raw": 0.0})
                g = norm[:, sl]
                a["n"] += int(valid.sum())
                a["max"] = max(a["max"], float(g.max()))
                a["sum"] += float(g.sum())
                a["cnt"] += g.numel()
                a["raw"] = max(a["raw"], float(diff[:, sl].max()))

    H = args_cli.horizon
    dumps = {}
    steps_to_report = sorted({0, H - 1})
    for rnd in range(args_cli.rounds):
        for _ in range(args_cli.gap):
            obs = env.step(policy(obs))[0]
            policy.on_done(rec.last["reset"])
        snap = snapshot(env)
        kinds_at_snapshot = kinds(env)
        if args_cli.mix == "random":
            kinds_at_snapshot = {"random": env.support_share() <= 0.0}
        actions = [policy(obs) for _ in range(H)]
        pol_state = {a: (policy.prev[a].clone(), policy.std[a].clone()) for a in policy.agents}
        ref = run(env, rec, actions)
        restore(env, snap)
        base = run(env, rec, actions)
        # pairs: a source per kind, a destination drawn from the other envs (not another source)
        masks = kinds_at_snapshot
        n = env.num_envs
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(rnd))
        used = torch.zeros(n, dtype=torch.bool)
        pairs = {}
        for kind, mask in masks.items():
            cand = [int(i) for i in perm if mask[i] and not used[i]][: args_cli.pairs]
            for i in cand:
                used[i] = True
            pairs[kind] = cand
        unsupported = (env.support_share() <= 0.0).cpu()
        free = [int(i) for i in perm if not used[i] and unsupported[i]]
        # per source two destinations: copy_all writes the source into both, and their difference is PhysX's own
        # across envs (each destination keeps its own contact warm-start history): the cross-env floor
        srcs, dsts, dsts2, kind_of = [], [], [], []
        for kind, cand in pairs.items():
            for i in cand:
                if len(free) < 2:
                    break
                srcs.append(i)
                dsts.append(free.pop())
                dsts2.append(free.pop())
                kind_of.append(kind)
        src = torch.tensor(srcs, device=env.device, dtype=torch.long)
        dst = torch.tensor(dsts, device=env.device, dtype=torch.long)
        dst2 = torch.tensor(dsts2, device=env.device, dtype=torch.long)
        outs = {}
        for mode, everything in (("copy", False), ("copy_all", True)):
            restore(env, snap)
            s_w, d_w = (torch.cat([src, src]), torch.cat([dst, dst2])) if everything else (src, dst)
            copy_state(env, rec, s_w, d_w, everything)
            if rnd == 0:
                pre_copy_check(env, rec, src, dst)
            acts = []
            for a in actions:
                b = {k: v.clone() for k, v in a.items()}
                for k in b:
                    b[k][d_w] = a[k][s_w]
                acts.append(b)
            outs[mode] = run(env, rec, acts)
        # validity per step: no reset / mid-episode draw so far, in either env of the pair
        for kind in pairs:
            sel = torch.tensor([i for i, k in enumerate(kind_of) if k == kind], dtype=torch.long, device=env.device)
            if len(sel) == 0:
                continue
            s_i, d_i, d2_i = src[sel], dst[sel], dst2[sel]
            for step in steps_to_report:
                # baseline: the source envs themselves, rewound
                bad_b = (ref["reset"][: step + 1, s_i] | ref["flag"][: step + 1, s_i]).any(0)
                compare("baseline", kind, {k: ref[k][:, s_i] for k in ("s", "o", "r")},
                        {k: base[k][:, s_i] for k in ("s", "o", "r")}, step, ~bad_b)
                for mode, out in outs.items():
                    bad = (out["reset"][: step + 1, s_i] | out["flag"][: step + 1, s_i]
                           | out["reset"][: step + 1, d_i] | out["flag"][: step + 1, d_i]).any(0)
                    compare(mode, kind, {k: out[k][:, s_i] for k in ("s", "o", "r")},
                            {k: out[k][:, d_i] for k in ("s", "o", "r")}, step, ~bad)
                out = outs["copy_all"]
                bad = (out["reset"][: step + 1, d2_i] | out["flag"][: step + 1, d2_i]
                       | out["reset"][: step + 1, d_i] | out["flag"][: step + 1, d_i]).any(0)
                compare("floor_x", kind, {k: out[k][:, d2_i] for k in ("s", "o", "r")},
                        {k: out[k][:, d_i] for k in ("s", "o", "r")}, step, ~bad)
        if args_cli.dump:  # raw pairs: baseline over every eligible env, floor_x and copy over the sources
            elig = torch.nonzero(env.support_share() <= 0.0).squeeze(1)
            for step in steps_to_report:
                sets = {"baseline": (ref, base, elig, elig),
                        "floor_x": (outs["copy_all"], outs["copy_all"], dst2, dst),
                        "copy": (outs["copy"], outs["copy"], src, dst)}
                for mode, (oa, ob, ia, ib) in sets.items():
                    bad = (oa["reset"][: step + 1, ia] | oa["flag"][: step + 1, ia]
                           | ob["reset"][: step + 1, ib] | ob["flag"][: step + 1, ib]).any(0)
                    ok = ~bad
                    d = dumps.setdefault((mode, step + 1), {})
                    for key in ("s", "o", "r"):
                        d.setdefault(key + "_a", []).append(oa[key][step, ia][ok].cpu())
                        d.setdefault(key + "_b", []).append(ob[key][step, ib][ok].cpu())
        # continue the rollout from the reference pass's end state: restore and replay the reference
        restore(env, snap)
        for a in actions:
            obs = env.step({k: v.clone() for k, v in a.items()})[0]
            policy.on_done(rec.last["reset"])
        for a, (p, s) in pol_state.items():
            policy.prev[a], policy.std[a] = p, s
        print(f"[WM] round {rnd + 1}/{args_cli.rounds}: pairs {dict((k, len(v)) for k, v in pairs.items())}",
              flush=True)

    # table: per group, step 1 and step H, baseline / copy / copy_all, the worst kind
    os.makedirs(args_cli.out, exist_ok=True)
    if args_cli.dump:
        torch.save({f"{m}@{k}": {key: torch.cat(v) for key, v in d.items()} for (m, k), d in dumps.items()},
                   args_cli.dump)
        print(f"[WM] pairs dumped to {args_cli.dump}: " + ", ".join(
            f"{m}@{k} {sum(len(x) for x in d['s_a'])}" for (m, k), d in dumps.items()), flush=True)
    rows = []
    for key in ("s", "o", "r"):
        for name, _, size in groups[key]:
            row = {"group": name, "size": size}
            for mode in ("baseline", "floor_x", "copy", "copy_all"):
                for step in steps_to_report:
                    worst = None
                    for kind in sorted({k[1] for k in acc}):  # the kinds compared (kinds, or "random")
                        a = acc.get((mode, kind, name, step))
                        if a is None or a["cnt"] == 0:
                            continue
                        cell = {"kind": kind, "n": a["n"], "max": a["max"], "mean": a["sum"] / a["cnt"],
                                "raw_max": a["raw"]}
                        row.setdefault("by_kind", {})[f"{mode}@{step + 1}/{kind}"] = cell
                        if worst is None or cell["max"] > worst["max"]:
                            worst = cell
                    row[f"{mode}@{step + 1}"] = worst
            rows.append(row)
    with open(os.path.join(args_cli.out, "roundtrip.json"), "w") as f:
        json.dump({"rows": rows, "args": vars(args_cli)}, f, indent=1)
    cols = [f"{m}@{s + 1}" for m in ("baseline", "floor_x", "copy", "copy_all") for s in steps_to_report]
    lines = [f"{'group':72s} {'size':>4s} " + " ".join(f"{c:>17s}" for c in cols),
             "  (each cell: max / mean of |diff| over the group's one-step delta std, worst kind)"]
    for row in rows:
        cells = []
        for c in cols:
            cell = row.get(c)
            cells.append(f"{cell['max']:8.2e}/{cell['mean']:8.1e}" if cell else f"{'-':>17s}")
        lines.append(f"{row['group'][-72:]:72s} {row['size']:4d} " + " ".join(cells))
    with open(os.path.join(args_cli.out, "roundtrip.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
