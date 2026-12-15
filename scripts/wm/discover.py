"""Discover the env's per-env tensors and classify them over a rollout (wm/env_hooks.py, wm/state_spec.py).

    python scripts/wm/discover.py --headless [--num_envs 64] [--steps 1500] [--out <dir>]

Walks the env's object graph (env_hooks.discover), runs random actions and classifies every discovered tensor:
static (never changes; constant over envs, or a per-env constant), reset-only (changes only on reset steps) or
evolving (changes inside a step). Writes <out>/discovery.json (path, shape, dtype, classification, per-dim std of the
one-step delta on non-reset steps); a DRAFT state spec (decisions from the classification and
scripts/wm/write_spec.py's rules) is written from discovery.json by scripts/wm/write_spec.py.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="LocoManip-Marl-Paper-v0")
parser.add_argument("--env", nargs="*", default=[], help="Env cfg overrides key=value (e.g. smoothness_on_mean_action=[]).")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=1500)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--std_max", type=float, default=0.3)
parser.add_argument("--out", default="/home/max/wm_data/discovery")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from locomanipulation_game.wm import env_hooks  # noqa: E402
from locomanipulation_game.wm.collect import RandomPolicy, make_env  # noqa: E402


def _same(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(N,) per env: equal, NaN equal to NaN."""
    if a.shape != b.shape:
        return torch.zeros(a.shape[0], dtype=torch.bool, device=a.device)
    eq = (a == b)
    if a.is_floating_point():
        eq |= torch.isnan(a) & torch.isnan(b)
    return eq.reshape(a.shape[0], -1).all(dim=1)


def main():
    env = make_env(args_cli.task, overrides=args_cli.env, num_envs=args_cli.num_envs, seed=args_cli.seed, noise_off=True, training=False,
                   cache_dir="/home/max/wm_data/cache")
    obs, _ = env.reset()
    policy = RandomPolicy(env, std_min=0.02, std_max=args_cli.std_max)
    for _ in range(3):  # past the first steps' aliasing (term._processed_actions is term._applied until a substep)
        obs = env.step(policy(obs))[0]
    found = env_hooks.discover(env)
    tokens = {p: env_hooks.parse_path(p) for p in found}
    extra = env_hooks.physics_state(env)
    print(f"[WM] discovered {len(found)} per-env tensors, {sum(t[0].numel() for t in found.values())} dims")

    def snap():
        out = {}
        for p, tok in tokens.items():
            try:
                out[p] = env_hooks.resolve(env, tok).clone()
            except (AttributeError, KeyError, IndexError, TypeError):
                out[p] = None
        for p, t in env_hooks.physics_state(env).items():
            out[p] = t.clone()
        return out

    stats = {p: {"nonreset": False, "reset": False, "missing": 0} for p in list(found) + list(extra)}
    acc = {}
    n_keep = 0
    prev = snap()
    clock = {"step": 0.0, "snap": 0.0, "diff": 0.0}
    for t in range(args_cli.steps):
        t0 = time.time()
        obs, _, term, trunc, _ = env.step(policy(obs))
        torch.cuda.synchronize()
        t1 = time.time()
        done = env.reset_buf.clone().bool()
        policy.on_done(done)
        cur = snap()
        torch.cuda.synchronize()
        t2 = time.time()
        keep = (~done).float().unsqueeze(1)
        for p, b in cur.items():
            a = prev[p]
            st = stats[p]
            if a is None or b is None:
                st["missing"] += 1
                continue
            changed = ~_same(a, b).to(done.device)
            # flags stay on the GPU (no host sync per tensor)
            st["nr"] = st.get("nr", False) | (changed & ~done).any()
            st["r"] = st.get("r", False) | (changed & done).any()
            if a.shape == b.shape:
                d = (b.float() - a.float()).reshape(a.shape[0], -1).to(done.device) * keep
                d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0).double()
                if p not in acc:
                    acc[p] = [torch.zeros(d.shape[1], device=d.device, dtype=torch.float64),
                              torch.zeros(d.shape[1], device=d.device, dtype=torch.float64)]
                acc[p][0] += d.sum(0)
                acc[p][1] += d.square().sum(0)
        n_keep += int((~done).sum())
        prev = cur
        torch.cuda.synchronize()
        clock["step"] += t1 - t0
        clock["snap"] += t2 - t1
        clock["diff"] += time.time() - t2
        if (t + 1) % 25 == 0:
            print(f"[WM] step {t + 1}/{args_cli.steps}: seconds {({k: round(v, 1) for k, v in clock.items()})}",
                  flush=True)

    for st in stats.values():
        st["nonreset"] = bool(st.pop("nr", False))
        st["reset"] = bool(st.pop("r", False))
    rows = []
    for p in stats:
        t = prev[p]
        st = stats[p]
        if t is None:
            cls = "missing"
        elif st["nonreset"]:
            cls = "evolving"
        elif st["reset"]:
            cls = "reset-only"
        else:
            flat = t.float().reshape(t.shape[0], -1)
            varies = bool((flat != flat[:1]).any()) if flat.numel() else False
            cls = "static-per-env" if varies else "static-constant"
        delta_std = []
        if p in acc:
            s1, s2 = acc[p]
            n = max(n_keep, 1)
            delta_std = (s2 / n - (s1 / n) ** 2).clamp(min=0).sqrt().float().tolist()
        owner_slot = None
        if p in tokens:
            owner = env_hooks.resolve(env, tokens[p][:-1])
            slot, window = getattr(owner, "_slot", None), getattr(owner, "_window", None)
            if isinstance(slot, int) and t is not None and t.ndim >= 2 and t.shape[1] == window:
                owner_slot = "ring:_slot"
        rows.append({"path": p, "shape": list(t.shape) if t is not None else None,
                     "dtype": str(t.dtype) if t is not None else None, "class": cls, "missing": st["missing"],
                     "transform": owner_slot, "delta_std": delta_std})
    os.makedirs(args_cli.out, exist_ok=True)
    with open(os.path.join(args_cli.out, "discovery.json"), "w") as f:
        json.dump(rows, f, indent=1)
    counts = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    print(f"[WM] classes: {counts}; wrote {args_cli.out}/discovery.json")
    for r in rows:
        dims = 1
        for s in (r["shape"] or [0])[1:]:
            dims *= s
        print(f"  {r['class']:16s} {dims:6d} {str(r['dtype']):14s} {r['path']}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
