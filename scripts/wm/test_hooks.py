"""Exactness tests of the world model's env hooks (wm/env_hooks.py, wm/compose.py, wm/state_spec.py). Headless.

    # a) compose(recorded r, d, lambda, ramp) == the env's per-agent rewards, and c) the state report
    python scripts/wm/test_hooks.py --headless --test compose [--num_envs 64 --steps 2000]
    # b) no behaviour change: the same seed and actions with and without the recorder (two processes), then compare
    python scripts/wm/test_hooks.py --headless --test nochange --record 0 --out /home/max/wm_data/tests/plain.pt
    python scripts/wm/test_hooks.py --headless --test nochange --record 1 --out /home/max/wm_data/tests/rec.pt
    python scripts/wm/test_hooks.py --compare /home/max/wm_data/tests/plain.pt /home/max/wm_data/tests/rec.pt

All with every noise off and pushes off (wm.collect.configure_cfg noise_off). --ramp_test makes the arm goals' ramp
run 0 -> 1 over the test (goals_enabled_at set at the start, arm_goal_ramp_steps = steps), so the ramp's paths in the
formula are exercised (it changes the env's behaviour: only for this test).
"""

import argparse
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--test", choices=["compose", "nochange"], default=None)
parser.add_argument("--task", default="LocoManip-Marl-Paper-v0")
parser.add_argument("--env", nargs="*", default=[], help="Env cfg overrides key=value (e.g. smoothness_on_mean_action=[]).")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--std_max", type=float, default=0.5)
parser.add_argument("--record", type=int, default=1)
parser.add_argument("--ramp_test", action="store_true")
parser.add_argument("--training", action="store_true")
parser.add_argument("--out", default="/home/max/wm_data/tests/out.pt")
parser.add_argument("--discovery", default="/home/max/wm_data/discovery/discovery.json")
parser.add_argument("--compare", nargs=2, default=None)

if "--compare" in sys.argv:
    args_cli = parser.parse_args()
    import torch

    a, b = (torch.load(p) for p in args_cli.compare)
    for key in ("reward", "obs", "s"):
        if key not in a or key not in b:
            continue
        diff = (a[key] - b[key]).abs()
        first = (diff.reshape(diff.shape[0], -1).amax(dim=1) > 0).nonzero()
        print(f"{key}: max abs diff {diff.max().item():.3e}; first differing step "
              f"{first[0].item() if len(first) else None} of {diff.shape[0]}")
    sys.exit(0)

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import json  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

from locomanipulation_game.wm.collect import RandomPolicy, make_env  # noqa: E402
from locomanipulation_game.wm.compose import Composer, floor0  # noqa: E402
from locomanipulation_game.wm.env_hooks import WMRecorder  # noqa: E402


def lambdas(rec, schema, xi):
    g = next(g for g in schema.xi_groups if g.name == schema.meta["lambda_group"])
    return xi[:, g.start:g.start + g.size]


def test_compose():
    env = make_env(args_cli.task, overrides=args_cli.env, num_envs=args_cli.num_envs, seed=args_cli.seed, noise_off=True,
                   training=args_cli.training, cache_dir="/home/max/wm_data/cache")
    obs, _ = env.reset()
    rec = WMRecorder(env)
    schema = rec.schema
    comp = Composer(schema, env.device)
    if args_cli.ramp_test:
        env._arm_command.goals_enabled = True
        env._arm_command.goals_enabled_at = env.common_step_counter
        env._arm_command.cfg.arm_goal_ramp_steps = args_cli.steps
    gen = torch.Generator(device=env.device).manual_seed(args_cli.seed)
    policy = RandomPolicy(env, std_min=0.02, std_max=args_cli.std_max, generator=gen)
    n_s = schema.state_dim
    max_err = torch.zeros(len(schema.meta["possible_agents"]), device=env.device)
    worst = None
    counts = {"resets": 0, "terminated": 0, "trip_new": 0, "exo_draws": 0, "steps": 0}
    ramps = []
    # c) per-dim one-step delta stats of s on non-reset steps
    s1 = torch.zeros(n_s, device=env.device, dtype=torch.float64)
    s2 = torch.zeros_like(s1)
    cnt = 0
    obs_err = 0.0
    prev_s, prev_reset = None, None
    for t in range(args_cli.steps):
        actions = policy(obs)
        obs, rew, term, trunc, _ = env.step(actions)
        r = rec.last
        lam = lambdas(rec, schema, r["xi"])
        out = comp(r["r"], r["d"], lam, r["ramp"])
        err = (out - r["env_reward"]).abs().amax(dim=0)
        if (err > max_err).any():
            worst = (t, err.tolist())
        max_err = torch.maximum(max_err, err)
        # the recorder's noise-free observations equal the env's when the env has no noise
        env_obs = torch.cat([obs[a] for a in env.cfg.possible_agents] + [env._obs_buf["critic"]], dim=1)
        obs_err = max(obs_err, (env_obs - r["o"]).abs().max().item())
        counts["resets"] += int(r["reset"].sum())
        counts["terminated"] += int(term[env.cfg.possible_agents[0]].sum())
        counts["trip_new"] += int(r["d"][:, -len(schema.meta["bodies"]):].sum())
        counts["exo_draws"] += int(sum(r["exo"][:, g.start].sum() for g in schema.exo_groups
                                       if g.name.endswith("/resampled")))
        counts["steps"] += 1
        ramps.append(float(r["ramp"]))
        if prev_s is not None:
            keep = ~prev_reset
            d = (r["s"] - prev_s)[keep].double()
            d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            s1 += d.sum(0)
            s2 += d.square().sum(0)
            cnt += int(keep.sum())
        prev_s, prev_reset = r["s"], r["reset"]
        policy.on_done(r["reset"])
        if (t + 1) % 500 == 0:
            print(f"[WM] step {t + 1}: max |compose - env| {max_err.tolist()}", flush=True)
    # straight-through: same forward, unfloored gradient
    x = torch.linspace(-1, 1, 11, requires_grad=True)
    y = floor0(x, straight_through=True)
    y.sum().backward()
    st_ok = bool(torch.equal(y.detach(), x.detach().clamp(min=0)) and torch.all(x.grad == 1.0))
    r = rec.last
    rs = r["r"].detach().clone().requires_grad_(True)
    out_st = comp(rs, r["d"], lambdas(rec, schema, r["xi"]), r["ramp"], straight_through=True)
    out_pl = comp(r["r"], r["d"], lambdas(rec, schema, r["xi"]), r["ramp"])
    out_st.sum().backward()
    st_forward = (out_st.detach() - out_pl).abs().max().item()
    result = {"max_abs_err_per_agent": max_err.tolist(), "worst_step": worst, "counts": counts,
              "ramp_range": [min(ramps), max(ramps)], "clean_obs_vs_env_obs_max_err": obs_err,
              "straight_through_unit_ok": st_ok, "straight_through_forward_diff": st_forward,
              "straight_through_grad_finite": bool(torch.isfinite(rs.grad).all()),
              "num_envs": env.num_envs, "steps": args_cli.steps}
    print("[WM] compose test:", json.dumps(result, indent=1))
    # c) the state report
    std = (s2 / max(cnt, 1) - (s1 / max(cnt, 1)) ** 2).clamp(min=0).sqrt().float().cpu()
    classes = {}
    if os.path.isfile(args_cli.discovery):
        classes = {row["path"]: row["class"] for row in json.load(open(args_cli.discovery))}
    lines = [f"{'kind':5s} {'size':>5s} {'class':15s} {'delta std (min/med/max)':>30s}  source"]
    report = []
    for section, groups in (("s", schema.state_groups), ("xi", schema.xi_groups), ("exo", schema.exo_groups)):
        lines.append(f"--- {section}: {sum(g.size for g in groups)} dims in {len(groups)} groups")
        for g in groups:
            cls = classes.get(g.source, "explicit" if not g.source.startswith("env") else "?")
            if section == "s":
                gs = std[g.start:g.start + g.size]
                txt = f"{gs.min().item():.2e}/{gs.median().item():.2e}/{gs.max().item():.2e}"
                per_dim = gs.tolist()
            else:
                txt, per_dim = "", []
            lines.append(f"{g.kind:5s} {g.size:5d} {cls:15s} {txt:>30s}  {g.source}")
            report.append({"section": section, "name": g.name, "size": g.size, "kind": g.kind, "source": g.source,
                           "class": cls, "delta_std": per_dim})
    print("\n".join(lines))
    os.makedirs(os.path.dirname(args_cli.out), exist_ok=True)
    with open(args_cli.out.replace(".pt", "_report.json"), "w") as f:
        json.dump({"result": result, "groups": report, "schema_dims": {
            "s": schema.state_dim, "xi": schema.xi_dim, "exo": schema.exo_dim, "a": schema.action_dim,
            "r": len(schema.reward_terms), "d": len(schema.done_terms), "o": schema.obs_dim}}, f, indent=1)
    with open(args_cli.out.replace(".pt", "_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    env.close()


def test_nochange():
    env = make_env(args_cli.task, overrides=args_cli.env, num_envs=args_cli.num_envs, seed=args_cli.seed, noise_off=True,
                   training=args_cli.training, cache_dir="/home/max/wm_data/cache")
    obs, _ = env.reset()
    rec = WMRecorder(env) if args_cli.record else None
    gen = torch.Generator(device=env.device).manual_seed(1234)
    policy = RandomPolicy(env, std_min=0.02, std_max=args_cli.std_max, generator=gen)
    rewards, observations = [], []
    for t in range(args_cli.steps):
        obs, rew, term, trunc, _ = env.step(policy(obs))
        policy.on_done(env.reset_buf.bool())
        rewards.append(torch.stack([rew[a] for a in env.cfg.possible_agents], dim=1).cpu())
        observations.append(torch.cat([obs[a] for a in env.cfg.possible_agents] + [env._obs_buf["critic"]],
                                      dim=1).cpu())
    os.makedirs(os.path.dirname(args_cli.out), exist_ok=True)
    torch.save({"reward": torch.stack(rewards), "obs": torch.stack(observations)}, args_cli.out)
    print(f"[WM] nochange (recorder {'on' if rec else 'off'}): wrote {args_cli.out}")
    env.close()


if __name__ == "__main__":
    {"compose": test_compose, "nochange": test_nochange}[args_cli.test]()
    simulation_app.close()
