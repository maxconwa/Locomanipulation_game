"""Imagination cost and gradient reach (phase 2 smoke): imagined steps/s and peak VRAM of one forward + backward at
B rollouts x H steps (per-step checkpointing on/off, chunks), and dJ/da_t's norm per imagined step (whether the
return's gradient reaches the actions all along the horizon and stays finite).

    python scripts/wm/imagine_bench.py --wm logs/wm/v3_exact_long/model_best.pt --data /home/max/wm_data/phase1_policy_v2 \
        --init /home/max/wm_data/ckpts/paperv2d_57600/checkpoints/agent_57600.pt [--rollouts 4096 --chunk 1024 --horizon 100]
"""

import argparse
import time

import _nosim  # noqa: F401
import torch

from locomanipulation_game.wm.actors import build_agents, load_checkpoint
from locomanipulation_game.wm.imagine import ImagineCfg, Imaginer
from locomanipulation_game.wm.model import WorldModel
from locomanipulation_game.wm.remap import remap_batch, remap_index
from locomanipulation_game.wm.replay import FIT_KEYS, Replay

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--wm", required=True)
p.add_argument("--data", required=True)
p.add_argument("--init")
p.add_argument("--rollouts", type=int, default=4096)
p.add_argument("--chunk", type=int, default=1024)
p.add_argument("--horizon", type=int, default=100)
p.add_argument("--reach_rollouts", type=int, default=128)
p.add_argument("--max_envs", type=int, default=256)
p.add_argument("--run_dir", default="/home/max/wm_data/ckpts/paperv2d_57600")
p.add_argument("--no_exact_grad", action="store_true")
p.add_argument("--trunc", type=int, default=32)
p.add_argument("--detach_flags", default="state", choices=["none", "state", "state_reward"])
p.add_argument("--grad_mode", default="implicit", choices=["implicit", "unrolled"])
p.add_argument("--skip_speed", action="store_true")
a = p.parse_args()
dev = "cuda"
wm = WorldModel.load(a.wm, dev).eval()
rb = Replay.load(a.data, dev, 0.0, ("o",), env_ids=torch.arange(a.max_envs), keys=FIT_KEYS + ("h_legs", "c_legs", "h_arms", "c_arms"))
idx = remap_index(wm.schema, rb.schema)
agents = build_agents(wm.schema, a.chunk, dev)
if a.init:
    load_checkpoint(agents, a.init, dev)
uids = list(wm.schema.meta["possible_agents"])
if wm.hint is not None:
    wm.hint.grad_mode = a.grad_mode
from locomanipulation_game.wm.schedule import load_env_yaml, termination_cfg  # noqa: E402
env_cfg = load_env_yaml(f"{a.run_dir}/params/env.yaml")
term = termination_cfg(env_cfg)


def batch(n):
    st = rb.starts(2, "all")
    b = remap_batch(rb.gather(st[torch.randint(len(st), (n,))], 2), idx)
    rnn = {u: (b[f"h_{u}"][:, 1].unsqueeze(0).contiguous(), b[f"c_{u}"][:, 1].unsqueeze(0).contiguous()) for u in uids}
    return b["s"][:, 1], b["o"][:, 0], b["xi"][:, 1], rnn


for ck in (() if a.skip_speed else (True, False)):
    im = Imaginer(wm, agents, ImagineCfg(horizon=a.horizon, ckpt_steps=ck, exact_grad=not a.no_exact_grad, trunc=a.trunc, detach_flags=a.detach_flags), rb.schema.meta.get("obs_noise"), term, env_cfg)
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    try:
        t0 = time.time()
        for _ in range(a.rollouts // a.chunk):
            s, o, xi, rnn = batch(a.chunk)
            out = im.rollout(s, o, xi, rnn)
            (-sum(out["J"][u].mean() for u in uids)).backward()
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"ckpt_steps={ck}: {a.rollouts} x H={a.horizon} in chunks of {a.chunk}: {dt:.1f} s fwd+bwd, "
              f"{a.rollouts * a.horizon / dt:.0f} imagined steps/s, peak VRAM {(torch.cuda.max_memory_allocated() - base) / 2**30:.2f} GB "
              f"(+{base / 2**30:.2f} GB model/data)", flush=True)
    except torch.cuda.OutOfMemoryError:
        print(f"ckpt_steps={ck}: OOM at chunk {a.chunk}", flush=True)
    for ag in agents.values():
        ag.zero_grad(set_to_none=True)

# gradient reach: dJ/da_t per step, no checkpointing, a small batch
im = Imaginer(wm, agents, ImagineCfg(horizon=a.horizon, ckpt_steps=False, exact_grad=not a.no_exact_grad, trunc=a.trunc, detach_flags=a.detach_flags), rb.schema.meta.get("obs_noise"), term, env_cfg)
im.keep_actions = []
s, o, xi, rnn = batch(a.reach_rollouts)
out = im.rollout(s, o, xi, rnn)
(-sum(out["J"][u].mean() for u in uids)).backward()
norms = [float(x.grad.norm()) if x.grad is not None else float("nan") for x in im.keep_actions]
finite = all(torch.isfinite(x.grad).all() for x in im.keep_actions if x.grad is not None)
pg = {u: float(torch.sqrt(sum((q.grad ** 2).sum() for q in agents[u].policy.parameters() if q.grad is not None))) for u in uids}
print("dJ/da_t norm at t = " + ", ".join(f"{t}: {norms[t]:.3g}" for t in (0, 1, 5, 10, 25, 50, 75, a.horizon - 1) if t < len(norms)))
print(f"all finite: {finite}; actor grad norms {pg}; alive at H {float(out['alive'][-1].mean()):.3f}")
