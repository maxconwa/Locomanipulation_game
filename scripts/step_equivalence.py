"""Step-equivalence check for behaviour-neutral speedups: record N env steps under a fixed seed and a fixed action
sequence (observations per agent, the critic state, rewards, terminated / time-out flags), then compare two records.

    python scripts/step_equivalence.py record --out <a.pt> [--num_envs 256] [--steps 200] [--pool_file <pool.pt>]
    python scripts/step_equivalence.py compare <a.pt> <b.pt> [--atol 1e-5] [--rtol 1e-4]

The actions are drawn on the CPU from torch.Generator(seed) (N(0, 0.3), as a policy-like load: the robots move,
fall and reset), so they don't depend on any GPU state. GPU PhysX is not bitwise deterministic across processes, so
compare a record against a second record of the same code first (the noise floor), then against the change.
compare reports, per tensor, the first step where they differ beyond tolerance and the max abs error per step band.
"""

import argparse
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["record", "compare"])
p.add_argument("files", nargs="*")
p.add_argument("--out")
p.add_argument("--task", default="LocoManip-Marl-Paper-v0")
p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--steps", type=int, default=200)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--pool_file", default=None)
p.add_argument("--atol", type=float, default=1e-5)
p.add_argument("--rtol", type=float, default=1e-4)

if len(sys.argv) > 1 and sys.argv[1] == "compare":
    import torch

    a = p.parse_args()
    A, B = (torch.load(f, weights_only=False) for f in a.files)
    worst = 0.0
    for k in A:
        x, y = A[k].double(), B[k].double()
        err = (x - y).abs()
        bad = ~torch.isclose(x, y, rtol=a.rtol, atol=a.atol)
        per_step = err.reshape(err.shape[0], -1).max(1).values
        first = int(bad.reshape(bad.shape[0], -1).any(1).float().argmax()) if bad.any() else None
        bands = [float(per_step[s:s + 50].max()) for s in range(0, len(per_step), 50)]
        print(f"{k:28s} max {float(err.max()):.3e}  first step beyond tol: {first}  "
              f"max per 50-step band: {', '.join(f'{b:.1e}' for b in bands)}")
        worst = max(worst, float(err.max()))
    print(f"worst abs difference {worst:.3e}")
    sys.exit(0)

import importlib.util
if importlib.util.find_spec("isaaclab_newton"):
    raise SystemExit("not ported to Isaac Lab 3.x yet: run it under 2.3 (env_isaaclab)")
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(p)
a, hydra_args = p.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(a).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401


@hydra_task_config(a.task, "skrl_mappo_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    env_cfg.scene.num_envs = a.num_envs
    env_cfg.seed = a.seed
    if a.pool_file:
        env_cfg.log_dir = str(Path(a.pool_file).resolve().parent)
        env_cfg.commands.arm_targets.pool_file = str(Path(a.pool_file).resolve())
    env_cfg.sync_derived()
    env = gym.make(a.task, cfg=env_cfg)
    raw = env.unwrapped
    gen = torch.Generator().manual_seed(a.seed)
    obs, _ = env.reset()
    rec = {}

    def put(k, v):
        rec.setdefault(k, []).append(v.detach().float().cpu().clone())

    for _ in range(a.steps):
        act = {ag: (0.3 * torch.randn((a.num_envs, raw.cfg.action_spaces[ag]), generator=gen)).to(raw.device)
               for ag in raw.cfg.possible_agents}
        obs, rew, term, trunc, _ = env.step(act)
        for ag in sorted(obs):
            put(f"obs/{ag}", obs[ag])
            put(f"rew/{ag}", rew[ag])
            put(f"term/{ag}", term[ag])
            put(f"trunc/{ag}", trunc[ag])
        st = raw.state()
        if st is not None:
            put("state", st)
    torch.save({k: torch.stack(v) for k, v in rec.items()}, a.out)
    print(f"[equivalence] wrote {a.out}: {len(rec)} tensors x {a.steps} steps")
    env.close()


if __name__ == "__main__":
    main()
    app.close()
