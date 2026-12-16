"""The SuperMimic loop (wm/loop.py): improve in imagination / check in Isaac / collect / refit, as separate processes.

    python scripts/wm/supermimic_loop.py --out logs/wm/loop_v2f_1 --wm <model.pt> \
        --init /home/max/wm_data/ckpts/paperv2f_57600/checkpoints/agent_57600.pt \
        --run_dir /home/max/wm_data/ckpts/paperv2f_57600 --state_file /home/max/wm_data/ckpts/paperv2f_57600/state_57600.pt \
        --goal_pool /home/max/wm_data/ckpts/paperv2f_57600/arm_goal_pool.pt --base_data <v2f data>:1:2048 \
        [--rounds 5 --policy_updates 400 --check_every 100 --refit_updates 1000 --anchor_weight 0.1 --lr 5e-5] [--dry_run]

Rerunning with the same --out continues from loop_state.json (the cfg is the one saved at the first run unless
--override_cfg). --dry_run prints the first round's command lines and exits.
"""

import argparse
import dataclasses
import json
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(__file__))
import _nosim  # noqa: F401,E402

from locomanipulation_game.wm.loop import Loop, LoopCfg  # noqa: E402

p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
for f in dataclasses.fields(LoopCfg):
    if f.type in ("int", "float", "str"):
        p.add_argument("--" + f.name, type=eval(f.type), default=f.default)
    elif f.type == "bool":
        p.add_argument("--" + f.name, action=argparse.BooleanOptionalAction, default=f.default)
    elif f.type == "tuple":
        p.add_argument("--" + f.name, nargs="*", default=list(f.default),
                       help="a list; pass extra flags quoted with a leading space, e.g. --check_args ' --noise_off'")
p.add_argument("--dry_run", action="store_true")
p.add_argument("--override_cfg", action="store_true", help="on a rerun: use these arguments, not the saved cfg")
a = p.parse_args()
kw = {f.name: getattr(a, f.name) for f in dataclasses.fields(LoopCfg)}
for f in dataclasses.fields(LoopCfg):
    if f.type == "tuple":
        kw[f.name] = tuple(x.strip() for x in kw[f.name])
if not a.out:
    p.error("--out is required")
kw["out"] = a.out = os.path.abspath(a.out)  # (the Isaac steps run from the worktree)
cfg_path = os.path.join(a.out, "loop_cfg.json")
if os.path.exists(cfg_path) and not a.override_cfg and not a.dry_run:
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in json.load(open(cfg_path)).items()}
cfg = LoopCfg(**kw)
for need in ("wm", "init"):
    if not getattr(cfg, need):
        p.error(f"--{need} is required")
if a.dry_run:
    loop = Loop.__new__(Loop)
    loop.cfg, loop.policy_dir = cfg, os.path.join(cfg.out, "policy")
    loop.st = {"wm": cfg.wm, "rounds_data": [], "round": 0}
    print("# base check\n" + shlex.join(loop.cmd_collect(cfg.init, os.path.join(cfg.out, "checks", "base"),
                                                        cfg.check_envs, cfg.check_steps, cfg.check_seed,
                                                        cfg.check_args, deterministic=True)))
    print(f"# improve, {cfg.policy_updates // cfg.check_every} segments of\n" + shlex.join(loop.cmd_policy(cfg.check_every)))
    print("# collect\n" + shlex.join(loop.cmd_collect("<latest checkpoint>", os.path.join(cfg.out, "round_0", "data"),
                                                     cfg.collect_envs, cfg.collect_steps, 1000, cfg.collect_args)))
    loop.st["rounds_data"] = [os.path.join(cfg.out, "round_0", "data")]
    print("# refit\n" + shlex.join(loop.cmd_refit(os.path.join(cfg.out, "round_0", "wm"))))
    sys.exit(0)
os.makedirs(cfg.out, exist_ok=True)
json.dump(dataclasses.asdict(cfg), open(cfg_path, "w"), indent=1)
Loop(cfg, log=lambda s: print(s, flush=True)).run()
