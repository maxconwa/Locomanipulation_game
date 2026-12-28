"""Write (or --check) the Isaac task's resolved config as this package reads it, with config.OLDER's values. Needs Isaac Lab (env_isaaclab):

    python source/locomanipulation_mjx/scripts/dump_config.py [--check] [--hz 100]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import importlib.util
if importlib.util.find_spec("isaaclab_newton"):
    raise SystemExit("not ported to Isaac Lab 3.x yet: run it under 2.3 (env_isaaclab)")
from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--hz", type=int, default=100)
ap.add_argument("--check", action="store_true", help="compare with the file instead of writing it")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "source/locomanipulation_game"), str(REPO / "source/locomanipulation_mjx")]
import locomanipulation_game  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from locomanipulation_mjx import config, sources  # noqa: E402

assert Path(locomanipulation_game.__file__).is_relative_to(REPO), locomanipulation_game.__file__
TASK = "LocoManip-Marl-Paper-v0"


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, str):
        return x.replace(str(REPO), "<repo>")
    if x is None or isinstance(x, (bool, int, float)):
        return x
    if isinstance(x, slice):
        return [x.start, x.stop, x.step]
    return str(x).replace(str(REPO), "<repo>")


code = 0
try:
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.sim.dt, cfg.decimation = 1.0 / args.hz, args.hz // 100
    for name, value in config.OLDER.items():  # where the port is behind main
        if not hasattr(cfg, name):
            raise AttributeError(f"main's config has no {name}: config.OLDER is out of date")
        setattr(cfg, name, value)
    cfg.sync_derived()
    data = plain(cfg.to_dict())
    for key in ("viewer", "xr", "ui_window_class_type", "log_dir"):
        data.pop(key, None)
    data["agent"] = plain(load_cfg_from_registry(TASK, "skrl_mappo_cfg_entry_point"))
    data["sources"] = sources.hashes()
    path = config.DATA / f"paper_v0_{args.hz}hz.json"
    if args.check:
        diff = config.differences(json.loads(path.read_text()), json.loads(json.dumps(data)))
        print(f"[CHECK] {len(diff)} differences from main's config", *diff[:60], sep="\n  ")
        code = int(bool(diff))
    else:
        path.write_text(json.dumps(data, indent=1) + "\n")
        print(f"[DUMP] {path}")
except Exception:
    import traceback
    traceback.print_exc()
    code = 2
sys.stdout.flush()
os._exit(code)  # the app's own shutdown would replace the exit code
