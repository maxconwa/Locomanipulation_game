"""Add schema.meta["obs_noise"] (wm/obs_noise.py) to existing datasets' schema.json, from the task's env cfg.

    python scripts/wm/add_obs_noise_meta.py --headless /home/max/wm_data/phase1_noiseoff_v3 [<dir> ...] [--env k=v ...]

Builds a 2-env env of the task (the overrides given, e.g. smoothness_on_mean_action=[]), checks the observation
groups' sizes against each dataset's schema, and writes the meta into its schema.json (the old file kept as
schema.json.bak). Datasets collected after the change carry it already.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("datasets", nargs="+")
parser.add_argument("--task", default="LocoManip-Marl-Paper-v0")
parser.add_argument("--env", nargs="*", default=[], help="Env cfg overrides key=value.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402

from locomanipulation_game.wm.collect import make_env  # noqa: E402
from locomanipulation_game.wm.obs_noise import obs_noise_meta  # noqa: E402
from locomanipulation_game.wm.schema import Schema  # noqa: E402


def main():
    env = make_env(args_cli.task, overrides=args_cli.env, num_envs=2, seed=0, noise_off=True,
                   cache_dir="/home/max/wm_data/cache")
    dims = {g: env.observation_manager.group_obs_dim[g][0] for g in env.observation_manager.group_obs_dim}
    for d in args_cli.datasets:
        path = os.path.join(d, "schema.json")
        schema = Schema.from_json(open(path).read())
        sizes = {g: size for g, (_, size) in schema.obs_groups.items()}
        if any(dims.get(g) != size for g, size in sizes.items()):
            print(f"[WM] {d}: obs groups {sizes} are not the env's {dims}: skipped")
            continue
        schema.meta["obs_noise"] = obs_noise_meta(env, schema)
        if not os.path.exists(path + ".bak"):
            shutil.copy(path, path + ".bak")
        with open(path, "w") as f:
            f.write(schema.to_json())
        n = sum(1 for t in schema.meta["obs_noise"]["terms"] if t["noise"])
        print(f"[WM] {d}: obs_noise meta written ({len(schema.meta['obs_noise']['terms'])} terms, {n} with noise)")
    print(json.dumps(schema.meta["obs_noise"]["terms"][:3], indent=1))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
