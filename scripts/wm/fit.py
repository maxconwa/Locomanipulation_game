"""Offline world-model fit on a collected dataset dir (schema.json + chunk_<i>.pt), with the per-group / per-term
validation report (report.md / .json / .png in the output dir). No Isaac needed.

    python scripts/wm/fit.py /home/max/wm_data/phase1_noiseoff --out logs/wm/fit_phase1 [--updates 300] [--compile]
    python scripts/wm/fit.py --synthetic /tmp/wm_syn --out logs/wm/fit_syn      # writes a synthetic dataset first
"""

import argparse
import dataclasses
import os

import _nosim  # noqa: F401  (import locomanipulation_game.wm without the Isaac tasks)

from locomanipulation_game.wm.fit import FitCfg, fit

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("data_dir", nargs="?")
p.add_argument("--out", required=True)
p.add_argument("--synthetic", help="generate a synthetic dataset in this dir and fit on it")
p.add_argument("--device", default="cuda")
for f in dataclasses.fields(FitCfg):
    if f.type in ("int", "float", "str"):
        p.add_argument("--" + f.name, type=eval(f.type), default=f.default)
    elif f.type == "bool":
        p.add_argument("--" + f.name, action=argparse.BooleanOptionalAction, default=f.default)
p.add_argument("--hidden", type=int, nargs="+", default=list(FitCfg.hidden))
p.add_argument("--store_half", nargs="*", default=[], help="replay keys kept in bf16, e.g. o h_legs c_legs h_arms c_arms")
p.add_argument("--datasets", nargs="*", default=[], metavar="PATH:SHARE[:MAX_ENVS]",
               help="several datasets in one fit (the first one's layout is the model's; data_dir unused)")
p.add_argument("--model", nargs="*", default=[], metavar="KEY=VALUE",
               help="WorldModel switches, e.g. drop_const=True in_clip=5 xi_noise=0.1 bool_loss=flip (WorldModel.DEFAULTS)")
a = p.parse_args()
if a.synthetic:
    from locomanipulation_game.wm.synthetic import generate

    if not os.path.exists(os.path.join(a.synthetic, "schema.json")):
        generate(a.synthetic)
    a.data_dir = a.synthetic
import ast


def _parse_val(v: str):
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


a.model = {kv.split("=", 1)[0]: _parse_val(kv.split("=", 1)[1]) for kv in a.model}
a.datasets = tuple(a.datasets)
if a.datasets and not a.data_dir:
    a.data_dir = a.datasets[0].split(":")[0]
cfg = FitCfg(**{f.name: getattr(a, f.name) for f in dataclasses.fields(FitCfg) if hasattr(a, f.name)})
fit(a.data_dir, a.out, cfg, a.device, log=lambda *x: print(*x, flush=True))
print(f"report: {os.path.join(a.out, 'report.md')}")
