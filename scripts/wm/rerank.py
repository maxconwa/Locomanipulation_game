"""Rank saved world models (snapshots, model_best.pt, the state dict of a ckpt.pt) by the guarded checkpoint metric
(fit.guarded_metric: per dataset the pooled continuous 1-step nMSE, share-weighted), on the fit's datasets' own val
envs (only those are loaded):

    python scripts/wm/rerank.py logs/wm/<fit> [model.pt ...] [--windows 4096] [--device cpu] [--out rank.json]

The fit's datasets, val_frac, seed and k come from <fit>/model_best.pt (the FitCfg saved with it).
With no model paths: <fit>/model_best.pt and <fit>/ckpt.pt.
"""

import argparse
import json
import os

import _nosim  # noqa: F401
import torch

from locomanipulation_game.wm.fit import METRIC, guarded_metric
from locomanipulation_game.wm.model import WorldModel
from locomanipulation_game.wm.replay import FIT_KEYS, MultiReplay

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("fit_dir")
p.add_argument("models", nargs="*")
p.add_argument("--windows", type=int, default=4096)
p.add_argument("--device", default="cpu")
p.add_argument("--threads", type=int, default=4)
p.add_argument("--out")
a = p.parse_args()
torch.set_num_threads(a.threads)
best_path = os.path.join(a.fit_dir, "model_best.pt")
cfg = torch.load(best_path, map_location="cpu", weights_only=False)["extra"]["cfg"]  # the fit's FitCfg
specs = []
for spec in cfg["datasets"]:
    parts = spec.split(":")
    specs.append((parts[0], float(parts[1]) if len(parts) > 1 else 1.0, int(parts[2]) if len(parts) > 2 else 0))
rb = MultiReplay(specs, a.device, 0.0, tuple(cfg.get("store_half", ())), FIT_KEYS, cfg.get("val_frac", 0.1),
                 cfg.get("seed", 0), val_only=True)
models = a.models or [best_path, os.path.join(a.fit_dir, "ckpt.pt")]
rows = []
for path in models:
    if os.path.basename(path).startswith("ckpt"):  # a resumable checkpoint: its model state on the best's skeleton
        model = WorldModel.load(best_path, a.device)
        ck = torch.load(path, map_location=a.device, weights_only=False)
        model.load_state_dict(ck["model"])
        upd = ck["update"]
    else:
        model = WorldModel.load(path, a.device)
        upd = torch.load(path, map_location="cpu", weights_only=False).get("extra", {}).get("update")
    with torch.no_grad():
        gm = guarded_metric(model, rb, cfg.get("k", 8), a.windows)
    rows.append(dict(model=path, update=upd, value=gm["value"], per_dataset=gm["per_dataset"]))
    per = ", ".join(f"{n} {d['cont_nmse_1_pooled']:.4g} (per-dim {d['cont_nmse_1_mean']:.4g})"
                    for n, d in gm["per_dataset"].items())
    print(f"{path} (update {upd}): {METRIC} {gm['value']:.4g}; {per}", flush=True)
rows.sort(key=lambda r: r["value"])
print("best:", rows[0]["model"])
if a.out:
    json.dump(dict(metric=METRIC, ranking=rows), open(a.out, "w"), indent=1)
