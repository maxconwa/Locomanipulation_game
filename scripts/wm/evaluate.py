"""Re-evaluate a saved world model with the current evaluation code (e.g. after a report change, or to apply the exo
overwrites to an older model), on its own validation envs:

    python scripts/wm/evaluate.py logs/wm/<fit> [data_dir] [--out <dir>] [--no-exo_overwrite]

Writes report.json / report.md / report.png into --out (default <fit>/reeval).
"""

import argparse
import json
import os

import _nosim  # noqa: F401

from locomanipulation_game.wm.fit import FitCfg, evaluate, load_floor, write_report
from locomanipulation_game.wm.model import WorldModel
from locomanipulation_game.wm.replay import FIT_KEYS, Replay

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("fit_dir")
p.add_argument("data_dir", nargs="?")
p.add_argument("--out")
p.add_argument("--windows", type=int, default=16384)
p.add_argument("--exo_overwrite", action=argparse.BooleanOptionalAction, default=True)
p.add_argument("--floor", default=FitCfg.floor)
p.add_argument("--device", default="cuda")
a = p.parse_args()
old = json.load(open(os.path.join(a.fit_dir, "report.json")))
cfg = old["cfg"]
data = a.data_dir or old["data_dir"]
model = WorldModel.load(os.path.join(a.fit_dir, "model.pt"), a.device)
if not a.exo_overwrite:
    model.n_ow = 0
env_ids, val_ids = Replay.choose_envs(Replay.n_envs_of(data), cfg.get("max_envs", 0), cfg.get("val_frac", 0.1),
                                      cfg.get("seed", 0))
rb = Replay.load(data, a.device, 2.0, ("o",), env_ids=val_ids, keys=FIT_KEYS)  # the val envs only
rb.split_envs(val_ids=val_ids)
report = evaluate(model, rb, cfg.get("k", 8), a.windows)
old_rows = {r["group"]: r for r in old["state"]}
for r in report["state"]:  # keep the fit's train column and the old val number beside the new ones
    o = old_rows.get(r["group"], {})
    r["train_nmse_1"], r["train_flip_recall"], r["train_exact_1"] = (o.get("train_nmse_1", float("nan")),
                                                                    o.get("train_flip_recall", float("nan")),
                                                                    o.get("train_exact_1", float("nan")))
    r["old_nmse_1"] = o.get("nmse_1", float("nan"))
report.update(data_dir=data, cfg=cfg, reeval_of=a.fit_dir, exo_overwrite=a.exo_overwrite and model.n_ow > 0)
out = a.out or os.path.join(a.fit_dir, "reeval")
os.makedirs(out, exist_ok=True)
hist = json.load(open(os.path.join(a.fit_dir, "log.json")))
write_report(report, hist, out, load_floor(a.floor))
print(f"{out}/report.md (exo overwrite {'on' if report['exo_overwrite'] else 'off'}, {model.n_ow} maps)")
