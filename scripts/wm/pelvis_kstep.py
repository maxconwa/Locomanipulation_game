"""The k-step open-loop error of the pelvis height and tilt on a dataset's held-out windows (the fit's own metric for
what the fall diagnostic sees in closed loop): nMSE = MSE / variance of the k-step change, and the RMS error.

    python scripts/wm/pelvis_kstep.py --wm <model.pt> --data /home/max/wm_data/phase1_policy_v2b [--k 8]
"""

import argparse
import json

import _nosim  # noqa: F401
import torch

from locomanipulation_game.wm.fit import _ramp, _sched, batch_ramp, batch_sched
from locomanipulation_game.wm.imagine import _roll_pitch
from locomanipulation_game.wm.model import WorldModel
from locomanipulation_game.wm.remap import remap_batch, remap_index
from locomanipulation_game.wm.replay import FIT_KEYS, Replay

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--wm", required=True)
p.add_argument("--data", required=True)
p.add_argument("--k", type=int, default=8)
p.add_argument("--windows", type=int, default=4096)
p.add_argument("--max_envs", type=int, default=256)
a = p.parse_args()
wm = WorldModel.load(a.wm, "cuda").eval()
env_ids, val_ids = Replay.choose_envs(Replay.n_envs_of(a.data), a.max_envs, 0.1, 0, of_subset=True)
rb = Replay.load(a.data, "cuda", 0.0, ("o",), env_ids=env_ids, keys=FIT_KEYS)
rb.split_envs(val_ids=val_ids)
idx = remap_index(wm.schema, rb.schema)
b = remap_batch(rb.sample(a.windows, a.k, "val", torch.Generator().manual_seed(0)), idx)
br, bs = batch_ramp(wm, b), batch_sched(wm, b)
s = b["s"][:, 0]
with torch.no_grad():
    for j in range(a.k):
        s = wm(s, b["a"][:, j], b["xi"][:, j], b["exo"][:, j], b["a_mean"][:, j] if "a_mean" in b else None,
               ramp=_ramp(br, j), sched=_sched(bs, j))["s_next"]
live = b["live"].prod(1) > 0
s0, sk = b["s"][:, 0][live], b["s"][:, a.k][live]
s = s[live]
tilt = lambda x: torch.stack(_roll_pitch(x[:, 3:7]), -1).norm(dim=-1)  # noqa: E731
out = {}
for name, f in (("height", lambda x: x[:, 2]), ("tilt", tilt)):
    err, delta = f(s) - f(sk), f(sk) - f(s0)
    out[name] = {"nmse": float((err ** 2).mean() / delta.var()), "rmse": float(err.pow(2).mean().sqrt()),
                 "delta_std": float(delta.std())}
print(json.dumps({"k": a.k, "windows": int(live.sum()), **out}))
