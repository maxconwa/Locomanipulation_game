"""The PhysX floor in the fit report's units: nMSE of the round trip's pair differences (scripts/wm/test_roundtrip.py
--dump) over the dataset's variances, as wm/fit.py computes them. No Isaac.

    python scripts/wm/floor_nmse.py --pairs <roundtrip dir>/pairs.pt --data /home/max/wm_data/phase1_noiseoff_v2 \
        --out <roundtrip dir>/floor_nmse.json [--chunks 6]

Per state group: mean over the group's dims (those with variance > 1e-12) of MSE(pair difference, in the model's error
space: wm/model.Layout.diff) / variance of the target's one-step (k-step) delta over the dataset's live windows. Per
reward term: MSE / variance of the term (nan where the term has no variance: std < max(1% of |weight|, 1e-6), as fit.py).
Per obs group: mean over dims of MSE / variance of the obs. Modes: floor_x (two foreign envs given the same whole state:
PhysX across envs, the floor a world model of this data can reach), baseline (the same env rewound: PhysX's own
warm-start floor), copy (the spec's s and xi written into another env). Each also as <mode>_<k>_trim1: the same
without the worst 1% of the pairs (the floor's bulk; a few contact-heavy pairs make the plain mean heavy-tailed).
"""

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                                "locomanipulation_game"))
from wm.model import Layout  # noqa: E402
from wm.schema import Schema  # noqa: E402


class Acc:
    def __init__(self):
        self.s = self.s2 = 0.0
        self.n = 0.0

    def add(self, x, w=None):
        x = x.double().reshape(-1, x.shape[-1])
        w = torch.ones(len(x), dtype=x.dtype) if w is None else w.double().reshape(-1)
        self.s = self.s + (w[:, None] * x).sum(0)
        self.s2 = self.s2 + (w[:, None] * x * x).sum(0)
        self.n += float(w.sum())

    @property
    def var(self):
        n = max(self.n, 1.0)
        return (self.s2 / n - (self.s / n) ** 2).clamp_min(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--data", default="/home/max/wm_data/phase1_noiseoff_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=6, help="Dataset chunks the variances are taken over (spread).")
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    schema = Schema.from_json(open(os.path.join(a.data, "schema.json")).read())
    L = Layout(schema)
    k = a.k
    # -- the dataset's variances (fit.py: 1-step delta over live steps, k-step delta s_0 -> s_k over live windows,
    # rewards over every step, obs over live steps)
    files = sorted(f for f in os.listdir(a.data) if f.startswith("chunk_"))
    pick = [files[int(i * (len(files) - 1) / max(a.chunks - 1, 1))] for i in range(min(a.chunks, len(files)))]
    d1, dk, rv, ov = Acc(), Acc(), Acc(), Acc()
    for f in pick:
        c = torch.load(os.path.join(a.data, f))
        s, r, o, reset = c["s"].double(), c["r"], c["o"], c["reset"]
        live = (~reset).float()  # step t's s_{t+1} is the same episode's
        d1.add(L.diff(s[:-1], s[1:]), live[:-1])
        alive = torch.ones_like(live[: len(s) - k])
        for j in range(k):
            alive = alive * live[j: len(s) - k + j]
        dk.add(L.diff(s[:-k], s[k:]), alive)
        rv.add(r)
        ov.add(o, live)
    pairs = torch.load(a.pairs)
    names = [g.name for g in schema.state_groups]

    def state_nmse(err_mse, var, gi):
        idx = (L.err_group == gi).nonzero().squeeze(1)
        keep = var[idx] > 1e-12
        return float((err_mse[idx][keep] / var[idx][keep]).mean()) if keep.any() else float("nan")

    def trimmed(sq, var, idx, frac=0.01):
        """The nMSE without the worst frac of the pairs (per pair: mean over dims of err^2 / var): the floor's bulk,
        without the heavy tail a few contact-heavy pairs give."""
        keep = var[idx] > 1e-12
        if not keep.any():
            return float("nan")
        per_pair = (sq[:, idx][:, keep] / var[idx][keep]).mean(1)
        n = max(1, int(round(len(per_pair) * (1 - frac))))
        return float(per_pair.sort().values[:n].mean())

    out = {"meta": {"pairs": a.pairs, "data": a.data, "chunks": pick, "k": k,
                    "note": "floor_x: two foreign envs given the same whole state (PhysX across envs); baseline: the "
                            "same env rewound; copy: the spec's s and xi written into another env. Pairs exclude "
                            "gantry-supported envs and windows with a reset or a command draw; the round trip ran "
                            "with the arms' pose-error integral off (a state write leaves PhysX's Jacobian stale). "
                            "_trim1: without the worst 1% of the pairs. The plain means are heavy-tailed: a split-half "
                            "check agrees within ~2x for most groups, but single contact-heavy pairs dominate some "
                            "entries (e.g. baseline_8 physics/joint_vel, legs/feet_contact_forces floor_x_1)."},
           "state": {n: {} for n in names}, "reward": {t: {} for t in schema.reward_terms},
           "obs": {g: {} for g in schema.obs_groups}}
    for key, p in pairs.items():
        mode, step = key.split("@")
        step = int(step)
        if step not in (1, k):
            continue
        tag = f"{mode}_{step}"
        n = len(p["s_a"])
        out["meta"][f"n_{tag}"] = n
        if n == 0:
            continue
        if p["s_a"].shape[1] != schema.state_dim or p["o_a"].shape[1] != schema.obs_dim:
            raise ValueError(f"{key}: the pairs' layout is not the dataset's (s {p['s_a'].shape[1]} vs "
                             f"{schema.state_dim}, o {p['o_a'].shape[1]} vs {schema.obs_dim})")
        err = L.diff(p["s_a"].double(), p["s_b"].double())
        mse = (err ** 2).mean(0)
        var = d1.var if step == 1 else dk.var
        sq = err ** 2
        for gi, name in enumerate(names):
            out["state"][name][tag] = state_nmse(mse, var, gi)
            out["state"][name][tag + "_trim1"] = trimmed(sq, var, (L.err_group == gi).nonzero().squeeze(1))
        rsq = (p["r_a"].double() - p["r_b"].double()) ** 2
        rmse = rsq.mean(0)
        for i, t in enumerate(schema.reward_terms):
            w = abs(schema.reward_weights.get(t) or 0.0)
            flat = float(rv.var[i].sqrt()) < max(0.01 * w, 1e-6)
            out["reward"][t][tag] = float("nan") if flat else float(rmse[i] / rv.var[i])
            out["reward"][t][tag + "_trim1"] = float("nan") if flat else trimmed(rsq, rv.var, torch.tensor([i]))
        osq = (p["o_a"].double() - p["o_b"].double()) ** 2
        omse = osq.mean(0)
        for g, (start, size) in schema.obs_groups.items():
            v = ov.var[start:start + size]
            keep = v > 1e-12
            out["obs"][g][tag] = float((omse[start:start + size][keep] / v[keep]).mean()) if keep.any() else float("nan")
            out["obs"][g][tag + "_trim1"] = trimmed(osq, ov.var, torch.arange(start, start + size))
    for sec in ("state", "reward", "obs"):  # json: nan -> None
        for row in out[sec].values():
            for kk, vv in row.items():
                if isinstance(vv, float) and math.isnan(vv):
                    row[kk] = None
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}: " + ", ".join(f"{kk} {vv}" for kk, vv in out["meta"].items() if kk.startswith("n_")))
    cols = [c for c in ("floor_x_1", "floor_x_8", "baseline_1", "baseline_8", "copy_1", "copy_8")
            if f"n_{c}" in out["meta"]]
    fmt = lambda v: f"{v:9.2e}" if v is not None else f"{'n/a':>9s}"  # noqa: E731
    print(f"{'state group':66s} " + " ".join(f"{c:>9s}" for c in cols))
    for name, row in out["state"].items():
        print(f"{name[-66:]:66s} " + " ".join(fmt(row.get(c)) for c in cols))
    for sec in ("reward", "obs"):
        print(f"--- {sec}")
        for name, row in out[sec].items():
            print(f"{name[-66:]:66s} " + " ".join(fmt(row.get(c)) for c in cols))


if __name__ == "__main__":
    main()
