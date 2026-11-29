"""Earliest divergence of every TensorBoard scalar from the baseline (RewardShare200k_s42).

usage: python tools/diverge.py [--bin 1000] [--persist 3] [--z 4] [--csv out.csv] [--table 10000,20000,...] [substr ...]

Each run's scalars are averaged in bins of --bin env steps. The baseline's noise per tag is the robust std (1.4826 x
MAD) of its bin-to-bin differences up to 60k, divided by sqrt(2). A paper run diverges at the first bin from which
|run - baseline| > --z x noise for --persist consecutive bins. Steps are env steps per env (45000 = "45k").
Needs tensorboard."""
import argparse, glob, math, os, csv
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs")
SHORT = {"RewardShare200k_s42": "RS", "Paperv1_s42": "v1", "Paperv1_s43": "v1s43", "Paperv2_s42": "v2",
         "Paperv3_s42": "v3"}


def load(bin_size):
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        k = next(v for s, v in SHORT.items() if d.endswith(s))
        ea = EventAccumulator(glob.glob(os.path.join(d, "events.out*"))[0], size_guidance={"scalars": 0})
        ea.Reload()
        tags = {}
        for t in ea.Tags()["scalars"]:
            ev = ea.Scalars(t)
            st = np.array([e.step for e in ev]); va = np.array([e.value for e in ev], dtype=float)
            b = st // bin_size
            ub = np.unique(b)
            tags[t] = {int(u) * bin_size: float(np.nanmean(va[b == u])) for u in ub}
        runs[k] = tags
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=int, default=1000)
    ap.add_argument("--persist", type=int, default=3)
    ap.add_argument("--z", type=float, default=4.0)
    ap.add_argument("--csv", default="")
    ap.add_argument("--table", default="")
    ap.add_argument("pats", nargs="*")
    a = ap.parse_args()
    runs = load(a.bin)
    base = runs["RS"]
    others = [k for k in runs if k != "RS"]
    rows = []
    for t in sorted(base):
        if a.pats and not any(p in t for p in a.pats):
            continue
        bs = base[t]
        steps = sorted(s for s in bs if s <= 60000)
        v = np.array([bs[s] for s in steps])
        d = np.diff(v)
        d = d[np.isfinite(d)]
        noise = 1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2) if len(d) > 5 else float("nan")
        if not noise or not np.isfinite(noise):
            noise = max(1e-9, 0.05 * float(np.nanmean(np.abs(v)) if len(v) else 1.0))
        row = {"tag": t, "noise": noise}
        for k in others:
            rs = runs[k].get(t)
            first = None
            if rs:
                common = sorted(s for s in rs if s in bs)
                flags = [abs(rs[s] - bs[s]) > a.z * noise for s in common]
                for i in range(len(flags) - a.persist + 1):
                    if all(flags[i:i + a.persist]):
                        first = common[i]
                        break
            row[k] = first
        rows.append(row)
    rows.sort(key=lambda r: min([r[k] for k in others if r[k] is not None] or [10 ** 9]))
    print(f"{'tag':55s} {'noise':>9s} " + " ".join(f"{k:>7s}" for k in others))
    for r in rows:
        print(f"{r['tag'][-55:]:55s} {r['noise']:9.3g} " +
              " ".join(f"{(str(r[k] // 1000) + 'k') if r[k] is not None else '-':>7s}" for k in others))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["tag", "noise"] + others)
            w.writeheader(); w.writerows(rows)
    if a.table:
        steps = [int(s) for s in a.table.split(",")]
        for r in rows:
            t = r["tag"]
            print(f"\n{t}")
            for k in runs:
                vals = []
                for s in steps:
                    near = [runs[k].get(t, {}).get(s + o * a.bin) for o in (-1, 0)]
                    near = [x for x in near if x is not None]
                    vals.append(f"{np.mean(near):9.3f}" if near else f"{'-':>9s}")
                print(f"  {k:6s} " + " ".join(vals))


if __name__ == "__main__":
    main()
