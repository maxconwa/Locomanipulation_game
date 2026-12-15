"""Offline fit of the world model on a dataset dir (wm/schema.py format), and its validation report.

Loss (SuperMimic eq. 1): k-step autoregressive windows seeded at the logged s_0 and rolled on the logged actions (and
xi, exo); the sum over the k steps of the state loss + per-term reward + termination BCE + obs (WorldModel.losses).
The trunk, the bool stage and the heads have separate Adam optimisers and separate grad-norm clips, and (detach_heads) the head losses
do not reach the trunk: a rare large reward term cannot starve the dynamics (the November pitfall).

Report (evaluate / write_report), on a validation split held out BY ENV:
  state groups  1-step (teacher forced, every step of the window) and k-step (open loop, s_k from s_0) error per group:
                nMSE = MSE / per-dim variance of the target delta (1-step delta resp. k-step delta, in the model's error
                space: wrapped angles, quaternion rotation vectors, bool flips), averaged over the group's non-constant
                dims, and raw RMSE. Constant-delta dims (e.g. a step counter: always +1) have no nMSE.
                With noise off, every group of a deterministic system should reach ~0 one-step nMSE: a group that does
                not points at MISSING STATE (the table is sorted worst first).
  reward terms  1-step and k-step nMSE (MSE / variance of the term) and raw RMSE
  done terms    BCE, accuracy, AUC, positive rate (1-step)
  obs groups    1-step and k-step nMSE and RMSE
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time

import torch

from .model import WorldModel
from .replay import Replay


@dataclasses.dataclass
class FitCfg:
    k: int = 8                       # window length (SuperMimic)
    lr: float = 2e-4                 # the trunk's (SuperMimic)
    lr_bools: float = 1e-3           # the bool stage's (sharp thresholds learn slowly at 2e-4)
    lr_heads: float = 1e-3           # the reward / done / obs heads'
    batch: int = 2048                # windows per gradient step
    batches_per_update: int = 10     # gradient steps per update (SuperMimic: 10 x 2048)
    updates: int = 300
    clip: float = 1.0                # grad-norm clip, applied separately to the trunk and the heads
    detach_heads: bool = True        # head losses do not reach the trunk
    weights: dict = dataclasses.field(default_factory=lambda: dict(state=1.0, reward=1.0, done=1.0, obs=1.0))
    hidden: tuple = (2048, 2048, 2048)
    bf16: bool = False
    compile: bool = False
    val_frac: float = 0.1
    norm_windows: int = 200_000      # transitions used to fit the normalisers
    eval_windows: int = 16_384
    eval_every: int = 50             # updates between validation losses in the log
    gpu_budget_gb: float = 4.0       # replay storage on the GPU only below this
    store_half: tuple = ()           # replay keys kept in bf16 (e.g. "o", "h_legs", ...) to halve their memory
    max_envs: int = 0                # > 0: load only the dataset's first max_envs envs (RAM)
    seed: int = 0


def window_loss(model: WorldModel, b: dict, k: int, detach_heads: bool, weights: dict):
    """The k-step autoregressive loss of a window batch: (total, {part: mean summed over steps})."""
    s_hat = b["s"][:, 0]
    is_bool = torch.zeros(s_hat.shape[-1], dtype=torch.bool, device=s_hat.device)
    is_bool[model.layout.bool] = True
    parts = {key: 0.0 for key in weights}
    for j in range(k):
        p = model(s_hat, b["a"][:, j], b["xi"][:, j], b["exo"][:, j], detach_heads=detach_heads)
        lj = model.losses(p, s_hat, b["s"][:, j + 1], b["r"][:, j], b["d"][:, j], b["o"][:, j], b["live"][:, j])
        for key in parts:
            parts[key] = parts[key] + lj[key].mean()
        # the bools feed the next step as hard values WITHOUT their straight-through gradient: otherwise the later
        # steps' continuous losses reach the bool stage through the surrogate gradient and swamp its BCE (measured:
        # bool-stage grad norm ~100, latch flips never sharpened)
        s_hat = torch.where(is_bool, p["s_next"].detach(), p["s_next"])
    total = sum(weights[key] * parts[key] for key in parts)
    return total, parts


def fit_normalisers(model: WorldModel, rb: Replay, n: int, gen: torch.Generator):
    """Fit the model's normalisers on n training transitions."""
    for i in range(0, n, 16384):
        b = rb.sample(min(16384, n - i), 1, "train", gen)
        model.update_normalisers({"s": b["s"], "a": b["a"][:, 0], "xi": b["xi"][:, 0], "exo": b["exo"][:, 0],
                                  "r": b["r"][:, 0], "o": b["o"][:, 0], "live": b["live"][:, 0]})


class _Acc:
    """Sums of x, x^2 and counts per column, for masked batch accumulation."""

    def __init__(self):
        self.s = self.s2 = self.n = 0.0

    def add(self, x, w=None):
        x = x.double()
        w = torch.ones(x.shape[:-1], device=x.device, dtype=x.dtype) if w is None else w.double()
        self.s = self.s + (w[..., None] * x).reshape(-1, x.shape[-1]).sum(0)
        self.s2 = self.s2 + (w[..., None] * x * x).reshape(-1, x.shape[-1]).sum(0)
        self.n = self.n + w.sum()

    @property
    def mse(self):
        return self.s2 / max(float(self.n), 1)

    @property
    def var(self):
        n = max(float(self.n), 1)
        return (self.s2 / n - (self.s / n) ** 2).clamp_min(0)


def _auc(logit, label):
    pos, neg = int(label.sum()), int((1 - label).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = torch.empty_like(logit)
    ranks[logit.argsort()] = torch.arange(1, len(logit) + 1, dtype=logit.dtype, device=logit.device)
    return float((ranks[label > 0.5].sum() - pos * (pos + 1) / 2) / (pos * neg))


@torch.no_grad()
def evaluate(model: WorldModel, rb: Replay, k: int, n_windows: int, split: str = "val", seed: int = 1) -> dict:
    """The validation report as a dict (see the module docstring)."""
    model.eval()
    L, sch = model.layout, model.schema
    gen = torch.Generator().manual_seed(seed)
    st = rb.starts(k, split)
    st = st[torch.randperm(len(st), generator=gen)[:n_windows]]
    e1, d1, ek, dk = _Acc(), _Acc(), _Acc(), _Acc()
    r1, rk, rv, o1, ok, ov = _Acc(), _Acc(), _Acc(), _Acc(), _Acc(), _Acc()
    logits, labels = [], []
    for i in range(0, len(st), 2048):
        b = rb.gather(st[i:i + 2048], k)
        s_hat = b["s"][:, 0]
        for j in range(k):
            s0, s1, live = b["s"][:, j], b["s"][:, j + 1], b["live"][:, j]
            tf = model(s0, b["a"][:, j], b["xi"][:, j], b["exo"][:, j], round_int=True)  # teacher forced
            e1.add(L.diff(s1, tf["s_next"]), live)
            d1.add(L.diff(s0, s1), live)
            r1.add(tf["r"] - b["r"][:, j])
            rv.add(b["r"][:, j])
            o1.add(tf["o"] - b["o"][:, j], live)
            ov.add(b["o"][:, j], live)
            logits.append(tf["done"])
            labels.append(b["d"][:, j][:, model.done_idx])
            ol = model(s_hat, b["a"][:, j], b["xi"][:, j], b["exo"][:, j], round_int=True)  # open loop
            s_hat = ol["s_next"]
        live_k = b["live"][:, k - 1]
        ek.add(L.diff(b["s"][:, k], s_hat), live_k)
        dk.add(L.diff(b["s"][:, 0], b["s"][:, k]), live_k)
        rk.add(ol["r"] - b["r"][:, k - 1])
        ok.add(ol["o"] - b["o"][:, k - 1], live_k)
    model.train()

    def nmse(mse, var, idx):
        keep = var[idx] > 1e-12
        return float((mse[idx][keep] / var[idx][keep]).mean()) if keep.any() else float("nan")

    groups = []
    for gi, g in enumerate(sch.state_groups):
        idx = (L.err_group == gi).nonzero().squeeze(1).to(e1.mse.device)
        row = dict(group=g.name, kind=g.kind, size=g.size, source=g.source,
                   nmse_1=nmse(e1.mse, d1.var, idx), rmse_1=float(e1.mse[idx].mean().sqrt()),
                   nmse_k=nmse(ek.mse, dk.var, idx), rmse_k=float(ek.mse[idx].mean().sqrt()),
                   delta_std_1=float(d1.var[idx].mean().sqrt()))
        if g.kind == "bool":
            row["flip_rate_1"], row["flip_rate_k"] = float(e1.mse[idx].mean()), float(ek.mse[idx].mean())
        groups.append(row)
    rewards = [dict(term=t, weight=sch.reward_weights.get(t), nmse_1=float(r1.mse[i] / rv.var[i].clamp_min(1e-12)),
                    rmse_1=float(r1.mse[i].sqrt()), nmse_k=float(rk.mse[i] / rv.var[i].clamp_min(1e-12)),
                    rmse_k=float(rk.mse[i].sqrt()), std=float(rv.var[i].sqrt()))
               for i, t in enumerate(sch.reward_terms)]
    lg, lb = torch.cat(logits).float(), torch.cat(labels).float()
    dones = []
    for i, name in enumerate(model.done_names):
        bce = float(torch.nn.functional.binary_cross_entropy_with_logits(lg[:, i], lb[:, i]))
        dones.append(dict(term=name, bce=bce, acc=float(((lg[:, i] > 0).float() == lb[:, i]).float().mean()),
                          auc=_auc(lg[:, i], lb[:, i]), pos_rate=float(lb[:, i].mean()),
                          n_pos=int(lb[:, i].sum())))
    obs = []
    for name, (start, size) in model.obs_slices:
        idx = torch.arange(start, start + size, device=o1.mse.device)
        obs.append(dict(group=name, size=size, nmse_1=nmse(o1.mse, ov.var, idx), rmse_1=float(o1.mse[idx].mean().sqrt()),
                        nmse_k=nmse(ok.mse, ov.var, idx), rmse_k=float(ok.mse[idx].mean().sqrt())))
    key = lambda r: -r["nmse_1"] if not math.isnan(r["nmse_1"]) else 0.0  # noqa: E731
    return dict(k=k, split=split, n_windows=len(st), state=sorted(groups, key=key), reward=sorted(rewards, key=key),
                done=dones, obs=obs)


def fit(data_dir: str, out_dir: str, cfg: FitCfg, device: str = "cuda", rb: Replay | None = None, log=print):
    """Fit a world model on data_dir; writes model.pt, log.json and the report (json, md, png) to out_dir.
    Returns (model, report)."""
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    rb = rb or Replay.load(data_dir, device, cfg.gpu_budget_gb, tuple(cfg.store_half), max_envs=cfg.max_envs)
    rb.split_envs(cfg.val_frac, cfg.seed)
    log(f"replay: {rb.size} steps x {rb.n_envs} envs, {rb.nbytes / 2**30:.2f} GB on {rb.storage}, "
        f"{len(rb.starts(cfg.k, 'train'))} train / {len(rb.starts(cfg.k, 'val'))} val windows")
    model = WorldModel(rb.schema, hidden=tuple(cfg.hidden), bf16=cfg.bf16).to(device)
    fit_normalisers(model, rb, cfg.norm_windows, gen)
    groups = model.param_groups()
    lrs = dict(trunk=cfg.lr, bools=cfg.lr_bools, heads=cfg.lr_heads)
    opts = {g: torch.optim.Adam(ps, lr=lrs[g]) for g, ps in groups.items()}
    loss_fn = torch.compile(window_loss, dynamic=False) if cfg.compile else window_loss
    hist, t0, n_win, t_w = [], time.time(), 0, None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for u in range(1, cfg.updates + 1):
        acc = {}
        for _ in range(cfg.batches_per_update):
            b = rb.sample(cfg.batch, cfg.k, "train", gen)
            total, parts = loss_fn(model, b, cfg.k, cfg.detach_heads, cfg.weights)
            for o in opts.values():
                o.zero_grad(set_to_none=True)
            total.backward()
            gn = {f"gn_{g}": torch.nn.utils.clip_grad_norm_(groups[g], cfg.clip) for g in groups}
            for o in opts.values():
                o.step()
            for key, v in {**parts, **gn}.items():
                acc[key] = acc.get(key, 0.0) + float(v) / cfg.batches_per_update
        if u == 2:  # throughput from the 3rd update on (after compile / warm-up)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t_w, n_win = time.time(), 0
        elif u > 2:
            n_win += cfg.batch * cfg.batches_per_update
        row = dict(update=u, time=time.time() - t0, **acc)
        if u % cfg.eval_every == 0 or u == cfg.updates:
            with torch.no_grad():
                vb = rb.sample(min(cfg.batch, 4096), cfg.k, "val", gen)
                _, vp = window_loss(model, vb, cfg.k, False, cfg.weights)
            row.update({f"val_{k}": float(v) for k, v in vp.items()})
            log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        hist.append(row)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    perf = dict(windows_per_s=n_win / max(time.time() - t_w, 1e-9) if t_w else float("nan"),
                peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0,
                train_s=time.time() - t0)
    model.save(os.path.join(out_dir, "model.pt"), extra=dict(cfg=dataclasses.asdict(cfg), data_dir=data_dir))
    report = evaluate(model, rb, cfg.k, cfg.eval_windows)
    report.update(perf=perf, cfg=dataclasses.asdict(cfg), data_dir=data_dir)
    with open(os.path.join(out_dir, "log.json"), "w") as f:
        json.dump(hist, f)
    write_report(report, hist, out_dir)
    log(f"perf: {perf}")
    return model, report


def _f(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3g}"


def write_report(report: dict, hist: list, out_dir: str):
    """report.json, report.md (tables, worst first) and report.png (bars of the nMSEs, the loss curves)."""
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    k = report["k"]
    md = [f"# World-model fit: {report.get('data_dir', '')}", "",
          f"Validation split ({report['split']}, held out by env), {report['n_windows']} windows of k = {k}. "
          f"nMSE = MSE / variance of the target delta (state) or of the target (reward, obs); 1-step teacher forced, "
          f"{k}-step open loop.", ""]
    if "perf" in report:
        p = report["perf"]
        md += [f"Fit: {p['windows_per_s']:.0f} windows/s, peak GPU {p['peak_gpu_gb']:.2f} GB, {p['train_s']:.0f} s.", ""]
    md += ["## State groups (the missing-state detector: with noise off every group should be ~0 at 1 step)", "",
           f"| group | kind | dims | nMSE 1-step | nMSE {k}-step | RMSE 1-step | RMSE {k}-step | delta std | source |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in report["state"]:
        md.append(f"| {r['group']} | {r['kind']} | {r['size']} | {_f(r['nmse_1'])} | {_f(r['nmse_k'])} | {_f(r['rmse_1'])} "
                  f"| {_f(r['rmse_k'])} | {_f(r['delta_std_1'])} | {r['source']} |")
    md += ["", "## Reward terms", "", f"| term | weight | nMSE 1-step | nMSE {k}-step | RMSE 1-step | RMSE {k}-step | std |",
           "|---|---|---|---|---|---|---|"]
    for r in report["reward"]:
        md.append(f"| {r['term']} | {_f(r['weight'])} | {_f(r['nmse_1'])} | {_f(r['nmse_k'])} | {_f(r['rmse_1'])} "
                  f"| {_f(r['rmse_k'])} | {_f(r['std'])} |")
    md += ["", "## Done terms (1-step)", "", "| term | BCE | accuracy | AUC | positive rate | positives |", "|---|---|---|---|---|---|"]
    for r in report["done"]:
        md.append(f"| {r['term']} | {_f(r['bce'])} | {r['acc']:.5f} | {_f(r['auc'])} | {_f(r['pos_rate'])} | {r['n_pos']} |")
    md += ["", "## Observation groups", "", f"| group | dims | nMSE 1-step | nMSE {k}-step | RMSE 1-step | RMSE {k}-step |",
           "|---|---|---|---|---|---|"]
    for r in report["obs"]:
        md.append(f"| {r['group']} | {r['size']} | {_f(r['nmse_1'])} | {_f(r['nmse_k'])} | {_f(r['rmse_1'])} | {_f(r['rmse_k'])} |")
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    _plot(report, hist, os.path.join(out_dir, "report.png"))


def _plot(report: dict, hist: list, path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c1, ck, ink, grid = "#257de0", "#f47230", "#666666", "#e6e6e6"
    panels = [("State groups", report["state"], "group"), ("Reward terms", report["reward"], "term"),
              ("Obs groups", report["obs"], "group")]
    n_rows = [len(p[1]) for p in panels]
    fig = plt.figure(figsize=(15, max(6, 0.28 * max(n_rows) + 2)))
    gs = fig.add_gridspec(2, 3, height_ratios=[3, 1])
    for col, (title, rows, key) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        names = [r[key] for r in rows][::-1]
        y = range(len(names))
        for off, field, color, label in ((0.2, "nmse_1", c1, "1-step"), (-0.2, "nmse_k", ck, f"{report['k']}-step")):
            pts = [(i + off, max(r[field], 1e-9)) for i, r in zip(y, rows[::-1]) if not math.isnan(r[field])]
            if pts:
                ax.barh(*zip(*pts), height=0.36, color=color, label=label)
        ax.set_xscale("log")
        for i, r in zip(y, rows[::-1]):  # no nMSE: the target delta is constant (e.g. a step counter)
            if math.isnan(r["nmse_1"]):
                ax.text(0.01, i, "constant delta: see RMSE", transform=ax.get_yaxis_transform(), va="center",
                        fontsize=7, color=ink)
        ax.set_yticks(list(y), names, fontsize=7, color=ink)
        ax.set_title(title + " (nMSE, worst on top)", fontsize=10)
        ax.grid(axis="x", color=grid)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if col == 0:
            ax.legend(fontsize=8, frameon=False)
    for col, part in enumerate(("state", "reward", "obs")):
        ax = fig.add_subplot(gs[1, col])
        ax.plot([h["update"] for h in hist], [h[part] for h in hist], color=c1, lw=1.5, label="train")
        v = [(h["update"], h[f"val_{part}"]) for h in hist if f"val_{part}" in h]
        if v:
            ax.plot(*zip(*v), color=ck, lw=1.5, marker="o", ms=4, label="val")
        ax.set_yscale("log")
        ax.set_title(f"{part} loss (sum over the window)", fontsize=9)
        ax.set_xlabel("update", fontsize=8, color=ink)
        ax.grid(color=grid)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if col == 0:
            ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
