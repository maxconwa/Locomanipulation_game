"""Offline fit of the world model on a dataset dir (wm/schema.py format), and its validation report.

Loss (SuperMimic eq. 1): k-step autoregressive windows seeded at the logged s_0 and rolled on the logged actions (and
xi, exo); the sum over the k steps of the state loss + per-term reward + termination BCE + obs (WorldModel.losses).
The trunk, the bool stage and the heads have separate Adam optimisers and separate grad-norm clips, and (detach_heads) the head losses
do not reach the trunk: a rare large reward term cannot starve the dynamics (the November pitfall).
Long fits: lr_schedule="cosine" with warmup; ckpt_every saves a resumable ckpt.pt (model, optimisers, sampler, history)
and evaluates the checkpoint metric (guarded_metric: per dataset, the mean over continuous groups of the POOLED group
1-step nMSE, then share-weighted; a near-static dim cannot dominate it as it did the per-dim mean), keeping the best in
model_best.pt (the report's model); patience stops early; resume=True continues from ckpt.pt.

Report (evaluate / write_report), on a validation split held out BY ENV (a fixed 10% of ALL the dataset's envs, so
runs on different env subsets compare on the same envs), with the train split's 1-step numbers beside it:
  continuous state groups (float, quat, angle)  1-step (teacher forced, every step of the window) and k-step (open loop,
                s_k from s_0) nMSE = MSE / per-dim variance of the target delta (1-step resp. k-step delta, in the
                model's error space: wrapped angles, quaternion rotation vectors), averaged over the group's
                non-constant dims, and raw RMSE. With noise off every group of a deterministic system should reach ~0
                one-step nMSE: val high with train ~0 is overfitting across envs, both high points at MISSING STATE.
  int counters  exact-match rate after rounding, RMSE
  bools         AUC, precision / recall of 1, flip recall (true flips predicted) and flip precision, error rate
  reward terms  1-step and k-step nMSE (MSE / variance of the term; n/a where the split has none) and raw RMSE
  done terms    BCE, accuracy, AUC, precision, recall, positive rate (1-step)
  obs groups    1-step and k-step nMSE and RMSE
  loss          the window loss parts on fixed train and val batches; a summary (pooled and per-dim mean / median continuous nMSE, per dataset; mean
                flip recall, mean int exact match) for comparing settings
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from .model import WorldModel
from .replay import FIT_KEYS, Replay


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
    weights: dict = dataclasses.field(default_factory=lambda: dict(state=1.0, reward=1.0, done=1.0, obs=1.0, golem=1.0))
    hidden: tuple = (2048, 2048, 2048)
    bf16: bool = False
    compile: bool = False
    val_frac: float = 0.1
    norm_windows: int = 200_000      # transitions used to fit the normalisers
    eval_windows: int = 16_384
    eval_every: int = 50             # updates between validation losses in the log
    gpu_budget_gb: float = 4.0       # replay storage on the GPU only below this
    store_half: tuple = ()           # replay keys kept in bf16 (e.g. "o", "h_legs", ...) to halve their memory
    floor: str = "/home/max/wm_data/roundtrip_v5/floor_nmse.json"  # the PhysX round-trip floor for the report, if present
    max_envs: int = 0                # > 0: load only max_envs envs (the fixed val envs + the first training envs)
    lr_schedule: str = "const"       # "const" | "cosine": linear warm-up over warmup updates, then cosine to lr_final x lr
    warmup: int = 0
    lr_final: float = 0.03           # (SuperMimic decays to 0.03x)
    ckpt_every: int = 0              # > 0: every ckpt_every updates save ckpt.pt (resumable) and evaluate the val
    #                                  continuous 1-step nMSE (ckpt_windows windows); the best goes to model_best.pt
    ckpt_windows: int = 4096
    patience: int = 0                # > 0: stop after this many checkpoints without a 1% gain (the report uses the best)
    resume: bool = False             # continue from <out_dir>/ckpt.pt if it exists
    huber: float = 0.0               # > 0: Huber state / obs loss with this threshold (normalised units)
    window_cap: float = 0.0          # > 0: each window's total loss soft-capped at this (cap x tanh(loss / cap)):
    #                                  rare wild windows (train-loss spikes of 1e5) no longer swamp an update
    head_weight_decay: float = 0.0   # > 0: AdamW decay on the heads only (they overfit across envs; the trunk does not)
    weight_decay: float = 0.0        # > 0: AdamW with this decoupled weight decay (all groups)
    model: dict = dataclasses.field(default_factory=dict)  # WorldModel switches (WorldModel.DEFAULTS), e.g.
    #                                  dict(drop_const=True, in_clip=5.0, xi_noise=0.1, bool_loss="flip")
    env_yaml: str = "/home/max/wm_data/ckpts/paperv2d_57600/params/env.yaml"  # the task cfg (kernel std lists)
    init: str = ""                   # a saved WorldModel to fine-tune (the SuperMimic loop's refit; needs datasets): built
    #                                  on the first dataset's layout with the saved switches and sizes (hidden / model
    #                                  unused), exact modules rebuilt from it and env_yaml (init_model), weights and
    #                                  normaliser stats transferred by name (wm/transfer.py)
    datasets: tuple = ()             # > 0: several datasets, "path:share[:max_envs]" each (MultiReplay; the first one's
    #                                  layout is the model's; data_dir is then unused)
    seed: int = 0


ENV_DERIVED = ("lin_vel_stds", "ang_vel_stds", "reward_params", "arm_target")  # WorldModel cfg keys from the run cfg


def init_model(path: str, data_dir: str, env_yaml: str, log=print) -> tuple:
    """(new, old) for fine-tuning a saved model (old) on another run's data (e.g. PaperV2d's on V2f's): new is built on
    the NEW dataset's schema (layout and meta) with old's switches and sizes, everything the exact modules read taken
    from the new data and run cfg instead of the saved ones:
      schema.meta     the new dataset's (schema.json): arm_ik (the DLS solve / posture bounds, DLSHint), joint_names
                      (ExactBuffers), globals, obs_noise, ...; arm_ik from env_yaml (schedule.arm_ik_cfg) if the data
                      did not record it
      cfg             lin_vel_stds / ang_vel_stds / reward_params (ExactRewards) and arm_target (ExactArmTarget's
                      bounds, gains, effort) recomputed from env_yaml
    The exact modules hold no weights. After new's normalisers are fitted on the new data, wm.transfer.transfer
    copies old's weights and normaliser stats by name (new fields: zero-initialised inputs / outputs)."""
    from .schedule import arm_ik_cfg, arm_target_cfg, load_env_yaml, reward_params
    from .schema import Schema
    old = WorldModel.load(path, "cpu")
    schema = Schema.from_json(open(os.path.join(data_dir, "schema.json")).read())
    env_cfg = load_env_yaml(env_yaml)
    mc = dict(old.cfg)
    if mc.get("dls_hint") and "arm_ik" not in schema.meta:
        schema.meta["arm_ik"] = arm_ik_cfg(env_cfg)
    if mc.get("exact_rewards"):
        bv = env_cfg["commands"]["base_velocity"]
        mc.update(lin_vel_stds=list(bv["lin_vel_stds"]), ang_vel_stds=list(bv["ang_vel_stds"]),
                  reward_params=reward_params(env_cfg))
    if mc.get("exact_arm_target"):
        mc["arm_target"] = arm_target_cfg(env_cfg)
    for k in ("a_mean", "golem_head"):  # derived from the schema at construction: let the new one decide
        mc.pop(k, None)
    new = WorldModel(schema, **mc)
    changed = [k for k in ENV_DERIVED if old.cfg.get(k) != mc.get(k)]
    if old.schema.meta.get("arm_ik") != schema.meta.get("arm_ik"):
        changed.append("arm_ik")
    log(f"init {path}: exact modules rebuilt from {env_yaml} and {data_dir}/schema.json; changed: {changed or 'none'}")
    return new, old


def batch_ramp(model: WorldModel, b: dict):
    """The window batch's arm-goal ramp from its recorded globals: a float when it is one value (the usual case:
    torch.compile then sees a constant), else (B, k); None (1) without globals."""
    names = model.schema.meta.get("globals", []) if isinstance(model.schema.meta, dict) else []
    if "glob" not in b or "goal_ramp" not in names:
        return None
    g = b["glob"][..., names.index("goal_ramp")]
    first = float(g.reshape(-1)[0])
    return first if bool(torch.all(g == first)) else g


def batch_sched(model: WorldModel, b: dict):
    """The window batch's schedule for the exact reward terms (exact_rewards): {"lin_std", "ang_std",
    "accel_scale"} from its recorded globals (the kernel stages through the model's std lists), each a float when the
    batch has one value, else (B, k); None without globals or without exact rewards."""
    names = model.schema.meta.get("globals", []) if isinstance(model.schema.meta, dict) else []
    if model.exact_rw is None or "glob" not in b:
        return None
    g = b["glob"]

    def one(x):
        first = float(x.reshape(-1)[0])
        return first if bool(torch.all(x == first)) else x
    lin = torch.tensor(model.cfg["lin_vel_stds"], device=g.device)[g[..., names.index("lin_kernel_stage")].long()]
    ang = torch.tensor(model.cfg["ang_vel_stds"], device=g.device)[g[..., names.index("ang_kernel_stage")].long()]
    return {"lin_std": one(lin), "ang_std": one(ang), "accel_scale": one(g[..., names.index("action_accel_scale")])}


def _ramp_groups(model: WorldModel, b: dict):
    """The batch split by its windows' arm-goal ramp: [(sub-batch, weight = its share of the rows, compiled)], one
    constant ramp per sub-batch (a mixed-dataset batch holds ramp 1 and ramp 0 windows; a window whose ramp changes
    inside it, at a gate, goes to an uncompiled sub-batch)."""
    names = model.schema.meta.get("globals", []) if isinstance(model.schema.meta, dict) else []
    if "glob" not in b or "goal_ramp" not in names:
        return [(b, 1.0, True)]
    g = b["glob"][..., names.index("goal_ramp")]
    first = g[:, 0]
    const = torch.all(g == first.unsqueeze(1), dim=1)
    values = torch.unique(first[const]).tolist()
    if len(values) <= 1 and bool(const.all()):
        return [(b, 1.0, True)]
    n = g.shape[0]
    groups = [(const & (first == v), True) for v in values] + ([(~const, False)] if not bool(const.all()) else [])
    return [({k: v[m] for k, v in b.items()}, float(m.sum()) / n, c) for m, c in groups if bool(m.any())]


def _warm_bounds(model: WorldModel, ramp):
    """Compute the exact arm solve's torso bounds for the batch's ramp value(s) eagerly, outside torch.compile (the
    trace then only reads the cache: inductor failed to lower torso_bounds' clamp)."""
    hint = getattr(model, "hint", None)
    if hint is None or not hasattr(hint, "bounds") or ramp is None:
        return
    for v in (torch.unique(ramp).tolist() if torch.is_tensor(ramp) else [ramp]):
        hint.bounds(v)


def _sched(sched, j: int):
    return None if sched is None else {k: (v[:, j] if torch.is_tensor(v) else v) for k, v in sched.items()}


def _ramp(ramp, j: int):
    """Step j's ramp from batch_ramp's value."""
    return ramp[:, j] if torch.is_tensor(ramp) else ramp


def _at(b: dict, key: str, j: int):
    """Step j of an optional window key (None if the data has no such key)."""
    return b[key][:, j] if key in b else None


def lr_scale(cfg: "FitCfg", u: int) -> float:
    """The learning-rate factor at update u (1-based)."""
    if cfg.warmup and u <= cfg.warmup:
        return u / cfg.warmup
    if cfg.lr_schedule != "cosine":
        return 1.0
    x = (u - cfg.warmup) / max(cfg.updates - cfg.warmup, 1)
    return cfg.lr_final + (1 - cfg.lr_final) * 0.5 * (1 + math.cos(math.pi * min(x, 1.0)))


def window_loss(model: WorldModel, b: dict, k: int, detach_heads: bool, weights: dict, huber: float = 0.0,
                window_cap: float = 0.0, ramp=None, sched=None):
    """The k-step autoregressive loss of a window batch: (total, {part: mean summed over steps}). huber / window_cap:
    the robust variants (FitCfg); the reported parts are the uncapped per-part means."""
    s_hat = b["s"][:, 0]
    is_bool = torch.zeros(s_hat.shape[-1], dtype=torch.bool, device=s_hat.device)
    is_bool[model.layout.bool] = True
    parts = {key: 0.0 for key in weights}
    per_window = 0.0  # (B,) the weighted total of each window
    for j in range(k):
        p = model(s_hat, b["a"][:, j], b["xi"][:, j], b["exo"][:, j], _at(b, "a_mean", j), detach_heads=detach_heads,
                  augment=True, exact_grad=False, ramp=_ramp(ramp, j), sched=_sched(sched, j))
        lj = model.losses(p, s_hat, b["s"][:, j + 1], b["r"][:, j], b["d"][:, j], b["o"][:, j], b["live"][:, j],
                          _at(b, "golem", j), huber)
        for key in parts:
            parts[key] = parts[key] + lj[key].mean()
            per_window = per_window + weights[key] * lj[key]
        # the bools feed the next step as hard values WITHOUT their straight-through gradient: otherwise the later
        # steps' continuous losses reach the bool stage through the surrogate gradient and swamp its BCE (measured:
        # bool-stage grad norm ~100, latch flips never sharpened)
        s_hat = torch.where(is_bool, p["s_next"].detach(), p["s_next"])
    if window_cap > 0:
        total = (window_cap * torch.tanh(per_window / window_cap)).mean()
    else:
        total = sum(weights[key] * parts[key] for key in parts)
    return total, parts


def fit_normalisers(model: WorldModel, rb: Replay, n: int, gen: torch.Generator):
    """Fit the model's normalisers on n training transitions."""
    for i in range(0, n, 16384):
        b = rb.sample(min(16384, n - i), 1, "train", gen)
        model.update_normalisers({"s": b["s"], "a": b["a"][:, 0], "xi": b["xi"][:, 0], "exo": b["exo"][:, 0],
                                  "r": b["r"][:, 0], "o": b["o"][:, 0], "d": b["d"][:, 0], "live": b["live"][:, 0],
                                  **{k: b[k][:, 0] for k in ("a_mean", "golem") if k in b}})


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


def _bool_stats(prob, target, current) -> dict:
    """Bool next-value metrics over the flattened elements: AUC, precision / recall of 1, and of the flips (the
    steps where the value changes: how many true flips were predicted, how many predicted flips were true)."""
    pred = (prob > 0.5).float()
    tp = float((pred * target).sum())
    flip_t, flip_p = (target != current), (pred != current)
    n_ft, n_fp = int(flip_t.sum()), int(flip_p.sum())
    return dict(auc=_auc(prob, target), precision=tp / max(float(pred.sum()), 1) if pred.sum() else float("nan"),
                recall=tp / float(target.sum()) if target.sum() else float("nan"),
                flip_recall=float((flip_t & flip_p).sum()) / n_ft if n_ft else float("nan"),
                flip_precision=float((flip_t & flip_p).sum()) / n_fp if n_fp else float("nan"),
                n_flips=n_ft, err_rate=float((pred != target).float().mean()))


@torch.no_grad()
def evaluate(model: WorldModel, rb: Replay, k: int, n_windows: int, split: str = "val", seed: int = 1,
             open_loop: bool = True) -> dict:
    """The validation report as a dict (see the module docstring)."""
    model.eval()
    L, sch = model.layout, model.schema
    gen = torch.Generator().manual_seed(seed)
    st = rb.starts(k, split)
    st = st[torch.randperm(len(st), generator=gen)[:n_windows]]
    e1, d1, ek, dk, x1, xk, e1n = _Acc(), _Acc(), _Acc(), _Acc(), _Acc(), _Acc(), _Acc()
    r1, rk, rv, o1, ok, ov, g1, gv = _Acc(), _Acc(), _Acc(), _Acc(), _Acc(), _Acc(), _Acc(), _Acc()
    logits, labels, bprob, btgt, bcur = [], [], [], [], []
    for i in range(0, len(st), 2048):
        b = rb.gather(st[i:i + 2048], k)
        br, bs = batch_ramp(model, b), batch_sched(model, b)
        s_hat = b["s"][:, 0]
        for j in range(k):
            s0, s1, live = b["s"][:, j], b["s"][:, j + 1], b["live"][:, j]
            tf = model(s0, b["a"][:, j], b["xi"][:, j], b["exo"][:, j], _at(b, "a_mean", j), round_int=True,
                       ramp=_ramp(br, j), sched=_sched(bs, j))  # teacher forced
            if "golem" in tf and "golem" in b:
                g1.add(tf["golem"] - b["golem"][:, j].clamp(-5, 5))
                gv.add(b["golem"][:, j].clamp(-5, 5))
            err = L.diff(s1, tf["s_next"])
            e1.add(err, live)
            e1n.add(err, live * (~model.draw_fired(b["exo"][:, j])).to(live.dtype))  # steps without a draw
            x1.add((err.abs() < 0.5).float(), live)  # exact match (for the rounded int counters)
            d1.add(L.diff(s0, s1), live)
            r1.add(tf["r"] - b["r"][:, j])
            rv.add(b["r"][:, j])
            o1.add(tf["o"] - b["o"][:, j], live)
            ov.add(b["o"][:, j], live)
            logits.append(tf["done"])
            labels.append(b["d"][:, j][:, model.done_idx])
            m = live > 0
            bprob.append(torch.sigmoid(tf["logit"])[m])
            btgt.append(s1[..., L.bool][m])
            bcur.append(s0[..., L.bool][m])
            if open_loop:
                ol = model(s_hat, b["a"][:, j], b["xi"][:, j], b["exo"][:, j], _at(b, "a_mean", j), round_int=True,
                           ramp=_ramp(br, j), sched=_sched(bs, j))
                s_hat = ol["s_next"]
        if open_loop:
            live_k = b["live"][:, k - 1]
            errk = L.diff(b["s"][:, k], s_hat)
            ek.add(errk, live_k)
            xk.add((errk.abs() < 0.5).float(), live_k)
            dk.add(L.diff(b["s"][:, 0], b["s"][:, k]), live_k)
            rk.add(ol["r"] - b["r"][:, k - 1])
            ok.add(ol["o"] - b["o"][:, k - 1], live_k)
    model.train()
    nan = float("nan")

    def nmse(acc, ref, idx):  # MSE of acc / variance of ref
        if not isinstance(acc.s2, torch.Tensor):
            return nan
        var = ref.var
        keep = var[idx] > 1e-12
        return float((acc.mse[idx][keep] / var[idx][keep]).mean()) if keep.any() else nan

    def nmse_pooled(acc, ref, idx):  # the group's MSE / the group's variance (summed over its non-constant dims): a
        # near-static dim (variance ~1e-10) cannot blow the group up on a negligible absolute error
        if not isinstance(acc.s2, torch.Tensor):
            return nan
        var = ref.var
        keep = var[idx] > 1e-12
        return float(acc.mse[idx][keep].sum() / var[idx][keep].sum()) if keep.any() else nan

    def rmse(acc, idx):
        return float(acc.mse[idx].mean().sqrt()) if isinstance(acc.s2, torch.Tensor) else nan

    bprob, btgt, bcur = torch.cat(bprob), torch.cat(btgt), torch.cat(bcur)
    bool_group = L.err_group[L.n_out:]
    groups = []
    for gi, g in enumerate(sch.state_groups):
        idx = (L.err_group == gi).nonzero().squeeze(1).to(e1.mse.device)
        row = dict(group=g.name, kind=g.kind, size=g.size, source=g.source,
                   nmse_1=nmse(e1, d1, idx), nmse_1_pooled=nmse_pooled(e1, d1, idx),
                   nmse_k_pooled=nmse_pooled(ek, dk, idx), nmse_1_nodraw=nmse(e1n, d1, idx), rmse_1=rmse(e1, idx), nmse_k=nmse(ek, dk, idx), rmse_k=rmse(ek, idx),
                   delta_std_1=float(d1.var[idx].mean().sqrt()))
        if g.kind == "bool":
            bi = (bool_group == gi).nonzero().squeeze(1)
            row.update(_bool_stats(bprob[:, bi].flatten(), btgt[:, bi].flatten(), bcur[:, bi].flatten()))
        if g.kind == "int":
            row["exact_1"] = float((x1.s[idx] / max(float(x1.n), 1)).mean())
            row["exact_k"] = float((xk.s[idx] / max(float(xk.n), 1)).mean()) if open_loop else nan
        groups.append(row)
    rewards = []
    for i, t in enumerate(sch.reward_terms):
        w = abs(sch.reward_weights.get(t) or 0.0)
        flat = float(rv.var[i].sqrt()) < max(0.01 * w, 1e-6)  # no variance in this split: nMSE is meaningless
        rewards.append(dict(term=t, weight=sch.reward_weights.get(t), no_var=flat,
                            nmse_1=nan if flat else float(r1.mse[i] / rv.var[i]), rmse_1=float(r1.mse[i].sqrt()),
                            nmse_k=nan if flat or not open_loop else float(rk.mse[i] / rv.var[i]),
                            rmse_k=float(rk.mse[i].sqrt()) if open_loop else nan, std=float(rv.var[i].sqrt())))
    lg, lb = torch.cat(logits).float(), torch.cat(labels).float()
    dones = []
    for i, name in enumerate(model.done_names):
        bce = float(torch.nn.functional.binary_cross_entropy_with_logits(lg[:, i], lb[:, i]))
        pr = (lg[:, i] > 0).float()
        dones.append(dict(term=name, bce=bce, acc=float((pr == lb[:, i]).float().mean()),
                          auc=_auc(lg[:, i], lb[:, i]), pos_rate=float(lb[:, i].mean()), n_pos=int(lb[:, i].sum()),
                          precision=float((pr * lb[:, i]).sum() / pr.sum()) if pr.sum() else nan,
                          recall=float((pr * lb[:, i]).sum() / lb[:, i].sum()) if lb[:, i].sum() else nan))
    obs = []
    for name, (start, size) in model.obs_slices:
        idx = torch.arange(start, start + size, device=o1.mse.device)
        obs.append(dict(group=name, size=size, nmse_1=nmse(o1, ov, idx), rmse_1=rmse(o1, idx),
                        nmse_k=nmse(ok, ov, idx), rmse_k=rmse(ok, idx)))
    golem = [dict(margin=m, nmse_1=float(g1.mse[i] / gv.var[i].clamp_min(1e-12)), rmse_1=float(g1.mse[i].sqrt()),
                  std=float(gv.var[i].sqrt()))
             for i, m in enumerate(sch.meta.get("golem_margins", []))] if isinstance(g1.s2, torch.Tensor) else []
    cont = [r["nmse_1"] for r in groups if r["kind"] in ("float", "quat", "angle") and not math.isnan(r["nmse_1"])]
    pooled = [r["nmse_1_pooled"] for r in groups
              if r["kind"] in ("float", "quat", "angle") and not math.isnan(r["nmse_1_pooled"])]
    summary = dict(cont_nmse_1_pooled=sum(pooled) / max(len(pooled), 1),
                   cont_nmse_1_mean=sum(cont) / max(len(cont), 1),
                   cont_nmse_1_median=sorted(cont)[len(cont) // 2] if cont else nan,
                   bool_flip_recall_mean=_mean([r["flip_recall"] for r in groups if r["kind"] == "bool"]),
                   int_exact_1_mean=_mean([r["exact_1"] for r in groups if r["kind"] == "int"]))

    def key(r):  # worst first; bools by flip recall, rewards without variance by RMSE at the end
        if r.get("kind") == "bool":
            return -(1 - r["flip_recall"]) if not math.isnan(r["flip_recall"]) else 0.0
        return -r["nmse_1"] if not math.isnan(r["nmse_1"]) else 1.0 - r.get("rmse_1", 0.0) * 1e-9
    return dict(k=k, split=split, n_windows=len(st), summary=summary, state=sorted(groups, key=key),
                reward=sorted(rewards, key=key), done=dones, obs=obs, golem=golem)


def _mean(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


METRIC = "cont_nmse_1_pooled/share"  # the checkpoint / early-stop metric (stored in ckpt.pt: resume re-baselines on a change)


def guarded_metric(model: WorldModel, rb, k: int, n_windows: int, split: str = "val", seed: int = 1) -> dict:
    """The checkpoint metric: each dataset's mean over continuous groups of the pooled group nMSE (group MSE / group
    variance, so a near-static dim cannot dominate as it does the per-dim mean), evaluated on that dataset's own val
    envs with windows in proportion to its share (at least 256), and the share-weighted mean over the datasets.
    {"value", "per_dataset": {name: summary}}; a single Replay is one dataset."""
    parts = rb.views() if hasattr(rb, "views") else [("data", 1.0, rb)]
    per, value = {}, 0.0
    for name, share, view in parts:
        sv = evaluate(model, view, k, max(256, round(n_windows * share)), split, seed, open_loop=False)["summary"]
        per[name] = dict(share=share, **sv)
        value += share * sv["cont_nmse_1_pooled"]
    return dict(value=value, per_dataset=per)


@torch.no_grad()
def mean_loss(model: WorldModel, rb: Replay, cfg: "FitCfg", split: str, n_batches: int = 8, seed: int = 2) -> dict:
    """The window loss parts averaged over n_batches fixed batches of a split (no augmentation)."""
    gen = torch.Generator().manual_seed(seed)
    acc = {}
    for _ in range(n_batches):
        _, parts = window_loss(model, rb.sample(cfg.batch, cfg.k, split, gen), cfg.k, False, cfg.weights)
        for key, v in parts.items():
            acc[key] = acc.get(key, 0.0) + float(v) / n_batches
    return acc


def fit(data_dir: str, out_dir: str, cfg: FitCfg, device: str = "cuda", rb: Replay | None = None, log=print):
    """Fit a world model on data_dir; writes model.pt, log.json and the report (json, md, png) to out_dir.
    Returns (model, report)."""
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    val_gen = torch.Generator().manual_seed(cfg.seed + 1)  # (gen is used by the prefetch thread)
    if rb is None and cfg.datasets:
        from .replay import MultiReplay
        specs = []
        for spec in cfg.datasets:
            parts = spec.split(":")
            specs.append((parts[0], float(parts[1]) if len(parts) > 1 else 1.0, int(parts[2]) if len(parts) > 2 else 0))
        init = init_model(cfg.init, specs[0][0], cfg.env_yaml, log) if cfg.init else None
        rb = MultiReplay(specs, device, cfg.gpu_budget_gb, tuple(cfg.store_half), val_frac=cfg.val_frac, seed=cfg.seed,
                         schema=init[0].schema if init is not None else None)
        log(f"datasets: {rb.describe()}")
        data_dir = ";".join(s[0] for s in specs)
    elif cfg.init:
        raise ValueError("fine-tuning (init) takes --datasets (the data is remapped into the model's layout)")
    if rb is None:  # the validation envs are a fixed val_frac of ALL the dataset's envs, whatever max_envs
        env_ids, val_ids = Replay.choose_envs(Replay.n_envs_of(data_dir), cfg.max_envs, cfg.val_frac, cfg.seed)
        rb = Replay.load(data_dir, device, cfg.gpu_budget_gb, tuple(cfg.store_half), env_ids=env_ids, keys=FIT_KEYS)
        rb.split_envs(val_ids=val_ids)
    else:
        rb.split_envs(cfg.val_frac, cfg.seed)
    log(f"replay: {rb.size} steps x {rb.n_envs} envs, {rb.nbytes / 2**30:.2f} GB on {rb.storage}, "
        f"{len(rb.starts(cfg.k, 'train'))} train / {len(rb.starts(cfg.k, 'val'))} val windows")
    mcfg = dict(cfg.model)
    if mcfg.get("exact_rewards") or mcfg.get("exact_arm_target"):  # the task's settings, from the run cfg
        from .schedule import arm_target_cfg, load_env_yaml, reward_params
        env_cfg = load_env_yaml(cfg.env_yaml)
        bv = env_cfg["commands"]["base_velocity"]
        if mcfg.get("exact_rewards") and mcfg.get("lin_vel_stds") is None:
            mcfg.update(lin_vel_stds=list(bv["lin_vel_stds"]), ang_vel_stds=list(bv["ang_vel_stds"]))
        if mcfg.get("exact_rewards") and mcfg.get("reward_params") is None:
            mcfg["reward_params"] = reward_params(env_cfg)
        if mcfg.get("exact_arm_target") and mcfg.get("arm_target") is None:
            mcfg["arm_target"] = arm_target_cfg(env_cfg)
    if cfg.init:  # fine-tune: the new data's layout and exact modules, the saved weights and normalisers by name
        from .transfer import transfer
        model = init[0].to(device)
        fit_normalisers(model, rb, cfg.norm_windows, gen)  # (new dims' stats; matched dims are overwritten)
        transfer(init[1].to(device), model, log)
        model.train()
        log(f"fine-tuning {cfg.init}")
    else:
        model = WorldModel(rb.schema, hidden=tuple(cfg.hidden), bf16=cfg.bf16, **mcfg).to(device)
        fit_normalisers(model, rb, cfg.norm_windows, gen)
    groups = model.param_groups()
    lrs = dict(trunk=cfg.lr, bools=cfg.lr_bools, heads=cfg.lr_heads)
    wds = dict(trunk=cfg.weight_decay, bools=cfg.weight_decay, heads=cfg.head_weight_decay or cfg.weight_decay)
    opts = {g: torch.optim.AdamW(ps, lr=lrs[g], weight_decay=wds[g]) if wds[g] > 0 else torch.optim.Adam(ps, lr=lrs[g])
            for g, ps in groups.items()}
    if cfg.compile:  # the window's steps, the ramp sub-batches and the step-0 state make a few dozen small graphs:
        # past the default limit of 8 dynamo fell back to eager (5x slower)
        import torch._dynamo as dynamo
        dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 128)
        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 128)
    loss_fn = torch.compile(window_loss, dynamic=False) if cfg.compile else window_loss
    hist, t0, n_win, t_w = [], time.time(), 0, None
    ck_path, best_path = os.path.join(out_dir, "ckpt.pt"), os.path.join(out_dir, "model_best.pt")
    start, best, stale, ck_hist = 1, float("inf"), 0, []
    if cfg.resume and os.path.exists(ck_path):  # model, optimisers, sampler, history, best so far
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        for g, o in opts.items():
            o.load_state_dict(ck["opts"][g])
        gen.set_state(ck["gen"].cpu())
        start, best, stale, hist, ck_hist = ck["update"] + 1, ck["best"], ck["stale"], ck["hist"], ck["ck_hist"]
        if ck.get("metric") != METRIC:  # best was measured with another metric: not comparable, start over
            log(f"resume: checkpoint metric was {ck.get('metric', 'cont_nmse_1_mean')}, now {METRIC}: best and "
                f"patience re-baselined (model_best.pt is replaced at the next checkpoint)")
            best, stale = float("inf"), 0
        log(f"resumed at update {start} (best val {METRIC} {best:.4g})")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    pool = ThreadPoolExecutor(1)  # gathers the next batch (CPU indexing + copy) while the GPU trains on this one
    nxt = pool.submit(rb.sample, cfg.batch, cfg.k, "train", gen)
    for u in range(start, cfg.updates + 1):
        acc = {}
        scale = lr_scale(cfg, u)
        for g, o in opts.items():
            for pg in o.param_groups:
                pg["lr"] = lrs[g] * scale
        for _ in range(cfg.batches_per_update):
            b = nxt.result()
            nxt = pool.submit(rb.sample, cfg.batch, cfg.k, "train", gen)
            total, parts = 0.0, {}
            for sub, w, compiled in _ramp_groups(model, b):  # one ramp value per sub-batch (torch.compile constants)
                br = batch_ramp(model, sub)
                _warm_bounds(model, br)
                fn = loss_fn if compiled else window_loss
                tot, pt = fn(model, sub, cfg.k, cfg.detach_heads, cfg.weights, cfg.huber, cfg.window_cap,
                             br, batch_sched(model, sub))
                total = total + w * tot
                for key, v in pt.items():
                    parts[key] = parts.get(key, 0.0) + w * v
            for o in opts.values():
                o.zero_grad(set_to_none=True)
            total.backward()
            gn = {f"gn_{g}": torch.nn.utils.clip_grad_norm_(groups[g], cfg.clip) for g in groups}
            for o in opts.values():
                o.step()
            for key, v in {**parts, **gn}.items():
                acc[key] = acc.get(key, 0.0) + float(v) / cfg.batches_per_update
        if u == start + 1:  # throughput from the 3rd update on (after compile / warm-up)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t_w, n_win = time.time(), 0
        elif u > start + 1:
            n_win += cfg.batch * cfg.batches_per_update
        row = dict(update=u, time=time.time() - t0, **acc)
        if u % cfg.eval_every == 0 or u == cfg.updates:
            with torch.no_grad():
                vb = rb.sample(min(cfg.batch, 4096), cfg.k, "val", val_gen)
                _, vp = window_loss(model, vb, cfg.k, False, cfg.weights)
            row.update({f"val_{k}": float(v) for k, v in vp.items()})
            log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        hist.append(row)
        if cfg.ckpt_every and (u % cfg.ckpt_every == 0 or u == cfg.updates):
            gm = guarded_metric(model, rb, cfg.k, cfg.ckpt_windows)
            metric = gm["value"]
            ck_hist.append(dict(update=u, metric=METRIC, val_metric=metric,
                                per_dataset={n: {key: d[key] for key in ("cont_nmse_1_pooled", "cont_nmse_1_mean",
                                                                         "cont_nmse_1_median")}
                                             for n, d in gm["per_dataset"].items()}))
            if metric < best * 0.99:
                best, stale = metric, 0
                model.save(best_path, extra=dict(cfg=dataclasses.asdict(cfg), data_dir=data_dir, update=u))
            else:
                stale += 1
            torch.save(dict(model=model.state_dict(), opts={g: o.state_dict() for g, o in opts.items()},
                            gen=gen.get_state(), update=u, best=best, stale=stale, hist=hist, ck_hist=ck_hist,
                            metric=METRIC),
                       ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)
            per = ", ".join(f"{n} {d['cont_nmse_1_pooled']:.4g} (per-dim mean {d['cont_nmse_1_mean']:.4g})"
                            for n, d in gm["per_dataset"].items())
            log(f"checkpoint {u}: val pooled nMSE {metric:.4g} (best {best:.4g}, {stale} without a gain); {per}")
            if cfg.patience and stale >= cfg.patience:
                log(f"early stop at update {u}")
                break
    nxt.cancel()
    if cfg.ckpt_every and os.path.exists(best_path):  # report the best checkpoint
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["state_dict"])
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    perf = dict(windows_per_s=n_win / max(time.time() - t_w, 1e-9) if t_w else float("nan"),
                peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0,
                train_s=time.time() - t0)
    model.save(os.path.join(out_dir, "model.pt"), extra=dict(cfg=dataclasses.asdict(cfg), data_dir=data_dir))
    report = evaluate(model, rb, cfg.k, cfg.eval_windows)
    gm = guarded_metric(model, rb, cfg.k, cfg.eval_windows)
    report["summary"].update(metric=METRIC, value=gm["value"], per_dataset=gm["per_dataset"])
    # the same 1-step metrics on TRAINING envs, per state group: train ~0 but val high = overfitting across envs;
    # both high = missing state (or not yet fitted)
    train = evaluate(model, rb, cfg.k, cfg.eval_windows // 2, "train", open_loop=False)
    by_name = {r["group"]: r for r in train["state"]}
    for r in report["state"]:
        tr = by_name[r["group"]]
        r["train_nmse_1"], r["train_flip_recall"], r["train_exact_1"] = \
            tr["nmse_1"], tr.get("flip_recall", float("nan")), tr.get("exact_1", float("nan"))
    report["summary_train"] = train["summary"]
    report["loss"] = dict(train=mean_loss(model, rb, cfg, "train"), val=mean_loss(model, rb, cfg, "val"))
    report.update(perf=perf, cfg=dataclasses.asdict(cfg), data_dir=data_dir, checkpoints=ck_hist)
    log(f"final loss: {report['loss']}  summary val: {report['summary']}  train: {report['summary_train']}")
    with open(os.path.join(out_dir, "log.json"), "w") as f:
        json.dump(hist, f)
    write_report(report, hist, out_dir, load_floor(cfg.floor))
    log(f"perf: {perf}")
    return model, report


def _f(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3g}"


def load_floor(path: str | None) -> dict:
    """The PhysX round-trip floor (wm/env_hooks round trip: the error a perfect model still has, from PhysX's own
    cross-env non-determinism) as {section: {name: {"nmse_1", "nmse_k"}}}, section in state / reward / obs. Reads a
    json of {section: {name: entry}} where a section key starts with s / r / o (state, state_groups, reward, obs, ...)
    and an entry is a number (1-step nMSE) or a dict whose keys end in 1 and 8 (floor_x_1 preferred: the cross-env
    floor, untrimmed; else e.g. nmse_1, nmse@8). {} if the
    file does not exist."""
    if not path or not os.path.exists(path):
        return {}
    raw = json.load(open(path))
    out = {}
    for sec, entries in raw.items():
        if not isinstance(entries, dict):
            continue
        name = {"s": "state", "r": "reward", "o": "obs"}.get(sec[:1].lower())
        if name is None:
            continue
        for key, e in entries.items():
            if isinstance(e, (int, float)):
                e = {"nmse_1": float(e)}
            elif isinstance(e, dict):
                def pick(tag, e=e):  # prefer the cross-env floor ("floor_x_1"), untrimmed (our nMSE is a plain mean)
                    keys = [kk for kk, v in e.items() if isinstance(v, (int, float)) and str(kk).endswith(tag)]
                    keys.sort(key=lambda kk: (not str(kk).startswith("floor"), "trim" in str(kk)))
                    return float(e[keys[0]]) if keys else float("nan")
                e = {"nmse_1": pick("1"), "nmse_k": pick("8")}
            else:
                continue
            out.setdefault(name, {})[key] = e
    return out


# The reward-sample buffers (gait-cycle windows of 70 steps, stored oldest -> newest): what feeds them, what they
# feed, and whether the model could compute them exactly (analysis 2026-12-15 on v3: each step is the window shifted by
# one slot, an exact copy, plus one new sample; ~95-99% of their error is in the shifted slots).
BUFFER_NOTES = {
    "@track_lin_vel_xy._samples": dict(
        terms=["legs/track_lin_vel_xy"],
        source="the pelvis's linear velocity xy in its BODY frame at t+1 (matches the data to 5e-7)",
        exact="yes: shift + root_lin_vel rotated into the predicted root_quat's body frame"),
    "@track_ang_vel_z._samples": dict(
        terms=["legs/track_ang_vel_z"],
        source="the pelvis's angular velocity z in its body frame at t+1",
        exact="yes: shift + root_ang_vel in the predicted body frame"),
    "@feet_pass._samples": dict(
        terms=["legs/feet_pass"],
        source="the feet's fore-aft offset (left - right) in the pelvis heading frame at t+1",
        exact="yes with a leg forward-kinematics step (URDF chain from the predicted joint_pos and root_quat): the IK "
              "step's pattern, legs instead of arms"),
    "base_velocity]._vel_samples": dict(
        terms=[],
        source="the pelvis's body-frame (vx, vy, wz) at t+1 (5e-7)",
        exact="yes: shift + the predicted body-frame velocities; it feeds no reward term, only the velocity command's "
              "tracking metrics and kernel curriculum (sport metrics)"),
}


def write_report(report: dict, hist: list, out_dir: str, floor: dict | None = None):
    """report.json, report.md (tables, worst first) and report.png (bars of the nMSEs, the loss curves). floor
    (load_floor): adds the round-trip floor and val/floor columns; the continuous table is then sorted by val - floor."""
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    k = report["k"]
    floor = floor or {}

    def fl(sec, name):  # (floor 1-step, val/floor ratio cell) for a row
        e = floor.get(sec, {}).get(name)
        return e["nmse_1"] if e else float("nan")

    def ratio(v, f_):
        return "-" if math.isnan(f_) or math.isnan(v) or f_ <= 0 else f"{v / f_:.3g}"
    fh, fs = (" floor 1-step | val/floor |", "---|---|") if floor else ("", "")
    md = [f"# World-model fit: {report.get('data_dir', '')}", "",
          f"Validation split ({report['split']}, held out by env), {report['n_windows']} windows of k = {k}. "
          f"nMSE = MSE / variance of the target delta (state) or of the target (reward, obs); 1-step teacher forced, "
          f"{k}-step open loop.", ""]
    if "perf" in report:
        p = report["perf"]
        md += [f"Fit: {p['windows_per_s']:.0f} windows/s, peak GPU {p['peak_gpu_gb']:.2f} GB, {p['train_s']:.0f} s.", ""]
    if "loss" in report:
        lt, lv = report["loss"]["train"], report["loss"]["val"]
        md += ["| loss (sum over the window) | " + " | ".join(lt) + " |", "|---" * (len(lt) + 1) + "|",
               "| train | " + " | ".join(_f(v) for v in lt.values()) + " |",
               "| val | " + " | ".join(_f(lv[k_]) for k_ in lt) + " |", ""]
    if "summary" in report:
        sv, st_ = report["summary"], report.get("summary_train", {})
        if "value" in sv:
            md += [f"Checkpoint metric ({sv['metric']}: per dataset, the mean over continuous groups of the pooled "
                   f"group nMSE = group MSE / group variance; then share-weighted): {_f(sv['value'])}.", "",
                   "| dataset | share | pooled nMSE | per-dim mean nMSE | median nMSE |", "|---|---|---|---|---|"]
            md += [f"| {n} | {_f(d['share'])} | {_f(d['cont_nmse_1_pooled'])} | {_f(d['cont_nmse_1_mean'])} | "
                   f"{_f(d['cont_nmse_1_median'])} |" for n, d in sv["per_dataset"].items()]
            md += [""]
        md += [f"Summary (val / train): continuous groups' 1-step pooled nMSE mean {_f(sv.get('cont_nmse_1_pooled'))} / "
               f"{_f(st_.get('cont_nmse_1_pooled'))}; per-dim nMSE mean {_f(sv['cont_nmse_1_mean'])} / "
               f"{_f(st_.get('cont_nmse_1_mean'))}, median {_f(sv['cont_nmse_1_median'])} / "
               f"{_f(st_.get('cont_nmse_1_median'))}; bool flip recall {_f(sv['bool_flip_recall_mean'])} / "
               f"{_f(st_.get('bool_flip_recall_mean'))}; int exact match {_f(sv['int_exact_1_mean'])} / "
               f"{_f(st_.get('int_exact_1_mean'))}.", ""]
    rows = report["state"]
    cont = [r for r in rows if r["kind"] in ("float", "quat", "angle")]
    if floor:  # furthest above what PhysX allows first
        gap = lambda r: (r["nmse_1"] - (0.0 if math.isnan(fl("state", r["group"])) else fl("state", r["group"])))  # noqa: E731
        cont = sorted(cont, key=lambda r: -gap(r) if not math.isnan(r["nmse_1"]) else 1e9)
    md += ["## State groups: continuous (the missing-state detector)", "",
           ("Floor: the PhysX round-trip floor (the error of an exact model under PhysX's cross-env non-determinism); "
            "sorted by val - floor." if floor else "No round-trip floor file given."), "",
           "With noise off every group should be ~0 at 1 step. Val high and train ~0: overfitting across envs; both "
           "high: missing state (or not fitted yet).", "",
           f"| group | kind | dims | val nMSE 1-step |{fh} val no-draw | train nMSE 1-step | val nMSE {k}-step | "
           f"val RMSE 1-step | val RMSE {k}-step | delta std | val pooled 1-step |", f"|---|---|---|---|{fs}---|---|---|---|---|---|---|"]
    for r in cont:
        f_ = fl("state", r["group"])
        fc = f" {_f(f_)} | {ratio(r['nmse_1'], f_)} |" if floor else ""
        md.append(f"| {r['group']} | {r['kind']} | {r['size']} | {_f(r['nmse_1'])} |{fc} {_f(r.get('nmse_1_nodraw'))} | "
                  f"{_f(r.get('train_nmse_1'))} "
                  f"| {_f(r['nmse_k'])} | {_f(r['rmse_1'])} | {_f(r['rmse_k'])} | {_f(r['delta_std_1'])} | "
                  f"{_f(r.get('nmse_1_pooled'))} |")
    md += ["", "## State groups: int counters (rounded)", "",
           f"| group | dims | val exact 1-step | train exact 1-step | val exact {k}-step | val RMSE 1-step | "
           f"val RMSE {k}-step | val nMSE 1-step |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["kind"] == "int":
            md.append(f"| {r['group']} | {r['size']} | {_f(r['exact_1'])} | {_f(r.get('train_exact_1'))} | "
                      f"{_f(r['exact_k'])} | {_f(r['rmse_1'])} | {_f(r['rmse_k'])} | {_f(r['nmse_1'])} |")
    md += ["", "## State groups: bools (1-step, teacher forced; flips = steps where the value changes)", "",
           "| group | dims | val flip recall | train flip recall | val flip precision | val flips | AUC | precision | "
           "recall | error rate |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["kind"] == "bool":
            md.append(f"| {r['group']} | {r['size']} | {_f(r['flip_recall'])} | {_f(r.get('train_flip_recall'))} | "
                      f"{_f(r['flip_precision'])} | {r['n_flips']} | {_f(r['auc'])} | {_f(r['precision'])} | "
                      f"{_f(r['recall'])} | {_f(r['err_rate'])} |")
    md += ["", "## Reward terms", "", "nMSE is n/a where the term has no variance in the split (a rare event absent): "
           "judge those by RMSE.", "",
           f"| term | weight | nMSE 1-step |{fh} nMSE {k}-step | RMSE 1-step | RMSE {k}-step | std |",
           f"|---|---|---|{fs}---|---|---|---|"]
    for r in report["reward"]:
        na = "n/a (no variance in val)"
        f_ = fl("reward", r["term"])
        fc = f" {_f(f_)} | {'-' if r.get('no_var') else ratio(r['nmse_1'], f_)} |" if floor else ""
        md.append(f"| {r['term']} | {_f(r['weight'])} | {na if r.get('no_var') else _f(r['nmse_1'])} |{fc} "
                  f"{na if r.get('no_var') else _f(r['nmse_k'])} | {_f(r['rmse_1'])} | {_f(r['rmse_k'])} | {_f(r['std'])} |")
    rw_by = {r["term"]: r for r in report["reward"]}
    buf_rows = [(r, note) for r in report["state"] for key, note in BUFFER_NOTES.items() if r["group"].endswith(key)]
    if buf_rows:
        md += ["", "## Reward-sample buffers (gait-cycle windows): what they feed, and whether they could be exact", "",
               "Each step a buffer is the last one shifted by one slot (an exact copy) plus one new sample; most of "
               "its error is in the copied slots. Analysis only: they stay learned (Max decides).", "",
               "| buffer | val nMSE 1-step | floor | feeds (reward term: val nMSE 1-step) | new sample | exact? |",
               "|---|---|---|---|---|---|"]
        for r, note in buf_rows:
            feeds = ", ".join(f"{tn}: {_f(rw_by[tn]['nmse_1'])}" for tn in note["terms"] if tn in rw_by) or "no reward term"
            md.append(f"| {r['group']} | {_f(r['nmse_1'])} | {_f(fl('state', r['group']))} | {feeds} | {note['source']} "
                      f"| {note['exact']} |")
    md += ["", "## Done terms (1-step)", "", "| term | BCE | accuracy | AUC | precision | recall | positive rate | positives |",
           "|---|---|---|---|---|---|---|---|"]
    for r in report["done"]:
        md.append(f"| {r['term']} | {_f(r['bce'])} | {r['acc']:.5f} | {_f(r['auc'])} | {_f(r.get('precision'))} | "
                  f"{_f(r.get('recall'))} | {_f(r['pos_rate'])} | {r['n_pos']} |")
    if report.get("golem"):
        md += ["", "## GOLEM e-stop margins (regression head; the trip flags are derived from these when golem_flags)", "",
               "| margin | nMSE 1-step | RMSE 1-step | std |", "|---|---|---|---|"]
        for r in report["golem"]:
            md.append(f"| {r['margin']} | {_f(r['nmse_1'])} | {_f(r['rmse_1'])} | {_f(r['std'])} |")
    md += ["", "## Observation groups", "", f"| group | dims | nMSE 1-step |{fh} nMSE {k}-step | RMSE 1-step | RMSE {k}-step |",
           f"|---|---|---|{fs}---|---|---|"]
    for r in report["obs"]:
        f_ = fl("obs", r["group"])
        fc = f" {_f(f_)} | {ratio(r['nmse_1'], f_)} |" if floor else ""
        md.append(f"| {r['group']} | {r['size']} | {_f(r['nmse_1'])} |{fc} {_f(r['nmse_k'])} | {_f(r['rmse_1'])} | {_f(r['rmse_k'])} |")
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    _plot(report, hist, os.path.join(out_dir, "report.png"))


def _plot(report: dict, hist: list, path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c1, ck, ink, grid = "#257de0", "#f47230", "#666666", "#e6e6e6"
    panels = [("State groups", [r for r in report["state"] if r["kind"] != "bool"], "group"),
              ("Reward terms", report["reward"], "term"),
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
                ax.text(0.01, i, "no nMSE (constant target): see RMSE", transform=ax.get_yaxis_transform(), va="center",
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
