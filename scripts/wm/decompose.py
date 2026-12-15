"""Where a fitted world model's 1-step error comes from, per state group, on the validation envs: split by event
(any exo resample flag at the step, and which one), by episode phase (the first step after a reset vs later), by
posture (root height below --fallen_z vs above), by the prepose rope (prepose episode, and its rope phase: episode
time before release_start + release_duration), plus each group's delta distribution (how much of the target delta's
variance and of the model's squared error the top 1% / 0.1% of steps carry).

    python scripts/wm/decompose.py logs/wm/v2_best_u1200 /home/max/wm_data/phase1_noiseoff_v2 [--groups a b ...]

nMSE per split = the split's mean squared error / the variance of the target delta over ALL validation steps (the
report's normalisation), averaged over the group's dims; "share" = the split's part of the group's total squared error.
Writes decompose.json and decompose.md into the fit dir.
"""

import argparse
import json
import os

import _nosim  # noqa: F401
import torch

from locomanipulation_game.wm.fit import FitCfg
from locomanipulation_game.wm.model import WorldModel
from locomanipulation_game.wm.replay import FIT_KEYS, Replay

DEFAULT_GROUPS = ["env.action_manager._terms[joint_pos]._beyond", "env.command_manager._terms[arm_targets].hold_time",
                  "env.lowstate_imu.target_rate", "env.command_manager._terms[arm_targets].seed_error",
                  "env.command_manager._terms[arm_targets].seed_q", "env.action_manager._terms[arm_pos]._posture",
                  "env.action_manager._terms[arm_pos]._integral",
                  "env.command_manager._terms[base_velocity].pose_start",
                  "env.command_manager._terms[base_velocity].pose_target", "physics/joint_vel"]

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("fit_dir")
p.add_argument("data_dir")
p.add_argument("--groups", nargs="*", default=DEFAULT_GROUPS)
p.add_argument("--fallen_z", type=float, default=0.55, help="root height (m, env frame) below which a step is 'fallen'")
p.add_argument("--device", default="cuda")
a = p.parse_args()

model = WorldModel.load(os.path.join(a.fit_dir, "model.pt"), a.device).eval()
cfg = json.load(open(os.path.join(a.fit_dir, "report.json")))["cfg"]
_, val_ids = Replay.choose_envs(Replay.n_envs_of(a.data_dir), cfg.get("max_envs", 0), cfg.get("val_frac", 0.1),
                                cfg.get("seed", 0))
rb = Replay.load(a.data_dir, a.device, gpu_budget_gb=2.0, env_ids=val_ids, keys=FIT_KEYS)
sch, L = rb.schema, model.layout
G = {g.name: g for g in sch.state_groups}
X = {g.name: g for g in sch.xi_groups}
E = [g for g in sch.exo_groups if g.name.endswith("resampled")]
root = G["physics/root_pos_env"].start + 2
ep_step = G["env.episode_length_buf"].start
pre = X["prepose"].start  # active, anchor (3), lower_drop, lower_duration, lower_start, release_duration, release_start, ...
groups = [n for n in a.groups if n in G]

# every validation step with a valid next state, in batches
st = rb.starts(1, "all")
reset = rb.data["reset"]
cats = {}  # name -> bool mask over steps, filled per batch
sums = {}  # (group, cat) -> [sse per dim, n]
delta_sq, err_sq_all = {g: [] for g in groups}, {g: [] for g in groups}
d_acc = [0.0, 0.0, 0.0]  # sum, sum sq, n of the delta (per error dim)
err_idx = {g: (L.err_group == list(G).index(g)).nonzero().squeeze(1) for g in groups}
with torch.no_grad():
    for i in range(0, len(st), 8192):
        sb = st[i:i + 8192]
        b = rb.gather(sb, 1)
        s0, s1, live = b["s"][:, 0], b["s"][:, 1], b["live"][:, 0] > 0
        out = model(s0, b["a"][:, 0], b["xi"][:, 0], b["exo"][:, 0], b["a_mean"][:, 0] if "a_mean" in b else None,
                    round_int=True)
        err = L.diff(s1, out["s_next"])[live]
        dlt = L.diff(s0, s1)[live]
        t, n = sb[:, 0].to(a.device), sb[:, 1].to(a.device)
        first = torch.zeros_like(live)
        first[t > 0] = reset[(t[t > 0] - 1).to(reset.device), n[t > 0].to(reset.device)].to(a.device)
        exo, xi = b["exo"][:, 0], b["xi"][:, 0]
        ev = {f"exo:{g.name.split('/')[1]}": exo[:, g.start] > 0.5 for g in E}
        any_ev = torch.stack(list(ev.values()), -1).any(-1)
        t_ep = s0[:, ep_step] * sch.step_dt
        prepose = xi[:, pre] > 0.5
        rope = prepose & (t_ep < xi[:, pre + 9] + xi[:, pre + 8])  # release_start + release_duration
        fallen = s0[:, root] < a.fallen_z
        split = {"all": torch.ones_like(live), "event (any exo)": any_ev, "no event": ~any_ev, **ev,
                 "first step after reset": first, "later": ~first, "fallen": fallen, "upright": ~fallen,
                 "prepose episode": prepose, "rope phase": rope, "no prepose": ~prepose}
        for name, m in split.items():
            m = m[live]
            for g in groups:
                e = err[:, err_idx[g]]
                acc = sums.setdefault((g, name), [0.0, 0])
                acc[0] = acc[0] + (e[m] ** 2).sum(0).double()
                acc[1] += int(m.sum())
        d_acc[0] = d_acc[0] + dlt.sum(0).double()
        d_acc[1] = d_acc[1] + (dlt.double() ** 2).sum(0)
        d_acc[2] += len(dlt)
        for g in groups:
            delta_sq[g].append(dlt[:, err_idx[g]].float().cpu())
            err_sq_all[g].append((err[:, err_idx[g]] ** 2).sum(-1).float().cpu())

var = (d_acc[1] / d_acc[2] - (d_acc[0] / d_acc[2]) ** 2).clamp_min(0)
res = {}
for g in groups:
    idx = err_idx[g]
    v = var[idx]
    keep = v > 1e-12
    tot = float(sums[(g, "all")][0].sum())
    rows = {}
    for (gg, name), (sse, n) in sums.items():
        if gg != g or n == 0:
            continue
        rows[name] = dict(n=n, nmse=float((sse[keep] / n / v[keep]).mean()) if keep.any() else float("nan"),
                          share=float(sse.sum()) / tot if tot > 0 else float("nan"))
    d = torch.cat(delta_sq[g])
    dc = ((d - d.mean(0)) ** 2).sum(-1)
    es = torch.cat(err_sq_all[g])
    top = lambda x, q: float(x.sort(descending=True).values[:max(1, int(q * len(x)))].sum() / x.sum().clamp_min(1e-30))  # noqa: E731
    dist = dict(delta_var_top1pct=top(dc, 0.01), delta_var_top01pct=top(dc, 0.001), err_top1pct=top(es, 0.01),
                err_top01pct=top(es, 0.001), frac_zero_delta=float((d.abs().amax(-1) < 1e-9).float().mean()))
    res[g] = dict(splits=rows, dist=dist)

order = ["all", "event (any exo)", "no event"] + [f"exo:{g.name.split('/')[1]}" for g in E] + \
    ["first step after reset", "later", "fallen", "upright", "prepose episode", "rope phase", "no prepose"]
md = [f"# Error decomposition: {a.fit_dir} on {a.data_dir} (val envs, 1-step, teacher forced)", "",
      "Per cell: nMSE (share of the group's squared error). nMSE uses the variance of the delta over all val steps.", ""]
md.append("| group | " + " | ".join(order) + " |")
md.append("|---" * (len(order) + 1) + "|")
n_row = "| steps | " + " | ".join(str(res[groups[0]]["splits"].get(o, {}).get("n", 0)) for o in order) + " |"
md.append(n_row)
for g in groups:
    cells = []
    for o in order:
        r = res[g]["splits"].get(o)
        cells.append("-" if r is None else f"{r['nmse']:.3g} ({100 * r['share']:.0f}%)")
    md.append(f"| {g} | " + " | ".join(cells) + " |")
md += ["", "## Delta distribution", "", "| group | delta var from top 1% steps | top 0.1% | sq. error from top 1% | "
       "top 0.1% | steps with zero delta |", "|---|---|---|---|---|---|"]
for g in groups:
    d = res[g]["dist"]
    md.append(f"| {g} | {d['delta_var_top1pct']:.2f} | {d['delta_var_top01pct']:.2f} | {d['err_top1pct']:.2f} | "
              f"{d['err_top01pct']:.2f} | {d['frac_zero_delta']:.2f} |")
json.dump(res, open(os.path.join(a.fit_dir, "decompose.json"), "w"), indent=1)
open(os.path.join(a.fit_dir, "decompose.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
