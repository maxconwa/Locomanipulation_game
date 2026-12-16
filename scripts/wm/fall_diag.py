"""Imagined vs recorded falls: the recorded policy (its checkpoint, the recorded LSTM states, mean actions plus the
collector's noise scheme) run closed-loop in the world model from recorded start states, no policy update, against the
recorded continuations of the same starts over the same H.

    python scripts/wm/fall_diag.py --wm logs/wm/v3_exact_long/model_best.pt --data /home/max/wm_data/phase1_policy_v2b \
        --init /home/max/wm_data/ckpts/paperv2d_57600/checkpoints/agent_57600.pt [--rollouts 1024 --horizon 100]

Reports: the fall rate per second, imagined (the expected falls 1 - alive_H over the expected alive time) and recorded
(falls over the observed env-seconds, a time-out or other reset censoring a start); which termination path fires in
imagination (the learned fell head > 0.5, the hard tilt check, both); for the imagined falls, the predicted pelvis
height / tilt at the fall against the recorded ones at the same step (drift or an eager head); the time to the first
divergence of the pelvis height (> --dz) and tilt (> --dtilt) from the recorded continuation.
"""

import argparse
import json

import _nosim  # noqa: F401
import torch

from locomanipulation_game.wm.actors import build_agents, load_checkpoint
from locomanipulation_game.wm.imagine import ImagineCfg, Imaginer, _roll_pitch
from locomanipulation_game.wm.model import WorldModel
from locomanipulation_game.wm.remap import remap_index
from locomanipulation_game.wm.replay import FIT_KEYS, Replay
from locomanipulation_game.wm.schedule import Schedule, termination_cfg

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--wm", required=True)
p.add_argument("--data", required=True)
p.add_argument("--init", required=True)
p.add_argument("--run_dir", default="/home/max/wm_data/ckpts/paperv2d_57600")
p.add_argument("--state_file", default="/home/max/wm_data/ckpts/paperv2d_57600/state_57600.pt")
p.add_argument("--rollouts", type=int, default=1024)
p.add_argument("--horizon", type=int, default=100)
p.add_argument("--max_envs", type=int, default=256)
p.add_argument("--noise", type=float, nargs=2, default=(0.05, 0.2), help="the collector's per-env action std range")
p.add_argument("--det_share", type=float, default=0.5, help="the collector's share of deterministic (mean) envs")
p.add_argument("--dz", type=float, default=0.02)
p.add_argument("--dtilt", type=float, default=0.05)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--open_loop", action="store_true",
               help="replay the recorded actions (and exo draws) instead of running the policy: the dynamics' own drift")
p.add_argument("--out")
p.add_argument("--device", default="cuda")
p.add_argument("--threads", type=int, default=0)
a = p.parse_args()
dev = a.device
if a.threads:
    torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
wm = WorldModel.load(a.wm, dev).eval()
rb = Replay.load(a.data, dev, 0.0, ("o",), env_ids=torch.arange(a.max_envs),
                 keys=FIT_KEYS + ("h_legs", "c_legs", "h_arms", "c_arms"))
idx = remap_index(wm.schema, rb.schema)
sch = Schedule.from_run(a.run_dir, a.state_file)
agents = build_agents(wm.schema, a.rollouts, dev)
load_checkpoint(agents, a.init, dev)
H, B = a.horizon, a.rollouts
cfg = ImagineCfg(horizon=H, trunc=0, ckpt_steps=False, ramp=sch.goal_ramp(0),
                 sched={"lin_std": sch.lin_vel_std(), "ang_std": sch.ang_vel_std(), "accel_scale": sch.action_accel_scale(0)})
im = Imaginer(wm, agents, cfg, rb.schema.meta.get("obs_noise"), termination_cfg(sch.cfg), sch.cfg)
im.trace = []
uids = im.uids

# starts: any recorded step with H steps after it in the data (resets inside are allowed: they end the comparison)
T = rb.size
g = torch.Generator().manual_seed(a.seed)
t0 = torch.randint(1, T - H, (B,), generator=g)
env = torch.randint(0, rb.n_envs, (B,), generator=g)
D = rb.data
tt = (t0.unsqueeze(1) + torch.arange(H + 1)).to(rb.storage)
nn = env.unsqueeze(1).to(rb.storage)
s_rec = D["s"][tt, nn][..., idx["s"].to(rb.storage)].to(dev).float()  # (B, H+1, Ds): s_t0 .. s_t0+H
d_rec = D["d"][tt[:, :H], nn][..., idx["d"].to(rb.storage)].to(dev).float()
reset_rec = D["reset"][tt[:, :H], nn].to(dev)
o_prev = D["o"][(t0 - 1).to(rb.storage), env.to(rb.storage)][..., idx["o"].to(rb.storage)].to(dev).float()
xi0 = D["xi"][t0.to(rb.storage), env.to(rb.storage)]
if "xi" in rb.cols:  # the constant columns put back (the buffer stores the varying ones)
    c_, full = rb.cols["xi"]
    x = full.expand(B, len(full)).clone()
    x[:, c_] = xi0.to(dev).float()
    xi0 = x
xi0 = xi0.to(dev).float()[..., idx["xi"].to(dev)]
rnn = {u: (D[f"h_{u}"][t0.to(rb.storage), env.to(rb.storage)].to(dev).float().unsqueeze(0).contiguous(),
           D[f"c_{u}"][t0.to(rb.storage), env.to(rb.storage)].to(dev).float().unsqueeze(0).contiguous()) for u in uids}
det = torch.rand(B, device=dev) < a.det_share
std = torch.where(det, torch.zeros(B, device=dev), a.noise[0] + (a.noise[1] - a.noise[0]) * torch.rand(B, device=dev))

if a.open_loop:  # the recorded actions and exo draws, the world model's own drift; same trace / alive as rollout
    a_rec = D["a"][tt[:, :H], nn].to(dev).float()
    am_rec = D["a_mean"][tt[:, :H], nn].to(dev).float() if "a_mean" in D else None
    exo_rec = D["exo"][tt[:, :H], nn][..., idx["exo"].to(rb.storage)].to(dev).float()
    names = wm.schema.meta.get("globals", [])
    alive_l, s = [torch.ones(B, device=dev)], s_rec[:, 0]
    bools = wm.layout.bool
    with torch.no_grad():
        for j in range(H):
            pj = wm(s, a_rec[:, j], xi0, exo_rec[:, j], am_rec[:, j] if am_rec is not None else None,
                    ramp=cfg.ramp, sched=cfg.sched)
            s = pj["s_next"]
            hard = im._hard_fall(s)
            fl = torch.sigmoid(pj["done"][..., im.fell]) if im.fell is not None else torch.zeros_like(hard)
            roll, pitch = _roll_pitch(s[..., 3:7])
            im.trace.append({"fell_learned": fl, "hard": hard, "height": s[..., 2], "roll": roll, "pitch": pitch})
            alive_l.append(alive_l[-1] * (1 - torch.maximum(fl, hard)))
    out = {"alive": torch.stack(alive_l)}
else:
    with torch.no_grad():
        out = im.rollout(s_rec[:, 0], o_prev, xi0, rnn, action_std=std)
dt = wm.schema.step_dt
alive = out["alive"]  # (H+1, B)
im_falls = 1 - alive[-1]
im_time = alive[1:].sum(0) * dt  # expected alive seconds
fell_col = wm.schema.done_terms.index("fell")
fell_step = (d_rec[..., fell_col] > 0.5)
ended = reset_rec.cumsum(1) > 0  # after a reset the continuation is another episode
prior_reset = torch.cat([torch.zeros_like(ended[:, :1]), ended[:, :-1]], 1)
real_fall = (fell_step & ~prior_reset).any(1)
observed = (~prior_reset).float().sum(1) * dt
res = {"mode": "open_loop" if a.open_loop else "closed_loop", "starts": B, "horizon_s": H * dt,
       "deterministic_share": float(det.float().mean())}
res["imagined_fall_rate_per_s"] = float(im_falls.sum() / im_time.sum())
res["recorded_fall_rate_per_s"] = float(real_fall.float().sum() / observed.sum())
res["imagined_fell_within_H"] = float(im_falls.mean())
res["recorded_fell_within_H"] = float(real_fall.float().mean())
tr = {k: torch.stack([x[k] for x in im.trace]) for k in im.trace[0]}  # (H, B)
learned_fire = (tr["fell_learned"] > 0.5).any(0)
hard_fire = (tr["hard"] > 0.5).any(0)
fell_im = im_falls > 0.5
res["paths_among_imagined_falls"] = {
    "learned_only": int((fell_im & learned_fire & ~hard_fire).sum()), "hard_only": int((fell_im & hard_fire & ~learned_fire).sum()),
    "both": int((fell_im & hard_fire & learned_fire).sum()), "neither_>0.5": int((fell_im & ~hard_fire & ~learned_fire).sum()),
    "imagined_falls": int(fell_im.sum())}
# at the imagined fall step: predicted vs recorded pelvis
term = 1 - alive[1:] / alive[:-1].clamp(min=1e-9)  # (H, B) per-step termination
first = torch.where((term > 0.5).any(0), (term > 0.5).float().argmax(0), torch.full((B,), -1, device=dev))
rows = (first >= 0).nonzero().squeeze(1)
if len(rows):
    f = first[rows]
    z_im = tr["height"][f, rows]
    rp_im = torch.stack([tr["roll"][f, rows], tr["pitch"][f, rows]], -1)
    s_r = s_rec[rows, f + 1]
    roll_r, pitch_r = _roll_pitch(s_r[:, 3:7])
    valid = ~prior_reset[rows, f]
    res["at_imagined_fall"] = {
        "n": int(len(rows)), "recorded_still_running": int(valid.sum()),
        "pred_height_median": float(z_im.median()), "rec_height_median": float(s_r[:, 2][valid].median()) if valid.any() else None,
        "pred_tilt_median_rad": float(rp_im.norm(dim=-1).median()),
        "rec_tilt_median_rad": float(torch.stack([roll_r, pitch_r], -1).norm(dim=-1)[valid].median()) if valid.any() else None,
        "pred_tilt_over_limit_share": float(((rp_im[:, 0].abs() > im.max_roll) | (rp_im[:, 1].abs() > im.max_pitch)).float().mean())}
# divergence of the pelvis from the recorded continuation (until the recorded reset)
z_im_all = torch.cat([s_rec[:, :1, 2].T, tr["height"]], 0)  # (H+1, B)
r_im, p_im = torch.cat([_roll_pitch(s_rec[:, 0, 3:7])[0].unsqueeze(0), tr["roll"]]), torch.cat([_roll_pitch(s_rec[:, 0, 3:7])[1].unsqueeze(0), tr["pitch"]])
r_rec, p_rec = _roll_pitch(s_rec[..., 3:7])
dz = (z_im_all.T - s_rec[..., 2]).abs()
dtilt = torch.sqrt((r_im.T - r_rec) ** 2 + (p_im.T - p_rec) ** 2)
mask = torch.cat([torch.ones_like(prior_reset[:, :1]), ~prior_reset], 1).bool()


def first_over(x, thr):
    over = (x > thr) & mask
    t = torch.where(over.any(1), over.float().argmax(1), torch.full((B,), float("nan"), device=dev))
    return t


for name, x, thr in (("height", dz, a.dz), ("tilt", dtilt, a.dtilt)):
    t = first_over(x, thr)
    ok = ~torch.isnan(t)
    q = torch.quantile(t[ok] * dt, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], device=dev)).tolist() if ok.any() else []
    res[f"divergence_{name}"] = {"threshold": thr, "share_diverged_within_H": float(ok.float().mean()),
                                 "time_s_quantiles_10_25_50_75_90": [round(v, 3) for v in q]}
print(json.dumps(res, indent=1))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
