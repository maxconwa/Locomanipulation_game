"""Phase 2: the two LSTM actors trained by backpropagating imagined returns through a frozen world model (SuperMimic
Algorithm A.1's improve step; the design's phase 4), with the reward share's two-head critics fit to GAE targets.

One update:
  1. starts: replay windows of burn_in + horizon steps (training envs); the actors' LSTM states burnt in over the
     first burn_in steps on the recorded observations (with noise), or the recorded h / c at the window's start
     (use_recorded_rnn: data collected with the same policy, phase1_policy_*)
  2. imagine H steps from the state after the burn-in (wm/imagine.py) and step each actor on -mean(J_i) / H, plus
     the guard rails against exploiting the frozen model (policy_combined_v1: imagined J up, real falls 84 / 84):
       trust_weight x the actor mean's squared distance to the recorded behaviour (the data's mean actions a_mean
         where recorded, else its actions) over the burn-in steps: a data-support penalty on data states. With
         use_recorded_rnn the actors are re-run over the burn-in from the recorded LSTM state for it (before
         2026-12-16 the term was silently zero there)
       anchor_weight x the KL (or the means' squared distance, anchor="mse") of each trained actor to a frozen
         reference actor (anchor_init, default the init checkpoint) on the imagined states (Imaginer.ref)
       lr: the actors' learning rate (lower = a smaller step per update)
     Adam (0.9, 0.95), grad-norm clip, then element-wise clip (SuperMimic)
  3. fit each critic's two heads to the rollout's GAE(lambda) returns (critic_epochs x critic_minibatches), the
     targets fixed per rollout
Switches: per-agent freeze (an actor not stepped: the warm start's arms frozen until the gate), the critics'
warm-up (no bootstrap in J for the first critic_warmup updates), value clamps, H. Logged every update: the imagined
return (no bootstrap) against the recorded return over the same H steps from the same starts (the data's own
policy: an exploit shows as an imagined return running away from what any data reached), grad norms, the critic loss.
The recipe's ramps / gate are not hard-coded here: the arm goals' ramp is cfg.imagine.ramp, set by the caller (a
schedule adapter reading the task cfg; phase 5).
"""

from __future__ import annotations

import dataclasses
import json
import os
import time

import torch

from .actors import build_agents, load_checkpoint, save_checkpoint
from .compose import Composer
from .imagine import ImagineCfg, Imaginer, critic_targets
from .model import WorldModel
from .remap import remap_batch, remap_index
from .replay import FIT_KEYS, Replay


@dataclasses.dataclass
class PolicyCfg:
    imagine: ImagineCfg = dataclasses.field(default_factory=ImagineCfg)
    rollouts: int = 4096          # imagined rollouts per update (SuperMimic)
    chunk: int = 1024             # rollouts per backward (gradients accumulated over rollouts / chunk chunks)
    burn_in: int = 16             # replay steps the LSTMs run on before imagining
    use_recorded_rnn: bool = False
    lr: float = 2e-4
    betas: tuple = (0.9, 0.95)
    clip_norm: float = 1.0
    clip_value: float = 0.1       # element-wise, after the norm clip (SuperMimic)
    trust_weight: float = 0.0     # data-support penalty weight (the burn-in's distance to the recorded behaviour)
    anchor_weight: float = 0.0    # weight of the anchor to the reference actors on the imagined states
    anchor: str = "kl"            # "kl" | "mse"
    anchor_init: str = ""         # the reference actors' checkpoint (default: the init checkpoint)
    rerun_burn_in: bool = False   # use_recorded_rnn: start from the recorded LSTM state at the window's step 1 and run
    #                               the current actors over the burn-in (data collected by another policy, e.g. the
    #                               SuperMimic loop's older rounds) instead of taking the recorded state at its end
    freeze: tuple = ()            # agents whose actors are not stepped
    critic_lr: float = 2e-4
    critic_epochs: int = 5
    critic_minibatches: int = 4
    critic_warmup: int = 50       # updates without the bootstrap in J
    value_clamp: tuple | None = (-50.0, 50.0)
    updates: int = 100
    log_every: int = 1
    max_envs: int = 0
    seed: int = 0
    sport_every: int = 0          # > 0 with a schedule: feed the gate sport metrics every this many updates (phase 5)
    save_every: int = 0           # > 0: also write checkpoints/agent_<n>.pt every this many updates


class PolicyTrainer:
    """Holds the world model, the agents, their optimisers and the replay; update() runs one improve step."""

    def __init__(self, wm: WorldModel, data_dir, cfg: PolicyCfg, init_checkpoint: str | None = None,
                 device="cuda", schedule=None):
        """data_dir: a dataset dir, or a list of (path, share, max_envs) (MultiReplay in the model's layout, each
        dataset's own val envs held out; the SuperMimic loop's base data plus its fresh rounds). schedule: a
        wm.schedule.Schedule (the recipe's run cfg and curriculum state): the fall limits, the arm goals' ramp and
        the frozen agents follow it."""
        self.schedule = schedule
        self.cfg, self.dev, self.wm = cfg, device, wm
        torch.manual_seed(cfg.seed)
        self.gen = torch.Generator().manual_seed(cfg.seed)
        keys = FIT_KEYS + (("h_legs", "c_legs", "h_arms", "c_arms") if cfg.use_recorded_rnn else ())
        if isinstance(data_dir, (list, tuple)):
            from .replay import MultiReplay
            self.rb = MultiReplay(list(data_dir), device, 0.0, ("o",), keys, 0.1, cfg.seed, schema=wm.schema)
            self.index = None  # (MultiReplay remaps into the model's layout itself)
        else:
            env_ids, val_ids = Replay.choose_envs(Replay.n_envs_of(data_dir), cfg.max_envs, 0.1, cfg.seed)
            self.rb = Replay.load(data_dir, device, 0.0, ("o",), env_ids=env_ids, keys=keys)
            self.rb.split_envs(val_ids=val_ids)
            self.index = remap_index(wm.schema, self.rb.schema)  # the data in the model's layout (raises on mismatch)
        self.agents = build_agents(wm.schema, cfg.chunk, device)
        if init_checkpoint:
            load_checkpoint(self.agents, init_checkpoint, device)
        noise_meta = self.rb.schema.meta.get("obs_noise")
        from .schedule import termination_cfg
        term = termination_cfg(schedule.cfg) if schedule is not None else None
        self.im = Imaginer(wm, self.agents, cfg.imagine, noise_meta, term,
                           schedule.cfg if schedule is not None else None)
        if schedule is not None:
            cfg.freeze = tuple(sorted(set(cfg.freeze) | set(schedule.frozen())))
        self.uids = self.im.uids
        ref_path = cfg.anchor_init or init_checkpoint
        if cfg.anchor_weight > 0:
            if not ref_path:
                raise ValueError("anchor_weight > 0 needs a reference checkpoint (anchor_init or the init checkpoint)")
            self.ref = load_checkpoint(build_agents(wm.schema, cfg.chunk, device), ref_path, device)
            for ag in self.ref.values():
                for p in list(ag.policy.parameters()) + list(ag.value.parameters()):
                    p.requires_grad_(False)
            self.im.ref = {u: self.ref[u] for u in self.uids if u not in cfg.freeze}
            self.im.anchor = cfg.anchor
        self.opt_actor = {u: torch.optim.Adam(self.agents[u].policy.parameters(), lr=cfg.lr, betas=cfg.betas)
                          for u in self.uids if u not in cfg.freeze}
        self.opt_critic = {u: torch.optim.Adam(self.agents[u].value.parameters(), lr=cfg.critic_lr)
                           for u in self.uids}
        self.compose = Composer(wm.schema)
        self.step = 0

    def _starts(self, n: int):
        c = self.cfg
        k = c.burn_in + c.imagine.horizon
        b = self.rb.sample(n, k, "train", self.gen)
        return b if self.index is None else remap_batch(b, self.index)

    def _recorded(self, b, j):
        return {u: (b[f"h_{u}"][:, j].unsqueeze(0).contiguous(), b[f"c_{u}"][:, j].unsqueeze(0).contiguous())
                for u in self.uids}

    def _burn_in(self, b):
        """The actors' LSTM states after the window's first burn_in steps, and the trust term (the trained actors'
        mean squared distance to the recorded behaviour over the burn-in, with gradients; 0 when trust_weight = 0).
        The recorded LSTM state at window step j is the one the collector acted from at j, on the observation
        recorded after step j - 1 (o[:, j - 1])."""
        c, n = self.cfg, b["s"].shape[0]
        want_trust = c.trust_weight > 0
        if c.use_recorded_rnn and not (want_trust or c.rerun_burn_in):
            return self._recorded(b, c.burn_in), torch.zeros((), device=self.dev)
        target = b["a_mean"] if "a_mean" in b else b["a"]  # the behaviour policy's mean where the data has it
        if c.use_recorded_rnn:  # from the recorded state at step 1, acting on o[:, j - 1]
            rnn, js = self._recorded(b, 1), range(1, c.burn_in)
        else:  # from zeros (legacy alignment: step 0 sees o[:, 0])
            rnn, js = {u: self.agents[u].initial_state(n, self.dev) for u in self.uids}, range(c.burn_in)
        trust = torch.zeros((), device=self.dev)
        for j in js:
            o = self.im.noise(b["o"][:, j - 1]) if j > 0 else self.im.noise(b["o"][:, 0])
            for u in self.uids:
                a0, n_ = self.im.acts[u]
                with torch.set_grad_enabled(want_trust and u in self.opt_actor):
                    _, mean, _, rnn[u] = self.agents[u].act(self.im._o(o, u), rnn[u])
                if want_trust and u in self.opt_actor:
                    trust = trust + ((mean - target[:, j, a0:a0 + n_]) ** 2).mean() / len(js)
            rnn = {u: tuple(x.detach() for x in rnn[u]) for u in self.uids}
        if c.use_recorded_rnn and not c.rerun_burn_in:  # (the pass was for the trust term only)
            rnn = self._recorded(b, c.burn_in)
        return rnn, trust

    def _data_return(self, b):
        """Per agent the recorded discounted return over the H steps after the burn-in (no bootstrap)."""
        c = self.cfg
        j0, H = c.burn_in, c.imagine.horizon
        lam = b["xi"][:, j0, self.im.lam:self.im.lam + 2]
        names = self.wm.schema.meta.get("globals", [])
        ramp = (b["glob"][:, j0:j0 + H, names.index("goal_ramp")] if "glob" in b and "goal_ramp" in names
                else c.imagine.ramp)  # the data's own ramp (the recorded rewards were composed with it)
        rew = self.compose(b["r"][:, j0:j0 + H], b["d"][:, j0:j0 + H], lam.unsqueeze(1), ramp)
        disc = c.imagine.gamma ** torch.arange(H, device=self.dev, dtype=rew.dtype)
        alive = torch.cumprod(torch.cat([torch.ones_like(b["live"][:, :1]), b["live"][:, j0:j0 + H - 1]], 1), 1)
        return {u: (rew[..., i] * disc * alive).sum(1) for i, u in enumerate(self.uids)}

    def update(self) -> dict:
        c, t0 = self.cfg, time.time()
        if self.schedule is not None:  # the recipe's ramp / stds / scale now (the gate is fed by the caller)
            sch = self.schedule
            c.imagine.ramp = sch.goal_ramp(self.step)
            c.imagine.sched = {"lin_std": sch.lin_vel_std(), "ang_std": sch.ang_vel_std(),
                               "accel_scale": sch.action_accel_scale(self.step)}
        boot = 0.0 if self.step < c.critic_warmup else 1.0
        for o in self.opt_actor.values():
            o.zero_grad(set_to_none=True)
        stats = {u: {"J": 0.0, "J_noboot": 0.0, "data": 0.0} for u in self.uids}
        guard = {"trust": 0.0, **{f"{u}/anchor": 0.0 for u in self.im.ref or {}}}
        outs = []
        n_chunks = max(1, c.rollouts // c.chunk)
        for _ in range(n_chunks):
            b = self._starts(c.chunk)
            rnn, trust = self._burn_in(b)
            j = c.burn_in
            out = self.im.rollout(b["s"][:, j], b["o"][:, j - 1], b["xi"][:, j], rnn, boot_weight=boot,
                                  value_clamp=c.value_clamp)
            loss = -sum(out["J"][u].mean() for u in self.uids if u in self.opt_actor) / c.imagine.horizon
            anchor = sum((v.mean() for v in out["anchor"].values()), torch.zeros((), device=self.dev))
            loss = (loss + c.trust_weight * trust + c.anchor_weight * anchor) / n_chunks
            loss.backward()
            guard["trust"] += float(trust) / n_chunks
            for u, v in out["anchor"].items():
                guard[f"{u}/anchor"] += float(v.mean()) / n_chunks
            data = self._data_return(b)
            for u in self.uids:
                stats[u]["J"] += float(out["J"][u].mean()) / n_chunks
                stats[u]["J_noboot"] += float(out["J_noboot"][u].mean()) / n_chunks
                stats[u]["data"] += float(data[u].mean()) / n_chunks
            outs.append(out)
        gn = {}
        for u, o in self.opt_actor.items():
            ps = [p for p in self.agents[u].policy.parameters() if p.grad is not None]
            gn[u] = float(torch.nn.utils.clip_grad_norm_(ps, c.clip_norm))
            torch.nn.utils.clip_grad_value_(ps, c.clip_value)
            o.step()
        closs = self._fit_critics(outs)
        self.step += 1
        row = {"update": self.step, "time": time.time() - t0, "boot": boot, "grad_norm": gn, "critic_loss": closs,
               "alive_end": float(torch.cat([o["alive"][-1] for o in outs]).mean()),
               **{f"{u}/{k}": v for u in self.uids for k, v in stats[u].items()}, **guard}
        return row

    def _fit_critics(self, outs: list) -> dict:
        c = self.cfg
        losses = {}
        for u in self.uids:
            tg = torch.cat([critic_targets(self.im, o)[u] for o in outs], 1)  # (H, B, 2)
            crit = torch.cat([self.im._o(o["obs"][:-1], "critic") for o in outs], 1)
            if c.value_clamp is not None:
                tg = tg.clamp(*c.value_clamp)
            x, y = crit.reshape(-1, crit.shape[-1]), tg.reshape(-1, 2)
            total = 0.0
            for _ in range(c.critic_epochs):
                perm = torch.randperm(len(x), device=x.device)
                for mb in perm.chunk(c.critic_minibatches):
                    v = self.agents[u].values(x[mb])
                    loss = ((v - y[mb]) ** 2).mean()
                    self.opt_critic[u].zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.agents[u].value.parameters(), 1.0)
                    self.opt_critic[u].step()
                    total += float(loss) / (c.critic_epochs * c.critic_minibatches)
            losses[u] = total
        return losses

    def save(self, path: str):
        save_checkpoint(self.agents, path)

    def save_state(self, path: str):
        """Everything a resumed run needs (the SuperMimic loop's segments): agents, optimisers, step, sampler."""
        torch.save({"agents": {u: ag.checkpoint() for u, ag in self.agents.items()},
                    "opt_actor": {u: o.state_dict() for u, o in self.opt_actor.items()},
                    "opt_critic": {u: o.state_dict() for u, o in self.opt_critic.items()},
                    "step": self.step, "gen": self.gen.get_state(), "lr": self.cfg.lr}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load_state(self, path: str):
        st = torch.load(path, map_location=self.dev, weights_only=False)
        for u, ag in self.agents.items():
            _load_agent(ag, st["agents"][u])
        for u, o in self.opt_actor.items():
            if u in st["opt_actor"]:
                o.load_state_dict(st["opt_actor"][u])
                for pg in o.param_groups:  # this run's lr (a lower one may be asked on resume)
                    pg["lr"] = self.cfg.lr
        for u, o in self.opt_critic.items():
            o.load_state_dict(st["opt_critic"][u])
        self.step = int(st["step"])
        self.gen.set_state(st["gen"].cpu())


def _load_agent(a, mods: dict):
    for key, target in (("policy", a.policy), ("value", a.value), ("observation_preprocessor", a.obs_scaler),
                        ("state_preprocessor", a.state_scaler)):
        if mods.get(key):
            target.load_state_dict(mods[key])


def run(wm_path: str, data_dir, out_dir: str, cfg: PolicyCfg, init_checkpoint: str | None = None,
        device="cuda", log=print, run_dir: str | None = None, state_file: str | None = None, resume: bool = False):
    """Train for cfg.updates updates; log.jsonl, checkpoints/agent_<n>.pt (skrl layout), params/ and
    trainer_state.pt in out_dir. resume: continue from out_dir/trainer_state.pt if it exists (agents, critics,
    optimisers, step; cfg.updates more updates; the world model may be a newer one), else start from
    init_checkpoint."""
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    if run_dir and os.path.isdir(os.path.join(run_dir, "params")):  # first: a checkpoint written mid-run already
        # replays as a PPO run (collect.py / the scorecards read <run>/params)
        import shutil
        shutil.copytree(os.path.join(run_dir, "params"), os.path.join(out_dir, "params"), dirs_exist_ok=True)
    wm = WorldModel.load(wm_path, device).eval()
    schedule = None
    if run_dir:
        from .schedule import Schedule
        schedule = Schedule.from_run(run_dir, state_file)
    tr = PolicyTrainer(wm, data_dir, cfg, init_checkpoint, device, schedule)
    state_path = os.path.join(out_dir, "trainer_state.pt")
    if resume and os.path.exists(state_path):
        tr.load_state(state_path)
        log(f"resumed at update {tr.step} with {wm_path}")
    end = tr.step + cfg.updates
    with open(os.path.join(out_dir, "log.jsonl"), "a") as f:
        for _ in range(cfg.updates):
            row = tr.update()
            f.write(json.dumps(row) + "\n")
            f.flush()
            if tr.step % cfg.log_every == 0:
                log(json.dumps(row))
            if cfg.save_every and tr.step % cfg.save_every == 0 and tr.step < end:
                tr.save(os.path.join(out_dir, "checkpoints", f"agent_{tr.step}.pt"))
    # a skrl-style run dir, so scripts/skrl/export_marl.py takes it as a PPO run: checkpoints/agent_<n>.pt and the
    # recipe's params/ (env.yaml, agent.yaml, task.txt) copied from run_dir
    tr.save(os.path.join(out_dir, "checkpoints", f"agent_{tr.step}.pt"))
    tr.save_state(state_path)
    return tr
