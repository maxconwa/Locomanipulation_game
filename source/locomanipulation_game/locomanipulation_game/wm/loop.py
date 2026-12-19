"""The SuperMimic loop (the design's phase 5): improve the actors in imagination, check them in the real simulator,
collect fresh data with them, fine-tune the world model on it, repeat. Isaac and the world-model / policy training
run as separate processes (the GPU is shared): this module only builds their command lines, runs them one after the
other and keeps the loop's state; scripts/wm/supermimic_loop.py is its CLI.

One round:
  improve   train_policy.py --resume, in segments of check_every updates (trainer_state.pt carries the actors, the
            critics, the optimisers and the step across segments and world models), on the base data plus the fresh
            rounds (recency-weighted shares), with the guard rails (trust_weight, anchor_weight, lr)
  check     after each segment (checks/r<round>_agent_<step>/falls.json), a short real rollout of the segment's checkpoint (collect.py --deterministic on a
            few envs, the run's curriculum state and goal pool, a fixed seed); its falls per env-minute against the
            base checkpoint's on the same rollout (measured once, at the start). Above base x (1 + fall_tol): the
            policy phase stops (the round's remaining segments are skipped) and, with on_trip="revert", the actors go
            back to the last checkpoint that passed. Both numbers are logged. The same rollout's real returns,
            per-term rewards and velocity tracking (real_metrics) are logged too; return_tol > 0 also trips on a
            real return below the base's, and gap_ratio > 0 sends the loop to collect + refit early when the
            imagined return (J_noboot) exceeds the real one by that ratio for gap_segments segments in a row.
  collect   collect.py with the round's latest checkpoint (by default the one that tripped, if one did: its data
            shows the model where it was exploited) and the same curriculum state / goal pool
  refit     fit.py --init <current world model> on the base data plus the fresh rounds, refit_updates updates from
            its weights (normalisers kept), constant lr; the new model.pt is the next round's world model
The loop stops after rounds rounds, or after max_trips rounds in a row whose policy phase tripped.
loop_state.json (resumable: a rerun continues after the last completed step) and loop_log.jsonl in out_dir.
"""

from __future__ import annotations

import dataclasses
import glob
import json
import os
import shutil
import subprocess
import time

import torch

WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))  # the worktree
_CONDA_ROOT = next(
    (p for p in ("/home/max/anaconda3", "/home/max/miniconda3") if os.path.isdir(os.path.join(p, "envs", "env_isaaclab"))),
    "/home/max/miniconda3",
)
PY = os.path.join(_CONDA_ROOT, "envs", "env_isaaclab", "bin", "python")
ISAAC_ENV = (f"source {_CONDA_ROOT}/etc/profile.d/conda.sh && conda activate env_isaaclab && "
             "export PYTHONPATH={wt}/source/locomanipulation_game:$PYTHONPATH && "
             "export CL_ASSETS_DIR={wt}/third_party/CL_Assets && cd {wt} && ")


@dataclasses.dataclass
class LoopCfg:
    out: str = ""
    task: str = ""                # optional gym task id (e.g. LocoManip-Marl-Pretrain-v0)
    wm: str = ""                  # the starting world model (model.pt)
    init: str = ""                # the starting actors (a PPO checkpoint: agent_<n>.pt in a run dir)
    run_dir: str = ""             # the recipe's run dir (params/, curriculum state, goal pool)
    state_file: str = ""          # its curriculum state_<step>.pt
    goal_pool: str = ""           # its arm_goal_pool.pt
    base_data: tuple = ()         # "path:share[:max_envs]" each: the data the world model was fitted on
    rounds: int = 5
    policy_updates: int = 400     # N: policy updates per round
    check_every: int = 100        # updates per segment (a real check after each)
    refit_updates: int = 1000     # M: world-model updates per round
    refit_lr: float = 1e-4
    refit_args: tuple = ("--huber", "3", "--window_cap", "50", "--store_half", "o", "--compile")
    fresh_share: float = 0.5      # the fresh rounds' total share (of the policy starts and the refit's batches)
    recency: float = 0.5          # each older round's share x this
    keep_rounds: int = 4          # fresh rounds kept in the replay (RAM)
    fresh_max_envs: int = 0       # envs per fresh round loaded (0: all)
    collect_envs: int = 1024
    collect_steps: int = 1000
    collect_args: tuple = ("--noise_off", "--noise", "0.05", "0.2", "--det_share", "0.5")  # as phase1_v2f_policy: means,
    # half the envs plus N(0, std) with std uniform in [0.05, 0.2] (without --noise the collector samples the policy's own
    # std in every env and --det_share does nothing)
    check_envs: int = 64
    check_steps: int = 2000       # 20 s at 100 Hz: 64 x 20 s = 21 env-minutes
    check_seed: int = 7
    check_args: tuple = ()        # e.g. ("--noise_off",); the base and every checkpoint get the same
    keep_check_data: bool = False
    fall_tol: float = 0.0         # trip when falls/env-min > base x (1 + fall_tol)
    return_tol: float = 0.0       # > 0: also trip when an agent in return_agents scores a real return (real_metrics)
    return_agents: tuple = ("legs",)  # below base - return_tol x |base|
    gap_ratio: float = 0.0        # > 0: imagined J_noboot / real return above this for gap_segments segments in a row
    gap_segments: int = 2         # (any agent in return_agents) -> collect + refit now (the round's rest skipped)
    real_stride: int = 25         # real_metrics' window stride; its horizon / gamma: the policy's (policy_args)
    real_gamma: float = 0.99
    on_trip: str = "revert"       # "revert": continue from the last checkpoint that passed; "keep"
    collect_with: str = "latest"  # "latest": the round's last checkpoint (the tripped one if any); "good"
    max_trips: int = 2            # stop after this many rounds in a row that tripped
    policy_args: tuple = ("--horizon", "100", "--rollouts", "4096", "--chunk", "1024", "--use_recorded_rnn",
                          "--rerun_burn_in")
    trust_weight: float = 0.0
    anchor_weight: float = 0.0
    anchor: str = "kl"
    lr: float = 2e-4
    cores: str = "0-7,9-15"       # FatMan P-cores excluding CPU 8 (past kernel crashes)
    threads: int = 8
    device: str = "cuda"


def real_falls(data_dir: str) -> dict:
    """Terminations per env-minute in a collected dataset (schema.json + chunk_<i>.pt): each terminated term (the
    schema's meta terminated_terms: fell, golem_estop) counted where its done flag is set."""
    sch = json.load(open(os.path.join(data_dir, "schema.json")))
    names, dt = sch["done_terms"], float(sch.get("step_dt", 0.01))
    terms = sch["meta"].get("terminated_terms", ["fell"])
    counts, steps, n_envs = {t: 0 for t in terms}, 0, 0
    for path in sorted(glob.glob(os.path.join(data_dir, "chunk_*.pt"))):
        c = torch.load(path, map_location="cpu", weights_only=False)
        d = c["d"].float()
        steps += d.shape[0]
        n_envs = d.shape[1]
        for t in terms:
            counts[t] += int((d[..., names.index(t)] > 0.5).sum())
    minutes = steps * n_envs * dt / 60.0
    return {"env_minutes": minutes, "envs": n_envs, "steps": steps, "counts": counts,
            "falls_per_env_min": counts.get("fell", 0) / max(minutes, 1e-9),
            "terminations_per_env_min": sum(counts.values()) / max(minutes, 1e-9)}


def _quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """v (..., 3) in the frame of the unit quaternion q (..., 4), (w, x, y, z) as Isaac stores root_quat_w."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v - w * t + torch.cross(u, t, dim=-1)


def _group(groups: list, name: str):
    return next((g for g in groups if g.name == name), None)


def real_metrics(data_dir: str, horizon: int = 100, gamma: float = 0.99, stride: int = 25,
                 move_thr: float = 0.1) -> dict:
    """What the check rollout scored in the real simulator, from the same data as real_falls ({} if the chunks lack
    s / r / xi / ramp):
      returns     per agent, the mean discounted H-step return of windows starting every stride steps, composed as
                  the learner's reward (wm.compose, the rollout's own lambdas and ramp), survival-weighted (no
                  bootstrap): the real counterpart of train_policy's J_noboot (imagined) and "data"
      reward_per_step  per agent, the composed reward per step
      terms       per reward term, its mean per-step contribution (r x step_dt: a body's terms sum to its own reward)
      tracking    cos_v (mean cosine of the commanded and the body-frame planar velocity on steps commanding more
                  than move_thr m/s), lin_err (mean |v_cmd_xy - v_xy|, m/s), ang_err (mean |w_cmd_z - w_z|, rad/s),
                  against vel_command_b over all steps (an approximation of the scorecard's, not its filters)"""
    from .compose import Composer
    from .schema import Schema
    text = open(os.path.join(data_dir, "schema.json")).read()
    paths = sorted(glob.glob(os.path.join(data_dir, "chunk_*.pt")))
    if not paths or "state_groups" not in json.loads(text):
        return {}
    sch = Schema.from_json(text)
    G = {k: _group(sch.state_groups, n) for k, n in (
        ("cmd", "env.command_manager._terms[base_velocity].vel_command_b"), ("quat", "physics/root_quat_w"),
        ("v", "physics/root_lin_vel_w"), ("w", "physics/root_ang_vel_w"))}
    lam_g = _group(sch.xi_groups, "lambdas")
    r_l, d_l, rs_l, lam_l, ramp_l, tr = [], [], [], [], [], {k: [] for k in G}
    for path in paths:
        c = torch.load(path, map_location="cpu", weights_only=False)
        if not all(k in c for k in ("s", "r", "xi", "ramp", "reset")):
            return {}
        r_l.append(c["r"].float()), d_l.append(c["d"].float()), rs_l.append(c["reset"].float())
        ramp_l.append(c["ramp"].float())
        lam_l.append(c["xi"][..., lam_g.start:lam_g.start + 2].float() if lam_g is not None
                     else torch.zeros(*c["r"].shape[:2], 2))
        for k, g in G.items():
            if g is not None:
                tr[k].append(c["s"][..., g.start:g.start + g.size].float())
        del c
    r, d, reset, lam, ramp = (torch.cat(x) for x in (r_l, d_l, rs_l, lam_l, ramp_l))
    agents = list(sch.meta["possible_agents"])
    rew = Composer(sch)(r, d, lam, ramp.view(-1, 1))  # (T, N, n_agents)
    T = rew.shape[0]
    rets = []
    disc = gamma ** torch.arange(horizon, dtype=rew.dtype)
    for t0 in range(0, max(T - horizon + 1, 0), stride):
        alive = torch.cumprod(torch.cat([torch.ones_like(reset[t0:t0 + 1]), 1.0 - reset[t0:t0 + horizon - 1]]), 0)
        rets.append((rew[t0:t0 + horizon] * (disc.view(-1, 1) * alive).unsqueeze(-1)).sum(0))  # (N, n_agents)
    out = {"horizon": horizon, "gamma": gamma, "windows": len(rets) * rew.shape[1],
           "reward_per_step": {a: float(rew[..., i].mean()) for i, a in enumerate(agents)},
           "terms": {n: float(r[..., i].mean()) * sch.step_dt for i, n in enumerate(sch.reward_terms)}}
    if rets:
        R = torch.stack(rets)
        out["returns"] = {a: float(R[..., i].mean()) for i, a in enumerate(agents)}
    if all(tr[k] for k in G):
        cmd, q, v, w = (torch.cat(tr[k]) for k in ("cmd", "quat", "v", "w"))
        vb, wb = _quat_rotate_inv(q, v), _quat_rotate_inv(q, w)
        c2, v2 = cmd[..., :2], vb[..., :2]
        moving = c2.norm(dim=-1) > move_thr
        cos = (c2 * v2).sum(-1) / (c2.norm(dim=-1) * v2.norm(dim=-1)).clamp(min=1e-6)
        out["tracking"] = {"cos_v": float(cos[moving].mean()) if moving.any() else float("nan"),
                           "lin_err": float((c2 - v2).norm(dim=-1).mean()),
                           "ang_err": float((cmd[..., 2] - wb[..., 2]).abs().mean()),
                           "moving_share": float(moving.float().mean())}
    return out


def imagined_returns(log_path: str, lo: int, hi: int) -> dict:
    """Per agent, the mean imagined J_noboot (no critic bootstrap) and the data return ("data") over train_policy's
    log.jsonl rows with lo < update <= hi (the last segment's)."""
    if not os.path.exists(log_path):
        return {}
    rows = []
    for line in open(log_path):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row.get("update"), int) and lo < row["update"] <= hi:
            rows.append(row)
    out = {}
    for key in ("J_noboot", "data", "J"):
        names = {k.split("/")[0] for row in rows for k in row if k.endswith("/" + key)}
        if names:
            out[key] = {u: sum(row[f"{u}/{key}"] for row in rows if f"{u}/{key}" in row)
                        / max(sum(f"{u}/{key}" in row for row in rows), 1) for u in sorted(names)}
    return out


def fresh_specs(rounds: list, fresh_share: float, recency: float, max_envs: int = 0) -> list:
    """[(path, share, max_envs)] for the fresh rounds' data dirs (oldest first): shares recency^age (age 0 the
    newest), normalised to fresh_share in total."""
    if not rounds:
        return []
    w = [recency ** (len(rounds) - 1 - i) for i in range(len(rounds))]
    return [(p, fresh_share * x / sum(w), max_envs) for p, x in zip(rounds, w)]


def mix_specs(base: list, fresh: list) -> list:
    """The base specs scaled to 1 - (the fresh shares) by their own relative shares, then the fresh ones."""
    f = sum(s for _, s, _ in fresh)
    tb = sum(s for _, s, _ in base) or 1.0
    return [(p, (1.0 - f) * s / tb, m) for p, s, m in base] + list(fresh)


def parse_spec(x: str) -> tuple:
    parts = x.split(":")
    return (parts[0], float(parts[1]) if len(parts) > 1 else 1.0, int(parts[2]) if len(parts) > 2 else 0)


def spec_str(s: tuple) -> str:
    return f"{s[0]}:{s[1]:.6g}:{int(s[2])}"


def run_subprocess(cmd: list, log_path: str, env: dict | None = None) -> int:
    """Run cmd (a list; ["bash", "-c", ...] for Isaac) with its output appended to log_path; returns its exit code."""
    with open(log_path, "a") as f:
        f.write(f"\n# {time.strftime('%F %T')} {' '.join(cmd)}\n")
        f.flush()
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL)


class Loop:
    """The loop's driver. runner(cmd, log_path, env) -> exit code runs one step's process (tests pass a fake)."""

    def __init__(self, cfg: LoopCfg, runner=run_subprocess, log=print):
        self.cfg, self.runner, self.log = cfg, runner, log
        os.makedirs(cfg.out, exist_ok=True)
        self.policy_dir = os.path.join(cfg.out, "policy")
        self.state_path = os.path.join(cfg.out, "loop_state.json")
        if os.path.exists(self.state_path):
            self.st = json.load(open(self.state_path))
        else:
            self.st = {"round": 0, "phase": "base_check", "segment": 0, "step": 0, "wm": cfg.wm, "rounds_data": [],
                       "base": None, "good_step": 0, "good_ckpt": cfg.init, "trips_in_a_row": 0, "tripped": False,
                       "latest_ckpt": cfg.init, "done": False}
        self.env = dict(os.environ, OMP_NUM_THREADS=str(cfg.threads), MKL_NUM_THREADS=str(cfg.threads),
                        TORCH_NUM_THREADS=str(cfg.threads))

    # ---- state and logging
    def _save(self):
        tmp = self.state_path + ".tmp"
        json.dump(self.st, open(tmp, "w"), indent=1)
        os.replace(tmp, self.state_path)

    def _event(self, **kw):
        row = {"time": time.strftime("%F %T"), "round": self.st["round"], **kw}
        with open(os.path.join(self.cfg.out, "loop_log.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        self.log(json.dumps(row))

    def _run(self, name: str, cmd: list):
        log_path = os.path.join(self.cfg.out, "logs", f"r{self.st['round']}_{name}.log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        rc = self.runner(cmd, log_path, self.env)
        if rc != 0:
            raise RuntimeError(f"{name} failed (exit {rc}); see {log_path}")

    # ---- command lines
    def _taskset(self) -> list:
        return ["taskset", "-c", self.cfg.cores] if self.cfg.cores else []

    def _isaac(self, args: list) -> list:
        line = ISAAC_ENV.format(wt=WT) + " ".join(["exec"] + self._taskset() + ["python"] + [str(a) for a in args])
        return ["bash", "-c", line]

    def _data_specs(self) -> list:
        c = self.cfg
        fresh = fresh_specs(self.st["rounds_data"][-c.keep_rounds:] if c.keep_rounds else self.st["rounds_data"],
                            c.fresh_share, c.recency, c.fresh_max_envs)
        return mix_specs([parse_spec(x) for x in c.base_data], fresh)

    def cmd_collect(self, ckpt: str, out: str, envs: int, steps: int, seed: int, extra: tuple, deterministic=False):
        c = self.cfg
        args = ["scripts/wm/collect.py", "--headless", "--num_envs", envs, "--steps", steps, "--seed", seed, "--out", out]
        if ckpt:
            args += ["--checkpoint", ckpt]
        if c.task:
            args += ["--task", c.task]
        if c.state_file:
            args += ["--curriculum_state", c.state_file]
        if c.goal_pool:
            args += ["--goal_pool", c.goal_pool]
        if deterministic:
            args += ["--deterministic"]
        return self._isaac(args + list(extra))

    def cmd_policy(self, updates: int) -> list:
        c = self.cfg
        args = [PY, os.path.join(WT, "scripts/wm/train_policy.py"), "--wm", self.st["wm"],
                "--data", *[spec_str(s) for s in self._data_specs()], "--init", c.init, "--out", self.policy_dir,
                "--updates", updates, "--resume", "--device", c.device, "--trust_weight", c.trust_weight,
                "--anchor_weight", c.anchor_weight, "--anchor", c.anchor, "--lr", c.lr, *c.policy_args]
        if c.run_dir:
            args += ["--run_dir", c.run_dir]
        if c.state_file:
            args += ["--state_file", c.state_file]
        return self._taskset() + [str(a) for a in args]

    def cmd_refit(self, out: str) -> list:
        c = self.cfg
        args = [PY, os.path.join(WT, "scripts/wm/fit.py"), "--out", out, "--init", self.st["wm"],
                "--datasets", *[spec_str(s) for s in self._data_specs()], "--updates", c.refit_updates,
                "--lr", c.refit_lr, "--lr_schedule", "const", "--warmup", 0, "--ckpt_every", c.refit_updates,
                "--patience", 0, "--device", c.device, *c.refit_args]
        if c.run_dir:
            args += ["--env_yaml", os.path.join(c.run_dir, "params", "env.yaml")]
        return self._taskset() + [str(a) for a in args]

    # ---- the steps
    def real_check(self, ckpt: str, tag: str) -> dict:
        c = self.cfg
        out = os.path.join(c.out, "checks", tag)
        if os.path.exists(os.path.join(out, "falls.json")):
            return json.load(open(os.path.join(out, "falls.json")))
        shutil.rmtree(out, ignore_errors=True)
        self._run(f"check_{tag}", self.cmd_collect(ckpt, out, c.check_envs, c.check_steps, c.check_seed,
                                                     c.check_args, deterministic=True))
        res = dict(real_falls(out), checkpoint=ckpt)
        res.update(real_metrics(out, self._horizon(), c.real_gamma, c.real_stride))
        if not c.keep_check_data:
            for p in glob.glob(os.path.join(out, "chunk_*.pt")):
                os.remove(p)
        json.dump(res, open(os.path.join(out, "falls.json"), "w"), indent=1)
        return res

    def _horizon(self) -> int:
        a = list(self.cfg.policy_args)
        return int(a[a.index("--horizon") + 1]) if "--horizon" in a else 100

    def _return_trip(self, res: dict) -> list:
        """The agents (return_agents) whose real return fell below base - return_tol x |base|."""
        c, base = self.cfg, self.st["base"]
        if c.return_tol <= 0 or "returns" not in res or "returns" not in base:
            return []
        return [u for u in c.return_agents if u in res["returns"]
                and res["returns"][u] < base["returns"][u] - c.return_tol * abs(base["returns"][u])]

    def _gap(self, res: dict, lo: int, hi: int) -> dict:
        """Per agent: imagined J_noboot over the segment's updates, the real return, their ratio."""
        im = imagined_returns(os.path.join(self.policy_dir, "log.jsonl"), lo, hi).get("J_noboot", {})
        real = res.get("returns", {})
        out = {}
        for u in im:
            if u in real:
                ratio = im[u] / real[u] if real[u] > 1e-9 else (float("inf") if im[u] > real[u] else 1.0)
                out[u] = {"imagined": im[u], "real": real[u], "ratio": ratio}
        return out

    def _ckpt(self, step: int) -> str:
        return os.path.join(self.policy_dir, "checkpoints", f"agent_{step}.pt")

    def run(self):
        c, st = self.cfg, self.st
        if c.policy_updates % c.check_every:
            raise ValueError("policy_updates must be a multiple of check_every")
        n_seg = c.policy_updates // c.check_every
        while not st["done"]:
            if st["phase"] == "base_check":
                st["base"] = self.real_check(c.init, "base")
                self._event(event="base_check", falls_per_env_min=st["base"]["falls_per_env_min"],
                            counts=st["base"]["counts"], env_minutes=st["base"]["env_minutes"])
                st["phase"] = "improve"
                self._save()
            elif st["phase"] == "improve":
                if (c.return_tol > 0 or c.gap_ratio > 0) and "returns" not in st["base"]:
                    # (a loop started before real_metrics: its base check has no returns; measure it again)
                    if os.path.exists(os.path.join(c.out, "checks", "base", "falls.json")):
                        os.remove(os.path.join(c.out, "checks", "base", "falls.json"))
                    st["base"] = self.real_check(c.init, "base")
                    self._event(event="base_check", rerun=True, falls_per_env_min=st["base"]["falls_per_env_min"],
                                counts=st["base"]["counts"], returns=st["base"].get("returns"),
                                tracking=st["base"].get("tracking"))
                    self._save()
                if st["segment"] >= n_seg:
                    st["phase"] = "collect"
                    self._save()
                    continue
                self._run(f"policy_s{st['segment']}", self.cmd_policy(c.check_every))
                st["step"] += c.check_every
                ck = self._ckpt(st["step"])
                st["latest_ckpt"] = ck
                res = self.real_check(ck, f"r{st['round']}_agent_{st['step']}")
                base = st["base"]["falls_per_env_min"]
                limit = base * (1.0 + c.fall_tol)
                fall_trip = res["falls_per_env_min"] > limit
                ret_trip = self._return_trip(res)
                trip = fall_trip or bool(ret_trip)
                gap = self._gap(res, st["step"] - c.check_every, st["step"])
                gap_hit = c.gap_ratio > 0 and any(gap.get(u, {}).get("ratio", 0.0) > c.gap_ratio
                                                  for u in c.return_agents)
                st["gap_streak"] = st.get("gap_streak", 0) + 1 if gap_hit else 0
                self._event(event="check", step=st["step"], wm=st["wm"], falls_per_env_min=res["falls_per_env_min"],
                            base_falls_per_env_min=base, limit=limit, counts=res["counts"],
                            base_counts=st["base"]["counts"], env_minutes=res["env_minutes"], trip=trip,
                            fall_trip=fall_trip, return_trip=ret_trip, returns=res.get("returns"),
                            base_returns=st["base"].get("returns"), tracking=res.get("tracking"),
                            base_tracking=st["base"].get("tracking"), gap=gap, gap_streak=st["gap_streak"])
                state = os.path.join(self.policy_dir, "trainer_state.pt")
                if trip:
                    st["tripped"] = True
                    keep = ck.replace(".pt", f"_r{st['round']}_tripped.pt")  # (a later segment may rewrite agent_<n>)
                    shutil.copy(ck, keep)
                    st["tripped_ckpts"] = st.get("tripped_ckpts", []) + [keep]
                    if c.on_trip == "revert" and os.path.exists(state + ".good"):
                        shutil.copy(state + ".good", state)
                        self._event(event="revert", to_step=st["good_step"])
                        st["step"] = st["good_step"]
                    elif c.on_trip == "revert":  # nothing passed yet: back to the init actors (a fresh trainer)
                        os.remove(state)
                        self._event(event="revert", to_step=0)
                        st["step"] = 0
                    st["phase"] = "collect"
                else:
                    shutil.copy(state, state + ".good")
                    st["good_step"], st["good_ckpt"] = st["step"], ck
                    st["segment"] += 1
                    if gap_hit and st["gap_streak"] >= c.gap_segments and st["segment"] < n_seg:
                        self._event(event="early_refit", step=st["step"], gap_streak=st["gap_streak"])
                        st["phase"] = "collect"
                if st["phase"] == "collect":
                    st["gap_streak"] = 0  # (the next model's gap counts afresh)
                self._save()
            elif st["phase"] == "collect":
                ck = st["latest_ckpt"] if c.collect_with == "latest" else st["good_ckpt"]
                out = os.path.join(c.out, f"round_{st['round']}", "data")
                if not os.path.exists(os.path.join(out, "collect.json")):
                    shutil.rmtree(out, ignore_errors=True)
                    self._run("collect", self.cmd_collect(ck, out, c.collect_envs, c.collect_steps,
                                                          1000 + st["round"], c.collect_args))
                st["rounds_data"].append(out)
                self._event(event="collect", checkpoint=ck, data=out)
                st["phase"] = "refit"
                self._save()
            elif st["phase"] == "refit":
                out = os.path.join(c.out, f"round_{st['round']}", "wm")
                self._run("refit", self.cmd_refit(out))
                st["wm"] = os.path.join(out, "model.pt")
                rep = os.path.join(out, "report.json")
                summ = json.load(open(rep)).get("summary", {}) if os.path.exists(rep) else {}
                self._event(event="refit", wm=st["wm"], metric=summ.get("value"),
                            per_dataset={k: v.get("cont_nmse_1_pooled") for k, v in summ.get("per_dataset", {}).items()})
                st["trips_in_a_row"] = st["trips_in_a_row"] + 1 if st["tripped"] else 0
                st["round"] += 1
                st["segment"], st["tripped"] = 0, False
                st["phase"] = "improve"
                if st["round"] >= c.rounds or (c.max_trips and st["trips_in_a_row"] >= c.max_trips):
                    st["done"] = True
                    self._event(event="stop", reason="rounds" if st["round"] >= c.rounds else "trips",
                                good_ckpt=st["good_ckpt"])
                self._save()
        return st
