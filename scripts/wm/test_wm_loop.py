"""Tests of the SuperMimic loop (wm/loop.py) and the trainer's guard rails (wm/train_policy.py), CPU only, no Isaac:

    python -m pytest scripts/wm/test_wm_loop.py -q

  - real_falls counts the terminated terms per env-minute in a collected dataset
  - the recency-weighted shares of the fresh rounds and their mix with the base data
  - the loop's control flow with a fake process runner: base check, segments with checks, a trip (revert to the last
    checkpoint that passed, the tripped one archived and collected with), refit, the stop after max_trips, resume
  - the guard rails on a real world model and policy data: the trust term is non-zero with use_recorded_rnn (it was
    silently zero) and reaches the actors; the anchor is 0 at the reference and grows (with a gradient) away from it;
    the lr flag; trainer_state round trip
"""

import json
import math
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
import _nosim  # noqa: F401,E402

import pytest  # noqa: E402
import torch  # noqa: E402

from locomanipulation_game.wm.loop import (Loop, LoopCfg, fresh_specs, imagined_returns, mix_specs,  # noqa: E402
                                           real_falls, real_metrics)

torch.set_num_threads(min(8, torch.get_num_threads()))
DONE = ["time_out", "fell", "terrain_out_of_bounds", "golem_estop", "golem_trip_new_legs", "golem_trip_new_arms"]


def _fake_data(out, falls: int, envs=4, steps=60, estops=0):
    os.makedirs(out, exist_ok=True)
    json.dump({"done_terms": DONE, "step_dt": 0.01, "meta": {"terminated_terms": ["fell", "golem_estop"]}},
              open(os.path.join(out, "schema.json"), "w"))
    for i in range(2):
        d = torch.zeros(steps // 2, envs, len(DONE))
        if i == 0:
            d[:falls, 0, 1] = 1.0
            d[:estops, 1, 3] = 1.0
        torch.save({"d": d, "reset": d.amax(-1) > 0}, os.path.join(out, f"chunk_{i:04d}.pt"))
    json.dump({}, open(os.path.join(out, "collect.json"), "w"))


def test_real_falls():
    out = tempfile.mkdtemp()
    _fake_data(out, falls=3, estops=2)
    r = real_falls(out)
    assert r["counts"] == {"fell": 3, "golem_estop": 2}
    assert abs(r["env_minutes"] - 60 * 4 * 0.01 / 60) < 1e-9
    assert abs(r["falls_per_env_min"] - 3 / r["env_minutes"]) < 1e-6
    assert abs(r["terminations_per_env_min"] - 5 / r["env_minutes"]) < 1e-6


def test_shares():
    f = fresh_specs(["r0", "r1", "r2"], 0.5, 0.5, 64)
    assert [p for p, _, _ in f] == ["r0", "r1", "r2"]
    assert abs(sum(s for _, s, _ in f) - 0.5) < 1e-9 and abs(f[2][1] / f[1][1] - 2) < 1e-9 and f[0][2] == 64
    m = mix_specs([("a", 2.0, 0), ("b", 1.0, 0)], f)
    assert abs(sum(s for _, s, _ in m) - 1.0) < 1e-9 and abs(m[0][1] - 1 / 3) < 1e-9
    assert mix_specs([("a", 3.0, 0)], []) == [("a", 1.0, 0)]


class FakeRunner:
    """Plays the processes: train_policy writes agent_<step>.pt and trainer_state.pt (its step), collect.py a dataset
    whose falls follow fall_of(checkpoint), fit.py a model.pt and a report."""

    def __init__(self, fall_of):
        self.fall_of, self.calls = fall_of, []

    def __call__(self, cmd, log_path, env):
        line = " ".join(cmd)
        self.calls.append(line)
        val = lambda flag: cmd[cmd.index(flag) + 1] if flag in cmd else re.search(flag + r" (\S+)", line).group(1)  # noqa: E731
        if "train_policy.py" in line:
            out, n = val("--out"), int(val("--updates"))
            st = os.path.join(out, "trainer_state.pt")
            step = torch.load(st)["step"] if os.path.exists(st) else 0
            os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
            torch.save({"step": step + n}, st)
            torch.save({"step": step + n, "wm": val("--wm")}, os.path.join(out, "checkpoints", f"agent_{step + n}.pt"))
        elif "collect.py" in line:
            ck = val("--checkpoint")
            _fake_data(val("--out"), self.fall_of(ck))
        elif "fit.py" in line:
            out = val("--out")
            os.makedirs(out, exist_ok=True)
            torch.save({}, os.path.join(out, "model.pt"))
            json.dump({"summary": {"value": 0.1, "per_dataset": {}}}, open(os.path.join(out, "report.json"), "w"))
        return 0


def _cfg(out, **kw):
    base = dict(out=out, wm="/x/wm0.pt", init="/x/init/checkpoints/agent_57600.pt", run_dir="", state_file="/x/s.pt",
                goal_pool="/x/pool.pt", base_data=("/x/base:1:2048",), rounds=3, policy_updates=300, check_every=100,
                refit_updates=10, cores="", max_trips=2)
    base.update(kw)
    return LoopCfg(**base)


def test_loop_control_flow():
    out = tempfile.mkdtemp()
    # the base falls 2; agent_100 1 (pass), agent_200 5 (trip) in round 0; every checkpoint passes after that
    seen = {"n": 0}

    def fall_of(ck):
        if "agent_57600" in ck:
            return 2
        if ck.endswith("agent_200.pt") and seen["n"] == 0:
            seen["n"] += 1
            return 5
        return 1
    r = FakeRunner(fall_of)
    st = Loop(_cfg(out), runner=r, log=lambda *_: None).run()
    ev = [json.loads(x) for x in open(os.path.join(out, "loop_log.jsonl"))]
    kinds = [e["event"] for e in ev]
    assert kinds[:6] == ["base_check", "check", "check", "revert", "collect", "refit"], kinds
    assert ev[2]["trip"] and ev[2]["falls_per_env_min"] > ev[2]["base_falls_per_env_min"] and not ev[1]["trip"]
    assert ev[3]["to_step"] == 100
    assert ev[4]["checkpoint"].endswith("agent_200.pt")  # collected with the tripped actors
    assert os.path.exists(os.path.join(out, "policy", "checkpoints", "agent_200_r0_tripped.pt"))
    # round 1 resumes from the reverted state (step 100): 3 passing segments to 400; then round 2; stop on rounds
    assert [e["step"] for e in ev if e["event"] == "check"][2:5] == [200, 300, 400]
    assert kinds[-1] == "stop" and ev[-1]["reason"] == "rounds" and st["round"] == 3
    assert st["wm"].endswith("round_2/wm/model.pt")
    pol = [c for c in r.calls if "train_policy.py" in c]
    assert "--wm /x/wm0.pt" in pol[0] and "round_0/wm/model.pt" in pol[2]  # the refit model from round 1 on
    assert "round_0/data" in pol[2] and "round_0/data" in [c for c in r.calls if "fit.py" in c][1]
    checks = [c for c in r.calls if "collect.py" in c and "--deterministic" in c]
    assert all("--seed 7" in c and "--num_envs 64" in c for c in checks)
    collects = [c for c in r.calls if "collect.py" in c and "--deterministic" not in c]
    assert collects and all("--noise 0.05 0.2 --det_share 0.5" in c for c in collects)  # as phase1_v2f_policy
    # a rerun of a finished loop does nothing
    n = len(r.calls)
    Loop(_cfg(out), runner=r, log=lambda *_: None).run()
    assert len(r.calls) == n


def test_loop_stops_after_trips_and_resumes():
    out = tempfile.mkdtemp()
    r = FakeRunner(lambda ck: 2 if "agent_57600" in ck else 9)  # every checkpoint trips

    class Crash(Exception):
        pass

    calls = {"n": 0}

    def crashing(cmd, log_path, env):  # the first refit crashes: the rerun continues there
        if "fit.py" in " ".join(cmd) and calls["n"] == 0:
            calls["n"] += 1
            return 1
        return r(cmd, log_path, env)
    with pytest.raises(RuntimeError):
        Loop(_cfg(out), runner=crashing, log=lambda *_: None).run()
    st = json.load(open(os.path.join(out, "loop_state.json")))
    assert st["phase"] == "refit" and st["round"] == 0
    st = Loop(_cfg(out), runner=crashing, log=lambda *_: None).run()
    ev = [json.loads(x) for x in open(os.path.join(out, "loop_log.jsonl"))]
    assert ev[-1]["event"] == "stop" and ev[-1]["reason"] == "trips" and st["round"] == 2
    assert [e["to_step"] for e in ev if e["event"] == "revert"] == [0, 0]  # nothing ever passed: the init actors
    assert len([c for c in r.calls if "--deterministic" in c and "agent_57600" in c]) == 1  # the base once


WM = "/home/max/Locomanipulation_game_wm/logs/wm/v3_exact_long/model_best.pt"
PV2 = "/home/max/wm_data/phase1_policy_v2"
RUN = "/home/max/wm_data/ckpts/paperv2d_57600"


def _trainer(**kw):
    for p in (WM, os.path.join(PV2, "chunk_0000.pt"), os.path.join(RUN, "state_57600.pt")):
        if not os.path.exists(p):
            pytest.skip(f"needs {p}")
    from locomanipulation_game.wm.imagine import ImagineCfg
    from locomanipulation_game.wm.model import WorldModel
    from locomanipulation_game.wm.schedule import Schedule
    from locomanipulation_game.wm.train_policy import PolicyCfg, PolicyTrainer
    wm = WorldModel.load(WM, "cpu").eval()
    cfg = PolicyCfg(imagine=ImagineCfg(horizon=3, trunc=0, ckpt_steps=False, sensor_noise=False), rollouts=8, chunk=8,
                    burn_in=4, use_recorded_rnn=True, critic_epochs=1, critic_minibatches=1, **kw)
    sch = Schedule.from_run(RUN, os.path.join(RUN, "state_57600.pt"))
    return PolicyTrainer(wm, [(PV2, 1.0, 12)], cfg, os.path.join(RUN, "checkpoints", "agent_57600.pt"), "cpu", sch)


def test_guard_rails():
    tr = _trainer(trust_weight=1.0, anchor_weight=1.0, lr=1e-5)
    assert set(tr.im.ref) == {"legs"}  # the arms are frozen at this curriculum state: no anchor for them
    assert all(pg["lr"] == 1e-5 for o in tr.opt_actor.values() for pg in o.param_groups)
    b = tr._starts(8)
    rnn, trust = tr._burn_in(b)
    assert float(trust) > 0  # (was 0 with use_recorded_rnn)
    for u in tr.uids:  # the imagination still starts from the recorded state at the burn-in's end
        assert torch.equal(rnn[u][0], b[f"h_{u}"][:, tr.cfg.burn_in].unsqueeze(0))
    pol = tr.agents["legs"].policy
    ps = [p for p in pol.parameters() if p.requires_grad]
    gs = torch.autograd.grad(trust, ps, allow_unused=True)
    assert sum(float(g.abs().sum()) for g in gs if g is not None) > 0
    j = tr.cfg.burn_in
    out = tr.im.rollout(b["s"][:, j], b["o"][:, j - 1], b["xi"][:, j], rnn, boot_weight=0.0)
    assert float(out["anchor"]["legs"].abs().max()) < 1e-6  # at the reference
    with torch.no_grad():
        for p in pol.parameters():
            p.add_(0.05 * torch.randn_like(p))
    out = tr.im.rollout(b["s"][:, j], b["o"][:, j - 1], b["xi"][:, j], rnn, boot_weight=0.0)
    a = out["anchor"]["legs"].mean()
    assert float(a) > 1e-4
    gs = torch.autograd.grad(a, ps, allow_unused=True)
    assert sum(float(g.abs().sum()) for g in gs if g is not None) > 0
    row = tr.update()
    assert row["trust"] > 0 and row["legs/anchor"] > 0
    path = os.path.join(tempfile.mkdtemp(), "trainer_state.pt")
    tr.save_state(path)
    tr2 = _trainer(trust_weight=1.0, anchor_weight=1.0, lr=3e-6)
    tr2.load_state(path)
    assert tr2.step == tr.step == 1
    assert all(torch.equal(p, q) for p, q in zip(tr.agents["legs"].policy.state_dict().values(),
                                                tr2.agents["legs"].policy.state_dict().values()))
    assert all(pg["lr"] == 3e-6 for o in tr2.opt_actor.values() for pg in o.param_groups)


def test_trust_off_keeps_recorded_path():
    tr = _trainer()
    b = tr._starts(8)
    rnn, trust = tr._burn_in(b)
    assert float(trust) == 0 and tr.im.ref is None
    assert torch.equal(rnn["legs"][0], b["h_legs"][:, tr.cfg.burn_in].unsqueeze(0))


def _full_data(out, legs_r=1.0, arms_r=2.0, envs=4, steps=200, reset_at=None):
    """A dataset with the groups real_metrics reads: one reward term per body (constant), lambdas 0, ramp 1, the
    command (1, 0, 0), the root at yaw 90 deg moving at +y in the world (so +x in its frame: perfect tracking)."""
    os.makedirs(out, exist_ok=True)
    g = lambda name, start, size, kind="float": dict(name=name, start=start, size=size, kind=kind, source="")  # noqa: E731
    sg = [g("env.command_manager._terms[base_velocity].vel_command_b", 0, 3), g("physics/root_quat_w", 3, 4, "quat"),
          g("physics/root_lin_vel_w", 7, 3), g("physics/root_ang_vel_w", 10, 3)]
    meta = {"bodies": ["legs", "arms"], "possible_agents": ["legs", "arms"],
            "agent_bodies": {"legs": ["legs"], "arms": ["arms"]}, "reward_share_ramp_agents": [],
            "warm_start_ramp_bodies": [], "lambda_agents": ["legs", "arms"], "terminated_terms": ["fell", "golem_estop"]}
    sch = dict(state_groups=sg, xi_groups=[g("lambdas", 0, 2)], exo_groups=[], action_dims={"legs": 12, "arms": 15},
               reward_terms=["legs/track", "arms/reach"], reward_weights={}, share_terms={"legs": ["legs/track"], "arms": ["arms/reach"]},
               done_terms=DONE, obs_groups={}, step_dt=0.01, termination_penalty=0.0, golem_estop_penalty=0.0,
               meta=meta)
    json.dump(sch, open(os.path.join(out, "schema.json"), "w"))
    s = torch.zeros(steps, envs, 13)
    s[..., 0] = 1.0
    s[..., 3], s[..., 6] = math.cos(math.pi / 4), math.sin(math.pi / 4)  # yaw +90 deg
    s[..., 8] = 1.0
    r = torch.zeros(steps, envs, 2)
    r[..., 0], r[..., 1] = legs_r, arms_r
    reset = torch.zeros(steps, envs, dtype=torch.bool)
    if reset_at is not None:
        reset[reset_at] = True
    half = steps // 2
    for i in range(2):
        sl = slice(i * half, (i + 1) * half)
        torch.save({"s": s[sl], "r": r[sl], "d": torch.zeros(half, envs, len(DONE)), "xi": torch.zeros(half, envs, 2),
                    "ramp": torch.ones(half), "reset": reset[sl]}, os.path.join(out, f"chunk_{i:04d}.pt"))


def test_real_metrics():
    out = tempfile.mkdtemp()
    _full_data(out)
    m = real_metrics(out, horizon=10, gamma=0.9, stride=5)
    geo = sum(0.9 ** k for k in range(10))
    assert abs(m["reward_per_step"]["legs"] - 0.01) < 1e-7 and abs(m["reward_per_step"]["arms"] - 0.02) < 1e-7
    assert abs(m["returns"]["legs"] - 0.01 * geo) < 1e-6 and abs(m["returns"]["arms"] - 0.02 * geo) < 1e-6
    assert abs(m["terms"]["legs/track"] - 0.01) < 1e-7
    t = m["tracking"]
    assert abs(t["cos_v"] - 1.0) < 1e-5 and t["lin_err"] < 1e-5 and t["ang_err"] < 1e-6 and t["moving_share"] == 1.0
    # a reset at every step: each window keeps only its first step's reward
    out2 = tempfile.mkdtemp()
    _full_data(out2, reset_at=slice(None))
    assert abs(real_metrics(out2, horizon=10, gamma=0.9, stride=5)["returns"]["legs"] - 0.01) < 1e-7
    # the old datasets (d / reset only): nothing
    out3 = tempfile.mkdtemp()
    _fake_data(out3, falls=0)
    assert real_metrics(out3) == {}


def test_imagined_returns():
    p = os.path.join(tempfile.mkdtemp(), "log.jsonl")
    with open(p, "w") as f:
        for u in range(1, 7):
            f.write(json.dumps({"update": u, "legs/J_noboot": float(u), "legs/data": 5.0, "arms/J_noboot": 1.0}) + "\n")
        f.write("not json\n")
    im = imagined_returns(p, 3, 6)
    assert im["J_noboot"] == {"arms": 1.0, "legs": 5.0} and im["data"] == {"legs": 5.0}


def test_return_trip_and_gap():
    out = tempfile.mkdtemp()
    lp = Loop(_cfg(out, return_tol=0.05, gap_ratio=2.0), runner=FakeRunner(lambda ck: 0), log=lambda *_: None)
    lp.st["base"] = {"returns": {"legs": 4.0, "arms": 2.0}}
    assert lp._return_trip({"returns": {"legs": 3.9, "arms": 0.1}}) == []  # within 5 %; arms not watched
    assert lp._return_trip({"returns": {"legs": 3.7, "arms": 2.0}}) == ["legs"]
    lp.st["base"] = {"returns": {"legs": -4.0}}
    assert lp._return_trip({"returns": {"legs": -4.1}}) == [] and lp._return_trip({"returns": {"legs": -4.3}}) == ["legs"]
    os.makedirs(lp.policy_dir, exist_ok=True)
    with open(os.path.join(lp.policy_dir, "log.jsonl"), "w") as f:
        for u in range(1, 201):
            f.write(json.dumps({"update": u, "legs/J_noboot": 9.0 if u > 100 else 4.0}) + "\n")
    g = lp._gap({"returns": {"legs": 4.0}}, 100, 200)
    assert g["legs"]["imagined"] == 9.0 and abs(g["legs"]["ratio"] - 2.25) < 1e-9


class GapRunner(FakeRunner):
    """FakeRunner whose datasets carry real_metrics' groups (legs return constant) and whose train_policy writes
    log.jsonl rows with J_noboot = imagined."""

    def __init__(self, imagined):
        super().__init__(lambda ck: 0)
        self.imagined = imagined

    def __call__(self, cmd, log_path, env):
        rc = super().__call__(cmd, log_path, env)
        line = " ".join(cmd)
        if "train_policy.py" in line:
            out = cmd[cmd.index("--out") + 1]
            step = torch.load(os.path.join(out, "trainer_state.pt"))["step"]
            n = int(cmd[cmd.index("--updates") + 1])
            with open(os.path.join(out, "log.jsonl"), "a") as f:
                for u in range(step - n + 1, step + 1):
                    f.write(json.dumps({"update": u, "legs/J_noboot": self.imagined}) + "\n")
        elif "collect.py" in line:
            o = re.search(r"--out (\S+)", line).group(1)
            _full_data(o, steps=200)
        return rc


def test_loop_early_refit_on_gap():
    out = tempfile.mkdtemp()
    # real legs return 0.01 x sum(0.99^k, k < 100) ~ 0.634; imagined 2.0: ratio ~3.2 > 2 every segment
    st = Loop(_cfg(out, rounds=1, policy_updates=400, gap_ratio=2.0, gap_segments=2,
                   policy_args=("--horizon", "100")), runner=GapRunner(2.0), log=lambda *_: None).run()
    ev = [json.loads(x) for x in open(os.path.join(out, "loop_log.jsonl"))]
    kinds = [e["event"] for e in ev]
    assert kinds == ["base_check", "check", "check", "early_refit", "collect", "refit", "stop"], kinds
    assert ev[0]["event"] == "base_check" and ev[1]["gap"]["legs"]["ratio"] > 2 and ev[2]["gap_streak"] == 2
    assert not ev[1]["trip"] and ev[1]["tracking"]["cos_v"] > 0.999 and st["round"] == 1
