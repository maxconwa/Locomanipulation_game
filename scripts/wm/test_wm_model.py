"""Tests of the model side (wm/synthetic.py, wm/replay.py, wm/model.py, wm/fit.py) on synthetic data, no Isaac:

    python -m pytest scripts/wm/test_wm_model.py -q      (or: python scripts/wm/test_wm_model.py)

  - the synthetic dataset follows the schema's on-disk format and its step is exactly reproducible from (s, a, xi, exo)
  - windows never cross a reset (a reset only at a window's last step, masked there), the val split is by env, extra
    chunk keys are carried, FIFO mode keeps the newest steps
  - the quaternion / angle / bool / int handling round-trips (apply(s, targets(s, s')) == s')
  - save/load of model + normalisers round-trips bit for bit
  - step() is differentiable end to end (a reward term's gradient reaches the action, also through s')
  - the per-group table flags a scrambled (missing-state) group
  - a short fit drives every continuous state group, reward term and obs group to near-zero 1-step error
"""

import dataclasses
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
import _nosim  # noqa: F401,E402

import pytest  # noqa: E402
import torch  # noqa: E402

from locomanipulation_game.wm import synthetic  # noqa: E402
from locomanipulation_game.wm.fit import FitCfg, evaluate, fit  # noqa: E402
from locomanipulation_game.wm.model import WorldModel  # noqa: E402
from locomanipulation_game.wm.replay import Replay  # noqa: E402
from locomanipulation_game.wm.schema import Schema  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
_TMP = tempfile.mkdtemp(prefix="wm_test_")
DATA = os.path.join(_TMP, "syn")


def _data():
    if not os.path.exists(os.path.join(DATA, "schema.json")):
        synthetic.generate(DATA, n_envs=128, steps=1500, chunk_len=400)
    return DATA


def test_synthetic_format_and_determinism():
    d = _data()
    sch = Schema.from_json(open(os.path.join(d, "schema.json")).read())
    c = torch.load(os.path.join(d, "chunk_0.pt"))
    T, N = c["reset"].shape
    for key, dim in (("s", sch.state_dim), ("a", sch.action_dim), ("xi", sch.xi_dim), ("exo", sch.exo_dim),
                     ("r", len(sch.reward_terms)), ("d", len(sch.done_terms)), ("o", sch.obs_dim)):
        assert c[key].shape == (T, N, dim), key
    env = synthetic.SyntheticEnv(1)
    s1, r, dd, o = env.dynamics(c["s"][0], c["a"][0], c["xi"][0], c["exo"][0], env.A, env.C)
    live = ~c["reset"][0]
    assert torch.allclose(s1[live], c["s"][1][live]) and torch.allclose(r, c["r"][0]) and torch.allclose(o[live], c["o"][0][live])
    assert c["reset"].any() and (c["xi"][1:] != c["xi"][:-1]).any(-1)[~c["reset"][:-1]].sum() == 0  # xi only at resets


def test_windows_never_cross_resets():
    rb = Replay.load(_data(), DEV)
    rb.split_envs(0.25, 0)
    k = 8
    b = rb.sample(4096, k, "train", torch.Generator().manual_seed(0))
    assert b["s"].shape[1] == k + 1 and b["a"].shape[1] == k and "h_legs" in b and "a_applied" in b
    reset = 1 - b["live"]
    assert reset[:, :-1].sum() == 0 and reset[:, -1].sum() > 0  # resets only at the last step, and some are sampled
    # the episode step counter rises by exactly 1 over the window's states (it resets to 0 in a new episode)
    step = b["s"][..., 22]
    assert torch.all(step[:, 1:k] - step[:, :k - 1] == 1)
    # xi constant within the window
    assert torch.all(b["xi"] == b["xi"][:, :1])
    st = rb.starts(k, "val")
    assert rb.val_envs[st[:, 1]].all() and not rb.val_envs[rb.starts(k, "train")[:, 1]].any()


def test_fifo_mode():
    rb = Replay({"s": (2,), "reset": ()}, n_envs=3, capacity=5, device="cpu")
    for t in range(12):
        rb.append({"s": torch.full((3, 2), float(t)), "reset": torch.tensor([t == 9, False, False])})
    assert rb.size == 5
    st = rb.starts(2, "all")
    b = rb.gather(st, 2)
    assert set(b["s"][:, 0, 0].tolist()) == {7.0, 8.0, 9.0} and torch.all(b["s"][:, 1:, 0] - b["s"][:, :-1, 0] == 1)
    env0 = b["s"][st[:, 1] == 0, 0, 0].tolist()
    assert 8.0 in env0 and 9.0 not in env0  # env 0 reset at step 9: window [8, 9] ends at the reset (ok), [9, 10] crosses


def test_load_subsets_and_switches():
    """choose_envs keeps one validation set for every subset size; load(env_ids, keys) stores only those; a model with
    every switch on runs (a_mean / golem off here: the synthetic schema lists neither)."""
    e1, v1 = Replay.choose_envs(128, 64, 0.1, 0)
    e2, v2 = Replay.choose_envs(128, 0, 0.1, 0)
    assert torch.equal(v1, v2) and len(e1) == 64 and len(e2) == 128 and torch.isin(v1, e1).all()
    rb = Replay.load(_data(), DEV, env_ids=e1, keys=("s", "reset", "a", "xi", "exo", "r", "d", "o"))
    rb.split_envs(val_ids=v1)
    assert rb.n_envs == 64 and "h_legs" not in rb.data and rb.val_envs.sum() == len(v1)
    full = Replay.load(_data(), DEV)
    b, bf = rb.gather(torch.tensor([[10, 3]]), 4), full.gather(torch.tensor([[10, int(e1[3])]]), 4)
    assert torch.equal(b["s"], bf["s"]) and torch.equal(b["xi"], bf["xi"])
    m = WorldModel(rb.schema, hidden=(64,), drop_const=True, in_clip=5.0, xi_dropout=0.1, xi_noise=0.1,
                   bool_loss="flip", done_loss="balanced", linear_skip=True).to(DEV)
    assert not m.cfg["a_mean"] and m.n_golem == 0
    b = rb.sample(256, 2)
    m.update_normalisers({"s": b["s"][:, :2], **{k: b[k][:, 0] for k in ("a", "xi", "exo", "r", "o", "d", "live")}})
    p = m(b["s"][:, 0], b["a"][:, 0], b["xi"][:, 0], b["exo"][:, 0], augment=True)
    loss = m.losses(p, b["s"][:, 0], b["s"][:, 1], b["r"][:, 0], b["d"][:, 0], b["o"][:, 0], b["live"][:, 0])
    sum(v.mean() for v in loss.values()).backward()
    assert m.trunk.skip.weight.grad is not None


def test_exo_overwrite():
    """On a step whose draw flag fired, the overwritten group's next value is the exo value exactly, with no loss."""
    rb = Replay.load(_data(), DEV)
    m = WorldModel(rb.schema, hidden=(64,)).to(DEV)
    assert m.n_ow == 1 and m.ow_names[0][1] == "cmd/value"
    st = rb.starts(1, "all")
    b = rb.gather(st, 1)
    flag = b["exo"][:, 0, 3] > 0.5
    assert flag.sum() > 10
    b = {k: v[flag] for k, v in b.items()}
    p = m(b["s"][:, 0], b["a"][:, 0], b["xi"][:, 0], b["exo"][:, 0])
    g = next(g for g in rb.schema.state_groups if g.name == "cmd/value")
    live = b["live"][:, 0] > 0
    assert torch.equal(p["s_next"][live, g.start:g.start + 3], b["s"][live, 1, g.start:g.start + 3])
    assert p["ow_err"].sum(-1).eq(3).all() and m.draw_fired(b["exo"][:, 0]).all()


V3 = "/home/max/wm_data/phase1_noiseoff_v3"


def test_dls_exact_mode():
    """dls_hint="exact": on the TRUE next root pose the task's per-step arm update reproduces the recorded believed_b,
    seed_q and seed_error (non-draw steps), the model's exact columns carry no loss, and gradients are finite.
    Skipped without the v3 data or the robot assets (outside the worktree)."""
    import pytest
    from locomanipulation_game.wm.dls_hint import ArmIKCfg
    if not (os.path.exists(os.path.join(V3, "chunk_0003.pt")) and os.path.exists(ArmIKCfg.urdf)):
        pytest.skip("needs v3 data and CL_Assets")
    sch = Schema.from_json(open(os.path.join(V3, "schema.json")).read())
    m = WorldModel(sch, hidden=(64,), dls_hint="exact").to(DEV)
    c = torch.load(os.path.join(V3, "chunk_0003.pt"), mmap=True, map_location="cpu")
    s0, s1 = c["s"][10, :512].float().to(DEV), c["s"][11, :512].float().to(DEV)
    fa = next(g for g in sch.exo_groups if g.name == "exo/arm_targets/resampled").start
    nd = (~c["reset"][10, :512] & (c["exo"][10, :512, fa] < 0.5)).to(DEV)
    H = m.hint
    b1, q1, e1 = H.exact_next(s0, s1)
    assert (b1 - s1[:, H.b0:H.b0 + 14])[nd].abs().max() < 1e-4
    assert (e1[:, 0] - s1[:, H._g["seed_error"]])[nd].abs().max() < 0.01
    d = (s1 - s0)[nd, H.q0:H.q0 + 15]
    err = (q1 - s1[:, H.q0:H.q0 + 15])[nd]
    v = d.var(0)
    assert float((err.pow(2).mean(0)[v > 0] / v[v > 0]).mean()) < 0.01
    sx = s1.clone().requires_grad_(True)
    _, q1, _ = H.exact_next(s0, sx)
    q1.sum().backward()
    assert torch.isfinite(sx.grad).all() and sx.grad.abs().sum() > 0
    pg = next(g for g in sch.state_groups if g.name == "env.action_manager._terms[arm_pos]._posture")
    live = (~c["reset"][10, :512]).to(DEV)
    assert (H.posture_next(s0) - s1[:, pg.start:pg.start + 15])[live].abs().max() < 1e-6
    assert m.exact_err.sum() == 45 and len(m.exact_cols) == 45


def test_exact_buffers():
    """exact_buffers: on the TRUE next state the reward-sample buffers' shift + new sample reproduce the recorded ones
    (velocities ~1e-6, feet_pass from leg FK ~3e-5 m), counts exact; the model splices them in, off the loss, with
    finite gradients. Skipped without the v3 data or the robot assets."""
    import pytest
    from locomanipulation_game.wm.exact_buffers import URDF, ExactBuffers
    if not (os.path.exists(os.path.join(V3, "chunk_0003.pt")) and os.path.exists(URDF)):
        pytest.skip("needs v3 data and CL_Assets")
    sch = Schema.from_json(open(os.path.join(V3, "schema.json")).read())
    c = torch.load(os.path.join(V3, "chunk_0003.pt"), mmap=True, map_location="cpu")
    live = ~c["reset"][10, :512]
    s0, s1 = c["s"][10, :512].float()[live].to(DEV), c["s"][11, :512].float()[live].to(DEV)
    eb = ExactBuffers(sch).to(DEV)
    eb.cols = eb.cols.to(DEV)
    assert len(eb.groups) == 8
    assert (eb.next(s0, s1) - s1[:, eb.cols]).abs().max() < 1e-4
    m = WorldModel(sch, hidden=(64,), exact_buffers=True).to(DEV)
    sx = s1.clone().requires_grad_(True)
    out = m.exact_buf.next(s0, sx)
    out.sum().backward()
    assert torch.isfinite(sx.grad).all() and sx.grad.abs().sum() > 0
    assert int(m.exact_err.sum()) == len(eb.cols)


def test_kind_roundtrip():
    rb = Replay.load(_data(), DEV)
    m = WorldModel(rb.schema, hidden=(64,)).to(DEV)
    b = rb.sample(2048, 1, "all")
    s0, s1, live = b["s"][:, 0], b["s"][:, 1], b["live"][:, 0] > 0
    tc, tb = m.layout.targets(s0, s1)
    logit = (tb * 2 - 1) * 10
    rec = m.layout.apply(s0, tc, logit, round_int=True)
    err = (rec - s1)[live]
    q = m.layout.quat.reshape(-1)
    err[:, q] = torch.minimum(err[:, q].abs(), (rec + s1)[live][:, q].abs())  # q and -q are the same rotation
    assert err.abs().max() < 1e-4, err.abs().amax(0)


def test_save_load_and_grad():
    rb = Replay.load(_data(), DEV)
    m = WorldModel(rb.schema, hidden=(128, 128)).to(DEV)
    b = rb.sample(512, 1, "all")
    m.update_normalisers({"s": b["s"], **{k: b[k][:, 0] for k in ("a", "xi", "exo", "r", "o", "live")}})
    path = os.path.join(_TMP, "m.pt")
    m.save(path)
    m2 = WorldModel.load(path, DEV)
    args = (b["s"][:, 0], b["a"][:, 0], b["xi"][:, 0], b["exo"][:, 0])
    for x, y in zip(m.step(*args), m2.step(*args)):
        assert torch.equal(x, y)
    assert torch.equal(m2.norm_delta.std, m.norm_delta.std) and m2.norm_r.count == m.norm_r.count
    # gradient from one reward term back to the action, through two imagined steps
    a = b["a"][:8, 0].clone().requires_grad_(True)
    s = b["s"][:8, 0]
    s1, _, _, _ = m.step(s, a, b["xi"][:8, 0], b["exo"][:8, 0])
    _, r, done, o = m.step(s1, torch.zeros_like(a), b["xi"][:8, 0], b["exo"][:8, 0])
    r[:, 0].sum().backward()
    assert a.grad is not None and a.grad.abs().sum() > 0 and torch.isfinite(a.grad).all()


def test_fit_reaches_near_zero():
    cfg = FitCfg(updates=300, batches_per_update=10, batch=1024, hidden=(1024, 1024, 1024), eval_every=100,
                 eval_windows=4096, norm_windows=50_000)
    model, rep = fit(_data(), os.path.join(_TMP, "fit"), cfg, DEV, log=lambda *_: None)
    # continuous groups: near-zero nMSE; bool latches (rare sharp thresholds of the next state, flip rate ~0.5%): a
    # small absolute flip-error rate (their nMSE, error / flip rate, converges much more slowly)
    bad = [(r["group"], r["nmse_1"]) for r in rep["state"] if r["kind"] != "bool" and r["nmse_1"] > 0.15]
    assert not bad, bad
    assert all(r["err_rate"] < 0.03 for r in rep["state"] if r["kind"] == "bool"), rep["state"]
    # legs/fall (-200, 0.3% of steps, a sharp threshold) is the rare-event term: not required to fit here; arms/freeze
    # follows the latch
    assert all(r["nmse_1"] < 0.1 for r in rep["reward"] if r["term"] != "legs/fall"), rep["reward"]
    assert all(r["nmse_1"] < 0.05 for r in rep["obs"]), rep["obs"]
    assert os.path.exists(os.path.join(_TMP, "fit", "report.png"))



def test_missing_state_detector():
    """Scramble one group (ctrl/integral: each env gets another env's integral trajectory, so it is no longer a function
    of this env's state) and check the per-group table flags exactly that group."""
    cfg = FitCfg(updates=100, batches_per_update=10, batch=1024, hidden=(512, 512, 512), eval_every=100,
                 eval_windows=4096, norm_windows=50_000)
    nmse = {}
    for scramble in (False, True):
        rb = Replay.load(_data(), DEV)
        if scramble:
            g = next(g for g in rb.schema.state_groups if g.name == "ctrl/integral")
            cols = slice(g.start, g.start + g.size)
            perm = torch.randperm(rb.n_envs, generator=torch.Generator().manual_seed(0)).to(rb.storage)
            rb.data["s"][:, :, cols] = rb.data["s"][:, perm, cols]
        _, rep = fit(_data(), os.path.join(_TMP, f"fit_scramble{int(scramble)}"), cfg, DEV, rb=rb, log=lambda *_: None)
        nmse[scramble] = {r["group"]: r["nmse_1"] for r in rep["state"]}
        if scramble:
            cont = [r for r in rep["state"] if r["kind"] != "bool"]
            assert cont[0]["group"] == "ctrl/integral", cont[:3]  # the worst continuous group
    assert nmse[True]["ctrl/integral"] > 5 * nmse[False]["ctrl/integral"], (nmse[False], nmse[True])
    assert nmse[True]["ctrl/integral"] > 0.3, nmse[True]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_exact_dls_ramp():
    """The exact arm update's torso range follows the arm goals' ramp (the task's torso_bounds): at ramp 0 the torso
    stays at its default angle, at ramp 1 it may move; per-row ramps pick per row. The replay carries the per-step
    globals. Skipped without v3 / the assets."""
    import pytest
    from locomanipulation_game.wm.dls_hint import ArmIKCfg, DLSHint
    if not (os.path.exists(os.path.join(V3, "chunk_0003.pt")) and os.path.exists(ArmIKCfg.urdf)):
        pytest.skip("needs v3 data and CL_Assets")
    sch = Schema.from_json(open(os.path.join(V3, "schema.json")).read())
    h = DLSHint(sch, "cpu")
    lo0, hi0 = h.bounds(0.0)
    assert lo0[0] == hi0[0] == h.cfg.torso_q and torch.equal(lo0[1:], h.low[1:])
    assert torch.equal(h.bounds(1.0)[0], h.low)
    c = torch.load(os.path.join(V3, "chunk_0003.pt"), mmap=True, map_location="cpu")
    s0, s1 = c["s"][10, :256].float(), c["s"][11, :256].float()
    _, q_full, _ = h.exact_next(s0, s1, False, 1.0)
    _, q_held, _ = h.exact_next(s0, s1, False, 0.0)
    on = (s0[:, h.arm] > 0.5) & (s0[:, h.rest] < 0.5)
    assert torch.all(q_held[on, 0] == h.cfg.torso_q) and (q_full[on, 0] != h.cfg.torso_q).any()
    mixed = torch.where(torch.arange(256) % 2 == 0, 0.0, 1.0)
    _, q_mix, _ = h.exact_next(s0, s1, False, mixed)
    assert torch.equal(q_mix[0::2], q_held[0::2]) and torch.equal(q_mix[1::2], q_full[1::2])
    rb = Replay.load(V3, "cpu", env_ids=torch.arange(8), keys=("s", "reset", "a", "xi", "exo", "r", "d", "o"))
    b = rb.sample(16, 4)
    gi = sch.meta["globals"].index("goal_ramp")
    assert b["glob"].shape == (16, 4, len(sch.meta["globals"])) and torch.all(b["glob"][..., gi] == 1.0)


def test_exact_rewards():
    """exact_rewards: on the true states the task's formulas give the recorded track_lin_vel_xy / track_ang_vel_z /
    action_accel (the command as of t, the buffers at t+1, the stds from the recorded kernel stages, the mean action);
    the model splices them in when given the schedule and keeps them off the reward loss."""
    import pytest
    from locomanipulation_game.wm.model import ExactRewards
    from locomanipulation_game.wm.schedule import load_env_yaml
    env_yaml = "/home/max/wm_data/ckpts/paperv2d_57600/params/env.yaml"
    for data in (V3, "/home/max/wm_data/phase1_policy_v2"):
        if not (os.path.exists(os.path.join(data, "chunk_0006.pt")) and os.path.exists(env_yaml)):
            pytest.skip("needs the datasets and the PaperV2d run cfg")
        sch = Schema.from_json(open(os.path.join(data, "schema.json")).read())
        bv = load_env_yaml(env_yaml)["commands"]["base_velocity"]
        c = torch.load(os.path.join(data, "chunk_0006.pt"), mmap=True, map_location="cpu")
        live = ~c["reset"][:-1, :256]
        s0, s1 = c["s"][:-1, :256].float()[live], c["s"][1:, :256].float()[live]
        r, am = c["r"][:-1, :256].float()[live], c["a_mean"][:-1, :256].float()[live]
        g = c["glob"][:-1].float().unsqueeze(1).expand(-1, 256, -1)[live]
        gn = sch.meta["globals"]
        sched = {"lin_std": torch.tensor(bv["lin_vel_stds"])[g[:, gn.index("lin_kernel_stage")].long()],
                 "ang_std": torch.tensor(bv["ang_vel_stds"])[g[:, gn.index("ang_kernel_stage")].long()],
                 "accel_scale": g[:, gn.index("action_accel_scale")]}
        ex = ExactRewards(sch)
        assert (ex(s0, s1, am, sched) - r[:, ex.cols]).abs().max() < 1e-4
    m = WorldModel(sch, hidden=(64,), exact_rewards=True, lin_vel_stds=bv["lin_vel_stds"], ang_vel_stds=bv["ang_vel_stds"])
    assert int((~m.r_keep).sum()) == 3


def test_multi_replay():
    """MultiReplay: several datasets in the first one's layout (remapped by name), shares respected, each dataset's own
    val envs, the per-step globals carried."""
    import pytest
    from locomanipulation_game.wm.replay import MultiReplay
    pv2 = "/home/max/wm_data/phase1_policy_v2"
    if not all(os.path.exists(os.path.join(p, "chunk_0000.pt")) for p in (V3, pv2)):
        pytest.skip("needs v3 and policy_v2")
    rb = MultiReplay([(V3, 3.0, 16), (pv2, 1.0, 16)], "cpu", store_half=("o",))
    assert rb.shares == [0.75, 0.25] and rb.schema.to_json() == rb.parts[0].schema.to_json()
    from locomanipulation_game.wm.replay import _fixed_counts
    assert _fixed_counts(2048, [0.5, 0.25, 0.25]) == [1024, 512, 512] and sum(_fixed_counts(1001, [0.3, 0.7])) == 1001
    b = rb.sample(400, 4, "train", torch.Generator().manual_seed(0))
    assert b["s"].shape == (400, 5, rb.schema.state_dim) and b["glob"].shape[:2] == (400, 4)
    st = rb.starts(4, "val")
    assert set(st[:, 0].tolist()) == {0, 1}
    for i, part in enumerate(rb.parts):
        assert part.val_envs[st[st[:, 0] == i, 2]].all()
    # a policy_v2 window, remapped: its mean_actions group sits where v3 keeps it
    g = next(x for x in rb.schema.state_groups if x.name == "env.mean_actions.action")
    gp = next(x for x in rb.parts[1].schema.state_groups if x.name == "env.mean_actions.action")
    one = rb.gather(torch.tensor([[1, 5, 3]]), 2)
    raw = rb.parts[1].gather(torch.tensor([[5, 3]]), 2)
    assert torch.equal(one["s"][..., g.start:g.start + g.size], raw["s"][..., gp.start:gp.start + gp.size])


def test_guarded_metric_and_resume():
    """The checkpoint metric: per dataset (MultiReplay.views, each on its own val envs) the mean over continuous groups
    of the pooled group nMSE (= mean MSE / mean variance over the group's dims), share-weighted; a ckpt.pt saved under
    another metric re-baselines best / patience on resume."""
    from locomanipulation_game.wm.fit import METRIC, guarded_metric
    from locomanipulation_game.wm.replay import MultiReplay
    d2 = os.path.join(_TMP, "syn2")
    if not os.path.exists(os.path.join(d2, "schema.json")):
        synthetic.generate(d2, n_envs=64, steps=600, chunk_len=300, seed=1)
    cfg = FitCfg(updates=4, batch=128, hidden=(64, 64), eval_every=2, eval_windows=512, norm_windows=5_000,
                 ckpt_every=2, ckpt_windows=512, datasets=[_data() + ":3:64", d2 + ":1:64"])
    out, logs = os.path.join(_TMP, "fit_gm"), []
    model, rep = fit(None, out, cfg, "cpu", log=logs.append)
    sv = rep["summary"]
    assert sv["metric"] == METRIC and set(sv["per_dataset"]) == {"syn", "syn2"}
    assert abs(sv["value"] - sum(d["share"] * d["cont_nmse_1_pooled"] for d in sv["per_dataset"].values())) < 1e-9
    assert [d["share"] for d in sv["per_dataset"].values()] == [0.75, 0.25]
    for r in rep["state"]:  # pooled = mean MSE / mean variance when every dim varies
        if r["kind"] == "float" and r["delta_std_1"] > 1e-3:
            assert abs(r["nmse_1_pooled"] - r["rmse_1"] ** 2 / r["delta_std_1"] ** 2) < 1e-3 * max(1.0, r["nmse_1_pooled"])
    rb = MultiReplay([(_data(), 3.0, 64), (d2, 1.0, 64)], "cpu")
    views = rb.views()
    assert [(n, s_) for n, s_, _ in views] == [("syn", 0.75), ("syn2", 0.25)]
    assert all(v.starts(4, "val").shape[0] > 0 and set(v.starts(4, "val")[:, 0].tolist()) == {0} for _, _, v in views)
    gm = guarded_metric(model, rb, cfg.k, 512)
    assert abs(gm["value"] - sum(d["share"] * d["cont_nmse_1_pooled"] for d in gm["per_dataset"].values())) < 1e-9
    # a near-static dim: the per-dim mean blows up, the pooled value does not
    from locomanipulation_game.wm.fit import _Acc
    e, dlt = _Acc(), _Acc()
    err = torch.stack([torch.randn(1000) * 0.5, torch.randn(1000) * 1e-3], 1)
    ref = torch.stack([torch.randn(1000), torch.randn(1000) * 1e-5], 1)
    e.add(err, torch.ones(1000)), dlt.add(ref, torch.ones(1000))
    per_dim = float((e.mse / dlt.var).mean())
    pooled = float(e.mse.sum() / dlt.var.sum())
    assert per_dim > 1e3 and pooled < 0.3
    # resume across a metric change: best and patience start over
    ck = torch.load(os.path.join(out, "ckpt.pt"), weights_only=False)
    ck.pop("metric")
    ck["best"], ck["stale"] = 1e-9, 1
    torch.save(ck, os.path.join(out, "ckpt.pt"))
    logs.clear()
    fit(None, out, dataclasses.replace(cfg, updates=6, resume=True), "cpu", log=logs.append)
    assert any("re-baselined" in str(m) for m in logs), logs
    ck2 = torch.load(os.path.join(out, "ckpt.pt"), weights_only=False)
    assert ck2["metric"] == METRIC and ck2["best"] < 1e3 and ck2["best"] > 1e-9 and ck2["update"] == 6


def test_fit_init_finetune():
    """fit(init=...): the SuperMimic loop's refit continues from a saved model's weights with its normalisers kept,
    on datasets remapped into its layout."""
    if not os.path.exists(FitCfg.env_yaml):
        pytest.skip(f"needs {FitCfg.env_yaml}")
    d2 = os.path.join(_TMP, "syn2")
    if not os.path.exists(os.path.join(d2, "schema.json")):
        synthetic.generate(d2, n_envs=64, steps=600, chunk_len=300, seed=1)
    cfg = FitCfg(updates=3, batch=128, hidden=(64, 64), eval_every=3, eval_windows=256, norm_windows=5_000,
                 ckpt_every=3, ckpt_windows=256, datasets=[_data() + ":1:64"])
    out0, out1 = os.path.join(_TMP, "fit_ft0"), os.path.join(_TMP, "fit_ft1")
    fit(None, out0, cfg, "cpu", log=lambda *_: None)
    m0 = WorldModel.load(os.path.join(out0, "model.pt"), "cpu")
    logs = []
    ft = dataclasses.replace(cfg, init=os.path.join(out0, "model.pt"), hidden=(32,), norm_windows=10,
                             datasets=[d2 + ":1:64", _data() + ":1:32"], lr=1e-3)
    m1, _ = fit(None, out1, ft, "cpu", log=logs.append)
    assert any("fine-tuning" in str(x) for x in logs)
    sd0, sd1 = m0.state_dict(), m1.state_dict()
    assert sd0.keys() == sd1.keys()  # the saved architecture, not cfg.hidden
    norm = [k for k in sd0 if k.startswith("norm_")]
    assert norm and all(torch.equal(sd0[k], sd1[k].cpu()) for k in norm)
    assert any(not torch.equal(sd0[k], sd1[k].cpu()) for k in sd0 if k not in norm)


def test_fit_init_rebuilds_exact_modules():
    """fit(init=...) on another run's data: the weights and normalisers are the saved model's, the exact modules are
    rebuilt from the NEW run cfg and data (the DLS solve / posture bounds from the data's arm_ik, ExactArmTarget's
    bounds and ExactRewards' stds from env_yaml), not from the saved cfg (PaperV2d's pre-measured limits)."""
    import json
    import shutil
    from locomanipulation_game.wm.dls_hint import ArmIKCfg
    from locomanipulation_game.wm.schedule import arm_ik_cfg, arm_target_cfg, load_env_yaml
    v2b = "/home/max/wm_data/phase1_policy_v2b"
    d_yaml = "/home/max/wm_data/ckpts/paperv2d_57600/params/env.yaml"
    f_yaml = "/home/max/wm_data/ckpts/paperv2f_57600/params/env.yaml"
    if not all(os.path.exists(p) for p in (os.path.join(v2b, "chunk_0000.pt"), d_yaml, f_yaml)):
        pytest.skip("needs phase1_policy_v2b and the PaperV2d / V2f run cfgs")
    sw = dict(drop_const=True, linear_skip=True, dls_hint="exact", exact_buffers=True, exact_rewards=True,
              exact_arm_target=True)
    cfg = FitCfg(updates=1, batch=32, hidden=(32,), eval_every=1, eval_windows=64, norm_windows=2_000, ckpt_every=1,
                 ckpt_windows=64, datasets=[v2b + ":1:6"], env_yaml=d_yaml, model=sw, floor="")
    out0 = os.path.join(_TMP, "fit_v2d")
    fit(None, out0, cfg, "cpu", log=lambda *_: None)
    m0 = WorldModel.load(os.path.join(out0, "model.pt"), "cpu")
    # "new" data: v2b's chunks under a schema whose meta records the V2f robot's solve settings (as the collector does)
    new = os.path.join(_TMP, "v2f_like")
    os.makedirs(new, exist_ok=True)
    sch = json.load(open(os.path.join(v2b, "schema.json")))
    f_env = load_env_yaml(f_yaml)
    sch["meta"]["arm_ik"] = arm_ik_cfg(f_env)
    json.dump(sch, open(os.path.join(new, "schema.json"), "w"))
    for p in sorted(os.listdir(v2b)):
        if p.startswith("chunk_") and not os.path.exists(os.path.join(new, p)):
            os.symlink(os.path.join(v2b, p), os.path.join(new, p))
    logs = []
    ft = dataclasses.replace(cfg, init=os.path.join(out0, "model.pt"), datasets=[new + ":1:6"], env_yaml=f_yaml,
                             lr=0.0, lr_bools=0.0, lr_heads=0.0, model={})
    m1, _ = fit(None, os.path.join(_TMP, "fit_v2f_ft"), ft, "cpu", log=logs.append)
    assert any("exact modules rebuilt" in str(x) for x in logs), logs
    want = arm_ik_cfg(f_env)
    assert m1.hint.cfg.low == tuple(want["low"]) and m1.hint.cfg.posture_high == tuple(want["posture_high"])
    assert m0.hint.cfg.low == ArmIKCfg().low and m1.hint.cfg.low != m0.hint.cfg.low  # (else the test is vacuous)
    at_f, at_d = arm_target_cfg(f_env), arm_target_cfg(load_env_yaml(d_yaml))
    assert m1.cfg["arm_target"] == at_f and m0.cfg["arm_target"] == at_d
    assert m1.exact_arm.c == at_f
    bv = f_env["commands"]["base_velocity"]
    assert m1.cfg["lin_vel_stds"] == list(bv["lin_vel_stds"]) and m1.cfg["ang_vel_stds"] == list(bv["ang_vel_stds"])
    sd0, sd1 = m0.state_dict(), m1.state_dict()
    assert sd0.keys() == sd1.keys() and all(torch.equal(sd0[k], sd1[k].cpu()) for k in sd0)  # lr 0: unchanged
    # a new xi group (as V2f's wrist friction), inserted first: the transferred model with its exact modules computes
    # the old model's next state on real data whatever the new columns hold
    import copy
    from locomanipulation_game.wm.fit import batch_ramp, batch_sched
    from locomanipulation_game.wm.replay import MultiReplay
    from locomanipulation_game.wm.schema import Group
    from locomanipulation_game.wm.transfer import transfer
    rb = MultiReplay([(new, 1.0, 6)], "cpu", store_half=("o",), schema=m1.schema)
    sch = copy.deepcopy(m1.schema)
    sch.xi_groups = _relayout([Group("env.wrist_friction", 0, 3, "float")] + sch.xi_groups)
    m2 = WorldModel(sch, **{k: v for k, v in m1.cfg.items() if k not in ("a_mean", "golem_head")})
    gen = torch.Generator().manual_seed(3)
    b = rb.sample(512, 1, "train", gen)
    xin = lambda x: _to_new(x, m1.schema.xi_groups, sch.xi_groups, torch.randn)  # noqa: E731
    m2.update_normalisers({"s": b["s"], "a": b["a"][:, 0], "xi": xin(b["xi"][:, 0]), "exo": b["exo"][:, 0],
                           "r": b["r"][:, 0], "o": b["o"][:, 0], "d": b["d"][:, 0], "live": b["live"][:, 0],
                           **{k: b[k][:, 0] for k in ("a_mean", "golem") if k in b}})
    summ = transfer(m1, m2, log=lambda *_: None)
    assert ("xi", "env.wrist_friction") in summ["new_inputs"]
    m1.eval(), m2.eval()
    b = rb.sample(256, 1, "val", torch.Generator().manual_seed(4))
    kw = dict(ramp=batch_ramp(m1, b), sched=batch_sched(m1, b))
    kw = {k: (v[:, 0] if isinstance(v, torch.Tensor) and v.dim() > 1 else v) for k, v in kw.items()}
    with torch.no_grad():
        args = (b["s"][:, 0], b["a"][:, 0])
        p1 = m1(*args, b["xi"][:, 0], b["exo"][:, 0], b.get("a_mean", b["a"])[:, 0], **kw)
        x3 = _to_new(b["xi"][:, 0], m1.schema.xi_groups, sch.xi_groups, lambda sh: 3 * torch.randn(sh))
        p2 = m2(*args, x3, b["exo"][:, 0], b.get("a_mean", b["a"])[:, 0], **kw)
    # float32: the trunk differs by summation order only (~5e-7); the exact DLS solve (seed_q, iterated near the
    # bounds) amplifies that to ~5e-4 in its own columns, which the heads read (r ~3e-5)
    for key, tol in (("y", 2e-5), ("logit", 2e-5), ("r", 2e-4), ("done", 2e-4), ("o", 2e-4)):
        assert torch.allclose(p1[key], p2[key], atol=tol, rtol=1e-5), (key, float((p1[key] - p2[key]).abs().max()))
    ex = torch.zeros(m1.schema.state_dim, dtype=torch.bool)
    ex[m1.exact_cols] = True
    assert torch.allclose(p1["s_next"][:, ~ex], p2["s_next"][:, ~ex], atol=2e-5, rtol=1e-5)
    assert torch.allclose(p1["s_next"][:, ex], p2["s_next"][:, ex], atol=2e-3)
    shutil.rmtree(new)


def _relayout(groups):
    import copy
    out, start = [], 0
    for g in groups:
        g = copy.copy(g)
        g.start, start = start, start + g.size
        out.append(g)
    return out


def _to_new(x, old_groups, new_groups, fill):
    """x in the old layout -> the new layout by group name; the new groups' columns from fill."""
    N = {g.name: g for g in new_groups}
    out = fill(x.shape[:-1] + (sum(g.size for g in new_groups),))
    for g in old_groups:
        n = N[g.name]
        out[..., n.start:n.start + n.size] = x[..., g.start:g.start + g.size]
    return out


def test_transfer_by_name_preserves_function():
    """wm/transfer.py: a model rebuilt on a schema with a new xi group (inserted first: every xi column shifts), a new
    state group (in the middle) and the reward terms reordered computes, on the old dims, exactly the old model's
    outputs (float64), whatever the new columns hold; a dim the old model dropped (drop_const) that varies in the new
    data is re-enabled with zero weights."""
    import copy
    from locomanipulation_game.wm.fit import fit_normalisers
    from locomanipulation_game.wm.schema import Group
    from locomanipulation_game.wm.transfer import transfer
    torch.manual_seed(0)
    rb = Replay.load(_data(), "cpu", keys=("s", "reset", "a", "xi", "exo", "r", "d", "o"))
    rb.split_envs(0.1, 0)
    old = WorldModel(rb.schema, hidden=(48, 48), bool_hidden=16, reward_hidden=8, done_hidden=8, obs_hidden=16,
                     drop_const=True, in_clip=5.0, linear_skip=True)
    fit_normalisers(old, rb, 4096, torch.Generator().manual_seed(0))
    with torch.no_grad():  # random non-zero weights everywhere (the skip starts at zero)
        for p in old.parameters():
            p.add_(0.05 * torch.randn_like(p))
        old.norm_xi.std[1] = old.norm_xi.floor[1]  # the old model drops xi dim 1
    sch = copy.deepcopy(rb.schema)
    mid = len(sch.state_groups) // 2
    sch.state_groups = _relayout(sch.state_groups[:mid] + [Group("env.new_state", 0, 3, "float")]
                                 + sch.state_groups[mid:])
    sch.xi_groups = _relayout([Group("env.wrist_friction", 0, 2, "float")] + sch.xi_groups)
    perm = list(reversed(range(len(sch.reward_terms))))
    sch.reward_terms = [sch.reward_terms[i] for i in perm]
    new = WorldModel(sch, **{k: v for k, v in old.cfg.items() if k not in ("a_mean", "golem_head")})
    og, ng = rb.schema, sch
    gen = torch.Generator().manual_seed(1)
    for _ in range(2):  # the new model's normalisers on "new data": old columns plus random new ones
        b = rb.sample(2048, 1, "train", gen)
        new.update_normalisers({"s": _to_new(b["s"], og.state_groups, ng.state_groups, torch.randn),
                                "a": b["a"][:, 0], "xi": _to_new(b["xi"][:, 0], og.xi_groups, ng.xi_groups, torch.randn),
                                "exo": b["exo"][:, 0], "r": b["r"][:, 0][:, perm], "o": b["o"][:, 0],
                                "d": b["d"][:, 0], "live": b["live"][:, 0]})
    summ = transfer(old, new, log=lambda *_: None)
    assert summ["new_inputs"] == [("s", "env.new_state"), ("xi", "env.wrist_friction")]
    xi1 = next(g.name for g in og.xi_groups if g.start <= 1 < g.start + g.size)
    assert summ["reenabled"] == [("xi", xi1)] and summ["new_outputs"] == [("c", "env.new_state")]
    assert not summ["dropped_outputs"] and not summ["obs_heads_reinitialised"]
    old, new = old.double().eval(), new.double().eval()
    for m in (old, new):  # (plain tensor attributes .double() does not move)
        m.ow_m_state, m.ow_m_err, m.g_thr = m.ow_m_state.double(), m.ow_m_err.double(), m.g_thr.double()
    b = rb.sample(256, 1, "val", torch.Generator().manual_seed(2))
    s, a, xi, exo = (b[k][:, 0].double() for k in ("s", "a", "xi", "exo"))
    with torch.no_grad():
        po = old(s, a, xi, exo)
        pn = new(_to_new(s, og.state_groups, ng.state_groups, lambda sh: torch.randn(sh, dtype=torch.float64)), a,
                 _to_new(xi, og.xi_groups, ng.xi_groups, lambda sh: 3 * torch.randn(sh, dtype=torch.float64)), exo)
    back = torch.cat([torch.arange(g.start, g.start + g.size) for g in sorted(
        (next(x for x in ng.state_groups if x.name == g.name) for g in og.state_groups), key=lambda x: x.start)])
    # old dims, in the old layout
    N = {g.name: g for g in ng.state_groups}
    cols = torch.cat([torch.arange(N[g.name].start, N[g.name].start + g.size) for g in og.state_groups])
    assert torch.allclose(pn["s_next"][:, cols], po["s_next"], atol=1e-10, rtol=0)
    assert torch.allclose(pn["r"], po["r"][:, perm], atol=1e-10, rtol=0)
    assert torch.allclose(pn["done"], po["done"], atol=1e-10, rtol=0)
    assert torch.allclose(pn["o"], po["o"], atol=1e-10, rtol=0)
    assert back.numel() == cols.numel()
    # the new state group's normalised delta starts at 0
    from locomanipulation_game.wm.transfer import err_keys
    ek = err_keys(new)
    newpos = [i for i, k in enumerate(ek[:new.layout.n_out]) if k[1] == "env.new_state"]
    assert newpos and torch.all(pn["y"][:, newpos] == 0)


def test_exact_arm_target_and_feet_pass():
    """exact_arm_target: on true states the arm action's residual and commanded target at t+1 come out exactly from
    the state, the action and the recorded ramp (v3: ramp 1, v2b: ramp 0); exact feet_pass from the cycle buffer and
    the command as of t."""
    import pytest
    from locomanipulation_game.wm.model import ExactArmTarget, ExactRewards
    from locomanipulation_game.wm.schedule import arm_target_cfg, load_env_yaml, reward_params
    env_yaml = "/home/max/wm_data/ckpts/paperv2d_57600/params/env.yaml"
    v2b = "/home/max/wm_data/phase1_policy_v2b"
    for data, ramp_expected in ((V3, 1.0), (v2b, 0.0)):
        if not (os.path.exists(os.path.join(data, "chunk_0006.pt")) and os.path.exists(env_yaml)):
            pytest.skip("needs the datasets and the PaperV2d run cfg")
        env_cfg = load_env_yaml(env_yaml)
        sch = Schema.from_json(open(os.path.join(data, "schema.json")).read())
        c = torch.load(os.path.join(data, "chunk_0006.pt"), mmap=True, map_location="cpu")
        live = ~c["reset"][:-1, :256]
        s0, s1 = c["s"][:-1, :256].float()[live], c["s"][1:, :256].float()[live]
        a, r = c["a"][:-1, :256].float()[live], c["r"][:-1, :256].float()[live]
        gn = sch.meta["globals"]
        ramp = c["glob"][:-1].float().unsqueeze(1).expand(-1, 256, -1)[live][:, gn.index("goal_ramp")]
        assert torch.all(ramp == ramp_expected)
        ex = ExactArmTarget(sch, arm_target_cfg(env_cfg))
        assert (ex(s0, s1, a, ramp) - s1[:, ex.cols]).abs().max() < 1e-5
        er = ExactRewards(sch, reward_params(env_cfg))
        assert er.TERMS[-1] == "legs/feet_pass"
        sched = {"lin_std": 0.5, "ang_std": 1.5, "accel_scale": 1.0}  # not checked here (test_exact_rewards)
        fp = er(s0, s1, c["a_mean"][:-1, :256].float()[live], sched)[:, -1]
        assert (fp - r[:, er.cols[-1]]).abs().max() < 1e-5


def test_dls_implicit_gradient():
    """The exact arm update's implicit gradient: finite, and the per-step map dq1/dq0 does not amplify (top singular
    value <= 1), unlike the unrolled iterations; the value is the task's solve."""
    import pytest
    from locomanipulation_game.wm.dls_hint import ArmIKCfg, DLSHint, _ImplicitSolve
    if not (os.path.exists(os.path.join(V3, "chunk_0004.pt")) and os.path.exists(ArmIKCfg.urdf)):
        pytest.skip("needs v3 data and CL_Assets")
    sch = Schema.from_json(open(os.path.join(V3, "schema.json")).read())
    h = DLSHint(sch, "cpu")
    c = torch.load(os.path.join(V3, "chunk_0004.pt"), mmap=True, map_location="cpu")
    s0, s1 = c["s"][10, :512].float(), c["s"][11, :512].float()
    on = (s0[:, h.arm] > 0.5) & (s0[:, h.rest] < 0.5)
    b, q = s1[on][:64, h.b0:h.b0 + 14], s0[on][:64, h.q0:h.q0 + 15]
    v = torch.randn_like(q)
    for _ in range(20):
        qq = q.clone().requires_grad_(True)
        with torch.no_grad():
            qv = h.solve(b, qq)
        out = _ImplicitSolve.apply(b, qq, qv, h, None)
        assert torch.equal(out, qv)
        g, = torch.autograd.grad((out * v).sum(), qq)
        n = g.norm(dim=-1, keepdim=True)
        v = g / n.clamp(min=1e-12)
    # (I - K J) is not symmetric (the torso weight): its eigenvalues are in [0, 1], its top singular value can sit a
    # hair above 1 in float32 (1.0024 seen; 1.000 in float64)
    assert torch.isfinite(g).all() and float(n.max()) <= 1.01
    bb = b.clone().requires_grad_(True)
    out = _ImplicitSolve.apply(bb, q, h.solve(b, q), h, None)
    out.sum().backward()
    assert torch.isfinite(bb.grad).all() and bb.grad.abs().sum() > 0
