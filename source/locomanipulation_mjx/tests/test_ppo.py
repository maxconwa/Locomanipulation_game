"""The learner against main's RewardShareMAPPO (its class, on skrl): the same weights and rollout through record_transition
and three updates, losses and parameters compared. Needs skrl 2.1."""
import copy
import dataclasses

import jax
import jax.numpy as jp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
torch = pytest.importorskip("torch")
pytest.importorskip("skrl")

from locomanipulation_mjx import config, ppo  # noqa: E402
from locomanipulation_mjx.shared import task  # noqa: E402

N, T = 16, 48
SIZES, ACTIONS = {"legs": 94, "arms": 119, "critic": 140}, {"legs": 12, "arms": 15}
AGENTS = ppo.AGENTS


def main_agent(cfg):
    """RewardShareMAPPO as MarlRunner builds it from the agent yaml, on the CPU in double precision."""
    import gymnasium as gym
    from skrl.memories.torch import RandomMemory
    from skrl.multi_agents.torch.mappo import MAPPO_CFG
    from skrl.resources.preprocessors.torch import RunningStandardScaler
    from skrl.resources.schedulers.torch import KLAdaptiveLR
    R, c, m = task("recurrent"), copy.deepcopy(cfg["agent"]["agent"]), cfg["agent"]["models"]
    box = lambda n: gym.spaces.Box(-np.inf, np.inf, (n,))  # noqa: E731
    learner = ppo.Learner(cfg, SIZES, ACTIONS, N)
    obs, act, state = ({a: box(s[a]) for a in AGENTS} for s in (SIZES, ACTIONS, {a: SIZES["critic"] for a in AGENTS}))
    models = {a: {"policy": R.LSTMGaussianPolicy(
        observation_space=obs[a], state_space=state[a], action_space=act[a], device="cpu", num_envs=N, sequence_length=T, hidden_size=64,
        skip_observations=True, cell_cap=m["policy"]["rnn"]["cell_cap"], layers=m["policy"]["network"][0]["layers"], min_log_std=learner.std_clamp[0],
        max_log_std=learner.std_clamp[1]), "value": R.MultiHeadValue(observation_space=obs[a], state_space=state[a], action_space=act[a], device="cpu",
                                                                     layers=m["value"]["network"][0]["layers"])} for a in AGENTS}
    for x in models.values():
        for net in x.values():
            net.double()
    per = lambda k: c[k] if isinstance(c[k], dict) else {a: c[k] for a in AGENTS}  # noqa: E731
    keep = ("rollouts", "learning_epochs", "mini_batches", "discount_factor", "gae_lambda", "learning_rate", "random_timesteps", "learning_starts",
            "grad_norm_clip", "ratio_clip", "value_clip", "entropy_loss_scale", "value_loss_scale", "kl_threshold", "time_limit_bootstrap")
    kw = {k: c[k] for k in keep}
    kw.update(learning_rate_scheduler=KLAdaptiveLR, learning_rate_scheduler_kwargs=per("learning_rate_scheduler_kwargs"),
              observation_preprocessor=RunningStandardScaler, state_preprocessor=RunningStandardScaler,
              observation_preprocessor_kwargs={a: {"size": obs[a]} for a in AGENTS}, state_preprocessor_kwargs={a: {"size": state[a]} for a in AGENTS},
              value_preprocessor_kwargs={a: {} for a in AGENTS}, experiment={"write_interval": 0, "checkpoint_interval": 0})
    agent = R.RewardShareMAPPO(possible_agents=list(AGENTS), models=models, memories={a: RandomMemory(memory_size=T, num_envs=N, device="cpu") for a in AGENTS},
                               observation_spaces=obs, state_spaces=state, action_spaces=act, device="cpu", cfg=MAPPO_CFG(**kw))
    agent.init(trainer_cfg=dataclasses.make_dataclass("Trainer", [("timesteps", int, 1000)])())
    agent.enable_training_mode(True)
    for a in AGENTS:  # the LSTM states and the memory's tensors in double too
        agent._rnn_states[a] = [x.double() for x in agent._rnn_states[a]]
        mem = agent.memories[a]
        for k, v in mem.tensors.items():
            if v.is_floating_point():
                mem.tensors[k] = v.double()
                mem.tensors_view[k] = mem.tensors[k].view(-1, *v.shape[2:])
    agent.symmetry_spec = lambda a: (task("symmetry").LegsMirrorSpec([k for k, v in cfg["observations"]["legs"].items() if isinstance(v, dict)]),
                                     cfg["legs_symmetry_loss_scale"]) if a == "legs" else None
    return agent, models


def tensors(agent, models):
    get = lambda s: {k: v.detach().clone() for k, v in s.state_dict().items()}  # noqa: E731
    return {a: {"policy": get(models[a]["policy"]), "value": get(models[a]["value"]), "observation_preprocessor": get(agent._observation_preprocessor[a]),
                "state_preprocessor": get(agent._state_preprocessor[a])} for a in AGENTS}


@pytest.mark.parametrize("lively", [False, True])
def test_updates_match_main(lively, monkeypatch):
    """lively: a tight KL threshold, so that the legs' epochs are cut short part of the way. The first update mostly fits the
    scalers, which moves the policy so far that the legs take no step (in main too); the later ones learn."""
    torch.set_default_dtype(torch.float64)
    monkeypatch.setattr(torch.Tensor, "float", lambda x: x.double())  # main's casts: only the arithmetic is compared
    torch.manual_seed(0)
    cfg, rng = config.load(100), np.random.default_rng(0)
    if lively:
        cfg["agent"]["agent"]["kl_threshold"]["legs"] = 0.012
    agent, models = main_agent(cfg)
    learner = ppo.Learner(cfg, SIZES, ACTIONS, N)
    with torch.no_grad():
        for a in AGENTS:
            models[a]["policy"].log_std_parameter.fill_(float(np.clip(np.log(0.4), *learner.bounds[a])))
    s, memory = ppo.from_torch(learner.init(jax.random.PRNGKey(0)), tensors(agent, models)), learner.memory()
    assert all(np.allclose(ppo.to_torch(s, 1.0)[a]["policy"][k], v, atol=1e-6) for a in AGENTS for k, v in tensors(agent, models)[a]["policy"].items())
    tt = lambda x: torch.as_tensor(np.array(x))  # noqa: E731
    spread = {k: np.exp(rng.normal(0, 1, n)) for k, n in SIZES.items()}
    make = lambda: {k: rng.normal(0, 1, (N, n)) * spread[k] for k, n in SIZES.items()}  # noqa: E731
    act, update = jax.jit(learner.act), jax.jit(learner.update)
    obs, lam, steps = make(), {a: rng.random(N) for a in AGENTS}, []
    for it in range(3):
        warm = it == 0  # the arms' actor frozen, then released
        agent.policy_frozen = lambda a, warm=warm: warm and a == "arms"
        roll, first = [], memory
        for t in range(T):
            o = {a: tt(obs[a]) for a in AGENTS}
            st = {a: tt(obs["critic"]) for a in AGENTS}
            with torch.no_grad():  # as skrl's trainer
                actions, outputs = agent.act(o, st, timestep=t, timesteps=1000)
            taken = {a: actions[a].detach().numpy() for a in AGENTS}
            ours, new = act(s, obs, memory)
            for a, at in (("legs", slice(0, 12)), ("arms", slice(12, 27))):
                assert np.abs(np.asarray(ours["mean"])[:, at] - outputs[a]["mean_actions"].detach().numpy()).max() < 1e-9, (it, t, a)
                logp = learner.log_prob(ours["mean"][:, at], learner.log_std(s[a]["params"]["policy"]), taken[a])
                assert np.abs(np.asarray(logp) - agent._current_log_prob[a].detach().numpy()[:, 0]).max() < 1e-8
            term, trunc = rng.random(N) < 0.03, rng.random(N) < 0.03
            trunc &= ~term
            nxt, lam_next = make(), {a: np.where(term | trunc, rng.random(N), lam[a]) for a in AGENTS}
            own, track = {a: rng.normal(0.05, 0.1, N) for a in AGENTS}, {a: rng.random(N) * 0.1 for a in AGENTS}
            info = {"reward_share": {k: {a: tt(v[a]) for a in AGENTS} for k, v in (("own", own), ("track", track), ("lambda", lam), ("lambda_next", lam_next))}}
            col = lambda x: {a: tt(x)[:, None] for a in AGENTS}  # noqa: E731
            f = lambda d: {a: d[a] for a in AGENTS}  # noqa: E731
            agent.record_transition(observations=o, states=st, actions={a: actions[a].detach() for a in AGENTS}, rewards=col(own["legs"]),
                                    next_observations={a: tt(nxt[a]) for a in AGENTS}, next_states={a: tt(nxt["critic"]) for a in AGENTS},
                                    terminated=col(term), truncated=col(trunc), infos=info, timestep=t, timesteps=1000)
            streams = learner.streams(s, {"own": f(own), "track": f(track), "lambda": f(lam), "timeout": trunc.astype(float)}, nxt["critic"])
            roll.append({"obs": obs, "action": taken, "log_prob": {a: agent._current_log_prob[a].detach().numpy()[:, 0] for a in AGENTS}, "value": ours["value"],
                         "streams": streams, "lambda": f(lam), "terminated": term.astype(float), "truncated": trunc.astype(float)})
            keep = ~(term | trunc)
            memory = {a: tuple(x * keep[:, None] for x in new[a]) for a in AGENTS}
            obs, lam = nxt, lam_next
        for a in AGENTS:
            agent.update(timestep=T * (it + 1), timesteps=1000, uid=a)
            with torch.no_grad():
                p = models[a]["policy"].log_std_parameter
                p.clamp_(*learner.bounds[a])  # train.py's bound_log_std
        roll = {**jax.tree.map(lambda *x: jp.stack([jp.asarray(v) for v in x]), *roll), "memory": first}
        s, log = update(s, roll, obs["critic"], f(lam), warm)
        steps.append(float(log["legs"]["steps"]))
        for name, key in (("Policy", "policy"), ("Value", "value"), ("Entropy", "entropy"), ("Symmetry", "symmetry")):
            assert float(log["legs"][key]) == pytest.approx(agent.tracking_data[f"Loss / {name} loss (legs)"][-1], abs=1e-6), (it, name)
        want, got = tensors(agent, models), ppo.to_torch(s, 1.0)
        for a in AGENTS:
            assert float(s[a]["lr"]) == pytest.approx(agent.schedulers[a].get_last_lr()[0], rel=1e-9), (it, a)
            for part, d in want[a].items():
                for k, v in d.items():
                    if k == "cell_cap_value":
                        continue
                    x = got[a][part][k].double()
                    assert (x - v).abs().max() < 2e-6 * max(1.0, float(v.abs().max())), (it, a, part, k, float((x - v).abs().max()))
    assert max(steps) > 0.3 and (min(steps[1:]) < 1.0 or not lively), steps


def test_fresh_weights_are_torchs():
    learner = ppo.Learner(config.load(100), SIZES, ACTIONS, N)
    s = learner.init(jax.random.PRNGKey(1))
    legs, arms = s["legs"]["params"], s["arms"]["params"]
    for w, n in ((legs["policy"]["net"][0]["weight"], 158), (legs["value"][0]["weight"], 140), (legs["policy"]["lstm"]["weight_ih"], 64)):
        assert np.abs(w).max() <= n**-0.5 and abs(float(w.std()) * np.sqrt(3 * n) - 1) < 0.03
    assert np.abs(arms["policy"]["net"][-1]["weight"]).max() <= 0.01 * 64**-0.5 and (arms["policy"]["net"][-1]["bias"] == 0).all()
    assert np.allclose(np.exp(arms["policy"]["log_std"]), 0.1) and np.allclose(legs["policy"]["log_std"], -0.51)


def test_a_saved_learner_goes_on_the_same(tmp_path):
    """train.py --resume: networks and scalers through agent_<step>.pt, Adam through optimizer/adam_<step>.pt; the next update is the
    unsaved learner's to the checkpoint's float32, and without Adam's state it isn't."""
    learner, rng = ppo.Learner(config.load(100), SIZES, ACTIONS, N), np.random.default_rng(1)
    pair = lambda f: {a: f() for a in AGENTS}  # noqa: E731
    act, update = jax.jit(learner.act), jax.jit(learner.update)

    def rollout(s):
        rows, memory = [], learner.memory()
        for _ in range(T):
            obs = {k: jp.asarray(rng.normal(0, 1, (N, n))) for k, n in SIZES.items()}
            out, new = act(s, obs, memory, jax.random.PRNGKey(rng.integers(1 << 30)))
            none = {"own": pair(lambda: rng.normal(0.05, 0.1, N)), "track": pair(lambda: rng.random(N) * 0.1), "lambda": pair(lambda: np.zeros(N)), "timeout": np.zeros(N)}
            rows.append({"obs": obs, "action": {"legs": out["action"][:, :12], "arms": out["action"][:, 12:]}, "log_prob": out["log_prob"], "value": out["value"],
                         "streams": learner.streams(s, none, obs["critic"]), "lambda": none["lambda"], "terminated": np.zeros(N), "truncated": np.zeros(N)})
            memory = new
        return {**jax.tree.map(lambda *x: jp.stack([jp.asarray(v) for v in x]), *rows), "memory": learner.memory()}, obs["critic"], none["lambda"], False
    s = learner.init(jax.random.PRNGKey(0))
    for _ in range(3):
        s, _ = update(s, *rollout(s))
    torch.save(ppo.to_torch(s, learner.cap), tmp_path / "agent.pt")
    torch.save(ppo.adam_of(s), tmp_path / "adam.pt")
    load = lambda f: torch.load(tmp_path / f, map_location="cpu", weights_only=False)  # noqa: E731
    bare = ppo.from_torch(learner.init(jax.random.PRNGKey(5)), load("agent.pt"))
    data = rollout(s)
    want, full, fresh = (update(x, *data)[0] for x in (s, ppo.with_adam(bare, load("adam.pt")), bare))
    far = lambda x: max(float(jp.abs(p - q).max()) for a in AGENTS for p, q in zip(jax.tree.leaves(x[a]["params"]), jax.tree.leaves(want[a]["params"])))  # noqa: E731
    assert float(want["legs"]["t"]["policy"]) == float(full["legs"]["t"]["policy"]) > float(fresh["legs"]["t"]["policy"])
    assert far(full) < 1e-4 < far(fresh), (far(full), far(fresh))


def test_the_mirrored_memory():
    """steady.py's sym_memory: a robot and its mirror image, seen from the start of an episode, keep each other's memories; the loss reads them, and
    without the option it is main's."""
    from locomanipulation_mjx import steady
    rng, key = np.random.default_rng(2), jax.random.PRNGKey(0)
    plain, learner = ppo.Learner(config.load(100), SIZES, ACTIONS, N), ppo.Learner(steady.apply(config.load(100), sym_memory=True), SIZES, ACTIONS, N)
    s, m, mm = learner.init(key), learner.memory(), learner.memory()
    assert set(plain.memory()) == set(AGENTS) and set(m) == {*AGENTS, "mirror"}
    s["legs"]["obs"] = ppo.fit(s["legs"]["obs"], jp.asarray(rng.normal(0.3, 2, (500, 94))))  # a scaler that is not symmetric
    act, raws = jax.jit(learner.act), []
    for _ in range(5):
        obs = {k: jp.asarray(rng.normal(0, 1, (N, n))) for k, n in SIZES.items()}
        raws.append(obs["legs"])
        _, m = act(s, obs, m)
        _, mm = act(s, {**obs, "legs": learner.flip(obs["legs"])}, mm)
    for a, b in ((m["mirror"], mm["legs"]), (m["legs"], mm["mirror"])):
        assert all(np.allclose(x, y, atol=1e-12) for x, y in zip(a, b))
    assert np.allclose(learner.flip(learner.flip(raws[0])), raws[0])
    raw, p, keep = jp.stack(raws), s["legs"]["params"]["policy"], jp.ones((5, N))
    x = ppo.scale(s["legs"]["obs"], raw)
    empty = learner.memory()
    none, zero, full = (float(learner._symmetry(p, s["legs"]["obs"], raw, x, keep, z)) for z in (None, (empty["legs"], empty["mirror"]), (m["legs"], m["mirror"])))
    assert none == zero != full and none == float(plain._symmetry(p, s["legs"]["obs"], raw, x, keep))


def test_the_left_right_loss_only_while_moving():
    """steady.py's sym_moving: the steps without a velocity command cost nothing, the others what they did."""
    from locomanipulation_mjx import steady
    rng = np.random.default_rng(3)
    every, moving = (ppo.Learner(steady.apply(config.load(100), sym_moving=x), SIZES, ACTIONS, N) for x in (False, True))
    s = every.init(jax.random.PRNGKey(0))["legs"]
    raw, keep = rng.normal(0, 1, (5, N, 94)), jp.ones((5, N))
    loss = lambda learner, raw: float(learner._symmetry(s["params"]["policy"], s["obs"], jp.asarray(raw), ppo.scale(s["obs"], jp.asarray(raw)), keep))  # noqa: E731
    raw[..., 6:9] = 0.0
    assert loss(moving, raw) == 0.0 < loss(every, raw)
    raw[..., 6:9] = [0.0, 0.0, -0.1]
    assert loss(moving, raw) == loss(every, raw) > 0.0
