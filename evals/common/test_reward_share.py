"""CPU checks (no simulator) of the split critic's targets for the reward share (recurrent.reward_share_streams and
recurrent.reward_share_targets, what RecurrentMAPPO's record_transition and update call): random rollouts with
terminations, truncations and per-episode lambdas, against a step-by-step reference written from the definitions.

    python -m pytest evals/common/test_reward_share.py -q        (or: python evals/common/test_reward_share.py)

recurrent.py is loaded from its file, so the locomanipulation_game package (and Isaac Lab) is not imported; the test
sits outside the package's tree because pytest imports every parent package of a test file.
"""

import importlib.util
import os

import pytest
import torch
from skrl.multi_agents.torch.mappo.mappo import compute_gae

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                     "locomanipulation_game", "tasks", "locomanip_marl", "recurrent.py")
_spec = importlib.util.spec_from_file_location("locomanip_recurrent", _PATH)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

AGENTS = ("legs", "arms")
OTHER = {"legs": "arms", "arms": "legs"}
GAMMA, LAM = 0.995, 0.975


@pytest.fixture(autouse=True, scope="module")
def double():
    """float64 for this file's identities only: left on, it changes the tests that run after it."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(before)


def rollout(seed: int, T: int = 48, N: int = 24, p_term: float = 0.04, p_trunc: float = 0.04):
    """A rollout as the agent records it: per step and agent the own stream O, the tracking stream T, the lambda the
    step's reward used (per episode: a new one after every done step), both heads' values of the step's state and
    of the next state (independent draws: the identities hold for any values), and the flags."""
    g = torch.Generator().manual_seed(seed)
    rand = lambda *s: torch.rand(*s, generator=g)  # noqa: E731
    randn = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    term = rand(T, N, 1) < p_term
    trunc = (rand(T, N, 1) < p_trunc) & ~term
    done = term | trunc
    lam = {}
    lam_next = {}
    for uid in AGENTS:
        cur, seq = rand(N, 1), []
        for t in range(T):
            seq.append(cur)
            cur = torch.where(done[t], rand(N, 1), cur)  # the next episode's draw
        lam[uid], lam_next[uid] = torch.stack(seq), cur
    own = {uid: randn(T, N, 1) for uid in AGENTS}
    track = {uid: rand(T, N, 1) * 2.0 for uid in AGENTS}
    values = {uid: randn(T, N, 2) for uid in AGENTS}
    next_values = {uid: randn(T, N, 2) for uid in AGENTS}
    last_values = {uid: randn(N, 2) for uid in AGENTS}
    return dict(term=term, trunc=trunc, lam=lam, lam_next=lam_next, own=own, track=track, values=values,
                next_values=next_values, last_values=last_values, T=T, N=N)


def recorded(r, bootstrap):
    """The memory as record_transition fills it, step by step through reward_share_streams."""
    streams = {uid: {k: [] for k in ("own", "track", "cross")} for uid in AGENTS}
    for t in range(r["T"]):
        s = R.reward_share_streams(
            own={u: r["own"][u][t] for u in AGENTS}, track={u: r["track"][u][t] for u in AGENTS},
            share={u: r["lam"][u][t] for u in AGENTS}, next_values={u: r["next_values"][u][t] for u in AGENTS},
            truncated=r["trunc"][t], bootstrap=bootstrap, gamma={u: GAMMA for u in AGENTS}, other=OTHER)
        for uid in AGENTS:
            for k in streams[uid]:
                streams[uid][k].append(s[uid][k])
    return {uid: {k: torch.stack(v) for k, v in d.items()} for uid, d in streams.items()}


def targets(r, bootstrap):
    m = recorded(r, bootstrap)
    out = R.reward_share_targets(
        own={u: m[u]["own"] for u in AGENTS}, track={u: m[u]["track"] for u in AGENTS},
        cross={u: m[u]["cross"] for u in AGENTS}, share=r["lam"], values=r["values"],
        last_values=r["last_values"], last_share=r["lam_next"], terminated=r["term"], truncated=r["trunc"],
        bootstrap=bootstrap, gamma={u: GAMMA for u in AGENTS}, gae_lambda={u: LAM for u in AGENTS}, other=OTHER)
    return m, out


def reference_gae(reward_fn, value_fn, cut_fn, T, N):
    """Raw GAE, env by env and step by step: reward_fn(t, n), value_fn(t, n) (t = T: the state after the rollout),
    cut_fn(t, n) True where the trace stops after step t."""
    adv = torch.zeros(T, N, 1)
    for n in range(N):
        a = 0.0
        for t in reversed(range(T)):
            keep = 0.0 if cut_fn(t, n) else 1.0
            delta = reward_fn(t, n) - value_fn(t, n) + GAMMA * keep * value_fn(t + 1, n)
            a = delta + GAMMA * LAM * keep * a
            adv[t, n, 0] = a
    return adv


def normalize(a):
    return (a - a.mean()) / (a.std() + 1e-8)


def _check_all(seed, bootstrap):
    r = rollout(seed)
    T, N = r["T"], r["N"]
    _, out = targets(r, bootstrap)
    term, trunc, lam = r["term"], r["trunc"], r["lam"]
    for uid in AGENTS:
        j, b = OTHER[uid], bootstrap[uid]
        vo = lambda t, n, u=uid: r["values"][u][t, n, 0] if t < T else r["last_values"][u][n, 0]  # noqa: E731
        vt = lambda t, n, u: r["values"][u][t, n, 1] if t < T else r["last_values"][u][n, 1]  # noqa: E731
        lam_at = lambda t, n, u=uid: lam[u][t, n, 0] if t < T else r["lam_next"][u][n, 0]  # noqa: E731
        boot = lambda t, n: b and bool(trunc[t, n, 0])  # noqa: E731
        cut = lambda t, n: bool(term[t, n, 0]) or boot(t, n)  # noqa: E731
        nvo = lambda t, n, u=uid: r["next_values"][u][t, n, 0]  # noqa: E731
        nvt = lambda t, n, u: r["next_values"][u][t, n, 1]  # noqa: E731

        # (i) the advantage: GAE on R_i = O_i + lambda_i T_j with the values V_O_i + lambda_i V_T_j, normalized once.
        # A step's lambda is the one its reward used; the state after it carries the next step's (a new episode's
        # after a done step, the post-reset draw after the rollout's last step); a truncation under agent i's flag
        # adds gamma (V_O_i + lambda_i V_T_j)(next state) with the ending episode's lambda and stops the trace
        def reward(t, n):
            x = r["own"][uid][t, n, 0] + lam[uid][t, n, 0] * r["track"][j][t, n, 0]
            if boot(t, n):
                x = x + GAMMA * (nvo(t, n) + lam[uid][t, n, 0] * nvt(t, n, j))
            return x

        value = lambda t, n: vo(t, n) + lam_at(t, n) * vt(t, n, j)  # noqa: E731
        raw = reference_gae(reward, value, cut, T, N)
        returns, advantages = out[uid]
        assert torch.allclose(advantages, normalize(raw), atol=1e-9), uid
        # ... and equal to skrl's compute_gae on the combined reward and values
        m = recorded(r, bootstrap)
        comb_r = m[uid]["own"] + m[uid]["cross"]
        comb_v = r["values"][uid][..., :1] + lam[uid] * r["values"][j][..., 1:]
        comb_last = r["last_values"][uid][:, :1] + r["lam_next"][uid] * r["last_values"][j][:, 1:]
        _, adv_skrl = compute_gae(rewards=comb_r, terminated=term, truncated=trunc, values=comb_v,
                                  last_values=comb_last, discount_factor=GAMMA, lambda_coefficient=LAM,
                                  time_limit_bootstrap=b)
        assert torch.allclose(advantages, adv_skrl, atol=1e-9), uid

        # (ii) the heads' targets: GAE returns of O_i with V_O_i (head 0) and of T_i with V_T_i (head 1), each
        # bootstrapped at a truncation with its own head under agent i's flag
        for head, stream in ((0, r["own"][uid]), (1, r["track"][uid])):
            v = lambda t, n, h=head: (r["values"][uid][t, n, h] if t < T else r["last_values"][uid][n, h])  # noqa: E731
            rew = lambda t, n, h=head, s=stream: s[t, n, 0] + (GAMMA * r["next_values"][uid][t, n, h]  # noqa: E731
                                                                if boot(t, n) else 0.0)
            ref = reference_gae(rew, v, cut, T, N) + r["values"][uid][..., head:head + 1]
            assert torch.allclose(returns[..., head:head + 1], ref, atol=1e-9), (uid, head)
    return r, out


def test_targets_bootstrap_legs_only():
    """The yaml's flags: the legs bootstrap time-outs, the arms don't."""
    for seed in range(3):
        _check_all(seed, {"legs": True, "arms": False})


def test_targets_bootstrap_both_and_neither():
    for seed in range(3, 5):
        _check_all(seed, {"legs": True, "arms": True})
        _check_all(seed, {"legs": False, "arms": False})


def test_bootstrap_consistent_by_linearity():
    """(iii) Under a time-limit bootstrap the trace stops at every episode end, and lambda is constant within an
    episode, so the raw combined advantage must split exactly into A(O_i; V_O_i) + lambda_i A(T_j; V_T_j), each
    bootstrapped under agent i's flag: the record-time bootstrap of the cross term and the GAE's cut agree."""
    r = rollout(11)
    bootstrap = {"legs": True, "arms": True}
    m, out = targets(r, bootstrap)
    for uid in AGENTS:
        j = OTHER[uid]
        lam = r["lam"][uid]
        comb_v = r["values"][uid][..., :1] + lam * r["values"][j][..., 1:]
        comb_last = r["last_values"][uid][:, :1] + r["lam_next"][uid] * r["last_values"][j][:, 1:]
        raw_comb = compute_gae(rewards=m[uid]["own"] + m[uid]["cross"], terminated=r["term"], truncated=r["trunc"],
                               values=comb_v, last_values=comb_last, discount_factor=GAMMA,
                               lambda_coefficient=LAM, time_limit_bootstrap=True)[0] - comb_v
        raw_o = out[uid][0][..., :1] - r["values"][uid][..., :1]
        # T_j bootstrapped with V_T_j under agent i's flag (True here, as agent j's): head 1 of agent j's targets
        raw_t = out[j][0][..., 1:] - r["values"][j][..., 1:]
        # the last step: an episode still running continues with the same lambda, so lam_next = lam there; where
        # the last step ended one, the cut removes the next state's term anyway
        assert torch.allclose(raw_comb, raw_o + lam * raw_t, atol=1e-9), uid


def test_no_bootstrap_streams_are_raw():
    """Without the flag nothing is added at a truncation (the trace runs on into the next episode, as skrl's GAE
    does); with it, exactly gamma x the head's next value (and lambda_i gamma V_T_j for the cross term)."""
    r = rollout(5)
    off = recorded(r, {"legs": False, "arms": False})
    on = recorded(r, {"legs": True, "arms": True})
    tr = r["trunc"].double()
    for uid in AGENTS:
        j = OTHER[uid]
        assert torch.equal(off[uid]["own"], r["own"][uid])
        assert torch.equal(off[uid]["track"], r["track"][uid])
        assert torch.allclose(off[uid]["cross"], r["lam"][uid] * r["track"][j])
        assert torch.allclose(on[uid]["own"], r["own"][uid] + GAMMA * r["next_values"][uid][..., :1] * tr)
        assert torch.allclose(on[uid]["track"], r["track"][uid] + GAMMA * r["next_values"][uid][..., 1:] * tr)
        assert torch.allclose(on[uid]["cross"],
                              r["lam"][uid] * (r["track"][j] + GAMMA * r["next_values"][j][..., 1:] * tr))


def test_streams_without_truncation_need_no_values():
    """No truncated env: next_values may be None (record_transition then skips the critics' forward pass)."""
    s = R.reward_share_streams(own={u: torch.ones(4, 1) for u in AGENTS}, track={u: torch.ones(4, 1) for u in AGENTS},
                               share={u: torch.full((4, 1), 0.5) for u in AGENTS}, next_values=None,
                               truncated=torch.zeros(4, 1, dtype=torch.bool), bootstrap={u: True for u in AGENTS},
                               gamma={u: GAMMA for u in AGENTS}, other=OTHER)
    assert torch.allclose(s["legs"]["cross"], torch.full((4, 1), 0.5))


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print(f"PASS {name}")
    print(f"{len(tests)} passed")
