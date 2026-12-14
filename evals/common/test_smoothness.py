"""CPU checks (no simulator) of the smoothness terms charged on the policy's mean action (smoothness.py, the env cfg's
smoothness_on_mean_action): the learner's means reach the env's store (recurrent.RecurrentMAPPO._send_mean_actions ->
set_policy_mean_actions -> MeanActions.set), and the rate and second difference that action_term_rate_l2,
action_term_accel_l2, ankle_action_rate_l2 and the arms' near-goal rate compute (smoothness.rate_l2, term_actions,
SecondDifference) use the mean for the agents named and the sampled action otherwise.

    python -m pytest evals/common/test_smoothness.py -q        (or: python evals/common/test_smoothness.py)

smoothness.py and recurrent.py are loaded from their files, so the locomanipulation_game package (and Isaac Lab) is not
imported (as test_reward_share.py).
"""

import importlib.util
import os
from types import SimpleNamespace

import torch

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                    "locomanipulation_game", "tasks", "locomanip_marl")


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_DIR, file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = _load("locomanip_smoothness", "smoothness.py")
R = _load("locomanip_recurrent", "recurrent.py")

N, LEGS, ARMS, CLIP = 64, 12, 15, 100.0
DIMS = {"legs": LEGS, "arms": ARMS}
LEGS_SLICE, ARMS_SLICE = slice(0, LEGS), slice(LEGS, LEGS + ARMS)


class FakeActionManager:
    """The ActionManager's action / prev_action bookkeeping (process_action, reset)."""

    def __init__(self):
        self.action = torch.zeros(N, LEGS + ARMS)
        self.prev_action = torch.zeros(N, LEGS + ARMS)

    def process_action(self, a):
        self.prev_action[:] = self.action
        self.action[:] = a.clamp(-CLIP, CLIP)

    def reset(self, env_ids):
        self.action[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0


class FakeEnv:
    """The parts of LocoManipMarlEnv the terms read: action_manager, mean_actions, set_policy_mean_actions, and the
    step order (the learner's act, then _pre_physics_step, then the rewards)."""

    def __init__(self, mean_agents):
        self.action_manager = FakeActionManager()
        self.mean_actions = S.MeanActions(DIMS, mean_agents, N, CLIP, "cpu") if mean_agents else None

    def set_policy_mean_actions(self, means):
        if self.mean_actions is not None:
            self.mean_actions.set(means)

    def pre_physics_step(self, sampled: dict):
        if self.mean_actions is not None:
            self.mean_actions.step()
        self.action_manager.process_action(torch.cat([sampled["legs"], sampled["arms"]], dim=1))


def _learner(env):
    """RecurrentMAPPO's mean-action hand-off, on a bare object (MarlRunner wires mean_action_sink)."""
    return SimpleNamespace(possible_agents=["legs", "arms"], mean_action_sink=env.set_policy_mean_actions)


def _rollout(env, steps: int, std: float, seed: int = 0):
    """steps env steps of a policy whose mean moves smoothly, sampled with std: per step the learner's act (sending
    the means), the env's step, then each term's value. Returns the means, the samples and the terms per step."""
    g = torch.Generator().manual_seed(seed)
    learner = _learner(env)
    accel_legs = S.SecondDifference(N, LEGS, "cpu")
    phase = torch.rand(N, 1, generator=g) * 6.28
    means, samples, terms = [], [], []
    for t in range(steps):
        mean = {"legs": 0.3 * torch.sin(0.05 * t + phase).repeat(1, LEGS),
                "arms": 0.1 * torch.cos(0.05 * t + phase).repeat(1, ARMS)}
        sampled = {k: v + std * torch.randn(v.shape, generator=g) for k, v in mean.items()}
        R.RecurrentMAPPO._send_mean_actions(learner, {k: {"mean_actions": v} for k, v in mean.items()})
        env.pre_physics_step(sampled)
        a_legs, _ = S.term_actions(env, LEGS_SLICE)
        terms.append({"rate_legs": S.rate_l2(env, LEGS_SLICE), "rate_arms": S.rate_l2(env, ARMS_SLICE),
                      "accel_legs": accel_legs(a_legs), "ankles": S.rate_l2(env, [4, 5, 10, 11])})
        means.append(torch.cat([mean["legs"], mean["arms"]], dim=1))
        samples.append(torch.cat([sampled["legs"], sampled["arms"]], dim=1))
    return means, samples, terms


def _rate(x, t, index):
    return (x[t][:, index] - x[t - 1][:, index]).square().sum(dim=1)


def _accel(x, t, index):
    return (x[t][:, index] - 2 * x[t - 1][:, index] + x[t - 2][:, index]).square().sum(dim=1)


def test_flag_on_charges_the_mean():
    """smoothness_on_mean_action ["legs"]: the legs' rate, second difference and ankle rate are the mean's; the arms'
    rate stays the sampled action's."""
    env = FakeEnv(["legs"])
    means, samples, terms = _rollout(env, 6, std=0.5)
    for t in range(2, 6):
        torch.testing.assert_close(terms[t]["rate_legs"], _rate(means, t, LEGS_SLICE))
        torch.testing.assert_close(terms[t]["accel_legs"], _accel(means, t, LEGS_SLICE))
        torch.testing.assert_close(terms[t]["ankles"], _rate(means, t, [4, 5, 10, 11]))
        torch.testing.assert_close(terms[t]["rate_arms"], _rate(samples, t, ARMS_SLICE))
        assert not torch.allclose(terms[t]["accel_legs"], _accel(samples, t, LEGS_SLICE))


def test_flag_off_charges_the_sample():
    """smoothness_on_mean_action []: every term on the sampled action, as before the option."""
    env = FakeEnv([])
    means, samples, terms = _rollout(env, 6, std=0.5)
    for t in range(2, 6):
        torch.testing.assert_close(terms[t]["rate_legs"], _rate(samples, t, LEGS_SLICE))
        torch.testing.assert_close(terms[t]["accel_legs"], _accel(samples, t, LEGS_SLICE))
        torch.testing.assert_close(terms[t]["rate_arms"], _rate(samples, t, ARMS_SLICE))


def test_noise_tax_removed():
    """On the sample the second difference is ~6 std^2 per dimension whatever the mean does; on the slow mean it is
    ~0."""
    std = 0.5
    _, _, on = _rollout(FakeEnv(["legs"]), 40, std=std, seed=1)
    _, _, off = _rollout(FakeEnv([]), 40, std=std, seed=1)
    sampled = torch.stack([t["accel_legs"] for t in off[2:]]).mean() / LEGS
    mean = torch.stack([t["accel_legs"] for t in on[2:]]).mean() / LEGS
    assert abs(sampled.item() - 6 * std**2) < 0.1 * 6 * std**2, sampled
    assert mean.item() < 1e-3, mean


def test_step_without_mean_falls_back():
    """A step the learner sent no means for is charged on the sampled action (and counted)."""
    env = FakeEnv(["legs"])
    _rollout(env, 3, std=0.5)
    before = env.action_manager.action.clone()
    sampled = {"legs": torch.randn(N, LEGS), "arms": torch.randn(N, ARMS)}
    env.pre_physics_step(sampled)  # no act / send this step
    assert not env.mean_actions.fresh and env.mean_actions.missed == 1
    torch.testing.assert_close(S.rate_l2(env, LEGS_SLICE), (sampled["legs"] - before[:, LEGS_SLICE]).square().sum(1))


def test_reset_and_clamp():
    """A reset zeroes the env's mean and its previous one (as the ActionManager's); the mean is clamped as the env
    clamps the sampled action."""
    store = S.MeanActions(DIMS, ["legs"], N, 1.0, "cpu")
    store.set({"legs": torch.full((N, LEGS), 3.0), "arms": torch.zeros(N, ARMS)})
    assert store.action[:, LEGS_SLICE].max().item() == 1.0
    store.set({"legs": torch.full((N, LEGS), 0.5), "arms": torch.zeros(N, ARMS)})
    ids = torch.tensor([0, 5])
    store.reset(ids)
    assert store.action[ids].abs().max().item() == 0.0 and store.prev_action[ids].abs().max().item() == 0.0
    assert store.action[1, 0].item() == 0.5 and store.prev_action[1, 0].item() == 1.0


def test_unknown_agent_rejected():
    try:
        S.MeanActions(DIMS, ["torso"], N, CLIP, "cpu")
    except ValueError:
        return
    raise AssertionError("an unknown agent was accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
