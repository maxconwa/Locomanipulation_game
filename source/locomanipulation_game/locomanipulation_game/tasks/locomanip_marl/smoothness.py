"""The actions the action-smoothness rewards are charged on (action_rate, action_accel, ankle_action_rate and the arms'
near-goal action rate): the sampled ones, the ActionManager's, or for the agents in the env cfg's
smoothness_on_mean_action the policy's deterministic mean.

On the sampled action the exploration noise dominates these terms: with an action std s, each dimension's first
difference costs 2 s^2 and its second difference 6 s^2 in expectation, whatever the mean does (Skills200k: the legs'
action_accel 2.6 x their action_rate, s ~0.5). That is a tax on the std rather than on the motion the policy commands. On
the mean they charge the commanded motion alone.

The learner hands the env each step's means before the step (recurrent.RecurrentMAPPO.act ->
LocoManipMarlEnv.set_policy_mean_actions -> MeanActions.set); a step without one (a learner that does not send them, an
evaluation loop) is charged on the sampled action, as with the option off.

Plain torch, no Isaac Lab, so it can be tested on the CPU (evals/common/test_smoothness.py).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


class MeanActions:
    """The policies' mean actions in the ActionManager's joint layout (the agents' actions concatenated in order),
    clamped as the env clamps the sampled ones, with the previous step's: zeroed at a reset, as the ActionManager's
    action and prev_action."""

    def __init__(self, agent_dims: dict[str, int], mean_agents: Sequence[str], num_envs: int, clip: float,
                 device: torch.device | str):
        unknown = set(mean_agents) - set(agent_dims)
        if unknown:
            raise ValueError(f"smoothness_on_mean_action: no agents {sorted(unknown)} (agents {list(agent_dims)})")
        self.agents = list(agent_dims)
        total = sum(agent_dims.values())
        self.clip = clip
        self.action = torch.zeros(num_envs, total, device=device)
        self.prev_action = torch.zeros(num_envs, total, device=device)
        # per joint-action dimension: whether its agent's smoothness terms are charged on the mean
        self.mask = torch.cat([torch.full((agent_dims[a],), a in mean_agents, dtype=torch.bool)
                               for a in self.agents]).to(device)
        self._pending = False
        self.fresh = False
        """The step being rewarded has its mean (set before the step)."""
        self.missed = 0
        """Steps without a mean from the learner (charged on the sampled action)."""

    def set(self, means: dict[str, torch.Tensor]):
        """This step's means per agent, before the env steps."""
        joint = torch.cat([means[a].detach().to(self.action.dtype) for a in self.agents], dim=1)
        self.prev_action[:] = self.action
        self.action[:] = joint.clamp(-self.clip, self.clip)
        self._pending = True

    def step(self):
        """At the step's start (the env's _pre_physics_step): the mean set since the last step is this step's."""
        self.fresh, self._pending = self._pending, False
        if not self.fresh:
            self.missed += 1

    def reset(self, env_ids):
        self.action[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0

    def covers(self, index) -> bool:
        """Every dimension of index (a slice, or a list / tensor of joint-action indices) is charged on the mean."""
        return bool(self.mask[index].all())


def term_actions(env, index) -> tuple[torch.Tensor, torch.Tensor]:
    """The (action, previous action) the smoothness terms charge for the joint-action dimensions index: the mean's when
    they are all an agent's in smoothness_on_mean_action and this step has one, else the ActionManager's."""
    store = getattr(env, "mean_actions", None)
    if store is not None and store.fresh and store.covers(index):
        return store.action[:, index], store.prev_action[:, index]
    manager = env.action_manager
    return manager.action[:, index], manager.prev_action[:, index]


def rate_l2(env, index) -> torch.Tensor:
    """|a_t - a_t-1|^2 summed over index's dimensions (term_actions')."""
    a, prev = term_actions(env, index)
    return torch.sum(torch.square(a - prev), dim=1)


class SecondDifference:
    """|a_t - 2 a_t-1 + a_t-2|^2 summed, per env from the actions it is fed each step; zero for the first two steps after a
    reset (their history is the reset's)."""

    def __init__(self, num_envs: int, dim: int, device: torch.device | str):
        self._prev = torch.zeros(num_envs, dim, device=device)
        self._prev2 = torch.zeros(num_envs, dim, device=device)
        self._seen = torch.zeros(num_envs, dtype=torch.long, device=device)  # steps since the reset, up to 2

    def reset(self, env_ids=None):
        self._seen[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, a: torch.Tensor) -> torch.Tensor:
        accel = torch.sum(torch.square(a - 2.0 * self._prev + self._prev2), dim=1)
        accel = torch.where(self._seen >= 2, accel, torch.zeros_like(accel))
        self._prev2[:] = self._prev
        self._prev[:] = a
        self._seen[:] = (self._seen + 1).clamp(max=2)
        return accel
