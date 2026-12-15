"""The imagination learner's networks: the task's own skrl MAPPO models, so a checkpoint exports and deploys as a PPO
one does (scripts/skrl/export_marl.py, lmg_deploy).

Per agent (schema.meta["possible_agents"]): the actor is tasks/locomanip_marl/recurrent.py's LSTMGaussianPolicy with
skrl_mappo_cfg.yaml's settings (LSTM 64, skip_observations, cell_cap 1.0, MLP 256-128-64 ELU, log std clipped to
[-3, 0] and to the per-agent bounds), the critic its MultiHeadValue (2 heads: the agent's own return and its
command-following return, the reward share's critics), and skrl's RunningStandardScaler for the observations (the
actor's group) and the state (the critic group), as the agent's observation_ / state_preprocessor.
recurrent.py is loaded by file (it imports skrl, not Isaac).
"""

from __future__ import annotations

import importlib.util
import os
import sys

import gymnasium as gym
import numpy as np
import torch

from .schema import Schema

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RECURRENT = os.path.join(_PKG, "tasks", "locomanip_marl", "recurrent.py")
LOG_STD_BOUNDS = {"legs": (-3.0, -0.51), "arms": (-3.0, 0.0)}  # skrl_mappo_cfg.yaml log_std_bounds


def recurrent_module():
    """tasks/locomanip_marl/recurrent.py, by file."""
    name = "wm_recurrent"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _RECURRENT)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _box(n: int):
    return gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)


class Agent(torch.nn.Module):
    """One agent's actor, critic and preprocessors (the skrl modules a MAPPO checkpoint holds)."""

    def __init__(self, uid: str, obs_dim: int, state_dim: int, act_dim: int, num_envs: int, device="cpu"):
        super().__init__()
        rec = recurrent_module()
        from skrl.resources.preprocessors.torch import RunningStandardScaler
        self.uid = uid
        spaces = dict(observation_space=_box(obs_dim), state_space=_box(state_dim), action_space=_box(act_dim))
        self.policy = rec.LSTMGaussianPolicy(**spaces, device=device, num_envs=num_envs, sequence_length=1,
                                             hidden_size=64, num_layers=1, skip_observations=True, cell_cap=1.0,
                                             layers=[256, 128, 64], activation="elu", clip_actions=False,
                                             clip_log_std=True, min_log_std=-3.0, max_log_std=0.0,
                                             initial_log_std=0.0)
        self.value = rec.MultiHeadValue(**spaces, device=device, layers=[256, 128, 64], activation="elu",
                                        num_outputs=2)
        self.obs_scaler = RunningStandardScaler(size=obs_dim, device=device)
        self.state_scaler = RunningStandardScaler(size=state_dim, device=device)
        self.log_std_bounds = LOG_STD_BOUNDS.get(uid, (-3.0, 0.0))

    def initial_state(self, n: int, device):
        z = torch.zeros(1, n, self.policy.hidden_size, device=device)
        return z, z.clone()

    def act(self, obs, rnn, noise: torch.Tensor | None = None):
        """One step: (actions, mean, log_std, new rnn) from raw observations (B, obs_dim) and rnn = (h, c), each
        (1, B, 64). noise (B, act_dim) standard normal, or None for the mean (deterministic). Differentiable in obs."""
        mean, out = self.policy.compute({"observations": self.obs_scaler(obs, no_grad=False), "rnn": list(rnn)})
        log_std = out["log_std"].clamp(*self.log_std_bounds)
        a = mean if noise is None else mean + log_std.exp() * noise
        return a, mean, log_std, tuple(out["rnn"])

    def values(self, state):
        """(B, 2): the critic's own and command-following values of raw critic states (B, state_dim)."""
        return self.value.compute({"states": self.state_scaler(state, no_grad=False)})[0]

    def checkpoint(self) -> dict:
        """The agent's modules in skrl's checkpoint layout (MultiAgent.write_checkpoint: per uid a dict of modules)."""
        return {"policy": self.policy.state_dict(), "value": self.value.state_dict(),
                "observation_preprocessor": self.obs_scaler.state_dict(),
                "state_preprocessor": self.state_scaler.state_dict()}


def build_agents(schema: Schema, num_envs: int, device="cpu") -> dict:
    """{uid: Agent} for the schema's agents: observations its obs group, the state the "critic" group, actions its
    action_dims entry."""
    obs = schema.obs_groups
    return {uid: Agent(uid, obs[uid][1], obs["critic"][1], schema.action_dims[uid], num_envs, device)
            for uid in schema.meta["possible_agents"]}


def save_checkpoint(agents: dict, path: str):
    """A skrl-style MAPPO checkpoint: {uid: {policy, value, observation_preprocessor, state_preprocessor}}."""
    torch.save({uid: a.checkpoint() for uid, a in agents.items()}, path)


def load_checkpoint(agents: dict, path: str, device="cpu"):
    """Load a skrl MAPPO checkpoint (a PPO run's agent_*.pt, or save_checkpoint's) into the agents (missing modules
    are left as they are)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    for uid, a in agents.items():
        mods = ck.get(uid, {})
        for key, target in (("policy", a.policy), ("value", a.value), ("observation_preprocessor", a.obs_scaler),
                            ("state_preprocessor", a.state_scaler)):
            if key in mods and mods[key]:
                target.load_state_dict(mods[key])
    return agents
