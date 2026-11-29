"""Recurrent actors, as ALMI-Open's (rsl_rl RNNActorMLPCritic): an LSTM over each actor's observations ahead of its MLP,
optionally with the raw observations concatenated to the LSTM's output (skip_observations); the critics stay MLPs.

skrl 2.1 has a recurrent PPO (PPO_RNN) but no recurrent MAPPO, and its yaml model instantiators build no RNNs. Here:
LSTMGaussianPolicy is the actor; RecurrentMAPPO is MAPPO with PPO_RNN's handling of the actors' LSTM state (kept per
env, zeroed at episode ends, stored with each step, and trained on each env's whole rollout as one sequence from its
stored first state); MarlRunner is skrl's Runner building both when the yaml's models.policy has an `rnn` entry.

The reward share (LocoManip-Marl-Direct-v0, an env with a reward_share command): RewardShareMAPPO with two-head
critics (MultiHeadValue). Agent i's reward is R_i = O_i + lambda_i T_j (the env's extras["reward_share"]: its own
stream O_i, its command-following stream T_i, the episode's lambda_i); head 0 of its critic predicts the return of
O_i, head 1 that of T_i, and its advantage is the GAE of R_i on V_O_i + lambda_i V_T_j, the other agent's head 1
(reward_share_streams, reward_share_targets).
"""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from skrl import config
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.multi_agents.torch import MultiAgent
from skrl.multi_agents.torch.mappo import MAPPO
from skrl.multi_agents.torch.mappo.mappo import compute_gae
from skrl.resources.schedulers.torch import KLAdaptiveLR
from skrl.utils.runner.torch import Runner

__all__ = ["LSTMGaussianPolicy", "MarlRunner", "MultiHeadValue", "RecurrentMAPPO", "RewardShareMAPPO",
           "reward_share_streams", "reward_share_targets"]

_ACTIVATIONS = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh}


class LSTMGaussianPolicy(GaussianMixin, Model):
    """observations -> LSTM -> MLP (layers, activation) -> mean actions, with a state-independent log std parameter.
    With skip_observations the MLP's input is the LSTM's output concatenated with the raw observations. With
    cell_cap s > 0 the cell state is squashed after every step, c <- s tanh(c / s), so it stays inside (-s, s) and
    cannot grow without bound over a long run (an uncapped policy's mean |c| rose from 4 to 11 over a 180 s stand);
    h keeps its usual o tanh(c). Such a policy carries a `cell_cap_value` buffer, which export_marl.py reads.

    Inputs carry the LSTM state as inputs["rnn"] = [h, c]. Without "terminated" in the inputs (acting) the LSTM takes
    one step from it. With them (an update) the observations are sequences of sequence_length steps, the state is each
    sequence's stored first one, and it is zeroed after every step that ended an episode (terminated or truncated).
    """

    def __init__(self, *, observation_space, state_space, action_space, device, num_envs: int, sequence_length: int,
                 hidden_size: int = 64, num_layers: int = 1, skip_observations: bool = False, cell_cap: float = 0.0,
                 layers: list[int] = (), activation: str = "elu",
                 clip_actions: bool = False, clip_log_std: bool = True, min_log_std: float = -20.0,
                 max_log_std: float = 2.0, initial_log_std: float = 0.0):
        Model.__init__(self, observation_space=observation_space, state_space=state_space,
                       action_space=action_space, device=device)
        GaussianMixin.__init__(self, clip_actions=clip_actions, clip_log_std=clip_log_std,
                               min_log_std=min_log_std, max_log_std=max_log_std)
        self.num_envs, self.sequence_length = num_envs, sequence_length
        self.hidden_size, self.num_layers = hidden_size, num_layers
        self.skip_observations = skip_observations
        self.lstm = nn.LSTM(self.num_observations, hidden_size, num_layers, batch_first=True)
        self.cell_cap = float(cell_cap)
        if self.cell_cap > 0.0:
            self.register_buffer("cell_cap_value", torch.tensor([self.cell_cap]))
        mlp, width = [], hidden_size + (self.num_observations if skip_observations else 0)
        for size in layers:
            mlp += [nn.Linear(width, size), _ACTIVATIONS[activation]()]
            width = size
        self.net = nn.Sequential(*mlp, nn.Linear(width, self.num_actions))
        self.log_std_parameter = nn.Parameter(torch.full((self.num_actions,), float(initial_log_std)))
        self.to(self.device)

    def get_specification(self):
        size = (self.num_layers, self.num_envs, self.hidden_size)
        return {"rnn": {"sequence_length": self.sequence_length, "sizes": [size, size]}}

    def compute(self, inputs, role=""):
        observations = inputs["observations"]
        h, c = inputs["rnn"]
        if "terminated" in inputs:
            length = self.sequence_length
            steps = observations.view(-1, length, observations.shape[-1])
            h = h.view(self.num_layers, -1, length, self.hidden_size)[:, :, 0].contiguous()
            c = c.view(self.num_layers, -1, length, self.hidden_size)[:, :, 0].contiguous()
            keep = (~(inputs["terminated"] | inputs["truncated"])).view(-1, length).float()
            outputs = []
            for t in range(length):
                out, (h, c) = self.lstm(steps[:, t : t + 1], (h, c))
                if self.cell_cap > 0.0:
                    c = self.cell_cap * torch.tanh(c / self.cell_cap)
                outputs.append(out)
                mask = keep[:, t].view(1, -1, 1)
                h, c = h * mask, c * mask
            features = torch.cat(outputs, dim=1).reshape(-1, self.hidden_size)
        else:
            out, (h, c) = self.lstm(observations.unsqueeze(1), (h, c))
            if self.cell_cap > 0.0:
                c = self.cell_cap * torch.tanh(c / self.cell_cap)
            features = out.squeeze(1)
        if self.skip_observations:
            features = torch.cat([features, observations], dim=-1)  # both env-major, in step order
        return self.net(features), {"log_std": self.log_std_parameter, "rnn": [h, c]}


class MultiHeadValue(DeterministicMixin, Model):
    """An MLP critic on the env state with num_outputs values (the reward share's: 0 the agent's own return, 1 its
    command-following return), as skrl's generated DeterministicModel on STATES otherwise."""

    def __init__(self, *, observation_space, state_space, action_space, device, layers: list[int] = (),
                 activation: str = "elu", num_outputs: int = 2):
        Model.__init__(self, observation_space=observation_space, state_space=state_space,
                       action_space=action_space, device=device)
        DeterministicMixin.__init__(self, clip_actions=False)
        mlp, width = [], self.num_states
        for size in layers:
            mlp += [nn.Linear(width, size), _ACTIVATIONS[activation]()]
            width = size
        self.net = nn.Sequential(*mlp, nn.Linear(width, num_outputs))
        self.to(self.device)

    def compute(self, inputs, role=""):
        return self.net(inputs["states"]), {}


def reward_share_streams(*, own: dict, track: dict, share: dict, next_values: dict | None, truncated: torch.Tensor,
                         bootstrap: dict, gamma: dict, other: dict) -> dict:
    """One step's reward-share streams as RecurrentMAPPO stores them, per agent i (all (num_envs, 1); next_values
    (num_envs, 2), both heads of each agent's critic on the next state):

        own   = O_i + b_i gamma V_O_i(next) truncated                    head 0's reward
        track = T_i + b_i gamma V_T_i(next) truncated                    head 1's reward
        cross = lambda_i (T_j + b_i gamma V_T_j(next) truncated)         the share of the other's tracking

    b_i is agent i's time_limit_bootstrap: everything in agent i's targets is bootstrapped at a time-out under its own
    flag, each stream with the head that predicts it (the cross term with the other agent's head 1), and the lambda
    of the ending episode. next_values may be None when no agent bootstraps a truncated env this step."""
    out = {}
    for uid in own:
        j = other[uid]
        boot = None
        if bootstrap[uid] and next_values is not None and truncated.any():
            boot = gamma[uid] * truncated.to(own[uid].dtype)
        if boot is None:
            out[uid] = {"own": own[uid], "track": track[uid], "cross": share[uid] * track[j]}
        else:
            out[uid] = {"own": own[uid] + boot * next_values[uid][:, :1],
                        "track": track[uid] + boot * next_values[uid][:, 1:2],
                        "cross": share[uid] * (track[j] + boot * next_values[j][:, 1:2])}
    return out


def reward_share_targets(*, own: dict, track: dict, cross: dict, share: dict, values: dict, last_values: dict,
                         last_share: dict, terminated: torch.Tensor, truncated: torch.Tensor, bootstrap: dict,
                         gamma: dict, gae_lambda: dict, other: dict) -> dict:
    """Per agent i, (returns (T, N, 2), advantages (T, N, 1)) from a rollout's stored streams (reward_share_streams;
    (T, N, 1) each), lambdas share[i] (T, N, 1), both heads' values (T, N, 2), the heads' values of the state after
    the rollout (N, 2) and that state's lambdas last_share (N, 1):

        returns[..., 0]  GAE return of own_i   with V_O_i            (head 0's target)
        returns[..., 1]  GAE return of track_i with V_T_i            (head 1's target)
        advantages       GAE of own_i + cross_i with V_O_i + lambda_i V_T_j, normalized once (skrl's compute_gae)

    The combined value of a state uses that state's lambda: step t's own, and the post-reset one after the rollout's
    last step. All GAEs of agent i cut the trace at time-outs under b_i (compute_gae's time_limit_bootstrap). Call it
    for every agent before any update changes a critic."""
    out = {}
    for uid in own:
        j = other[uid]
        kw = dict(terminated=terminated, truncated=truncated, discount_factor=gamma[uid],
                  lambda_coefficient=gae_lambda[uid], time_limit_bootstrap=bootstrap[uid])
        v, lv = values[uid], last_values[uid]
        ret_own, _ = compute_gae(rewards=own[uid], values=v[..., :1], last_values=lv[:, :1], **kw)
        ret_track, _ = compute_gae(rewards=track[uid], values=v[..., 1:2], last_values=lv[:, 1:2], **kw)
        _, advantages = compute_gae(
            rewards=own[uid] + cross[uid], values=v[..., :1] + share[uid] * values[j][..., 1:2],
            last_values=lv[:, :1] + last_share[uid] * last_values[j][:, 1:2], **kw)
        out[uid] = (torch.cat([ret_own, ret_track], dim=-1), advantages)
    return out


def caps20_delta(n_seq: int, length: int, dim: int, cfg: dict, device) -> torch.Tensor:
    """A consistent 20 Hz motion of the hip rolls as the actor would observe it, one per sequence (n_seq * length,
    dim), env-major: per sequence a frequency f ~ U(f_lo, f_hi) and per joint a phase; the joint's true velocity
    amp sin(2 pi f t + phi) reaches the reported velocity (dq_idx) through the drivers' 2nd-order Butterworth at lag_hz
    (its gain and phase at f) and the angle (q_idx) as its integral, -amp / (2 pi f) cos(2 pi f t + phi)."""
    t = torch.arange(length, device=device, dtype=torch.float32) * cfg["dt"]
    f = cfg["f_lo"] + (cfg["f_hi"] - cfg["f_lo"]) * torch.rand(n_seq, 1, 1, device=device)
    n = len(cfg["dq_idx"])
    phi = 2.0 * math.pi * torch.rand(n_seq, 1, n, device=device)
    w = 2.0 * math.pi * f
    arg = w * t.view(1, -1, 1) + phi
    delta = torch.zeros(n_seq, length, dim, device=device)
    if cfg.get("lag_hz"):
        wc = 2.0 * math.pi * cfg["lag_hz"]
        h = wc ** 2 / torch.complex(wc ** 2 - w ** 2, 2.0 * math.sqrt(0.5) * wc * w)  # the Butterworth at f
        gain, lag = h.abs(), torch.angle(h)
    else:
        gain, lag = torch.ones_like(w), torch.zeros_like(w)
    delta[:, :, cfg["dq_idx"]] = cfg["amp"] * gain * torch.sin(arg + lag)
    delta[:, :, cfg["q_idx"]] = -cfg["amp"] / w * torch.cos(arg)
    return delta.view(-1, dim)


class RecurrentMAPPO(MAPPO):
    """skrl's MAPPO with recurrent policies (critics without state), after skrl's PPO_RNN.

    While training, record_transition stores each step's input LSTM state and then moves on to the state the act
    produced, zeroed for envs whose episode ended. Outside training (evaluation scripts, which call act only) act
    moves on itself, and the script has to call reset_rnn(done) after every env step: an env that was reset would
    otherwise go on with its last episode's state, which no training episode started from.
    """

    def init(self, *, trainer_cfg=None) -> None:
        super().init(trainer_cfg=trainer_cfg)
        self._rnn_names, self._rnn_states, self._rnn_next, self._sequence_length = {}, {}, {}, {}
        for uid in self.possible_agents:
            spec = self.policies[uid].get_specification().get("rnn", {})
            self._sequence_length[uid] = spec.get("sequence_length", 1)
            self._rnn_names[uid], self._rnn_states[uid] = [], []
            for i, size in enumerate(spec.get("sizes", [])):
                if self.memories:
                    self.memories[uid].create_tensor(name=f"rnn_policy_{i}", size=(size[0], size[2]),
                                                     dtype=torch.float32, keep_dimensions=True)
                self._rnn_names[uid].append(f"rnn_policy_{i}")
                self._rnn_states[uid].append(torch.zeros(size, dtype=torch.float32, device=self.device))
            if self._rnn_names[uid] and self.memories and self._sequence_length[uid] != self.memories[uid].memory_size:
                raise ValueError(f"{uid}: sequence_length {self._sequence_length[uid]} must be the rollout length "
                                 f"{self.memories[uid].memory_size} (each env's rollout is one sequence)")
        if self.reward_share:
            self._init_reward_share()

    reward_share = False
    """RewardShareMAPPO: two-head critics and the reward share's targets (the module doc)."""

    def _init_reward_share(self):
        agents = list(self.possible_agents)
        if len(agents) != 2:
            raise ValueError(f"the reward share is between two agents, not {agents}")
        self._share_other = {agents[0]: agents[1], agents[1]: agents[0]}
        gammas = {float(self.cfg.discount_factor[uid]) for uid in agents}
        if len(gammas) != 1:
            # V_O_i + lambda_i V_T_j is one value only when both heads discount alike
            raise ValueError(f"the reward share needs one discount factor for both agents, not {gammas}")
        if not all(self._rnn_names[uid] for uid in agents):
            raise NotImplementedError("the reward share is implemented for the recurrent actors only")
        self._share_next = None  # the lambdas of the state after the last recorded step
        self._share_targets = {}
        if self.memories:
            for uid in agents:
                for name, size in (("values_heads", 2), ("returns_heads", 2), ("share_own", 1), ("share_track", 1),
                                   ("share_cross", 1), ("share_lambda", 1)):
                    self.memories[uid].create_tensor(name=name, size=size, dtype=torch.float32)
            self._share_tensor_names = ["observations", "states", "actions", "log_prob", "values_heads",
                                        "returns_heads", "advantages"]

    def _share_bootstrap(self) -> dict:
        return {uid: bool(self.cfg.time_limit_bootstrap[uid]) for uid in self.possible_agents}

    def _check_share_value_preprocessor(self, uid: str):
        if self._value_preprocessor[uid] != self._empty_preprocessor:  # (bound methods: equal, not identical)
            raise ValueError(f"{uid}: the reward share's two-head critics learn raw returns; list the agent in the"
                             f" agent yaml's no_value_preprocessor")

    def load(self, path: str) -> None:
        """skrl's load, except that an agent whose saved critic read another env state size (a checkpoint from before
        the critics' state lost the actors' duplicate observations) keeps its fresh critic, state scaler and optimizer:
        evaluation needs only the policies; a resumed run trains its critics anew."""
        modules = torch.load(path, map_location=self.device, weights_only=False)
        for uid in self.possible_agents:
            if uid not in modules:
                continue
            saved = modules[uid].get("state_preprocessor") or {}
            size = self.state_spaces[uid].shape[0]
            if "running_mean" in saved and saved["running_mean"].shape[0] != size:
                print(f"[WARN] {uid}: the checkpoint's critic reads a state of {saved['running_mean'].shape[0]}, the"
                      f" env's is {size}; loading the policy only (fresh critic, state scaler and optimizer)")
                for name in ("value", "state_preprocessor", "optimizer"):
                    modules[uid].pop(name, None)
            for name, data in modules[uid].items():
                module = self.checkpoint_modules[uid].get(name)
                if module is not None:
                    module.load_state_dict(data)
                    if hasattr(module, "eval"):
                        module.eval()

    def reset_rnn(self, done: torch.Tensor) -> None:
        """Zero the LSTM state of the envs where done (bool, (num_envs,) or (num_envs, 1))."""
        ids = done.view(-1).nonzero(as_tuple=False)[:, 0]
        if ids.numel():
            for states in self._rnn_states.values():
                for s in states:
                    s[:, ids] = 0.0

    def act(self, observations, states, *, timestep: int, timesteps: int):
        actions, log_prob, outputs, current_values = {}, {}, {}, {}
        for uid in self.possible_agents:
            inputs = {
                "observations": self._observation_preprocessor[uid](observations[uid]),
                "states": self._state_preprocessor[uid](states[uid]),
            }
            policy_inputs = {**inputs, "rnn": self._rnn_states[uid]} if self._rnn_names[uid] else inputs
            with torch.autocast(device_type=self._device_type, enabled=self.cfg.mixed_precision):
                actions[uid], outputs[uid] = self.policies[uid].act(policy_inputs, role="policy")
                log_prob[uid] = outputs[uid]["log_prob"]
                if self.training:
                    values, _ = self.values[uid].act(inputs, role="value")
                    if self.reward_share:  # both heads, raw
                        self._check_share_value_preprocessor(uid)
                        current_values[uid] = values
                    else:
                        current_values[uid] = self._value_preprocessor[uid](values, inverse=True)
            if self._rnn_names[uid]:
                self._rnn_next[uid] = outputs[uid]["rnn"]
                if not self.training:
                    self._rnn_states[uid] = self._rnn_next[uid]
        self._current_log_prob = log_prob
        self._current_values = current_values
        return actions, outputs

    def record_transition(self, *, observations, states, actions, rewards, next_observations, next_states,
                          terminated, truncated, infos, timestep: int, timesteps: int) -> None:
        MultiAgent.record_transition(
            self, observations=observations, states=states, actions=actions, rewards=rewards,
            next_observations=next_observations, next_states=next_states, terminated=terminated,
            truncated=truncated, infos=infos, timestep=timestep, timesteps=timesteps,
        )
        if not self.training:
            return
        self._current_next_observations = next_observations
        self._current_next_states = next_states
        if self.reward_share:
            self._record_reward_share(observations, states, actions, next_observations, next_states, terminated,
                                      truncated, infos, timestep, timesteps)
            return
        for uid in self.possible_agents:
            if self.cfg.rewards_shaper is not None:
                rewards[uid] = self.cfg.rewards_shaper(rewards[uid], timestep, timesteps)
            if self.cfg.time_limit_bootstrap[uid] and truncated[uid].any():
                with torch.no_grad():
                    inputs = {
                        "observations": self._observation_preprocessor[uid](next_observations[uid]),
                        "states": self._state_preprocessor[uid](next_states[uid]),
                    }
                    next_values, _ = self.values[uid].act(inputs, role="value")
                    next_values = self._value_preprocessor[uid](next_values, inverse=True)
                rewards[uid] += self.cfg.discount_factor[uid] * next_values * truncated[uid]
            rnn = {name: s.transpose(0, 1) for name, s in zip(self._rnn_names[uid], self._rnn_states[uid])}
            self.memories[uid].add_samples(
                observations=observations[uid], states=states[uid], actions=actions[uid], rewards=rewards[uid],
                terminated=terminated[uid], truncated=truncated[uid], log_prob=self._current_log_prob[uid],
                values=self._current_values[uid], **rnn,
            )
            if self._rnn_names[uid]:
                self._rnn_states[uid] = self._rnn_next[uid]
                ids = (terminated[uid] | truncated[uid]).view(-1).nonzero(as_tuple=False)[:, 0]
                if ids.numel():
                    for s in self._rnn_states[uid]:
                        s[:, ids] = 0.0

    def _record_reward_share(self, observations, states, actions, next_observations, next_states, terminated,
                             truncated, infos, timestep, timesteps) -> None:
        """record_transition with the reward share: per agent the env's streams (extras["reward_share"]), each
        bootstrapped at a time-out under the agent's own time_limit_bootstrap (reward_share_streams), both heads'
        values, and the lambda; R_i (own + cross) as the rewards."""
        info = (infos or {}).get("reward_share")
        if not info or "own" not in info:
            raise RuntimeError("the reward share needs the env's per-agent streams (extras['reward_share'])")
        agents = self.possible_agents
        column = lambda d: {uid: d[uid].reshape(-1, 1).float() for uid in agents}  # noqa: E731
        own, track, share = column(info["own"]), column(info["track"]), column(info["lambda"])
        self._share_next = {uid: v.clone() for uid, v in column(info["lambda_next"]).items()}
        if self.cfg.rewards_shaper is not None:  # (a scale: the same for both streams)
            own = {uid: self.cfg.rewards_shaper(v, timestep, timesteps) for uid, v in own.items()}
            track = {uid: self.cfg.rewards_shaper(v, timestep, timesteps) for uid, v in track.items()}
        bootstrap = self._share_bootstrap()
        truncated_any = truncated[agents[0]]
        next_values = None
        if any(bootstrap.values()) and truncated_any.any():
            with torch.no_grad():
                next_values = {uid: self.values[uid].act({
                    "observations": self._observation_preprocessor[uid](next_observations[uid]),
                    "states": self._state_preprocessor[uid](next_states[uid])}, role="value")[0] for uid in agents}
        streams = reward_share_streams(
            own=own, track=track, share=share, next_values=next_values, truncated=truncated_any, bootstrap=bootstrap,
            gamma={uid: self.cfg.discount_factor[uid] for uid in agents}, other=self._share_other)
        for uid in agents:
            j = self._share_other[uid]
            values = self._current_values[uid]
            rnn = {name: s.transpose(0, 1) for name, s in zip(self._rnn_names[uid], self._rnn_states[uid])}
            self.memories[uid].add_samples(
                observations=observations[uid], states=states[uid], actions=actions[uid],
                rewards=streams[uid]["own"] + streams[uid]["cross"], terminated=terminated[uid],
                truncated=truncated[uid], log_prob=self._current_log_prob[uid],
                values=values[:, :1] + share[uid] * self._current_values[j][:, 1:2], values_heads=values,
                share_own=streams[uid]["own"], share_track=streams[uid]["track"], share_cross=streams[uid]["cross"],
                share_lambda=share[uid], **rnn,
            )
            self._rnn_states[uid] = self._rnn_next[uid]
            ids = (terminated[uid] | truncated[uid]).view(-1).nonzero(as_tuple=False)[:, 0]
            if ids.numel():
                for s in self._rnn_states[uid]:
                    s[:, ids] = 0.0

    def _compute_reward_share_targets(self) -> dict:
        """Every agent's head targets and advantage (reward_share_targets), before any agent's update changes a
        critic: agent i's advantage reads the other agent's head 1."""
        agents = self.possible_agents
        last_values = {}
        with torch.no_grad(), torch.autocast(device_type=self._device_type, enabled=self.cfg.mixed_precision):
            for uid in agents:
                value = self.values[uid]
                inputs = {"observations": self._observation_preprocessor[uid](self._current_next_observations[uid]),
                          "states": self._state_preprocessor[uid](self._current_next_states[uid])}
                value.enable_training_mode(False)
                last_values[uid] = value.act(inputs, role="value")[0]
                value.enable_training_mode(True)
        get = lambda name: {uid: self.memories[uid].get_tensor_by_name(name) for uid in agents}  # noqa: E731
        first = self.memories[agents[0]]
        return reward_share_targets(
            own=get("share_own"), track=get("share_track"), cross=get("share_cross"), share=get("share_lambda"),
            values=get("values_heads"), last_values=last_values, last_share=self._share_next,
            terminated=first.get_tensor_by_name("terminated"), truncated=first.get_tensor_by_name("truncated"),
            bootstrap=self._share_bootstrap(), gamma={uid: self.cfg.discount_factor[uid] for uid in agents},
            gae_lambda={uid: self.cfg.gae_lambda[uid] for uid in agents}, other=self._share_other)

    def update(self, *, timestep: int, timesteps: int, uid: str) -> None:
        if not self._rnn_names[uid]:
            return super().update(timestep=timestep, timesteps=timesteps, uid=uid)
        policy, value, memory = self.policies[uid], self.values[uid], self.memories[uid]

        if self.reward_share:
            if uid == self.possible_agents[0]:  # all agents' targets, before the first update
                self._share_targets = self._compute_reward_share_targets()
            returns, advantages = self._share_targets.pop(uid)
            memory.set_tensor_by_name("returns_heads", returns)
            memory.set_tensor_by_name("advantages", advantages)
            names = self._share_tensor_names + ["terminated", "truncated"]
        else:
            with torch.no_grad(), torch.autocast(device_type=self._device_type, enabled=self.cfg.mixed_precision):
                inputs = {
                    "observations": self._observation_preprocessor[uid](self._current_next_observations[uid]),
                    "states": self._state_preprocessor[uid](self._current_next_states[uid]),
                }
                value.enable_training_mode(False)
                last_values, _ = value.act(inputs, role="value")
                value.enable_training_mode(True)
                last_values = self._value_preprocessor[uid](last_values, inverse=True)

            values = memory.get_tensor_by_name("values")
            returns, advantages = compute_gae(
                rewards=memory.get_tensor_by_name("rewards"),
                terminated=memory.get_tensor_by_name("terminated"),
                truncated=memory.get_tensor_by_name("truncated"),
                values=values,
                last_values=last_values,
                discount_factor=self.cfg.discount_factor[uid],
                lambda_coefficient=self.cfg.gae_lambda[uid],
                time_limit_bootstrap=self.cfg.time_limit_bootstrap[uid],
            )
            memory.set_tensor_by_name("values", self._value_preprocessor[uid](values, train=True))
            memory.set_tensor_by_name("returns", self._value_preprocessor[uid](returns, train=True))
            memory.set_tensor_by_name("advantages", advantages)
            names = self._tensors_names + ["terminated", "truncated"]

        # whole sequences: each mini-batch is a set of envs, each with its rollout in order
        mini_batches, length = self.cfg.mini_batches[uid], self._sequence_length[uid]
        batches = memory.sample_all(names=names, mini_batches=mini_batches, sequence_length=length)
        rnn_batches = memory.sample_all(names=self._rnn_names[uid], mini_batches=mini_batches, sequence_length=length)

        cumulative_policy_loss = cumulative_entropy_loss = cumulative_value_loss = cumulative_caps_term = 0
        cumulative_head_losses = torch.zeros(2, device=self.device)
        caps_steps, caps_scale = 0, 0.0
        for epoch in range(self.cfg.learning_epochs[uid]):
            kl_divergences = []
            for batch, rnn_batch in zip(batches, rnn_batches):
                (sampled_observations, sampled_states, sampled_actions, sampled_log_prob, sampled_values,
                 sampled_returns, sampled_advantages, sampled_terminated, sampled_truncated) = batch
                with torch.autocast(device_type=self._device_type, enabled=self.cfg.mixed_precision):
                    inputs = {
                        "observations": self._observation_preprocessor[uid](sampled_observations, train=not epoch),
                        "states": self._state_preprocessor[uid](sampled_states, train=not epoch),
                    }
                    _, outputs = policy.act({
                        **inputs, "taken_actions": sampled_actions, "rnn": [s.transpose(0, 1) for s in rnn_batch],
                        "terminated": sampled_terminated, "truncated": sampled_truncated,
                    }, role="policy")
                    next_log_prob = outputs["log_prob"]

                    with torch.no_grad():
                        ratio = next_log_prob - sampled_log_prob
                        kl_divergence = ((torch.exp(ratio) - 1) - ratio).mean()
                        kl_divergences.append(kl_divergence)
                    if self.cfg.kl_threshold[uid] and kl_divergence > self.cfg.kl_threshold[uid]:
                        break

                    if self.cfg.entropy_loss_scale[uid]:
                        entropy_loss = -self.cfg.entropy_loss_scale[uid] * policy.get_entropy(role="policy").mean()
                    else:
                        entropy_loss = 0

                    ratio = torch.exp(next_log_prob - sampled_log_prob)
                    surrogate = sampled_advantages * ratio
                    surrogate_clipped = sampled_advantages * torch.clip(
                        ratio, 1.0 - self.cfg.ratio_clip[uid], 1.0 + self.cfg.ratio_clip[uid]
                    )
                    policy_loss = -torch.min(surrogate, surrogate_clipped).mean()

                    # caps20: the policy's change of mean action under a 20 Hz hip-roll motion of its inputs
                    caps_loss = 0
                    caps = (getattr(self, "caps20", None) or {}).get(uid)
                    caps_scale = caps["weight"] * (caps["scale_fn"]() if caps and caps.get("scale_fn") else 1.0) if caps else 0.0
                    if caps_scale > 0.0:
                        delta = caps20_delta(sampled_observations.shape[0] // length, length,
                                             sampled_observations.shape[-1], caps, self.device)
                        perturbed = self._observation_preprocessor[uid](sampled_observations + delta, train=False)
                        mean_p, _ = policy.compute({"observations": perturbed, "rnn": [s.transpose(0, 1) for s in rnn_batch],
                                                    "terminated": sampled_terminated, "truncated": sampled_truncated},
                                                   role="policy")
                        caps_term = (mean_p - outputs["mean_actions"]).square().sum(-1).mean()
                        caps_loss = caps_scale * caps_term
                        cumulative_caps_term += caps_term.item()
                        caps_steps += 1

                    predicted_values, _ = value.act(inputs, role="value")
                    if self.cfg.value_clip[uid] > 0:
                        predicted_values = sampled_values + torch.clip(
                            predicted_values - sampled_values, min=-self.cfg.value_clip[uid], max=self.cfg.value_clip[uid]
                        )
                    if self.reward_share:
                        # both heads (each clipped above), their MSEs summed
                        head_losses = (sampled_returns - predicted_values).square().mean(dim=0)
                        value_loss = self.cfg.value_loss_scale[uid] * head_losses.sum()
                        cumulative_head_losses += head_losses.detach()
                    else:
                        value_loss = self.cfg.value_loss_scale[uid] * F.mse_loss(sampled_returns, predicted_values)

                self.optimizers[uid].zero_grad()
                self.scaler.scale(policy_loss + entropy_loss + value_loss + caps_loss).backward()
                if config.torch.is_distributed:
                    policy.reduce_parameters()
                    value.reduce_parameters()
                if self.cfg.grad_norm_clip[uid] > 0:
                    self.scaler.unscale_(self.optimizers[uid])
                    nn.utils.clip_grad_norm_(itertools.chain(policy.parameters(), value.parameters()),
                                             self.cfg.grad_norm_clip[uid])
                self.scaler.step(self.optimizers[uid])
                self.scaler.update()

                cumulative_policy_loss += policy_loss.item()
                cumulative_value_loss += value_loss.item()
                if self.cfg.entropy_loss_scale[uid]:
                    cumulative_entropy_loss += entropy_loss.item()

            if self.schedulers[uid]:
                if isinstance(self.schedulers[uid], KLAdaptiveLR):
                    kl = torch.tensor(kl_divergences, device=self.device).mean()
                    if config.torch.is_distributed:
                        torch.distributed.all_reduce(kl, op=torch.distributed.ReduceOp.SUM)
                        kl /= config.torch.world_size
                    self.schedulers[uid].step(kl.item())
                else:
                    self.schedulers[uid].step()

        steps = self.cfg.learning_epochs[uid] * self.cfg.mini_batches[uid]
        self.track_data(f"Loss / Policy loss ({uid})", cumulative_policy_loss / steps)
        self.track_data(f"Loss / Value loss ({uid})", cumulative_value_loss / steps)
        if self.reward_share:
            head = (cumulative_head_losses / steps).tolist()
            self.track_data(f"Loss / Value loss own head ({uid})", head[0])
            self.track_data(f"Loss / Value loss tracking head ({uid})", head[1])
        if self.cfg.entropy_loss_scale[uid]:
            self.track_data(f"Loss / Entropy loss ({uid})", cumulative_entropy_loss / steps)
        if (getattr(self, "caps20", None) or {}).get(uid):
            # the mean squared change of the mean action (action units^2) under the 20 Hz motion, and its weight now
            self.track_data(f"Loss / CAPS20 term ({uid})", cumulative_caps_term / max(caps_steps, 1))
            self.track_data(f"Loss / CAPS20 weight ({uid})", caps_scale)
        self.track_data(f"Policy / Standard deviation ({uid})", policy.distribution(role="policy").stddev.mean().item())
        if self.schedulers[uid]:
            self.track_data(f"Learning / Learning rate ({uid})", self.schedulers[uid].get_last_lr()[0])


class RewardShareMAPPO(RecurrentMAPPO):
    """RecurrentMAPPO with the reward share (the module doc; MarlRunner picks it for an env with a reward_share
    command)."""

    reward_share = True


class MarlRunner(Runner):
    """skrl's Runner; with models.policy.rnn ({hidden_size, num_layers, skip_observations}) in the cfg, the policies are
    LSTMGaussianPolicy (the MLP after the LSTM from models.policy.network[0]) and the agent RecurrentMAPPO. For an env
    with a reward share (env.unwrapped.reward_share, LocoManip-Marl-Direct-v0) the agent is RewardShareMAPPO and the
    critics MultiHeadValue with two outputs (models.value.network[0]'s layers).

    log_std_bounds: per agent, its log std's (low, high): the cfg's log_std_bounds, then the env cfg's
    policy_log_std_bounds over them (agents in neither: models.policy's). The models clamp their log std in the
    forward pass at models.policy's bounds, one pair for all agents, so those are widened here to hold every agent's:
    with them left at the yaml's -3.0, an agent given a lower floor never got below it. scripts/skrl/train.py keeps
    each agent's parameter inside its own pair."""

    def __init__(self, env, cfg: dict, **kwargs):
        policy = cfg["models"]["policy"]
        self._rnn_cfg = policy.get("rnn")
        bounds = {uid: (policy["min_log_std"], policy["max_log_std"]) for uid in env.possible_agents}
        per_agent = {**(cfg.get("log_std_bounds") or {}), **getattr(env.unwrapped.cfg, "policy_log_std_bounds", {})}
        bounds.update({uid: (float(low), float(high)) for uid, (low, high) in per_agent.items()})
        self.log_std_bounds = bounds
        policy["min_log_std"] = min(low for low, _ in bounds.values())
        policy["max_log_std"] = max(high for _, high in bounds.values())
        self._reward_share = getattr(env.unwrapped, "reward_share", None) is not None
        if self._reward_share and not self._rnn_cfg:
            raise NotImplementedError("the reward share is implemented for the recurrent actors only")
        super().__init__(env, cfg, **kwargs)

    def _generate_models(self, env, cfg: dict):
        if not self._rnn_cfg:
            return super()._generate_models(env, cfg)
        policy_cfg = cfg["models"].pop("policy")
        value_cfg = cfg["models"].pop("value") if self._reward_share else None
        models = super()._generate_models(env, cfg)  # the critics (none here with the reward share)
        if value_cfg is not None:
            for uid in env.possible_agents:
                models[uid]["value"] = MultiHeadValue(
                    observation_space=env.observation_spaces[uid], state_space=env.state_spaces[uid],
                    action_space=env.action_spaces[uid], device=env.device,
                    layers=value_cfg["network"][0]["layers"], activation=value_cfg["network"][0]["activations"],
                    num_outputs=2)
        network = policy_cfg["network"][0]
        for uid in env.possible_agents:
            models[uid]["policy"] = LSTMGaussianPolicy(
                observation_space=env.observation_spaces[uid], state_space=env.state_spaces[uid],
                action_space=env.action_spaces[uid], device=env.device, num_envs=env.num_envs,
                sequence_length=cfg["agent"]["rollouts"], hidden_size=self._rnn_cfg["hidden_size"],
                num_layers=self._rnn_cfg["num_layers"],
                skip_observations=self._rnn_cfg.get("skip_observations", False),
                cell_cap=self._rnn_cfg.get("cell_cap", 0.0),
                layers=network["layers"], activation=network["activations"],
                clip_actions=policy_cfg["clip_actions"], clip_log_std=policy_cfg["clip_log_std"],
                min_log_std=policy_cfg["min_log_std"], max_log_std=policy_cfg["max_log_std"],
                initial_log_std=policy_cfg["initial_log_std"],
            )
        return models

    def _component(self, name: str):
        if self._rnn_cfg and name.lower() == "mappo":
            return RewardShareMAPPO if self._reward_share else RecurrentMAPPO
        return super()._component(name)
