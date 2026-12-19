"""Recurrent actors (after rsl_rl's RNNActorMLPCritic): an LSTM over each actor's observations ahead of its MLP,
optionally with the raw observations concatenated to the LSTM's output (skip_observations); the critics stay MLPs.

skrl 2.1 has a recurrent PPO (PPO_RNN) but no recurrent MAPPO, and its yaml model instantiators build no RNNs. Here:
LSTMGaussianPolicy is the actor; RecurrentMAPPO is MAPPO with PPO_RNN's handling of the actors' LSTM state (kept per
env, zeroed at episode ends, stored with each step, and trained on each env's whole rollout as one sequence from its
stored first state); MarlRunner is skrl's Runner building both when the yaml's models.policy has an `rnn` entry.

The reward share (an env with a reward_share command): RewardShareMAPPO with two-head
critics (MultiHeadValue). Agent i's reward is R_i = O_i + lambda_i T_j (the env's extras["reward_share"]: its own
stream O_i, its command-following stream T_i, the episode's lambda_i); head 0 of its critic predicts the return of
O_i, head 1 that of T_i, and its advantage is the GAE of R_i on V_O_i + lambda_i V_T_j, the other agent's head 1
(reward_share_streams, reward_share_targets).

An actor can be held as it is while its critic trains (RecurrentMAPPO.policy_frozen, which MarlRunner takes from the
env: LocoManipMarlEnv.policy_frozen, the env cfg's warm_start_frozen_policies). A policy can also be updated on only
some of its action dimensions (RecurrentMAPPO.policy_action_dims, from LocoManipMarlEnv.policy_action_dims, the env
cfg's warm_start_policy_action_dims): its log-probability is then summed over those alone
(LSTMGaussianPolicy.log_prob_dims), when acting and in the update. The whole-body agent's through the warm start: the
legs' 12, while its 14 arm outputs have no gain.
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

try:
    from .symmetry import compute_recurrent_symmetry_loss
except ImportError:  # loaded from its file, outside the package (evals/common's CPU tests): symmetry.py beside it
    import importlib.util as _importlib_util
    import os as _os

    _spec = _importlib_util.spec_from_file_location(
        "locomanip_symmetry", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "symmetry.py"))
    _symmetry = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_symmetry)
    compute_recurrent_symmetry_loss = _symmetry.compute_recurrent_symmetry_loss

__all__ = ["LSTMGaussianPolicy", "MarlRunner", "MultiHeadValue", "RecurrentMAPPO", "RewardShareMAPPO",
           "per_action_dims", "reward_share_streams", "reward_share_targets"]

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

    log_prob_dims ((num_actions,) bool, or None: all, skrl's sum): the action dimensions the log-probability act
    returns is summed over. Every dimension is sampled as ever; a dimension left out is in no ratio, clipped
    surrogate or KL computed from that log-probability, so neither its mean's output row nor its log std gets a
    gradient from them. RecurrentMAPPO sets it once per rollout.
    """

    log_prob_dims: torch.Tensor | None = None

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

    def act(self, inputs, *, role: str = ""):
        """GaussianMixin.act, its log-probability summed over log_prob_dims when they are set."""
        actions, outputs = super().act(inputs, role=role)
        if self.log_prob_dims is not None:
            log_prob = self._g_distribution.log_prob(inputs.get("taken_actions", actions))
            outputs["log_prob"] = log_prob[..., self.log_prob_dims].sum(dim=-1, keepdim=True)
        return actions, outputs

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


class RecurrentMAPPO(MAPPO):
    """skrl's MAPPO with recurrent policies (critics without state), after skrl's PPO_RNN.

    While training, record_transition stores each step's input LSTM state and then moves on to the state the act
    produced, zeroed for envs whose episode ended. Outside training (evaluation scripts, which call act only) act
    moves on itself, and the script has to call reset_rnn(done) after every env step: an env that was reset would
    otherwise go on with its last episode's state, which no training episode started from.
    """

    def init(self, *, trainer_cfg=None) -> None:
        super().init(trainer_cfg=trainer_cfg)
        self._action_dims_due = {uid: True for uid in self.possible_agents}  # (_latch_action_dims)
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
        self._kl_anchor_policies = {}
        self._kl_anchor_obs_pre = {}
        self._kl_anchor_weights = {}
        self._kl_anchor_decay_steps = 50000
        self._kl_anchor_crouch_scale = 0.2
        self._kl_anchor_env = None

    def setup_kl_anchor(
        self,
        checkpoint_path: str,
        weights: dict[str, tuple[float, float]],
        decay_steps: int = 50000,
        crouch_scale: float = 0.2,
        env=None,
    ) -> None:
        """Load frozen Stage-1 reference actors + obs scalers for decaying KL regularisation in Stage 2."""
        import copy

        modules = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self._kl_anchor_decay_steps = max(1, int(decay_steps))
        self._kl_anchor_crouch_scale = float(crouch_scale)
        self._kl_anchor_env = env
        for uid, (w0, w1) in (weights or {}).items():
            if uid not in self.possible_agents or uid not in modules or (w0 <= 0.0 and w1 <= 0.0):
                continue
            ref_pol = copy.deepcopy(self.policies[uid]).to(self.device)
            ref_pol.load_state_dict(modules[uid]["policy"])
            ref_pol.eval()
            for p in ref_pol.parameters():
                p.requires_grad_(False)
            ref_pre = copy.deepcopy(self._observation_preprocessor[uid])
            if "observation_preprocessor" in modules[uid] and hasattr(ref_pre, "load_state_dict"):
                ref_pre.load_state_dict(modules[uid]["observation_preprocessor"])
            if hasattr(ref_pre, "eval"):
                ref_pre.eval()
            self._kl_anchor_policies[uid] = ref_pol
            self._kl_anchor_obs_pre[uid] = ref_pre
            self._kl_anchor_weights[uid] = (float(w0), float(w1))
            if self.memories and uid in self.memories:
                self.memories[uid].create_tensor(name="kl_crouch_mask", size=1, dtype=torch.float32)
            print(f"[INFO] {uid}: decaying KL anchor loaded from {checkpoint_path} "
                  f"({w0:g} -> {w1:g} over {self._kl_anchor_decay_steps} steps, crouch_scale={crouch_scale:g})")

    def _kl_anchor_weight(self, uid: str, timestep: int) -> float:
        w0, w1 = self._kl_anchor_weights[uid]
        frac = min(1.0, max(0.0, float(timestep) / float(self._kl_anchor_decay_steps)))
        return w1 + 0.5 * (w0 - w1) * (1.0 + math.cos(math.pi * frac))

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

    def load(self, path: str, policy_only: bool = False) -> None:
        """skrl's load, except that when `policy_only=True` or an agent's saved critic read another env state size,
        it keeps its fresh critic, state scaler and optimizer and loads only the policy + observation scaler."""
        modules = torch.load(path, map_location=self.device, weights_only=False)
        for uid in self.possible_agents:
            if uid not in modules:
                continue
            saved = modules[uid].get("state_preprocessor") or {}
            size = self.state_spaces[uid].shape[0]
            if policy_only or ("running_mean" in saved and saved["running_mean"].shape[0] != size):
                reason = "policy_only=True" if policy_only else f"state {saved['running_mean'].shape[0]} != {size}"
                print(f"[INFO] {uid}: loading policy & observation scaler only ({reason}; fresh critic & optimizer)")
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

    policy_action_dims = None
    """callable(uid) -> [[include, count], ...] or None, set by MarlRunner from the env
    (LocoManipMarlEnv.policy_action_dims; None: every policy is updated on all its action dimensions). While it gives
    runs for an agent, that policy's log-probability is summed over the included dimensions alone
    (LSTMGaussianPolicy.log_prob_dims): the one stored with each step of the rollout and the update's (the ratio, the
    clipped surrogate, the KL of the early stop and of the adaptive learning rate). The other dimensions are sampled
    and sent to the env as ever, and their output rows and log std get no gradient from the policy loss. It is read
    once per rollout, at the rollout's first act (_latch_action_dims), so an update uses the dimensions its rollout's
    log-probabilities were stored with and a change takes effect at an update boundary."""

    def _latch_action_dims(self, uid: str, timestep: int) -> None:
        """At the first act of a rollout: set the policy's log_prob_dims for the rollout and its update from
        policy_action_dims, and say so when they change."""
        if not self._action_dims_due[uid]:
            return
        self._action_dims_due[uid] = False
        policy = self.policies[uid]
        if not hasattr(policy, "log_prob_dims"):
            return
        spec = self.policy_action_dims(uid) if self.policy_action_dims else None
        mask = None
        if spec is not None:
            mask = torch.tensor([bool(v) for v in per_action_dims(spec, policy.num_actions)], device=policy.device)
        was = policy.log_prob_dims
        if mask is not None and (was is None or not torch.equal(mask, was)):
            print(f"[INFO] {uid}: policy update on {int(mask.sum())} of {mask.numel()} action dimensions {spec}"
                  f" (the log-probability's sum) applied from the rollout at timestep {timestep}")
        elif mask is None and was is not None:
            print(f"[INFO] {uid}: policy update on all {policy.num_actions} action dimensions: the restriction is"
                  f" released from the rollout at timestep {timestep}")
        policy.log_prob_dims = mask

    def act(self, observations, states, *, timestep: int, timesteps: int):
        actions, log_prob, outputs, current_values = {}, {}, {}, {}
        for uid in self.possible_agents:
            if self.training:
                self._latch_action_dims(uid, timestep)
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
        self._send_mean_actions(outputs)
        return actions, outputs

    mean_action_sink = None
    """The env's set_policy_mean_actions (MarlRunner wires it), or None: each step's deterministic mean actions per
    agent, sent before the env steps, for the smoothness terms charged on them (the env cfg's
    smoothness_on_mean_action, smoothness.py)."""

    def _send_mean_actions(self, outputs: dict):
        if self.mean_action_sink is not None:
            self.mean_action_sink({uid: outputs[uid]["mean_actions"] for uid in self.possible_agents})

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
        crouch_mask = None
        if self._kl_anchor_policies and self._kl_anchor_env is not None:
            arm_cmd = getattr(self._kl_anchor_env, "_arm_command", None)
            if arm_cmd is not None and hasattr(arm_cmd, "needs_legs") and hasattr(arm_cmd, "arm_mode"):
                crouch_mask = (arm_cmd.needs_legs & arm_cmd.arm_mode).float().unsqueeze(-1)
        for uid in agents:
            j = self._share_other[uid]
            values = self._current_values[uid]
            rnn = {name: s.transpose(0, 1) for name, s in zip(self._rnn_names[uid], self._rnn_states[uid])}
            extra_samples = {}
            if uid in self._kl_anchor_policies:
                cm = crouch_mask if crouch_mask is not None else torch.zeros_like(terminated[uid], dtype=torch.float32)
                extra_samples["kl_crouch_mask"] = cm
            self.memories[uid].add_samples(
                observations=observations[uid], states=states[uid], actions=actions[uid],
                rewards=streams[uid]["own"] + streams[uid]["cross"], terminated=terminated[uid],
                truncated=truncated[uid], log_prob=self._current_log_prob[uid],
                values=values[:, :1] + share[uid] * self._current_values[j][:, 1:2], values_heads=values,
                share_own=streams[uid]["own"], share_track=streams[uid]["track"], share_cross=streams[uid]["cross"],
                share_lambda=share[uid], **extra_samples, **rnn,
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

    policy_frozen = None
    """callable(uid) -> bool, set by MarlRunner from the env (LocoManipMarlEnv.policy_frozen; None: no actor is ever
    frozen). While it is True the agent's update steps on its critic's loss alone: the actor's parameters get no
    gradient and stay bit for bit as they are, and the learning-rate schedule (one rate for the agent's actor and
    critic) is not stepped, since a frozen actor's KL of about 0 would drive it to its cap. The observation and state
    scalers are fitted as in any update."""
    symmetry_spec = None
    """callable(uid) -> (LegsMirrorSpec, weight) | None, set by MarlRunner from the env (LocoManipMarlEnv.symmetry_spec)."""

    def update(self, *, timestep: int, timesteps: int, uid: str) -> None:
        # the rollout is over: the next act reads the policy's action dimensions again (_latch_action_dims); this
        # update uses the ones the rollout's log-probabilities were stored with
        self._action_dims_due[uid] = True
        if not self._rnn_names[uid]:
            return super().update(timestep=timestep, timesteps=timesteps, uid=uid)
        policy, value, memory = self.policies[uid], self.values[uid], self.memories[uid]
        frozen = bool(self.policy_frozen and self.policy_frozen(uid))
        was_frozen = getattr(self, "_was_frozen", {})
        if frozen != was_frozen.get(uid, False):
            print(f"[INFO] {uid}: actor {'frozen, its critic alone trains' if frozen else 'released, it trains'}"
                  f" from the update at timestep {timestep}")
        self._was_frozen = {**was_frozen, uid: frozen}

        if self.reward_share:
            if uid == self.possible_agents[0]:  # all agents' targets, before the first update
                self._share_targets = self._compute_reward_share_targets()
            returns, advantages = self._share_targets.pop(uid)
            memory.set_tensor_by_name("returns_heads", returns)
            memory.set_tensor_by_name("advantages", advantages)
            names = self._share_tensor_names + ["terminated", "truncated"]
            if uid in self._kl_anchor_policies:
                names = names + ["kl_crouch_mask"]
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

        cumulative_policy_loss = cumulative_entropy_loss = cumulative_value_loss = cumulative_sym_loss = 0
        cumulative_kl_anchor = 0.0
        cumulative_head_losses = torch.zeros(2, device=self.device)
        sym = self.symmetry_spec(uid) if (self.symmetry_spec and not frozen) else None
        kl_w = self._kl_anchor_weight(uid, timestep) if (not frozen and uid in self._kl_anchor_policies) else 0.0
        for epoch in range(self.cfg.learning_epochs[uid]):
            kl_divergences = []
            for batch, rnn_batch in zip(batches, rnn_batches):
                if uid in self._kl_anchor_policies and self.reward_share:
                    (sampled_observations, sampled_states, sampled_actions, sampled_log_prob, sampled_values,
                     sampled_returns, sampled_advantages, sampled_terminated, sampled_truncated,
                     sampled_crouch) = batch
                else:
                    (sampled_observations, sampled_states, sampled_actions, sampled_log_prob, sampled_values,
                     sampled_returns, sampled_advantages, sampled_terminated, sampled_truncated) = batch
                    sampled_crouch = None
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
                    kl_anchor_loss = 0.0
                    if kl_w > 0.0:
                        dist_cur = policy.distribution(role="policy")
                        mu_cur, std_cur = dist_cur.loc, dist_cur.scale.clamp(min=1e-4)
                        with torch.no_grad():
                            ref_obs = self._kl_anchor_obs_pre[uid](sampled_observations, train=False)
                            ref_pol = self._kl_anchor_policies[uid]
                            _, ref_out = ref_pol.act({
                                "observations": ref_obs,
                                "rnn": [torch.zeros_like(s.transpose(0, 1)) for s in rnn_batch],
                                "terminated": sampled_terminated,
                                "truncated": sampled_truncated,
                            }, role="policy")
                            ref_dist = ref_pol.distribution(role="policy")
                            mu_ref = ref_out["mean_actions"]
                            std_ref = ref_dist.scale.clamp(min=1e-4)
                        kl_per_step = (
                            torch.log(std_ref / std_cur)
                            + (std_cur.square() + (mu_cur - mu_ref).square()) / (2.0 * std_ref.square())
                            - 0.5
                        ).sum(dim=-1)
                        if uid == "legs" and sampled_crouch is not None:
                            gate = torch.where(
                                sampled_crouch.view(-1) > 0.5,
                                torch.full_like(kl_per_step, self._kl_anchor_crouch_scale),
                                torch.ones_like(kl_per_step),
                            )
                            kl_mean = (kl_per_step * gate).mean()
                        else:
                            kl_mean = kl_per_step.mean()
                        kl_anchor_loss = kl_w * kl_mean
                        policy_loss = policy_loss + kl_anchor_loss
                        cumulative_kl_anchor += kl_mean.item()
                    if sym is not None:
                        sym_spec, sym_weight = sym
                        sym_loss = compute_recurrent_symmetry_loss(
                            policy, sampled_observations, inputs["observations"], self._observation_preprocessor[uid],
                            sampled_terminated, sampled_truncated, sym_spec, sym_weight,
                        )
                    else:
                        sym_loss = 0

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
                loss = value_loss if frozen else policy_loss + entropy_loss + sym_loss + value_loss
                self.scaler.scale(loss).backward()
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
                if sym is not None:
                    cumulative_sym_loss += sym_loss.item()

            if self.schedulers[uid] and not frozen:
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
        if uid in self._kl_anchor_policies:
            self.track_data(f"Loss / KL anchor ({uid})", cumulative_kl_anchor / steps)
            self.track_data(f"Loss / KL anchor weight ({uid})", kl_w)
        if self.reward_share:
            head = (cumulative_head_losses / steps).tolist()
            self.track_data(f"Loss / Value loss own head ({uid})", head[0])
            self.track_data(f"Loss / Value loss tracking head ({uid})", head[1])
        if self.cfg.entropy_loss_scale[uid]:
            self.track_data(f"Loss / Entropy loss ({uid})", cumulative_entropy_loss / steps)
        if sym is not None:
            self.track_data(f"Loss / Symmetry loss ({uid})", cumulative_sym_loss / steps)
        self.track_data(f"Policy / Standard deviation ({uid})", policy.distribution(role="policy").stddev.mean().item())
        if self.schedulers[uid]:
            self.track_data(f"Learning / Learning rate ({uid})", self.schedulers[uid].get_last_lr()[0])


class RewardShareMAPPO(RecurrentMAPPO):
    """RecurrentMAPPO with the reward share (the module doc; MarlRunner picks it for an env with a reward_share
    command)."""

    reward_share = True


def _log_std_bounds(spec) -> tuple:
    """(low, high) from [low, high], or (low, high) tensors from runs [[low, high, count], ...]."""
    if isinstance(spec[0], (list, tuple)):
        low = [float(lo) for lo, _, count in spec for _ in range(int(count))]
        high = [float(hi) for _, hi, count in spec for _ in range(int(count))]
        return torch.tensor(low), torch.tensor(high)
    low, high = spec
    return float(low), float(high)


def per_action_dims(spec, size: int) -> list:
    """One value per action dimension from runs [[value, count], ...] in action order."""
    values = [value for value, count in spec for _ in range(int(count))]
    if len(values) != size:
        raise ValueError(f"runs {spec} cover {len(values)} action dimensions, the policy has {size}")
    return values


class MarlRunner(Runner):
    """skrl's Runner; with models.policy.rnn ({hidden_size, num_layers, skip_observations}) in the cfg, the policies are
    LSTMGaussianPolicy (the MLP after the LSTM from models.policy.network[0]) and the agent RecurrentMAPPO. For an env
    with a reward share (env.unwrapped.reward_share) the agent is RewardShareMAPPO and the
    critics MultiHeadValue with two outputs (models.value.network[0]'s layers).

    log_std_bounds: per agent, its log std's (low, high): the cfg's log_std_bounds, then the env cfg's
    policy_log_std_bounds over them (agents in neither: models.policy's). A bound may also be given per run of action
    dimensions, [[low, high, count], ...] in action order (the whole-body agent's legs then arms); it is kept as
    (low, high) tensors over the actions. The models clamp their log std in the forward pass at models.policy's
    bounds, one pair for all agents, so those are widened here to hold every agent's: with them left at the yaml's
    -3.0, an agent given a lower floor never got below it. scripts/skrl/train.py keeps each agent's parameter inside
    its own bounds."""

    def __init__(self, env, cfg: dict, **kwargs):
        policy = cfg["models"]["policy"]
        self._rnn_cfg = policy.get("rnn")
        bounds = {uid: (policy["min_log_std"], policy["max_log_std"]) for uid in env.possible_agents}
        per_agent = {**(cfg.get("log_std_bounds") or {}), **getattr(env.unwrapped.cfg, "policy_log_std_bounds", {})}
        bounds.update({uid: _log_std_bounds(spec) for uid, spec in per_agent.items()})
        self.log_std_bounds = bounds
        policy["min_log_std"] = min(float(torch.as_tensor(low).min()) for low, _ in bounds.values())
        policy["max_log_std"] = max(float(torch.as_tensor(high).max()) for _, high in bounds.values())
        self._reward_share = (getattr(env.unwrapped, "reward_share", None) is not None
                              and getattr(env.unwrapped, "shares_rewards", True))
        if self._reward_share and not self._rnn_cfg:
            raise NotImplementedError("the reward share is implemented for the recurrent actors only")
        super().__init__(env, cfg, **kwargs)
        self.agent.policy_frozen = getattr(env.unwrapped, "policy_frozen", None)
        self.agent.policy_action_dims = getattr(env.unwrapped, "policy_action_dims", None)
        self.agent.mean_action_sink = getattr(env.unwrapped, "set_policy_mean_actions", None)
        self.agent.symmetry_spec = getattr(env.unwrapped, "symmetry_spec", None)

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
