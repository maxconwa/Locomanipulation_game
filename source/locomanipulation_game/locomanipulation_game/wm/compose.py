"""The env's per-agent reward as a fixed function of the recorded per-term rewards and terminations: the same formula
as LocoManipMarlEnv._get_rewards, in torch, differentiable. Both the exactness test (scripts/wm/test_hooks.py) and the
imagination use it.

Per body b (legs, arms), with r[b/k] = term k's value x weight (per second, RewardManager._step_reward) and dt the
policy step:

    own_b   = max(sum_k r[b/k] dt, 0) + termination_penalty * terminated + golem_estop_penalty * trip_new_b
    track_b = max(sum_{k in share_terms[b]} r[b/k] dt, 0)
    body_b  = own_b + lambda_eff_b * track_{other body}
    lambda_eff_b = lambda_b * (ramp if b in reward_share_ramp_agents else 1)

and agent i's reward is the sum over its bodies (cfg.agent_bodies) of body_b times (ramp if b in
warm_start_ramp_bodies else 1). terminated is the OR of the non-time-out termination terms; ramp is the arm goals'
ramp (ArmTargetsCommand.goal_ramp, recorded per step).

straight_through=True: the forward value is the same (floored), the backward pass the unfloored sum's gradient
(x + (max(x, 0) - x).detach()), as wm_design.md's reward floor asks.
"""

from __future__ import annotations

import torch

from .schema import Schema


def floor0(x: torch.Tensor, straight_through: bool = False) -> torch.Tensor:
    """max(x, 0); straight_through: the same value, the identity's gradient."""
    if straight_through:
        return x + (x.clamp(min=0.0) - x).detach()
    return x.clamp(min=0.0)


class Composer:
    """compose() with the schema's index tensors built once (per device)."""

    def __init__(self, schema: Schema, device=None):
        self.schema = schema
        meta = schema.meta
        self.bodies = list(meta["bodies"])
        self.agents = list(meta["possible_agents"])
        self.agent_bodies = meta["agent_bodies"]
        self.share_ramp = set(meta["reward_share_ramp_agents"])
        self.body_ramp = set(meta["warm_start_ramp_bodies"])
        self.lambda_agents = list(meta["lambda_agents"])
        self.other = {self.bodies[0]: self.bodies[1], self.bodies[1]: self.bodies[0]}
        cols = {name: i for i, name in enumerate(schema.reward_terms)}
        self.own_cols = {b: torch.tensor([i for n, i in cols.items() if n.startswith(f"{b}/")], device=device)
                         for b in self.bodies}
        self.share_cols = {b: torch.tensor([cols[n] for n in schema.share_terms[b]], device=device)
                           for b in self.bodies}
        dcols = {name: i for i, name in enumerate(schema.done_terms)}
        self.term_cols = torch.tensor([dcols[n] for n in meta["terminated_terms"]], device=device)
        self.trip_cols = {b: dcols[f"golem_trip_new_{b}"] for b in self.bodies}

    def __call__(self, r: torch.Tensor, d: torch.Tensor, lam: torch.Tensor, ramp, straight_through: bool = False,
                 parts: bool = False):
        """r (..., K), d (..., Dd), lam (..., 2) drawn lambdas in meta["lambda_agents"] order, ramp a float or a
        tensor broadcastable to r[..., 0]. Returns (..., n_agents) in possible_agents order; parts=True also the
        per-body {"own", "track", "lambda"} the learner gets (extras["reward_share"])."""
        s, dt = self.schema, self.schema.step_dt
        dev = r.device
        if self.term_cols.device != dev:
            self.__init__(s, dev)
        terminated = d.index_select(-1, self.term_cols).amax(dim=-1) if len(self.term_cols) else 0.0
        if not torch.is_tensor(ramp):
            ramp = torch.tensor(float(ramp), device=dev, dtype=r.dtype)
        own, track, lam_eff = {}, {}, {}
        for b in self.bodies:
            total = r.index_select(-1, self.own_cols[b]).sum(dim=-1) * dt
            own[b] = (floor0(total, straight_through) + s.termination_penalty * terminated
                      + s.golem_estop_penalty * d[..., self.trip_cols[b]])
            share = r.index_select(-1, self.share_cols[b]).sum(dim=-1) * dt
            track[b] = floor0(share, straight_through)
            lam_b = lam[..., self.lambda_agents.index(b)]
            lam_eff[b] = lam_b * ramp if b in self.share_ramp else lam_b
        body = {b: own[b] + lam_eff[b] * track[self.other[b]] for b in self.bodies}
        out = torch.stack([
            sum(body[b] * (ramp if b in self.body_ramp else 1.0) for b in self.agent_bodies[a]) for a in self.agents
        ], dim=-1)
        if parts:
            return out, {"own": own, "track": track, "lambda": lam_eff}
        return out


def compose(r: torch.Tensor, d: torch.Tensor, lam: torch.Tensor, ramp, schema: Schema,
            straight_through: bool = False) -> torch.Tensor:
    """Per-agent env reward (..., n_agents) from the recorded terms (the module docstring)."""
    return Composer(schema, r.device)(r, d, lam, ramp, straight_through=straight_through)
