"""wm/compose.py without the sim: the formula on a hand-made schema, and the straight-through floor's gradient.

    python source/locomanipulation_game/locomanipulation_game/wm/tests/test_compose.py   (or pytest)

Imports wm as a top-level package (locomanipulation_game's own __init__ imports Isaac Lab).
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from wm.compose import Composer, floor0  # noqa: E402
from wm.schema import Schema  # noqa: E402


def _schema(share_ramp=("legs",), body_ramp=()):
    return Schema(
        state_groups=[], xi_groups=[], exo_groups=[], action_dims={"legs": 12, "arms": 15},
        reward_terms=["legs/track", "legs/pen", "arms/track", "arms/pen"],
        reward_weights={}, share_terms={"legs": ["legs/track"], "arms": ["arms/track"]},
        done_terms=["time_out", "fell", "golem_trip_new_legs", "golem_trip_new_arms"],
        obs_groups={}, step_dt=0.01, termination_penalty=-20.0, golem_estop_penalty=-1.0,
        meta={"bodies": ["legs", "arms"], "possible_agents": ["legs", "arms"],
              "agent_bodies": {"legs": ["legs"], "arms": ["arms"]}, "reward_share_ramp_agents": list(share_ramp),
              "warm_start_ramp_bodies": list(body_ramp), "lambda_agents": ["legs", "arms"],
              "terminated_terms": ["fell"]})


def test_formula():
    s = _schema()
    r = torch.tensor([[100.0, -300.0, 50.0, 10.0]])  # per second
    d = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
    lam = torch.tensor([[0.5, 0.25]])
    out = Composer(s)(r, d, lam, ramp=0.4)
    own_legs = max((100 - 300) * 0.01, 0) - 20.0 - 1.0
    own_arms = (50 + 10) * 0.01 - 20.0
    legs = own_legs + 0.5 * 0.4 * (50 * 0.01)
    arms = own_arms + 0.25 * (100 * 0.01)
    assert torch.allclose(out, torch.tensor([[legs, arms]]), atol=1e-6)


def test_straight_through():
    x = torch.tensor([-1.0, 0.5], requires_grad=True)
    y = floor0(x, straight_through=True)
    assert torch.equal(y.detach(), torch.tensor([0.0, 0.5]))
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones(2))
    s = _schema()
    r = torch.tensor([[-100.0, 0.0, 10.0, 0.0]], requires_grad=True)
    d, lam = torch.zeros(1, 4), torch.ones(1, 2)
    a = Composer(s)(r, d, lam, 1.0, straight_through=True)
    b = Composer(s)(r.detach(), d, lam, 1.0)
    assert torch.allclose(a.detach(), b)
    a[0, 0].backward()
    assert r.grad[0, 0] != 0.0  # floored in the forward pass, still a gradient


if __name__ == "__main__":
    test_formula()
    test_straight_through()
    print("ok")
