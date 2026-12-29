"""tune.py's changes land where they say, wrong ones are refused; and its reward term."""
import copy

import jax.numpy as jp
import numpy as np
import pytest

from locomanipulation_mjx import config, rewards, tune

CFG = config.load(100)
LINEAR = {"func": "track_error_linear", "weight": -3.0, "params": {"command_name": "base_velocity", "component": "ang_z", "cap": 1.0}}


def test_changes():
    c = tune.apply(copy.deepcopy(CFG), {"rewards.legs.orientation.weight": -5.0, "rewards.legs.turn_linear": LINEAR, "commands.base_velocity.pure_turn_prob": 0.3})
    assert c["rewards"]["legs"]["orientation"]["weight"] == -5.0 and c["rewards"]["legs"]["turn_linear"] == LINEAR and c["commands"]["base_velocity"]["pure_turn_prob"] == 0.3
    assert "turn_linear" in config.terms(c["rewards"]["legs"]) and not config.differences(CFG, tune.apply(copy.deepcopy(CFG), {}))
    for wrong in ({"rewards.legs.orientaton.weight": 1}, {"rewards.legs.orientation": 1}, {"rewards.legs.new": {"func": "no_such", "weight": 1, "params": {}}}, {"rewards.legs.orientation": LINEAR}, {"sim": 1}):
        with pytest.raises(ValueError):
            tune.apply(copy.deepcopy(CFG), wrong)


def test_the_linear_error_is_of_the_cycles_means():
    class S:
        root_vel_b, root_omega_b = jp.zeros((2, 3)), jp.array([[0.0, 0.0, 0.1], [0.0, 0.0, 0.1]])
        command = jp.array([[0.0, 0.0, 0.5], [0.3, 0.4, 3.0]])

    class L:
        window = 4
    m = {k: jp.broadcast_to(jp.asarray(v), (2, *np.shape(v))) for k, v in rewards.MEMORY["track_error_linear"](L, LINEAR["params"]).items()}
    for i in range(6):
        S.root_omega_b = S.root_omega_b.at[:, 2].set(0.1 + (0.2 if i % 2 else -0.2))  # the wobble inside a cycle is free
        v, m = rewards.track_error_linear(S, L, m, **LINEAR["params"])
    assert np.allclose(v, [0.4, 1.0], atol=1e-6)
    p = {"command_name": "base_velocity", "component": "lin_xy", "cap": 1.0}
    m = {k: jp.broadcast_to(jp.asarray(v), (2, *np.shape(v))) for k, v in rewards.MEMORY["track_error_linear"](L, p).items()}
    assert np.allclose(rewards.track_error_linear(S, L, m, **p)[0], [0.0, 0.5], atol=1e-5)
