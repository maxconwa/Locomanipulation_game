"""tune.py's changes land where they say, wrong ones are refused; and its reward term."""
import copy
import os

import jax
import jax.numpy as jp
import numpy as np
import pytest
import torch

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
        command, accel_scale = jp.array([[0.0, 0.0, 0.5], [0.3, 0.4, 3.0]]), 0.0

    class L:
        window = 4
    m = {k: jp.broadcast_to(jp.asarray(v), (2, *np.shape(v))) for k, v in rewards.MEMORY["track_error_linear"](L, LINEAR["params"]).items()}
    for i in range(6):
        S.root_omega_b = S.root_omega_b.at[:, 2].set(0.1 + (0.2 if i % 2 else -0.2))  # the wobble inside a cycle is free
        v, m = rewards.track_error_linear(S, L, m, **LINEAR["params"])
    assert np.allclose(v, [0.4, 1.0], atol=1e-6)
    assert np.allclose(rewards.track_error_linear(S, L, m, **LINEAR["params"], earn=True)[0], 1.0 - rewards.track_error_linear(S, L, m, **LINEAR["params"])[0], atol=1e-6)
    assert (np.asarray(rewards.track_error_linear(S, L, m, **LINEAR["params"], earn=True, ramped=True)[0]) == 0).all(), "nothing during the warm start"
    p = {"command_name": "base_velocity", "component": "lin_xy", "cap": 1.0}
    m = {k: jp.broadcast_to(jp.asarray(v), (2, *np.shape(v))) for k, v in rewards.MEMORY["track_error_linear"](L, p).items()}
    assert np.allclose(rewards.track_error_linear(S, L, m, **p)[0], [0.0, 0.5], atol=1e-5)


def test_a_bend_is_cheap_only_for_a_low_goal_while_standing():
    class S:
        gravity_b = jp.tile(jp.array([[0.3, 0.2, -0.93]]), (4, 1))
        command = jp.array([[0.0] * 3, [0.3, 0.0, 0.0], [0.0] * 3, [0.0] * 3])
        needs_legs, arm_mode = jp.array([True, True, False, True]), jp.array([True, True, True, False])

    class L:
        zero_cmd_eps = 0.03
    assert np.allclose(rewards.flat_orientation_bend_l2(S, L, 0.1), [0.04 + 0.009, 0.13, 0.13, 0.13], atol=1e-6)


def test_low_goals_come_at_level_1():
    pool = os.environ.get("LMG_GOAL_POOL")
    if not pool:
        pytest.skip("LMG_GOAL_POOL: a run's arm_goal_pool.pt")
    from locomanipulation_mjx.arm_goals import ArmGoals
    from locomanipulation_mjx.env import Env  # noqa: F401  (its imports set up the config)
    pool = torch.load(pool, map_location="cpu", weights_only=False)
    got = {}
    for name, change in (("off", {}), ("on", {"commands.arm_targets.low": {"share": 0.3, "drops": [0.05, 0.15]}})):
        c = tune.apply(copy.deepcopy(CFG), change)
        env = Env(pool, 4, seed=0, slots=4, cfg=c, soles="block")
        assert isinstance(env.goals, ArmGoals)
        got[name] = [np.asarray(x) for x in jax.jit(lambda k: env.goals.fresh(k, 2000, 1, 1.0))(jax.random.PRNGKey(3))]
    assert (got["off"][2] == 0).all()
    low = got["on"][2] > 1e-6
    assert 0.22 < low.mean() < 0.34 and got["on"][2][low].min() > 0.049 and got["on"][2].max() < 0.151
    same = ~low
    assert np.allclose(got["on"][0][same], got["off"][0][same], atol=1e-6) or (np.abs(got["on"][0][same] - got["off"][0][same]).max(axis=(1, 2)) > 1e-6).mean() < 0.12


def test_hand_shock():
    class L:
        step_dt = 0.01
        b = staticmethod(lambda names: np.array([0, 1]))

    class S:
        body_vel, goal_age, accel_scale = jp.zeros((3, 2, 3)), jp.array([2.0, 2.0, 0.5]), 0.5
    p = {"scale": 5.0, "cap": 4.0, "settle_s": 1.0}
    m = {k: jp.broadcast_to(jp.asarray(v), (3, *np.shape(v))) for k, v in rewards.MEMORY["hand_shock_l2"](L, p).items()}
    S.body_vel = S.body_vel + 1.0
    v, m = rewards.hand_shock_l2(S, L, m, **p)
    assert (np.asarray(v) == 0).all(), "no shock at an episode's first step"
    S.body_vel = S.body_vel.at[:, 0, 2].add(0.05).at[1, 1, 0].add(3.0)   # 5 m/s^2 on one hand; a blow on the other hand of robot 1
    v, m = rewards.hand_shock_l2(S, L, m, **p)
    assert np.allclose(v, [0.5 * 1.0, 0.5 * 5.0, 0.0], atol=1e-3)


def test_the_pull_to_a_low_goal():
    class S:
        command = jp.array([[0.0] * 3, [0.3, 0.0, 0.0], [0.0] * 3, [0.0] * 3])
        needs_legs, arm_mode, rest_goal = jp.array([True, True, False, True]), jp.ones(4, bool), jp.array([False, False, False, True])
        pos_error = jp.tile(jp.array([[0.1, 0.5]]), (4, 1))

    class L:
        zero_cmd_eps = 0.03
    assert np.allclose(rewards.low_goal_reach_linear(S, L, 0.3), [0.2, 0.0, 0.0, 0.0], atol=1e-6)


def test_the_place_on_the_way():
    class S:
        pose_error = jp.array([0.0, 0.1, 5.0]), jp.array([0.0, 0.2, 3.0]), jp.array([True, False, False])
        accel_scale = 1.0
    assert np.allclose(rewards.path_place_linear(S, None, 0.3, 0.5, 0.4), [0.5, 0.2 + 0.4 * 0.3, 0.0], atol=1e-6)


def test_the_target_moves_with_a_turn_and_stays_in_place():
    """velocity.py's target, which path_place_linear reads: after a pure turn it lies where the turn began, turned by the command."""
    from locomanipulation_mjx.velocity import VelocityCommand
    v = VelocityCommand(CFG, 0.01)
    s = v.init(1)
    s["env"].update(raw=jp.array([[0.0, 0.0, 0.5]]), left=jp.array([100.0]), fresh=jp.ones(1, bool))
    new = {"left": jp.array([100.0]), "raw": jp.zeros((1, 3)), "stand": jp.zeros(1, bool)}
    pos, still = jp.array([[1.0, 2.0, 1.0]]), jp.array([[1.0, 0.0, 0.0, 0.0]])
    for i in range(300):
        s = v.step(s, pos, still, jp.zeros((1, 3)), jp.asarray(i), new)
    dist, yaw, _ = v.pose_error(s, pos, still)
    assert float(dist[0]) < 1e-5 and 1.2 < float(yaw[0]) < 1.5


def test_standing_on_the_middle_of_the_feet():
    class S:
        tau = jp.array([[12.0, 11.0], [-12.0, -11.0], [-12.0, -11.0], [40.0, 40.0]])
        foot_force = jp.tile(jp.array([0.0, 0.0, 350.0]), (4, 1, 2, 1))
        command = jp.array([[0.0] * 3, [0.0] * 3, [0.3, 0.0, 0.0], [0.0] * 3])

    class L:
        zero_cmd_eps = 0.03
        j = staticmethod(lambda names: np.array([0, 1]))
    got = rewards.stand_on_middle(S, L, {"joint_names": [".*_ankle_pitch_joint"]}, 0.044, 0.02, 0.1)
    assert np.allclose(got, [0.0, 0.044 + 23 / 700 - 0.02, 0.0, 80 / 700 - 0.044 - 0.02], atol=1e-6)


def test_a_lean_costs_while_standing_on_either_side_alike():
    deg = np.radians([0.0, 0.4, 3.0, -3.0, 20.0, -3.0])

    class S:
        gravity_b = jp.stack([jp.zeros(6), -jp.sin(deg), -jp.cos(deg)], 1)
        command = jp.zeros((6, 3)).at[5, 0].set(0.3)

    class L:
        zero_cmd_eps = 0.03
    got = np.asarray(rewards.stand_level(S, L, free=np.radians(0.5), cap=0.1))
    assert np.allclose(got, [0.0, 0.0, np.radians(2.5), np.radians(2.5), 0.1, 0.0], atol=1e-5)
