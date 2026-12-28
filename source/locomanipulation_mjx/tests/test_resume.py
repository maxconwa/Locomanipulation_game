"""A continued run's env (train.py --resume): the warm start's clock, its ramps and the arm goals' level go on where they stood."""
import os

import jax
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from locomanipulation_mjx import config  # noqa: E402
from locomanipulation_mjx.env import Env  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def float32():
    """As in training; other test files switch the whole process to float64."""
    was = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", was)


def test_the_ramps_go_on():
    if not os.environ.get("LMG_GOAL_POOL"):
        pytest.skip("LMG_GOAL_POOL: a run's arm_goal_pool.pt")
    cfg = config.load(100)
    env = Env(torch.load(os.environ["LMG_GOAL_POOL"], map_location="cpu", weights_only=False), 8, cfg=cfg, slots=8, inner=4, soles="points")
    length, key = cfg["commands"]["arm_targets"]["arm_goal_ramp_steps"], jax.random.PRNGKey(0)
    clock = {"step": 60000, "enabled": True, "enabled_at": 60000 - length // 4, "streak": 3}
    S, _ = env.init(key, clock=clock, level=2)
    act = np.zeros((8, 27), np.float32)
    S, _ = env.step(S, act, act)
    w = jax.device_get(S["warm"])
    assert (int(w["step"]), bool(w["enabled"]), int(w["enabled_at"])) == (60001, True, clock["enabled_at"])
    assert float(env._ramps(S["warm"])[0]) == pytest.approx(0.25, abs=1e-3) and int(S["goals"]["all"]["level"]) == 2
    # from inside the warm start: still in it, both ramps at their start
    S, _ = env.init(key, clock={"step": 50016})
    assert int(S["warm"]["step"]) == 50016 and not bool(S["warm"]["enabled"]) and float(env._ramps(S["warm"])[0]) == 0.0
    # no clock: a run from scratch
    S, _ = env.init(key)
    assert int(S["warm"]["step"]) == 0 and not bool(S["warm"]["enabled"]) and int(S["goals"]["all"]["level"]) == 1
