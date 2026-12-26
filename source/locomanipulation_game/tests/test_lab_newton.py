"""lab/newton.py's speed cap: a hinge over its limit leaves the step at the limit, everything else keeps its bits."""
import importlib
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

wp = pytest.importorskip("warp")
HERE = Path(__file__).resolve().parents[1] / "locomanipulation_game/lab"
spec = importlib.util.spec_from_file_location("lab_pkg_newton", HERE / "__init__.py", submodule_search_locations=[str(HERE)])
pkg = importlib.util.module_from_spec(spec)
sys.modules["lab_pkg_newton"] = pkg
spec.loader.exec_module(pkg)
N = importlib.import_module("lab_pkg_newton.newton")
_cap = N._cap


def test_speed_cap():
    FREE, HINGE, dt = 4, 1, 0.01
    kind, q_start, v_start = [FREE, HINGE, HINGE, HINGE, HINGE], [0, 7, 8, 9, 10], [0, 6, 7, 8, 9]
    v = np.array([50.0] * 6 + [40.0, -40.0, 3.0, math.nan], np.float32)
    q = np.arange(11, dtype=np.float32) * 0.1
    Q, V = wp.array(q, dtype=float, device="cpu"), wp.array(v, dtype=float, device="cpu")
    limit = wp.array([1.0] * 6 + [30.0] * 4, dtype=float, device="cpu")
    ints = [wp.array(x, dtype=int, device="cpu") for x in (kind, q_start, v_start)]
    wp.launch(_cap, dim=5, inputs=[*ints, limit, dt, HINGE], outputs=[Q, V], device="cpu")
    assert V.numpy()[6:9].tolist() == [30.0, -30.0, 3.0] and np.isnan(V.numpy()[9])
    assert (V.numpy()[:6] == 50.0).all() and (Q.numpy()[[*range(7), 9, 10]] == q[[*range(7), 9, 10]]).all()
    assert np.allclose(Q.numpy()[7:9], [q[7] - dt * 10, q[8] + dt * 10])


BODY = [-1, 3, 3, 3, 4, 4, 5]
LABEL = ["/World/ground", "/R/left_ankle_roll_link/collisions/mesh", "/R/left_ankle_roll_link/sole_0", "/R/left_ankle_roll_link/sole_1",
         "/R/right_ankle_roll_link/collisions/mesh", "/R/right_ankle_roll_link/sole_0", "/R/pelvis/collisions/mesh"]


def test_the_ground_meets_the_soles_and_not_the_foot_meshes():
    group = [1] * 7
    assert N.group_soles(BODY, LABEL, group) == 2
    meet = lambda a, b: (a == b or b < 0) if a > 0 else a != b  # Newton's test_group_pair for groups other than 0  # noqa: E731
    assert [meet(group[0], g) for g in group[1:]] == [False, True, True, False, True, True]
    assert all(meet(group[i], group[6]) for i in range(1, 6))  # every shape of a foot still meets the other links
    assert meet(group[1], group[5]) and meet(group[4], group[2])  # and one foot the other, through its points


def test_a_foot_has_one_friction_and_the_ground_none():
    torch = pytest.importorskip("torch")
    mu = torch.tensor([1.0, 0.3, 0.9, 0.5, 0.7, 0.2, 0.4])
    N.feet_and_ground(mu, torch.tensor(BODY), LABEL, 2.0)
    torch.testing.assert_close(mu, torch.tensor([0.0, 0.6, 0.6, 0.6, 1.4, 1.4, 0.8]))
