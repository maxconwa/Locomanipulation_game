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
    assert N.apart_from_ground(BODY, LABEL) == [(0, 1), (0, 4)]
    assert N.apart_from_ground([3, -1, -1], [LABEL[1], "/World/a", "/World/b"]) == [(1, 0), (2, 0)]


def test_a_foot_has_one_friction_and_the_ground_none():
    torch = pytest.importorskip("torch")
    mu = torch.tensor([1.0, 0.3, 0.9, 0.5, 0.7, 0.2, 0.4])
    N.feet_and_ground(mu, torch.tensor(BODY), LABEL, 2.0)
    torch.testing.assert_close(mu, torch.tensor([0.0, 0.6, 0.6, 0.6, 1.4, 1.4, 0.8]))


def test_the_legs_can_be_left_out_of_the_speed_cut():
    torch = pytest.importorskip("torch")
    limit, start = torch.tensor([1e6] * 6 + [14.0, 9.0, 23.0, 31.4, 3.14]), [0, 6, 7, 8, 9, 10]
    label = ["/R/root", "/R/joints/left_knee_joint", "/R/joints/right_ankle_roll_joint", "/R/joints/torso_joint", "/R/joints/left_wrist_yaw_joint", "/R/joints/lg_a_hinge_b"]
    assert torch.equal(N.cut_limits(limit, start, label, "all"), limit)
    assert N.cut_limits(limit, start, label, "arms")[6:].tolist() == pytest.approx([0.0, 0.0, 0.0, 31.4, 3.14])
    assert limit[6] == 14.0  # a copy: the engine's own limits stay
    with pytest.raises(RuntimeError):
        N.cut_limits(limit, [0], ["/R/x"], "arms")
    with pytest.raises(KeyError):
        N.cut_limits(limit, start, label, "legs")


def test_one_friction_between_the_static_and_physx_dynamic():
    torch = pytest.importorskip("torch")
    static = 0.1 + 1.15 * torch.rand(200000, generator=torch.Generator().manual_seed(1))
    state = torch.random.get_rng_state()
    assert N.one_friction(static, 0.1, 1.25, 1.0, 42) is static
    low, half = N.one_friction(static, 0.1, 1.25, 0.0, 42), N.one_friction(static, 0.1, 1.25, 0.5, 42)
    assert torch.equal(state, torch.random.get_rng_state())
    assert (low <= static).all() and float(low.mean()) == pytest.approx(0.483, abs=0.005) and float(static.mean()) == pytest.approx(0.675, abs=0.005)
    torch.testing.assert_close(half, 0.5 * (static + low))
    nominal = torch.full((8,), 0.8)
    torch.testing.assert_close(N.one_friction(nominal, 0.8, 0.8, 0.3, 1), nominal)


@pytest.mark.parametrize("engine, cut, share, firm", [
    ("SolverMuJoCo", "All", 1.0, True), ("SolverMuJoCo", "all", 1.5, True), ("SolverMuJoCo", "all", float("nan"), True),
    (None, "arms", 1.0, True), (None, "all", 0.5, True), ("SolverSteel", "arms", 1.0, True), ("SolverMuJoCo", "arms", 1.0, False)])
def test_a_choice_nothing_would_follow_is_refused(engine, cut, share, firm):
    with pytest.raises(ValueError):
        N.check_choices(engine, cut, share, firm)


def test_the_defaults_pass_everywhere():
    for engine in (None, "SolverMuJoCo", "SolverSteel"):
        N.check_choices(engine, "all", 1.0, True)
    N.check_choices("SolverMuJoCo", "arms", 0.0, True)
    N.check_choices("SolverSteel", "all", 0.0, True)


@pytest.mark.parametrize("solver, cut, share", [("MJWarpSolverCfg", "arms", 0.5), ("SteelSolverCfg", "all", 0.5), (None, "all", 1.0)])
def test_an_evaluation_keeps_what_its_engine_can_follow(solver, cut, share, capsys):
    from types import SimpleNamespace as S
    physics = S(solver_cfg=type(solver, (), {})()) if solver else S()
    cfg = S(sim=S(physics=physics), speed_cut="arms", newton_static_share=0.5, firm_joints=True)
    N.eval_choices(cfg)
    assert (cfg.speed_cut, cfg.newton_static_share) == (cut, share)
    assert capsys.readouterr().out.count("[WARNING]") == (cut != "arms") + (share != 0.5)
    old = S(sim=S(), speed_cut="all", newton_static_share=1.0, firm_joints=True)  # 2.3: sim has no physics
    N.eval_choices(old)
    assert capsys.readouterr().out == ""
    cfg.speed_cut = "leg"
    with pytest.raises(ValueError):
        N.eval_choices(cfg)
