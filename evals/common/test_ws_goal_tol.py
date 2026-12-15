"""CPU checks (no simulator) of the warm start's goal window (ArmTargetsCommandCfg.warm_start_goal_torso_tol). While the
torso is held, arm goals come only from pool rows whose stored torso angle is within warm_start_goal_torso_tol of the
default, and (warm_start_goal_cone_deg / warm_start_goal_box) whose wrist orientation is inside P14's cones and whose
wrist position is inside P14's box. The window, the cones and the box widen with the torso's range over the ramp and
cover every row once the range is full (the window also with the tolerance <= 0). An arm with no row in the window
keeps all of its rows, and the pairs draw_torso_pairs makes from the window stay inside it.

    python -m pytest evals/common/test_ws_goal_tol.py -q        (or: python evals/common/test_ws_goal_tol.py)

mdp/warm_start_ramp.py and mdp/arm_kinematics.py are loaded from their files, so the locomanipulation_game package (and
Isaac Lab) is not imported.
"""

import importlib.util
import os

import torch

_MDP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                    "locomanipulation_game", "tasks", "locomanip_marl", "mdp")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"locomanip_{name}", os.path.join(_MDP, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W = _load("warm_start_ramp")
K = _load("arm_kinematics")
LOW, HIGH, DEFAULT, WS_TOL = -2.085, 2.085, 0.0, 0.02


def _pool(n=20000, seed=0):
    """Two arms' eligible rows sorted by their stored torso angle (sort_by_torso), a quarter of them at exactly 0 as
    in the paper task's pool."""
    g = torch.Generator().manual_seed(seed)
    rows, torso = [], []
    for _ in range(2):
        t = torch.where(torch.rand(n, generator=g) < 0.25, torch.zeros(n), (torch.rand(n, generator=g) * 2 - 1) * 2.0)
        r, t = K.sort_by_torso(torch.arange(n) * 3 + 7, t)  # row ids are not positions
        rows.append(r)
        torso.append(t)
    return rows, torso


def test_warm_start_keeps_the_held_rows_only():
    assert W.goal_torso_tol(WS_TOL, 0.0, LOW, HIGH, DEFAULT) == WS_TOL
    rows, torso = _pool()
    win_rows, win_torso = W.torso_window(rows, torso, DEFAULT, WS_TOL)
    for r, t, r0, t0 in zip(win_rows, win_torso, rows, torso):
        inside = (t0 - DEFAULT).abs() <= WS_TOL
        assert len(r) == int(inside.sum()) > 0
        assert ((t - DEFAULT).abs() <= WS_TOL).all()
        assert set(r.tolist()) == set(r0[inside].tolist())  # the rows, not their positions


def test_window_widens_over_the_ramp_to_every_row():
    tols = [W.goal_torso_tol(WS_TOL, s, LOW, HIGH, DEFAULT) for s in (0.0, 0.005, 0.25, 0.5, 0.99)]
    assert tols[0] == tols[1] == WS_TOL  # ws_tol until the range passes it
    assert all(b >= a for a, b in zip(tols, tols[1:])) and tols[-1] > tols[2] > WS_TOL
    assert abs(tols[2] - 0.25 * HIGH) < 1e-9
    assert W.goal_torso_tol(WS_TOL, 1.0, LOW, HIGH, DEFAULT) is None  # full range: every row
    rows, torso = _pool()
    sizes = [len(W.torso_window(rows, torso, DEFAULT, t)[0][0]) for t in tols]
    assert all(b >= a for a, b in zip(sizes, sizes[1:]))
    same_rows, same_torso = W.torso_window(rows, torso, DEFAULT, None)
    assert same_rows is rows and same_torso is torso


def test_off_with_no_tolerance():
    for s in (0.0, 0.5):
        assert W.goal_torso_tol(0.0, s, LOW, HIGH, DEFAULT) is None
        assert W.goal_torso_tol(-1.0, s, LOW, HIGH, DEFAULT) is None


def test_empty_window_keeps_the_arm_and_clamped_default():
    rows = [torch.arange(5), torch.arange(5)]
    torso = [torch.tensor([0.5, 0.6, 0.7, 0.8, 0.9]), torch.tensor([-0.1, 0.0, 0.01, 0.3, 0.9])]
    win_rows, win_torso = W.torso_window(rows, torso, 0.0, 0.02)
    assert torch.equal(win_rows[0], rows[0]) and torch.equal(win_torso[0], torso[0])  # none within: all kept
    assert win_rows[1].tolist() == [1, 2]
    # a default outside the range is clamped into it before the range's larger side is taken
    assert abs(W.goal_torso_tol(0.02, 0.5, -1.0, 1.0, 3.0) - 0.5 * 2.0) < 1e-9


def test_drawn_pairs_stay_in_the_window():
    rows, torso = _pool()
    g = torch.Generator().manual_seed(1)
    for tol in (WS_TOL, 0.3):
        win_rows, win_torso = W.torso_window(rows, torso, DEFAULT, tol)
        drawn = K.draw_torso_pairs(win_rows, win_torso, 0.2, (9, 500), generator=g)
        for a in range(2):
            angle = dict(zip(rows[a].tolist(), torso[a].tolist()))
            assert all(abs(angle[i] - DEFAULT) <= tol + 1e-7 for i in drawn[a].flatten().tolist())


def _rot(yaw_deg, pitch_deg, roll_deg):
    """Rotation matrix: yaw about z, then pitch about y (positive: approach axis down), then roll about x."""
    y, p, r = (torch.deg2rad(torch.tensor(float(v))) for v in (yaw_deg, pitch_deg, roll_deg))
    Rz = torch.tensor([[torch.cos(y), -torch.sin(y), 0.0], [torch.sin(y), torch.cos(y), 0.0], [0.0, 0.0, 1.0]])
    Ry = torch.tensor([[torch.cos(p), 0.0, torch.sin(p)], [0.0, 1.0, 0.0], [-torch.sin(p), 0.0, torch.cos(p)]])
    Rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, torch.cos(r), -torch.sin(r)], [0.0, torch.sin(r), torch.cos(r)]])
    return Rz @ Ry @ Rx


def test_goal_angles():
    rot = torch.stack([_rot(0, 0, 0), _rot(30, 0, 0), _rot(0, 40, 0), _rot(0, 0, 90), _rot(0, 0, 180)])
    approach, up = W.goal_angles(rot)
    assert torch.allclose(approach, torch.tensor([0.0, 30.0, 40.0, 0.0, 0.0]), atol=1e-3)
    assert torch.allclose(up, torch.tensor([0.0, 0.0, 40.0, 90.0, 180.0]), atol=1e-3)


BOX = ((0.10, 0.55), (0.0, 0.65), (0.05, 0.85))


def test_cone_and_box_through_the_warm_start_and_ramp():
    approach = torch.tensor([10.0, 44.0, 50.0, 10.0, 10.0, 120.0])
    up = torch.tensor([10.0, 10.0, 10.0, 46.0, 10.0, 10.0])
    pos = torch.tensor([[0.3, 0.3, 0.4]] * 4 + [[0.0, 0.3, 0.4], [0.3, 0.3, 0.4]])  # row 4: x behind the box
    m = W.warm_start_row_mask(approach, up, pos, 0.0, 45.0, BOX)
    assert m.tolist() == [True, True, False, False, False, False]
    assert W.warm_start_row_mask(approach, up, pos, 0.0, 45.0, None).tolist() == [True, True, False, False, True, False]
    assert W.warm_start_row_mask(approach, up, pos, 0.0, 0.0, BOX).tolist() == [True, True, True, True, False, True]
    sizes = [int(W.warm_start_row_mask(approach, up, pos, s, 45.0, BOX).sum()) for s in (0.0, 0.1, 0.5, 0.9)]
    assert all(b >= a for a, b in zip(sizes, sizes[1:])) and sizes[-1] == 6
    for s in (1.0, 1.5):
        assert W.warm_start_row_mask(approach, up, pos, s, 45.0, BOX) is None
    assert W.warm_start_row_mask(approach, up, pos, 0.0, 0.0, None) is None


def test_filter_rows_keeps_order_and_falls_back():
    rows = [torch.tensor([4, 0, 2, 3]), torch.tensor([1, 3])]
    torso = [torch.tensor([-0.3, -0.1, 0.0, 0.2]), torch.tensor([0.0, 0.1])]
    masks = [torch.tensor([True, False, True, False, True]), torch.tensor([True, True, False, False])]
    out_rows, out_torso = W.filter_rows(rows, torso, masks)
    assert out_rows[0].tolist() == [4, 0, 2]  # in order
    assert torch.allclose(out_torso[0], torch.tensor([-0.3, -0.1, 0.0]))
    assert out_rows[1].tolist() == [1] and torch.allclose(out_torso[1], torch.tensor([0.0]))
    none_kept = [torch.zeros(5, dtype=torch.bool), None]
    out_rows, _ = W.filter_rows(rows, torso, none_kept)
    assert torch.equal(out_rows[0], rows[0]) and torch.equal(out_rows[1], rows[1])


def test_frozen_goals_stay_at_the_warm_start_set():
    """warm_start_goals_frozen: the window, the cone and the box stay at their warm-start size through the ramp and
    after it, while the torso's range (the scale itself) still widens."""
    approach = torch.tensor([10.0, 44.0, 50.0, 10.0, 10.0, 120.0])
    up = torch.tensor([10.0, 10.0, 10.0, 46.0, 10.0, 10.0])
    pos = torch.tensor([[0.3, 0.3, 0.4]] * 4 + [[0.0, 0.3, 0.4], [0.3, 0.3, 0.4]])
    held = W.warm_start_row_mask(approach, up, pos, 0.0, 45.0, BOX).tolist()
    for torso_scale in (0.0, 0.3, 0.99, 1.0, 1.5):
        assert W.goal_select_scale(torso_scale, False) == torso_scale
        s = W.goal_select_scale(torso_scale, True)
        assert s == 0.0
        assert W.goal_torso_tol(WS_TOL, s, LOW, HIGH, DEFAULT) == WS_TOL
        assert W.warm_start_row_mask(approach, up, pos, s, 45.0, BOX).tolist() == held
    # unfrozen, the full range opens every row
    assert W.goal_torso_tol(WS_TOL, W.goal_select_scale(1.0, False), LOW, HIGH, DEFAULT) is None
    assert W.warm_start_row_mask(approach, up, pos, W.goal_select_scale(1.0, False), 45.0, BOX) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
