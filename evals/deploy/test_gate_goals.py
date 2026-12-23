"""The gate's arm goals (evals/deploy/golem/goals.py) and how score.py judges the unsafe ones. python -m evals.deploy.test_gate_goals"""
import json

import numpy as np

from evals.deploy.golem import goals as G

LOOKS = json.loads(G.LOOKS.read_text())


def old(n=40):
    return [{"poses": np.full((2, 7), float(i)), "timeout_s": 10.0 + i, "name": f"run/{i}"} for i in range(n)]


def test_the_looks_are_replaced_and_the_rest_stays():
    out = G.build(old(), LOOKS)
    gate = out["kind"] == "gate"
    assert gate.sum() == 40 and gate[:40].all() and len(LOOKS["goals"]) == 16 and LOOKS["first"] == 3
    kept = [i for i in range(40) if not 3 <= i <= 18]
    assert all((out["poses"][i] == i).all() and out["timeout"][i] == 10 + i and not out["plan"][i] for i in kept)
    for i, g in enumerate(LOOKS["goals"], 3):
        assert np.allclose(out["poses"][i], [g["left"], g["right"]]) and out["plan"][i] == g["plan"] and out["timeout"][i] == g["timeout"]


def test_the_unsafe_looks_follow_on_their_old_way():
    out = G.build(old(), LOOKS)
    after = [int(out["poses"][i][0, 0]) for i in range(40, len(out["kind"]))]
    assert after == list(G.AFTER)
    assert [a for a, k in zip(after, out["kind"][40:]) if k == "unsafe"] == [13, 14, 18]
    assert [a for a, k in zip(after, out["kind"][40:]) if k == "reported"] == [5]


def test_looks_are_poses_main_would_send():
    """Unit quaternions, and no direct look further than GOLEM's split (0.10 m, 0.35 rad) from the goal before it."""
    p = np.array([[g["left"], g["right"]] for g in LOOKS["goals"]])
    assert np.allclose(np.linalg.norm(p[..., 3:], axis=-1), 1, atol=1e-3)
    for i in range(1, len(p)):
        if not LOOKS["goals"][i]["plan"]:
            assert np.linalg.norm(p[i, :, :3] - p[i - 1, :, :3], axis=-1).max() < 0.11
            assert 2 * np.arccos(np.clip(np.abs((p[i, :, 3:] * p[i - 1, :, 3:]).sum(-1)), 0, 1)).max() < 0.40


def test_a_trial_with_few_goals_is_as_recorded():
    out = G.build(old(8), LOOKS)
    assert len(out["kind"]) == 8 and (out["kind"] == "gate").all() and (out["poses"][5] == 5).all()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"[PASS] {name}")
