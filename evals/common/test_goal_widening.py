"""CPU checks (no simulator) of the arm goals' performance-gated widening (ArmTargetsCommandCfg.goal_widen,
mdp/goal_widening.py): the baseline is measured after the skipped windows and kept; the scale widens by steps while the
legs' falls, new trips and tracking cos stay near the baseline, holds between the two thresholds and narrows past the
outer ones; every move skips the next window; an ineligible step drops the window; the state round-trips, and a state
without the widening's (a resume from a run without it) starts at scale 0 with a fresh baseline. The goal set's scale
never exceeds the torso's range scale, and the frozen set wins.

    python -m pytest evals/common/test_goal_widening.py -q        (or: python evals/common/test_goal_widening.py)

mdp/goal_widening.py and mdp/warm_start_ramp.py are loaded from their files, so the locomanipulation_game package (and
Isaac Lab) is not imported.
"""

import importlib.util
import math
import os
from types import SimpleNamespace

import torch

_MDP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                    "locomanipulation_game", "tasks", "locomanip_marl", "mdp")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"locomanip_{name}", os.path.join(_MDP, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G = _load("goal_widening")
W = _load("warm_start_ramp")
ENVS, WINDOW = 100, 10
BASE_FALLS, BASE_TRIPS, BASE_COS = 2, 20, 0.83  # per step


def _cfg(**kw):
    c = dict(enabled=True, window_steps=WINDOW, step=0.05, back_step=0.05, skip_windows=1, baseline_windows=2,
             trip_ratio=1.5, fall_ratio=1.25, back_trip_ratio=2.0, back_fall_ratio=1.5, cos_margin=0.03,
             back_cos_margin=0.06, rate_floor=1e-6, max_scale=1.0)
    c.update(kw)
    return SimpleNamespace(**c)


def _window(w, falls=BASE_FALLS, trips=BASE_TRIPS, cos=BASE_COS, eligible=True, tensors=False):
    """One window of identical steps; the last step's return (judged)."""
    judged = False
    for _ in range(WINDOW):
        f, t = (torch.tensor(falls), torch.tensor(trips)) if tensors else (falls, trips)
        judged = w.observe(f, t, ENVS, cos, eligible)
    return judged


def _with_baseline(**kw):
    w = G.GoalWidening(_cfg(**kw))
    for _ in range(3):  # 1 skipped + 2 baseline windows
        assert _window(w)
    assert w.baseline is not None and w.scale == 0.0
    return w


def test_baseline_after_the_skipped_windows_and_kept():
    w = G.GoalWidening(_cfg())
    assert _window(w, falls=50) and w.baseline is None  # skipped: not part of the baseline
    assert _window(w) and w.baseline is None
    assert _window(w, falls=4, cos=0.81)
    b = w.baseline
    assert math.isclose(b["fall_rate"], 3 / ENVS) and math.isclose(b["trip_rate"], BASE_TRIPS / ENVS)
    assert math.isclose(b["cos"], 0.82)
    assert w.scale == 0.0
    _window(w)  # a judged window widens; the baseline does not move
    assert w.baseline == b and w.scale == 0.05


def test_widens_by_steps_skipping_a_window_after_each_move_and_clamps():
    w = _with_baseline()
    scales = []
    for _ in range(60):
        _window(w, tensors=True)
        scales.append(round(w.scale, 6))
    assert scales[:4] == [0.05, 0.05, 0.1, 0.1]  # each move skips the next window
    assert max(scales) == 1.0 and scales[-1] == 1.0  # clamped at max_scale


def test_holds_between_and_narrows_past_the_outer_thresholds():
    w = _with_baseline()
    _window(w)
    _window(w)  # skipped after the move
    _window(w)
    assert math.isclose(w.scale, 0.1)
    _window(w)  # skip
    _window(w, trips=int(BASE_TRIPS * 1.8))  # between 1.5x and 2x: hold
    assert math.isclose(w.scale, 0.1) and w.last["decision"] == 0.0
    _window(w, trips=int(BASE_TRIPS * 2.5))  # past 2x: narrow
    assert math.isclose(w.scale, 0.05) and w.last["decision"] == -1.0
    _window(w)  # skip
    _window(w, falls=4)  # falls 2x the baseline (> 1.5x): narrow
    assert w.scale == 0.0
    _window(w)
    _window(w, falls=4)  # at 0: nothing to narrow, no skip
    assert w.scale == 0.0 and w.last["decision"] == 0.0


def test_cos_gates_widening_and_nan_is_ignored():
    w = _with_baseline()
    _window(w, cos=BASE_COS - 0.04)  # below the widening margin, above the narrowing one: hold
    assert w.scale == 0.0 and w.last["decision"] == 0.0
    _window(w, cos=BASE_COS - 0.07)  # below the narrowing margin, nothing to narrow at 0
    assert w.scale == 0.0
    _window(w, cos=float("nan"))  # no tracking metric: judged on falls and trips alone
    assert w.scale == 0.05
    w2 = _with_baseline(cos_margin=-1.0)
    _window(w2, cos=0.1)
    assert w2.scale == 0.05


def test_ineligible_steps_drop_the_window():
    w = G.GoalWidening(_cfg())
    for _ in range(WINDOW - 1):
        assert not w.observe(BASE_FALLS, BASE_TRIPS, ENVS, BASE_COS, eligible=True)
    assert not w.observe(BASE_FALLS, BASE_TRIPS, ENVS, BASE_COS, eligible=False)
    assert not w.observe(BASE_FALLS, BASE_TRIPS, ENVS, BASE_COS, eligible=True)  # a new window started
    assert w._steps == 1


def test_zero_baseline_falls_use_the_floor():
    w = _with_baseline(rate_floor=0.001)
    w.baseline["fall_rate"] = 0.0
    _window(w, falls=0)
    assert w.scale == 0.05


def test_state_round_trip_and_resume_without_it():
    w = _with_baseline()
    for _ in range(5):
        _window(w)
    state = w.state_dict()
    assert state["scale"] == w.scale > 0 and state["baseline"] == w.baseline
    r = G.GoalWidening(_cfg())
    r.load_state_dict(state)
    assert r.scale == w.scale and r.baseline == w.baseline
    assert _window(r) and r.scale == w.scale  # the first window after a resume is skipped
    _window(r)
    assert math.isclose(r.scale, w.scale + 0.05)
    # a resume from a run without the widening (PaperV2d_b's state): scale 0, the baseline measured afresh
    fresh = G.GoalWidening(_cfg())
    fresh.load_state_dict(None)
    assert fresh.scale == 0.0 and fresh.baseline is None
    fresh.load_state_dict({})
    assert fresh.scale == 0.0 and fresh.baseline is None
    # outside training the env sets 1; a saved state still wins
    ev = G.GoalWidening(_cfg(), scale=1.0)
    ev.load_state_dict(None)
    assert ev.scale == 1.0
    ev.load_state_dict({"scale": 0.35, "baseline": None})
    assert ev.scale == 0.35


def test_log_per_env_second():
    w = _with_baseline()
    _window(w)
    out = w.log(step_dt=0.01)
    assert math.isclose(out["Curriculum/goal_widen_scale"], 0.05)
    assert math.isclose(out["Curriculum/goal_widen_fall_rate"], BASE_FALLS / ENVS / 0.01)
    assert math.isclose(out["Curriculum/goal_widen_base_trip_rate"], BASE_TRIPS / ENVS / 0.01)
    assert out["Curriculum/goal_widen_decision"] == 1.0


def test_goal_set_scale_never_exceeds_the_torso_range_and_frozen_wins():
    for torso in (0.0, 0.2, 0.7, 1.0):
        for widen in (0.0, 0.1, 0.5, 1.0):
            s = W.goal_select_scale(torso, False, widen)
            assert s == min(torso, widen) <= torso
            assert W.goal_select_scale(torso, True, widen) == 0.0
        assert W.goal_select_scale(torso, False) == torso  # widening off: the torso's clock


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
