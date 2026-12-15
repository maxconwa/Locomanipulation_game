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
             back_cos_margin=0.06, rate_floor=1e-6, max_scale=1.0, warmup_age_tol=-1.0, warmup_stable_windows=2,
             warmup_max_steps=10**9, young_age_s=30.0)
    c.update(kw)
    return SimpleNamespace(**c)


def _window(w, falls=BASE_FALLS, trips=BASE_TRIPS, cos=BASE_COS, eligible=True, tensors=False, age=None,
            falls_young=None, envs_young=None):
    """One window of identical steps; the last step's return (a window's end)."""
    judged = False
    for _ in range(WINDOW):
        f, t = (torch.tensor(falls), torch.tensor(trips)) if tensors else (falls, trips)
        judged = w.observe(f, t, ENVS, cos, eligible, age=age, falls_young=falls_young, envs_young=envs_young)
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


def test_warmup_waits_for_the_age_mix_then_skips_and_measures():
    w = G.GoalWidening(_cfg(warmup_age_tol=0.05))
    for age in (5.0, 20.0, 40.0, 60.0):  # still filling in
        _window(w, falls=50, age=age)
        assert w.last["warm"] == 1.0 and w.baseline is None
    _window(w, falls=50, age=62.0)  # within 5 % of 60: 1 stable window
    assert w.last["warm"] == 1.0
    _window(w, falls=50, age=63.0)  # 2 stable windows: the warm-up ends with this one (not counted)
    assert w.last["warm"] == 1.0
    _window(w, age=63.0)  # skip_windows
    assert w.last["warm"] == 0.0 and w.baseline is None
    _window(w, age=63.0)
    _window(w, age=63.0)
    assert math.isclose(w.baseline["fall_rate"], BASE_FALLS / ENVS)  # the warm-up's 50 falls left out
    _window(w, age=63.0)
    assert w.scale == 0.05


def test_warmup_cap_and_no_age():
    w = G.GoalWidening(_cfg(warmup_age_tol=0.05, warmup_max_steps=3 * WINDOW))
    for _ in range(3):  # no age given: never stable; the cap ends it
        _window(w)
    assert not w._warm
    off = G.GoalWidening(_cfg(warmup_age_tol=-1.0))
    assert not off._warm


def test_resume_restarts_the_warmup_but_keeps_the_baseline():
    w = G.GoalWidening(_cfg(warmup_age_tol=0.05, warmup_max_steps=2 * WINDOW))
    for _ in range(2 + 1 + 2):  # warm-up (capped), skip, baseline
        _window(w)
    assert w.baseline is not None
    state = w.state_dict()
    r = G.GoalWidening(_cfg(warmup_age_tol=0.05, warmup_max_steps=2 * WINDOW))
    r.load_state_dict(state)
    assert r._warm and r.baseline == w.baseline
    _window(r)
    assert r.last["warm"] == 1.0


def test_young_and_old_fall_rates():
    w = G.GoalWidening(_cfg())
    _window(w, falls=4, falls_young=3, envs_young=20, age=40.0)
    assert math.isclose(w.last["fall_rate_young"], 3 / 20) and math.isclose(w.last["fall_rate_old"], 1 / 80)
    assert math.isclose(w.last["age"], 40.0)
    out = w.log(step_dt=0.01)
    assert math.isclose(out["Curriculum/goal_widen_fall_rate_young"], 15.0)
    _window(w)  # no split given: nan, not an error
    assert math.isnan(w.last["fall_rate_young"]) and math.isnan(w.last["age"])


def test_override_file(tmp_path=None):
    import tempfile

    import yaml
    d = tmp_path or tempfile.mkdtemp()
    path = os.path.join(str(d), "goal_widen.yaml")
    w = _with_baseline()
    w.overrides_path = path
    yaml.safe_dump({"fall_ratio": 3.0, "set_scale": 0.4}, open(path, "w"))
    _window(w, falls=5)  # read at this window's end: the scale set (and the window skipped), the ratio raised
    assert w.cfg.fall_ratio == 3.0 and math.isclose(w.scale, 0.4) and w.last["judged"] == 0.0
    _window(w, falls=5)  # 2.5x falls: within the new 3x (the back ratio 1.5 x still narrows)
    assert math.isclose(w.scale, 0.35)
    w.cfg.back_fall_ratio = 10.0
    _window(w, falls=5)  # skipped after the move; set_scale not applied again
    _window(w, falls=5)
    assert math.isclose(w.scale, 0.4)
    b = dict(w.baseline)
    yaml.safe_dump({"rebaseline": 1}, open(path, "w"))
    _window(w)
    assert w.baseline is None
    for _ in range(3):  # skip + 2 baseline windows
        _window(w, falls=4)
    assert w.baseline != b and math.isclose(w.baseline["fall_rate"], 4 / ENVS)
    # a resume finds the same file: nothing applied again
    r = G.GoalWidening(_cfg())
    r.load_state_dict(w.state_dict())
    r.overrides_path = path
    _window(r)
    assert r.baseline == w.baseline
    yaml.safe_dump({"no_such_field": 1}, open(path, "w"))
    _window(r)  # a warning, nothing else


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
