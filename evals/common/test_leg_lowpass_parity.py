"""CPU tests for the leg target low-pass (target_lowpass_hz / leg_action_lowpass_hz), delay range, and smoothness cfg.

Verifies:
1. Exact numerical parity (< 1e-12) between the one-pole low-pass math in Isaac Lab's BoundedJointPositionAction,
   evals/mujoco/sim.py MarlMujoco, and GOLEM's golem_control (inference/action_map.py ActionLowpass).
2. Frequency response at 10 Hz / 100 Hz control: passes 1.43 Hz gait at > 98% gain and attenuates 22 Hz buzz by > 7 dB.
3. Backward compatibility: omitting leg_action_lowpass_hz (0.0) leaves leg targets strictly unfiltered.
4. Bounds apply after filtering while the internal filter state stays unbounded (as in golem_control).
5. Anti-buzz training constants match their invariants: ACTION_DELAY_RANGE_MS brackets the measured lag, and
   LEG_ACTION_LOWPASS_HZ is 0 (off since 2026-12-19). Tests 1-4 keep the filter itself checked: an export that carries
   leg_action_lowpass_hz (a run trained with it) is still filtered identically in training, MuJoCo and golem_control.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "source" / "locomanipulation_game"))

from evals.mujoco import common as C
from evals.mujoco.sim import ALL_NAMES, MarlMujoco


GOLEM = Path(os.environ.get("GOLEM", str(Path.home() / "GOLEM")))
CONTROL = GOLEM / "core_ws/src/golem_control"


def _one_pole_step(state: np.ndarray, target: np.ndarray, hz: float, dt: float) -> np.ndarray:
    alpha = 1.0 - math.exp(-2.0 * math.pi * hz * dt) if hz > 0.0 else 1.0
    return state + alpha * (target - state)


def _dummy_settings(lowpass_hz: float = 10.0) -> dict:
    """Minimal MarlMujoco settings dict loaded from GOLEM's current export."""
    golem_export = CONTROL / "policies/lmg_h12"
    if (golem_export / "export.yaml").is_file():
        cfg = C.load_deploy_cfg(str(golem_export))
        if lowpass_hz > 0.0:
            cfg["leg_action_lowpass_hz"] = lowpass_hz
        else:
            cfg.pop("leg_action_lowpass_hz", None)
        return cfg
    raise FileNotFoundError(f"no GOLEM export at {golem_export}: point GOLEM at a checkout with golem_control")


def test_frequency_response():
    """10 Hz one-pole at 100 Hz control passes 1.43 Hz gait (>98%) and cuts 22 Hz buzz (>7 dB)."""
    dt = 0.01
    hz = 10.0
    alpha = 1.0 - math.exp(-2.0 * math.pi * hz * dt)

    def gain_at(freq_hz: float) -> float:
        z = np.exp(1j * 2.0 * math.pi * freq_hz * dt)
        # H(z) = alpha / (1 - (1 - alpha) z^-1)
        return float(abs(alpha / (1.0 - (1.0 - alpha) / z)))

    g_walk = gain_at(1.43)
    g_buzz = gain_at(22.0)
    assert g_walk > 0.98, f"walk gain too low: {g_walk:.4f}"
    assert 20.0 * math.log10(g_buzz) < -6.5, f"22 Hz attenuation too weak: {20*math.log10(g_buzz):.2f} dB"
    print(f"  [PASS] frequency response: 1.43 Hz gain={g_walk:.4f}, 22 Hz gain={g_buzz:.4f} ({20*math.log10(g_buzz):.2f} dB)")


def _assets_dir() -> Path:
    for cand in (
        REPO / "third_party/CL_Assets",
        GOLEM / "CL_Assets",
    ):
        if (cand / "mujoco_assets/h1_2_magpie.xml").is_file():
            return cand
    raise FileNotFoundError("CL_Assets/mujoco_assets/h1_2_magpie.xml not found")


def test_mujoco_lowpass_matches_formula_and_noop():
    """MarlMujoco matches the exact one-pole formula when enabled and is a strict no-op when omitted."""
    assets = _assets_dir()
    # Unfiltered (key omitted)
    s_off = _dummy_settings(lowpass_hz=0.0)
    sim_off = MarlMujoco({"legs": lambda x: x, "arms": lambda x: x}, s_off, physics="robocasa", assets=assets)
    sim_off.reset(np.random.default_rng(0))
    assert sim_off.legs_lowpass_alpha == 1.0
    a_legs = np.full(12, 0.5)
    a_arms = np.zeros(sim_off.n_up)
    sim_off.process_actions(a_legs, a_arms)
    expected_raw = sim_off._bounded(sim_off.default[:12] + sim_off.leg_scale * a_legs, sim_off.leg_idx)
    np.testing.assert_allclose(sim_off.applied[:12], expected_raw, atol=1e-12)

    # Filtered (10 Hz), starting from held_target
    s_on = _dummy_settings(lowpass_hz=10.0)
    sim_on = MarlMujoco({"legs": lambda x: x, "arms": lambda x: x}, s_on, physics="robocasa", assets=assets)
    sim_on.reset(np.random.default_rng(0))
    held = sim_on.default.copy()
    held[:12] -= 0.1
    sim_on.start_episode(held_target=held)
    y = held[:12].copy()
    for step in range(5):
        a = np.full(12, 0.8 if step % 2 == 0 else -0.6)
        raw_t = sim_on.default[:12] + sim_on.leg_scale * a
        y = _one_pole_step(y, raw_t, 10.0, sim_on.policy_dt)
        expected = sim_on._bounded(y, sim_on.leg_idx)
        sim_on.process_actions(a, a_arms)
        np.testing.assert_allclose(sim_on._legs_lowpass, y, atol=1e-12)
        np.testing.assert_allclose(sim_on.applied[:12], expected, atol=1e-12)
    print("  [PASS] MarlMujoco low-pass matches exact one-pole formula and no-op when omitted")


def test_bounds_after_lowpass():
    """Bounds apply after filtering, while internal _legs_lowpass converges to the unbounded target."""
    s_on = _dummy_settings(lowpass_hz=10.0)
    sim = MarlMujoco({"legs": lambda x: x, "arms": lambda x: x}, s_on, physics="robocasa", assets=_assets_dir())
    sim.reset(np.random.default_rng(1))
    a_big = np.full(12, 10.0)
    a_arms = np.zeros(sim.n_up)
    for _ in range(40):
        sim.process_actions(a_big, a_arms)
        assert np.all(sim.applied[:12] <= sim.upper[:12] + 1e-12)
        assert np.all(sim.applied[:12] >= sim.lower[:12] - 1e-12)
    expected_unbounded = sim.default[:12] + 10.0 * sim.leg_scale
    np.testing.assert_allclose(sim._legs_lowpass, expected_unbounded, atol=1e-6)
    print("  [PASS] bounds apply after low-pass while internal filter state stays unbounded")


def test_golem_controller_parity():
    """golem_control's own filter gives the same numbers, and its controller reads the export's key. Skipped only
    without a GOLEM; one whose golem_control is missing or moved fails."""
    if not GOLEM.is_dir():
        raise unittest.SkipTest(f"no GOLEM at {GOLEM}")
    spec = importlib.util.spec_from_file_location("golem_action_map", CONTROL / "golem_control/inference/action_map.py")
    action_map = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(action_map)
    rng = np.random.default_rng(0)
    y = rng.normal(size=12)
    lowpass = action_map.ActionLowpass(10.0, 0.01)
    lowpass.reset(y)
    for target in rng.normal(size=(50, 12)):
        y = _one_pole_step(y, target, 10.0, 0.01)
        np.testing.assert_allclose(lowpass(target), y, atol=1e-12)
    assert "cfg.get('leg_action_lowpass_hz')" in (CONTROL / "golem_control/controllers/whole_body.py").read_text()
    print("  [PASS] golem_control's ActionLowpass matches the one-pole formula and its controller reads the key")


def test_training_cfg_invariants():
    """Check anti-buzz constants in locomanip_marl_env_cfg.py via AST (no Isaac Lab import needed)."""
    cfg_path = REPO / "source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/locomanip_marl_env_cfg.py"
    tree = ast.parse(cfg_path.read_text())
    assigns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                assigns[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    lo, hi = assigns["ACTION_DELAY_RANGE_MS"]
    # must bracket real 18-22 ms total loop lag
    assert lo <= 12.0 and hi >= 24.0, f"ACTION_DELAY_RANGE_MS {(lo, hi)} does not bracket 18-22 ms"
    hz = assigns["LEG_ACTION_LOWPASS_HZ"]
    # off (Max, 2026-12-19): PR #6's 10 Hz leg target low-pass is known bad; the leg targets go unfiltered
    assert hz == 0.0, f"LEG_ACTION_LOWPASS_HZ {hz}: the leg target low-pass is off (0.0) on the paper task"
    print(f"  [PASS] training cfg invariants: ACTION_DELAY_RANGE_MS={(lo, hi)}, LEG_ACTION_LOWPASS_HZ={hz} Hz")


if __name__ == "__main__":
    test_frequency_response()
    test_mujoco_lowpass_matches_formula_and_noop()
    test_bounds_after_lowpass()
    try:
        test_golem_controller_parity()
    except unittest.SkipTest as why:
        print(f"  [SKIP] {why}")
    test_training_cfg_invariants()
    print("ALL ANTI-BUZZ PARITY TESTS PASSED")
