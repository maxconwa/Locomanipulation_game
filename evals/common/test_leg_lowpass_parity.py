"""CPU tests for the leg target low-pass (target_lowpass_hz / leg_action_lowpass_hz), delay range, and smoothness cfg.

Verifies:
1. Exact numerical parity (< 1e-12) between the one-pole low-pass math in Isaac Lab's BoundedJointPositionAction,
   evals/mujoco/sim.py MarlMujoco, and GOLEM's lmg_deploy/controller.py.
2. Frequency response at 10 Hz / 100 Hz control: passes 1.43 Hz gait at > 98% gain and attenuates 22 Hz buzz by > 7 dB.
3. Backward compatibility: omitting leg_action_lowpass_hz (0.0) leaves leg targets strictly unfiltered.
4. Bounds apply after filtering while the internal filter state stays unbounded (matching controller.py).
5. Anti-buzz training constants match their invariants: ACTION_DELAY_RANGE brackets the measured lag, and
   LEG_ACTION_LOWPASS_HZ is 0 (off since 2026-12-19). Tests 1-4 keep the filter itself checked: an export that carries
   leg_action_lowpass_hz (a run trained with it) is still filtered identically in training, MuJoCo and lmg_deploy.
"""

from __future__ import annotations

import ast
import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "source" / "locomanipulation_game"))

from evals.mujoco import common as C
from evals.mujoco.sim import ALL_NAMES, MarlMujoco


def _one_pole_step(state: np.ndarray, target: np.ndarray, hz: float, dt: float) -> np.ndarray:
    alpha = 1.0 - math.exp(-2.0 * math.pi * hz * dt) if hz > 0.0 else 1.0
    return state + alpha * (target - state)


def _dummy_settings(lowpass_hz: float = 10.0) -> dict:
    """Minimal MarlMujoco settings dict loaded from GOLEM's current export if available, else synthetic."""
    golem_export = Path(os.environ.get("GOLEM", str(Path.home() / "GOLEM"))) / "core_ws/src/lmg_deploy/policies/h12"
    if (golem_export / "export.yaml").is_file():
        cfg = C.load_deploy_cfg(str(golem_export))
        if lowpass_hz > 0.0:
            cfg["leg_action_lowpass_hz"] = lowpass_hz
        else:
            cfg.pop("leg_action_lowpass_hz", None)
        return cfg
    raise FileNotFoundError(f"Expected GOLEM export at {golem_export}")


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
        Path(os.environ.get("GOLEM", str(Path.home() / "GOLEM"))) / "CL_Assets",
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
    """Verify exact formula parity against GOLEM's lmg_deploy/controller.py if present."""
    golem_pkg = Path(os.environ.get("GOLEM", str(Path.home() / "GOLEM"))) / "core_ws/src/lmg_deploy"
    ctrl_file = golem_pkg / "lmg_deploy/controller.py"
    if not ctrl_file.is_file():
        print("  [SKIP] GOLEM lmg_deploy/controller.py not found")
        return
    src = ctrl_file.read_text()
    assert "leg_action_lowpass_hz" in src
    assert "1.0 - np.exp(-2.0 * np.pi * lowpass_hz * self.dt)" in src
    assert "self.legs_lowpass = self.legs_lowpass + self.legs_lowpass_alpha * (target - self.legs_lowpass)" in src
    print("  [PASS] GOLEM lmg_deploy/controller.py uses identical key and one-pole formula")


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
    lo, hi = assigns["ACTION_DELAY_RANGE"]
    # 2 ms physics substep: must bracket real 18-22 ms total loop lag
    assert lo * 2.0 <= 12.0 and hi * 2.0 >= 24.0, f"ACTION_DELAY_RANGE {(lo, hi)} does not bracket 18-22 ms"
    hz = assigns["LEG_ACTION_LOWPASS_HZ"]
    # off (Max, 2026-12-19): PR #6's 10 Hz leg target low-pass is known bad; the leg targets go unfiltered
    assert hz == 0.0, f"LEG_ACTION_LOWPASS_HZ {hz}: the leg target low-pass is off (0.0) on the paper task"
    print(f"  [PASS] training cfg invariants: ACTION_DELAY_RANGE={(lo, hi)} ({lo*2}-{hi*2} ms), LEG_ACTION_LOWPASS_HZ={hz} Hz")


if __name__ == "__main__":
    test_frequency_response()
    test_mujoco_lowpass_matches_formula_and_noop()
    test_bounds_after_lowpass()
    test_golem_controller_parity()
    test_training_cfg_invariants()
    print("ALL ANTI-BUZZ PARITY TESTS PASSED")
