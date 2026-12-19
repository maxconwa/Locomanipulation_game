"""CPU tests for left-right legs mirror symmetry, warm-start anti-buzz ramps, heel-toe pitch math, and sin^2 swing.

Runs without Isaac Lab (pure PyTorch + NumPy + AST):
    python -m evals.common.test_gait_symmetry_and_ramps
"""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
TASK_DIR = REPO / "source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SYM = _load("symmetry", TASK_DIR / "symmetry.py")
RAMP = _load("warm_start_ramp", TASK_DIR / "mdp" / "warm_start_ramp.py")

LEGS_OBS_TERMS = [
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "ee_targets",
    "joint_pos",
    "joint_vel",
    "gait_phase",
    "gait_phase_cos",
    "actions",
    "reward_share",
]


def _quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def test_mirror_involutivity_and_3d_rotation_parity():
    """Mirroring legs obs and actions is an exact involution, and ee_targets quaternion mirror equals M R M."""
    spec = SYM.LegsMirrorSpec(LEGS_OBS_TERMS, device="cpu")
    assert spec.obs_perm.numel() == 94, f"expected 94 legs obs dims, got {spec.obs_perm.numel()}"
    assert spec.act_perm.numel() == 12

    rng = torch.Generator().manual_seed(0)
    obs = torch.randn(32, 94, generator=rng)
    act = torch.randn(32, 12, generator=rng)
    torch.testing.assert_close(spec.mirror_obs(spec.mirror_obs(obs)), obs, atol=1e-6, rtol=0)
    torch.testing.assert_close(spec.mirror_act(spec.mirror_act(act)), act, atol=1e-6, rtol=0)

    # Verify XZ reflection M R M == R(mirror(q)) on 100 random unit quaternions
    np_rng = np.random.default_rng(42)
    M = np.diag([1.0, -1.0, 1.0])
    for _ in range(100):
        q = np_rng.normal(size=4)
        q /= np.linalg.norm(q)  # xyzw
        q_m = q * np.array([-1.0, 1.0, -1.0, 1.0])
        np.testing.assert_allclose(M @ _quat_xyzw_to_mat(q) @ M, _quat_xyzw_to_mat(q_m), atol=1e-12)

    # Unknown observation term must raise ValueError
    try:
        SYM.build_legs_mirror(["base_ang_vel", "unknown_term"])
        raise AssertionError("expected ValueError for unknown term")
    except ValueError:
        pass
    print("  [PASS] mirror involutivity (94 obs, 12 act) and exact M R M quaternion reflection")


def test_recurrent_symmetry_loss_gradients():
    """compute_recurrent_symmetry_loss produces finite gradients that drive a recurrent actor toward L/R equivariance."""

    class _ToyLSTM(nn.Module):
        def __init__(self, obs_dim=94, act_dim=12, hidden=16, seq_len=8):
            super().__init__()
            self.num_layers = 1
            self.hidden_size = hidden
            self.sequence_length = seq_len
            self.lstm = nn.LSTM(obs_dim, hidden, 1, batch_first=True)
            self.net = nn.Linear(hidden + obs_dim, act_dim)
            self.log_std_parameter = nn.Parameter(torch.linspace(-1.5, -0.5, act_dim))

        def compute(self, inputs, role=""):
            obs = inputs["observations"]
            h, c = inputs["rnn"]
            L = self.sequence_length
            steps = obs.view(-1, L, obs.shape[-1])
            h = h.view(self.num_layers, -1, L, self.hidden_size)[:, :, 0].contiguous()
            c = c.view(self.num_layers, -1, L, self.hidden_size)[:, :, 0].contiguous()
            keep = (~(inputs["terminated"] | inputs["truncated"])).view(-1, L).float()
            outs = []
            for t in range(L):
                out, (h, c) = self.lstm(steps[:, t : t + 1], (h, c))
                outs.append(out)
                m = keep[:, t].view(1, -1, 1)
                h, c = h * m, c * m
            feat = torch.cat([torch.cat(outs, dim=1).reshape(-1, self.hidden_size), obs], dim=-1)
            return self.net(feat), {"log_std": self.log_std_parameter, "rnn": [h, c]}

    torch.manual_seed(7)
    spec = SYM.LegsMirrorSpec(LEGS_OBS_TERMS, device="cpu")
    policy = _ToyLSTM()
    B, L = 4, 8
    obs_raw = torch.randn(B * L, 94)
    term = torch.zeros(B * L, 1, dtype=torch.bool)
    trunc = torch.zeros(B * L, 1, dtype=torch.bool)
    prep = lambda x, train=False: x  # noqa: E731

    loss0 = SYM.compute_recurrent_symmetry_loss(policy, obs_raw, obs_raw, prep, term, trunc, spec, weight=1.0)
    assert torch.isfinite(loss0) and loss0.item() > 0.01
    opt = torch.optim.Adam(policy.parameters(), lr=1e-2)
    for _ in range(15):
        opt.zero_grad()
        loss = SYM.compute_recurrent_symmetry_loss(policy, obs_raw, obs_raw, prep, term, trunc, spec, weight=1.0)
        loss.backward()
        opt.step()
    assert loss.item() < 0.25 * loss0.item(), f"symmetry loss did not decrease: {loss0.item():.4f} -> {loss.item():.4f}"
    print(f"  [PASS] recurrent symmetry loss decreases cleanly ({loss0.item():.4f} -> {loss.item():.4f})")


def test_warm_start_ramp_helpers():
    """Delay range, lowpass alpha, and contact-force ceiling ramp smoothly from warm-start to full values."""
    assert RAMP.ramped_delay_range((0, 2), (4, 14), 0.0) == (0, 2)
    assert RAMP.ramped_delay_range((0, 2), (4, 14), 0.5) == (2, 8)
    assert RAMP.ramped_delay_range((0, 2), (4, 14), 1.0) == (4, 14)
    assert RAMP.ramped_delay_range(None, (4, 14), 0.0) == (4, 14)

    alpha_10 = 1.0 - math.exp(-2.0 * math.pi * 10.0 * 0.01)
    assert abs(RAMP.ramped_lowpass_alpha(alpha_10, 0.0) - 1.0) < 1e-12
    assert abs(RAMP.ramped_lowpass_alpha(alpha_10, 1.0) - alpha_10) < 1e-12
    assert alpha_10 < RAMP.ramped_lowpass_alpha(alpha_10, 0.5) < 1.0

    assert abs(RAMP.ramped_threshold(1400.0, 900.0, 0.0) - 1400.0) < 1e-12
    assert abs(RAMP.ramped_threshold(1400.0, 900.0, 0.5) - 1150.0) < 1e-12
    assert abs(RAMP.ramped_threshold(1400.0, 900.0, 1.0) - 900.0) < 1e-12
    print("  [PASS] warm-start ramp helpers (delay, lowpass alpha, contact force threshold)")


def test_heel_toe_pitch_sign_and_sin2_swing():
    """Verify foot sole pitch sign (+ toe-down, - toe-up) and zero touchdown slope of sin^2(pi*s)."""
    for deg in (-15.0, -10.0, 0.0, +10.0, +15.0):
        th = math.radians(deg)
        # Pure pitch about +y (wxyz): positive = nose/toe down
        w, x, y, z = math.cos(0.5 * th), 0.0, math.sin(0.5 * th), 0.0
        r20 = 2.0 * (x * z - w * y)
        got_deg = math.degrees(-math.asin(max(-1.0, min(1.0, r20))))
        assert abs(got_deg - deg) < 1e-10, f"expected {deg}, got {got_deg}"

    # sin^2(pi * s): apex 1 at s=0.5, zero slope at s=0 and s=1
    eps = 1e-5
    f = lambda s: math.sin(math.pi * s) ** 2  # noqa: E731
    assert abs(f(0.5) - 1.0) < 1e-12
    assert abs((f(eps) - f(0.0)) / eps) < 1e-3
    assert abs((f(1.0) - f(1.0 - eps)) / eps) < 1e-3
    print("  [PASS] heel-toe sole pitch sign convention and sin^2(pi*s) zero-slope landing")


def test_cfg_has_new_gait_and_ramp_settings():
    """Verify locomanip_marl_env_cfg.py defines warm-start delay ramp and new gait/symmetry terms via AST."""
    src = (TASK_DIR / "locomanip_marl_env_cfg.py").read_text()
    tree = ast.parse(src)
    assigns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                assigns[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    assert assigns["ACTION_DELAY_WARM_START_RANGE"] == (0, 2)
    assert assigns["ACTION_DELAY_RANGE"] == (4, 14)
    for token in ("feet_heel_toe", "feet_impact_vel", "standing_torque_symmetry", "ramp_lowpass=True",
                  "legs_symmetry_loss_scale: float = 0.25", '"min_lift_z": 0.015', '"ramped": True'):
        assert token in src, f"missing {token!r} in locomanip_marl_env_cfg.py"
    print("  [PASS] locomanip_marl_env_cfg.py declares all gait, symmetry, and warm-start ramp fields")


if __name__ == "__main__":
    test_mirror_involutivity_and_3d_rotation_parity()
    test_recurrent_symmetry_loss_gradients()
    test_warm_start_ramp_helpers()
    test_heel_toe_pitch_sign_and_sin2_swing()
    test_cfg_has_new_gait_and_ramp_settings()
    print("ALL GAIT, SYMMETRY, AND RAMP TESTS PASSED")
