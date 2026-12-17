"""CPU equivalence and microbenchmark checks for the zero-physics-change step speedups:
  - imu_filter._butter2_step (JIT-fused 2nd-order Butterworth vs eager reference)
  - hip_roll_drive._integrate_rotors (JIT-fused 10-substep SEA integration vs eager reference)
  - golem_safety._golem_estop_step (JIT-fused e-stop check vs eager reference)

    python evals/common/test_step_speedups.py
"""

from __future__ import annotations

import importlib.util
import sys
import time
import types
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "source" / "locomanipulation_game" / "locomanipulation_game"
TASK = PKG / "tasks" / "locomanip_marl"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stub_isaac():
    class _Cfg:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    for mname, attrs in (
        ("isaaclab", {}),
        ("isaaclab.sim", {"UsdFileCfg": _Cfg, "PreviewSurfaceCfg": _Cfg,
                          "RigidBodyPropertiesCfg": _Cfg, "ArticulationRootPropertiesCfg": _Cfg}),
        ("isaaclab.actuators", {"IdealPDActuator": type("IdealPDActuator", (), {}),
                                "IdealPDActuatorCfg": _Cfg, "ImplicitActuatorCfg": _Cfg}),
        ("isaaclab.assets", {"ArticulationCfg": type("ArticulationCfg", (_Cfg,), {"InitialStateCfg": _Cfg})}),
        ("isaaclab.utils", {"configclass": lambda cls: cls}),
        ("isaaclab.utils.types", {"ArticulationActions": type("ArticulationActions", (), {})}),
    ):
        mod = types.ModuleType(mname)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[mname] = mod


def test_butter2_step_matches_eager():
    imf = _load("test_imu_filter", TASK / "imu_filter.py")
    n, axes = 512, 9
    g = torch.Generator().manual_seed(0)
    lp = imf.GyroLowpass(20.0, 0.002, n, "cpu", axes=axes)
    ad, bd = imf.discrete_matrices(20.0, 0.002)
    y_ref = torch.zeros(n, axes, dtype=torch.float64)
    dy_ref = torch.zeros_like(y_ref)
    fresh_ref = torch.ones(n, dtype=torch.bool)

    for step in range(25):
        if step == 10:
            ids = torch.arange(0, n, 4)
            lp.reset(ids)
            fresh_ref[ids] = True
        u = torch.randn(n, axes, generator=g)
        out = lp(u)
        u64 = u.to(torch.float64)
        y = ad[0, 0] * y_ref + ad[0, 1] * dy_ref + bd[0] * u64
        dy = ad[1, 0] * y_ref + ad[1, 1] * dy_ref + bd[1] * u64
        f = fresh_ref.unsqueeze(-1)
        y_ref = torch.where(f, u64, y)
        dy_ref = torch.where(f, torch.zeros_like(dy), dy)
        fresh_ref[:] = False
        assert torch.allclose(out, y_ref.to(u.dtype), atol=1e-7, rtol=0.0)


def test_integrate_rotors_matches_eager():
    _stub_isaac()
    hd = _load("locomanipulation_game.assets.h1_2_dynamics", PKG / "assets" / "h1_2_dynamics.py")
    lmg = types.ModuleType("locomanipulation_game")
    assets = types.ModuleType("locomanipulation_game.assets")
    assets.h1_2_dynamics = hd
    sys.modules["locomanipulation_game"] = lmg
    sys.modules["locomanipulation_game.assets"] = assets
    assets.h1_2 = _load("locomanipulation_game.assets.h1_2", PKG / "assets" / "h1_2.py")
    hrd = _load("test_hip_roll_drive", TASK / "hip_roll_drive.py")

    g = torch.Generator().manual_seed(1)
    n, j = 512, 2
    th = torch.randn(n, j, generator=g) * 0.2
    thd = torch.randn(n, j, generator=g) * 0.5
    q_cmd = torch.randn(n, j, generator=g) * 0.3
    dq_cmd = torch.zeros(n, j)
    tau_ff = torch.zeros(n, j)
    q = th + torch.randn(n, j, generator=g) * 0.02
    qd = thd + torch.randn(n, j, generator=g) * 0.1
    kp = torch.full((n, j), 200.0)
    kd = torch.full((n, j), 5.5)
    lim = torch.full((n, j), 200.0)
    k = 1200.0 + 1400.0 * torch.rand(n, j, generator=g)
    c = 5.0 + 15.0 * torch.rand(n, j, generator=g)
    J = 0.07 + 0.07 * torch.rand(n, j, generator=g)
    rigid = torch.rand(n, generator=g) < 0.2
    h = 0.002 / 10

    # Eager reference
    th_r, thd_r = th.clone(), thd.clone()
    sp_r = torch.zeros_like(q)
    pd_r = torch.zeros_like(q)
    for _ in range(10):
        pd_r = torch.clamp(kp * (q_cmd - th_r) + kd * (dq_cmd - thd_r) + tau_ff, -lim, lim)
        s = k * (th_r - q) + c * (thd_r - qd)
        thd_r = thd_r + h * (pd_r - s) / J
        th_r = th_r + h * thd_r
        sp_r = sp_r + s
    sp_r = sp_r / 10.0
    rcol = rigid.unsqueeze(1)
    lpd_r = torch.clamp(kp * (q_cmd - q) + kd * (dq_cmd - qd) + tau_ff, -lim, lim)
    th_r = torch.where(rcol, q, th_r)
    thd_r = torch.where(rcol, qd, thd_r)
    eff_pd_r = torch.where(rcol, lpd_r, pd_r)
    eff_out_r = torch.where(rcol, lpd_r, sp_r)

    # JIT version
    th_j, thd_j, eff_pd_j, eff_out_j = hrd._integrate_rotors(
        th, thd, q_cmd, dq_cmd, tau_ff, q, qd, kp, kd, lim, k, c, 1.0 / J, rigid, h, 10,
    )
    for got, ref in ((th_j, th_r), (thd_j, thd_r), (eff_pd_j, eff_pd_r), (eff_out_j, eff_out_r)):
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5), float((got - ref).abs().max())

    # Quick CPU microbenchmark (50 substeps = 10 policy steps)
    t0 = time.perf_counter()
    for _ in range(50):
        hrd._integrate_rotors(th, thd, q_cmd, dq_cmd, tau_ff, q, qd, kp, kd, lim, k, c, 1.0 / J, rigid, h, 10)
    t_jit = (time.perf_counter() - t0) * 1000.0
    print(f"  _integrate_rotors CPU 50x (512 envs): {t_jit:.2f} ms")


def test_golem_estop_step_matches_eager():
    _stub_isaac()
    hl = _load("locomanipulation_game.assets.h1_2_limits", PKG / "assets" / "h1_2_limits.py")
    lmg = types.ModuleType("locomanipulation_game")
    assets = types.ModuleType("locomanipulation_game.assets")
    assets.h1_2_limits = hl
    sys.modules["locomanipulation_game"] = lmg
    sys.modules["locomanipulation_game.assets"] = assets
    gs = _load("test_golem_safety", TASK / "golem_safety.py")

    g = torch.Generator().manual_seed(2)
    n, j = 512, 27
    q = torch.randn(n, j, generator=g)
    dq = torch.randn(n, j, generator=g) * 5.0
    qt = q + torch.randn(n, j, generator=g) * 0.4
    kp = torch.full((n, j), 150.0)
    kd = torch.full((n, j), 5.0)
    q_low = torch.full((j,), -1.0)
    q_high = torch.full((j,), 1.0)
    dq_max = torch.full((j,), 8.0)
    tau_max = torch.full((j,), 60.0)
    skip = torch.rand(n, generator=g) < 0.1
    legs_m = torch.zeros((1, j), dtype=torch.bool)
    legs_m[:, :13] = True
    arms_m = torch.zeros((1, j), dtype=torch.bool)
    arms_m[:, 12:] = True
    f_pos = torch.rand(n, generator=g) < 0.2
    f_vel = torch.rand(n, generator=g) < 0.2
    f_tau = torch.rand(n, generator=g) < 0.2

    out = gs._golem_estop_step(
        q, dq, qt, kp, kd, q_low, q_high, dq_max, tau_max, skip, legs_m, arms_m, f_pos, f_vel, f_tau,
    )
    bad_pos = (q < q_low) | (q > q_high)
    bad_vel = dq.abs() > dq_max
    bad_tau = ((kp * (qt - q) - kd * dq).abs() > tau_max) & ~skip.unsqueeze(1)
    any_c = bad_pos | bad_vel | bad_tau
    ref = (
        any_c[:, legs_m[0]].any(dim=1),
        any_c[:, arms_m[0]].any(dim=1),
        bad_pos.any(dim=1),
        bad_vel.any(dim=1),
        bad_tau.any(dim=1),
        (bad_pos & (bad_pos.any(dim=1) & ~f_pos).unsqueeze(1)).float().sum(dim=0),
        (bad_vel & (bad_vel.any(dim=1) & ~f_vel).unsqueeze(1)).float().sum(dim=0),
        (bad_tau & (bad_tau.any(dim=1) & ~f_tau).unsqueeze(1)).float().sum(dim=0),
    )
    for got, want in zip(out, ref):
        assert torch.equal(got, want)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
