"""lab/motion.py: one speed per physics step, the joint's movement; a reset's jump is none; the motors read it."""
import importlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

HERE = Path(__file__).resolve().parents[1] / "locomanipulation_game/lab"
spec = importlib.util.spec_from_file_location("lab_pkg_motion", HERE / "__init__.py", submodule_search_locations=[str(HERE)])
pkg = importlib.util.module_from_spec(spec)
sys.modules["lab_pkg_motion"] = pkg
spec.loader.exec_module(pkg)
M = importlib.import_module("lab_pkg_motion.motion")
DT = 0.01


def robot():
    d = NS(joint_pos=torch.zeros(2, 3), joint_vel=torch.full((2, 3), 9.0), joint_acc=torch.full((2, 3), 7.0), _sim_timestamp=0.0)
    return NS(data=d, actuators={})


def step(r, by):
    r.data.joint_pos = r.data.joint_pos + by
    r.data._sim_timestamp += DT


def test_the_movement_of_the_last_step():
    r = robot()
    m = M.JointMotion(r, DT)
    assert (m.vel == 9.0).all() and (m.acc == 0.0).all()  # nothing has moved yet
    step(r, 0.02)
    torch.testing.assert_close(m.vel, torch.full((2, 3), 2.0))
    assert m.vel is m.vel  # a second reader in the same step gets the same
    step(r, 0.05)
    torch.testing.assert_close(m.acc, torch.full((2, 3), 300.0))
    torch.testing.assert_close(m.vel, torch.full((2, 3), 5.0))


def test_a_resets_jump_is_no_movement():
    r = robot()
    m = M.JointMotion(r, DT)
    step(r, 0.02)
    r.data.joint_pos[1], r.data.joint_vel[1] = 5.0, 0.5
    m.restart(torch.tensor([1]))
    torch.testing.assert_close(m.vel, torch.tensor([[2.0] * 3, [0.5] * 3]))
    assert (m.acc[1] == 0.0).all()
    step(r, 0.01)
    torch.testing.assert_close(m.vel, torch.full((2, 3), 1.0), atol=1e-4, rtol=0)  # float32 at 5 rad


def test_a_step_nobody_read_is_an_error():
    r = robot()
    m = M.JointMotion(r, DT)
    step(r, 0.02)
    step(r, 0.02)
    with pytest.raises(RuntimeError):
        m.vel


def test_the_engines_own_until_attached(monkeypatch):
    r = robot()
    assert M.joint_vel(r) is r.data.joint_vel and M.joint_acc(r) is r.data.joint_acc
    solver = type("ImplicitActuator", (), {})
    monkeypatch.setitem(sys.modules, "isaaclab", NS())
    monkeypatch.setitem(sys.modules, "isaaclab.actuators", NS(ImplicitActuator=solver))
    seen = {}
    own = NS(joint_indices=[0, 2], compute=lambda action, joint_pos, joint_vel: seen.update(own=joint_vel))
    kept = solver()
    kept.joint_indices, kept.compute = [1], "untouched"
    r.actuators = {"legs": own, "grippers": kept}
    m = M.JointMotion(r, DT)
    M.attach(r, m)
    step(r, 0.03)
    own.compute(None, joint_pos=None, joint_vel=r.data.joint_vel[:, [0, 2]])
    torch.testing.assert_close(seen["own"], torch.full((2, 2), 3.0))
    assert kept.compute == "untouched" and M.joint_vel(r) is m.vel
