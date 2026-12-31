"""lab/model.py on stand-ins for Isaac Lab 3.1+ (PhysX and Newton)."""
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import torch

HERE = Path(__file__).resolve().parents[1] / "locomanipulation_game/lab"
spec = importlib.util.spec_from_file_location("lab_pkg", HERE / "__init__.py", submodule_search_locations=[str(HERE)])
pkg = importlib.util.module_from_spec(spec)
sys.modules["lab_pkg"] = pkg
spec.loader.exec_module(pkg)
P = importlib.import_module("lab_pkg.model")

N, S = 3, 5


class Physx31Robot:
    def __init__(self, dynamic=True):
        self.device, self.num_instances, self.held = "cpu", N, torch.arange(N * S * 3.0).reshape(N, S, 3)
        self.data = NS(joint_dynamic_friction_coeff=None) if dynamic else NS()
        self.root_view = NS(get_material_properties=lambda: self.held.clone(), set_material_properties=self.write)

    def write(self, x, indices):
        self.held[indices.long()] = x[indices.long()]

    def write_joint_friction_coefficient_to_sim_index(self, **kw):
        self.kw = kw


def test_joint_friction_writes_static_and_dynamic_on_physx():
    a, c, v = Physx31Robot(dynamic=True), torch.ones(1, 2), torch.zeros(1, 2)
    P.write_joint_friction(a, c, v, [4, 1], [2])
    assert a.kw["joint_friction_coeff"] is c and a.kw["joint_dynamic_friction_coeff"] is c and a.kw["joint_viscous_friction_coeff"] is v
    assert a.kw["joint_ids"].tolist() == [4, 1] and a.kw["env_ids"].tolist() == [2]


def test_joint_friction_omits_dynamic_on_newton():
    a, c, v = Physx31Robot(dynamic=False), torch.ones(1, 2), torch.zeros(1, 2)
    P.write_joint_friction(a, c, v, [4, 1], [2])
    assert "joint_dynamic_friction_coeff" not in a.kw
    assert a.kw["joint_friction_coeff"] is c and a.kw["joint_viscous_friction_coeff"] is v


def test_shape_friction_written_for_the_named_envs_restitution_kept(monkeypatch):
    wp = types.ModuleType("warp")
    wp.float32 = torch.float32
    wp.to_torch = lambda x: x
    wp.from_torch = lambda x, dtype=None: x
    monkeypatch.setitem(sys.modules, "warp", wp)
    a = Physx31Robot()
    before, new = a.held.clone(), P.shape_friction(a) + 100
    P.write_shape_friction(a, new, [1])
    assert torch.equal(a.held[[0, 2]], before[[0, 2]]) and torch.equal(a.held[1, :, :2], new[1]) and torch.equal(a.held[..., 2], before[..., 2])
