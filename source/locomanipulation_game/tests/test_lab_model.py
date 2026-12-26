"""lab/model.py on stand-ins: the arguments each version gets, the environments written. The engines: h12/live.py (3.1)."""
import importlib.util
import sys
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


class OldRobot:
    def __init__(self):
        self.device, self.num_instances, self.held, self.data = "cpu", N, torch.arange(N * S * 3.0).reshape(N, S, 3), NS()
        self.root_physx_view = NS(get_material_properties=lambda: self.held.clone(), set_material_properties=self.write)

    def write(self, x, ids):
        self.held[ids] = x[ids]

    def write_joint_friction_coefficient_to_sim(self, **kw):
        self.kw = kw


def test_joint_friction_static_and_dynamic_alike_in_2_3():
    a, c, v = OldRobot(), torch.ones(1, 2), torch.zeros(1, 2)
    P.write_joint_friction(a, c, v, [4, 1], [2])
    assert a.kw["joint_friction_coeff"] is c and a.kw["joint_dynamic_friction_coeff"] is c and a.kw["joint_viscous_friction_coeff"] is v
    assert a.kw["joint_ids"].tolist() == [4, 1] and a.kw["env_ids"].tolist() == [2]


def test_shape_friction_written_for_the_named_envs_restitution_kept():
    a = OldRobot()
    before, new = a.held.clone(), P.shape_friction(a) + 100
    P.write_shape_friction(a, new, [1])
    assert torch.equal(a.held[[0, 2]], before[[0, 2]]) and torch.equal(a.held[1, :, :2], new[1]) and torch.equal(a.held[..., 2], before[..., 2])
