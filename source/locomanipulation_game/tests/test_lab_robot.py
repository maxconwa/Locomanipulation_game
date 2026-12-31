"""lab/robot.py on stand-ins for Isaac Lab 3.1+, without a simulator."""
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
R = importlib.import_module("lab_pkg.robot")

N, L, J = 3, 2, 4
MASS = torch.arange(1.0, 1 + N * L).view(N, L)
COM = torch.cat([torch.rand(N, L, 3), torch.tensor([0.1, 0.2, 0.3, 0.9]).expand(N, L, 4)], -1)  # x, y, z, w
INERTIA = torch.rand(N, L, 9)
ARMATURE = torch.full((N, J), 0.01)
FULL = torch.diag(torch.arange(1.0, 7 + J)).expand(N, 6 + J, 6 + J).clone()


class Wrapped:
    def __init__(self, x):
        self.torch = x


class NewData:
    body_mass, body_com_pose_b, body_inertia = Wrapped(MASS), Wrapped(COM), Wrapped(INERTIA)
    joint_armature = Wrapped(ARMATURE)
    mass_matrix = Wrapped(FULL + torch.diag(torch.cat([torch.zeros(6), torch.full((J,), 0.01)])))


def robot():
    a = NS(data=NewData(), device="cpu", num_joints=J, wrote={})
    a.set_masses_index = lambda *, masses, env_ids: a.wrote.update(mass=masses, ids=env_ids)
    a.set_coms_index = lambda *, coms, env_ids: a.wrote.update(com=coms)
    a.set_inertias_index = lambda *, inertias, env_ids: a.wrote.update(inertia=inertias)
    return a


def test_joint_inertia_has_no_armature():
    want = torch.arange(7.0, 7 + J).expand(N, J)
    torch.testing.assert_close(R.joint_inertia(robot()), want)


def test_body_props_read_wxyz_and_written_back_unchanged():
    kept = COM.clone()
    asset = robot()
    p = R.body_props(asset)
    torch.testing.assert_close(p["com"][0, 0, 3:], torch.tensor([0.9, 0.1, 0.2, 0.3]))
    R.write_body_props(asset, p, [2, 0])
    assert asset.wrote["ids"].tolist() == [2, 0]
    for key, want in (("mass", MASS), ("com", COM), ("inertia", INERTIA)):
        torch.testing.assert_close(asset.wrote[key], want[[2, 0]])
    p["mass"] += 1.0
    p["com"] += 1.0
    assert torch.equal(COM, kept)  # copies: changing them doesn't reach the simulator
