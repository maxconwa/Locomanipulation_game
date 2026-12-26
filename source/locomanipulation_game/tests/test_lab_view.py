"""lab/view.py on stand-ins for both versions' data classes, without a simulator."""
import importlib.util
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1] / "locomanipulation_game/lab/view.py"
spec = importlib.util.spec_from_file_location("lab_view", HERE)
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

Q = torch.tensor([[0.1, 0.2, 0.3, 0.9]])  # x, y, z, w


class Wrapped:  # 3.x's ProxyArray
    def __init__(self, x):
        self.torch = x


class BaseData:
    __module__ = "isaaclab.assets.articulation.base_articulation_data"


class New(BaseData):
    joint_pos = Wrapped(torch.ones(1, 3))
    root_quat_w = Wrapped(Q)
    root_link_pose_w = Wrapped(torch.cat([torch.tensor([[1.0, 2.0, 3.0]]), Q], 1))
    default_root_state = Wrapped(torch.cat([torch.tensor([[1.0, 2.0, 3.0]]), Q, torch.arange(6.0)[None]], 1))
    net_forces_w = Wrapped(torch.full((1, 2, 3), 9.0))         # with friction
    net_normal_forces_w = Wrapped(torch.full((1, 2, 3), 5.0))  # 2.3's net_forces_w
    force_matrix_w = normal_force_matrix_w = None


class Asset:
    def __init__(self, d):
        self.data, self.written = d, None

    def write_root_pose_to_sim(self, pose, env_ids=None):
        self.written = pose


def test_quaternions_poses_and_states_are_w_first():
    d = V.data(Asset(New()))
    want = torch.tensor([[0.9, 0.1, 0.2, 0.3]])
    assert torch.equal(d.root_quat_w, want)
    assert torch.equal(d.root_link_pose_w, torch.cat([torch.tensor([[1.0, 2.0, 3.0]]), want], 1))
    assert torch.equal(d.default_root_state, torch.cat([torch.tensor([[1.0, 2.0, 3.0]]), want, torch.arange(6.0)[None]], 1))
    assert torch.equal(d.joint_pos, torch.ones(1, 3))


def test_contact_forces_are_the_normal_ones():
    d = V.data(Asset(New()))
    assert (d.net_forces_w == 5.0).all() and d.force_matrix_w is None


def test_nothing_is_guessed_or_written():
    d = V.data(Asset(New()))
    with pytest.raises(AttributeError):
        d.quat_w
    with pytest.raises(AttributeError):
        d.net_forces_w_history
    with pytest.raises(AttributeError):
        d.joint_pos = 1


def test_a_written_pose_comes_back():
    a = Asset(New())
    pose = V.data(a).root_link_pose_w
    V.pose_to_sim(a, pose)
    assert torch.equal(a.written, New.root_link_pose_w.torch)


def test_2_3_passes_through():
    class Old:
        __module__ = "isaaclab.assets.articulation.articulation_data"
        root_quat_w = Q
    a = Asset(Old())
    assert V.data(a) is a.data
    pose = torch.rand(1, 7)
    V.pose_to_sim(a, pose)
    assert a.written is pose
