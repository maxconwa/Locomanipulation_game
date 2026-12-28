"""CPU checks (no simulator) of the hand payload (mdp/payload.py add_hand_payload) after the arm links' mass scale: the
payload adds to the scaled mass PhysX holds, env.hand_payload is the drawn payload, the centre of mass moves toward
the grasp point by the payload's share and the inertia scales with the mass; env.payload_com_shift_b is that move,
and jacobian_at_offset takes it back out of a centre-of-mass Jacobian (the arms' base controller's load-free
kinematics, mdp/actions.py IKPostureArmAction._urdf_com_jacobian).

    python -m pytest evals/common/test_payload.py -q        (or: python evals/common/test_payload.py)

mdp/payload.py is loaded from its file with Isaac Lab's two imports stubbed, so neither the locomanipulation_game
package nor Isaac Lab is imported. The Isaac check of the same, in the task's event order:
evals/isaac/check_reset_state.py.
"""

import importlib.util
import os
import sys
import types

import torch

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                     "locomanipulation_game", "tasks", "locomanip_marl", "mdp", "payload.py")


def _load():
    stubs = {"isaaclab": types.ModuleType("isaaclab"), "isaaclab.managers": types.ModuleType("isaaclab.managers"),
             "locomanipulation_game": types.ModuleType("locomanipulation_game")}
    # lab/ is imported from the folder, without the package's own start
    stubs["locomanipulation_game"].__path__ = [os.path.join(os.path.dirname(_PATH), "..", "..", "..")]
    stubs["isaaclab.managers"].EventTermCfg = stubs["isaaclab.managers"].SceneEntityCfg = object
    stubs["isaaclab.managers"].ManagerTermBase = type("ManagerTermBase", (), {})
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location("locomanip_payload", _PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return module


P = _load()
N, BODIES, WRISTS = 64, 6, [2, 5]
OFFSET = (0.12, 0.0, -0.01)


class _View:
    """PhysX's CPU view as add_hand_payload uses it: get/set of masses, coms (pos + quat), inertias (3x3 flat)."""

    def __init__(self, masses, coms, inertias):
        self.masses, self.coms, self.inertias = masses, coms, inertias

    def get_masses(self):
        return self.masses.clone()

    def get_coms(self):
        return self.coms.clone()

    def get_inertias(self):
        return self.inertias.clone()

    def set_masses(self, v, ids):
        self.masses[ids] = v[ids]

    def set_coms(self, v, ids):
        self.coms[ids] = v[ids]

    def set_inertias(self, v, ids):
        self.inertias[ids] = v[ids]


def _env(scale: torch.Tensor):
    """An env whose wrists' masses were scaled (default x scale, as randomize_rigid_body_mass leaves them)."""
    default = 0.5 + torch.rand(N, BODIES)
    masses = default.clone()
    masses[:, WRISTS] *= scale
    coms = torch.zeros(N, BODIES, 7)
    coms[..., :3] = 0.02 * torch.randn(N, BODIES, 3)
    coms[..., 6] = 1.0
    inertias = torch.rand(N, BODIES, 9)
    view = _View(masses, coms, inertias)
    asset = types.SimpleNamespace(root_physx_view=view, data=types.SimpleNamespace(default_mass=default))
    env = types.SimpleNamespace(scene=_Scene(asset), device="cpu")
    return env, view, default, masses.clone(), coms.clone(), inertias.clone()


class _Scene:
    def __init__(self, asset):
        self.asset, self.num_envs = asset, N

    def __getitem__(self, name):
        return self.asset


def _add(env, env_ids=None):
    cfg = types.SimpleNamespace(name="robot", body_ids=WRISTS)
    P.add_hand_payload(env, env_ids, cfg, mass_range=(0.0, 1.0), zero_prob=0.5, offset=OFFSET)


def test_payload_adds_to_the_scaled_mass():
    torch.manual_seed(0)
    scale = 0.8 + 0.55 * torch.rand(N, len(WRISTS))
    env, view, default, m0, _, _ = _env(scale)
    _add(env)
    assert env.hand_payload.shape == (N, len(WRISTS))
    assert torch.allclose(view.masses[:, WRISTS], default[:, WRISTS] * scale + env.hand_payload)
    others = [b for b in range(BODIES) if b not in WRISTS]
    assert torch.equal(view.masses[:, others], m0[:, others])
    zero = (env.hand_payload == 0).float().mean()
    assert 0.3 < zero < 0.7 and env.hand_payload.max() <= 1.0 and env.hand_payload.min() >= 0.0


def test_payload_is_the_draw_not_the_mass_change_from_default():
    torch.manual_seed(1)
    env, view, default, _, _, _ = _env(torch.full((N, len(WRISTS)), 1.3))
    _add(env)
    # the scale's own change (default x 0.3) is not payload
    assert torch.allclose(view.masses[:, WRISTS] - default[:, WRISTS] * 1.3, env.hand_payload)
    assert not torch.allclose(view.masses[:, WRISTS] - default[:, WRISTS], env.hand_payload)


def test_com_and_inertia():
    torch.manual_seed(2)
    env, view, _, m0, c0, i0 = _env(torch.full((N, len(WRISTS)), 1.1))
    _add(env)
    point = torch.tensor(OFFSET)
    for k, b in enumerate(WRISTS):
        add, m = env.hand_payload[:, k], m0[:, b]
        com = (m.unsqueeze(1) * c0[:, b, :3] + add.unsqueeze(1) * point) / (m + add).unsqueeze(1)
        assert torch.allclose(view.coms[:, b, :3], com, atol=1e-6)
        assert torch.allclose(view.inertias[:, b], i0[:, b] * ((m + add) / m).unsqueeze(1))


def test_subset_of_envs():
    torch.manual_seed(3)
    env, view, _, m0, _, _ = _env(torch.ones(N, len(WRISTS)))
    _add(env)
    first = env.hand_payload.clone()
    ids = torch.tensor([1, 4, 9])
    _add(env, ids)
    rest = torch.ones(N, dtype=torch.bool)
    rest[ids] = False
    assert torch.equal(env.hand_payload[rest], first[rest])


def test_com_shift_records_the_move():
    torch.manual_seed(4)
    env, view, _, _, c0, _ = _env(torch.ones(N, len(WRISTS)))
    _add(env)
    assert env.payload_com_shift_b.shape == (N, BODIES, 3)
    assert torch.allclose(c0[..., :3] + env.payload_com_shift_b, view.coms[..., :3], atol=1e-7)
    others = [b for b in range(BODIES) if b not in WRISTS]
    assert torch.equal(env.payload_com_shift_b[:, others], torch.zeros(N, len(others), 3))
    loaded = env.hand_payload > 0
    moved = env.payload_com_shift_b[:, WRISTS].norm(dim=-1)
    assert (moved[loaded] > 0).all() and (moved[~loaded] == 0).all()  # exact: an empty hand is bit-identical
    # a second draw on some envs adds its move to theirs
    ids = torch.tensor([2, 7])
    _add(env, ids)
    assert torch.allclose(c0[..., :3] + env.payload_com_shift_b, view.coms[..., :3], atol=1e-6)


def _jacobian(points: torch.Tensor, axes: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
    """(N, 6, J): the Jacobian of point x (N, 3) of the last link of a chain of revolute joints, axes and origins
    (N, J, 3): linear a x (x - o), angular a."""
    lin = torch.cross(axes, points.unsqueeze(1) - origins, dim=-1)
    return torch.cat([lin, axes], dim=-1).transpose(1, 2)


def test_jacobian_at_offset_moves_the_point():
    torch.manual_seed(5)
    n, joints = 32, 7
    axes = torch.nn.functional.normalize(torch.randn(n, joints, 3, dtype=torch.float64), dim=-1)
    origins = torch.randn(n, joints, 3, dtype=torch.float64)
    urdf_com = torch.randn(n, 3, dtype=torch.float64)
    moved = urdf_com + 0.05 * torch.randn(n, 3, dtype=torch.float64)  # a payload's pull
    j_moved, j_urdf = _jacobian(moved, axes, origins), _jacobian(urdf_com, axes, origins)
    assert (j_moved - j_urdf).abs().max() > 1e-3
    assert torch.allclose(P.jacobian_at_offset(j_moved, urdf_com - moved), j_urdf, atol=1e-12)


def test_jacobian_at_zero_offset_is_bit_identical():
    torch.manual_seed(6)
    jac = torch.randn(16, 6, 15)
    assert torch.equal(P.jacobian_at_offset(jac, torch.zeros(16, 3)), jac)
    assert torch.equal(P.jacobian_at_offset(jac, -torch.zeros(16, 3)), jac)


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
