"""lab/math.py against the Isaac Lab installed here: 2.3's own functions to the last bit, 3.x's with the quaternions turned round.
Runs without a simulator: python -m pytest source/locomanipulation_game/tests/test_lab_math.py, ISAACLAB_PATH names the checkout."""
import ast
import importlib.util
import os
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1] / "locomanipulation_game/lab/math.py"
LAB = Path(os.environ.get("ISAACLAB_PATH", Path.home() / "IsaacLab"))
THEIRS = LAB / "source/isaaclab/isaaclab/utils/math.py"
NEW = (LAB / "source/isaaclab_newton").is_dir()  # 3.x
NAMES = ("combine_frame_transforms compute_pose_error euler_xyz_from_quat matrix_from_quat quat_apply quat_apply_inverse quat_error_magnitude "
         "quat_from_euler_xyz quat_inv quat_mul quat_unique subtract_frame_transforms wrap_to_pi yaw_quat").split()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ours = load("lab_math", HERE)
ARGS = {n.name: [(a.arg, ast.unparse(a.annotation)) for a in n.args.args] for n in ast.parse(HERE.read_text()).body if isinstance(n, ast.FunctionDef)}


def turned(x):  # w, x, y, z -> x, y, z, w
    return x[..., [1, 2, 3, 0]]


@pytest.mark.skipif(not THEIRS.is_file(), reason=f"no Isaac Lab at {LAB}")
@pytest.mark.parametrize("name", NAMES)
def test_same_as_isaac_lab(name):
    f, g = getattr(ours, name), getattr(load("theirs", THEIRS), name)
    torch.manual_seed(0)
    unit = lambda: torch.nn.functional.normalize(torch.randn(4096, 4), dim=-1)  # noqa: E731
    args, theirs = [], []
    for p, kind in ARGS[name]:
        if "Tensor" not in kind:
            continue  # its default
        if p.startswith("q"):
            x = unit()
        elif p.startswith(("t", "vec", "v")):
            x = torch.randn(4096, 3)
        elif p in ("roll", "pitch", "yaw", "angles"):
            x = 8.0 * torch.rand(4096) - 4.0
        else:
            raise AssertionError(f"{name}: what is {p}?")
        args.append(x)
        theirs.append(turned(x) if NEW and x.shape[-1] == 4 else x)
    a, b = f(*args), g(*theirs)
    a, b = (x if isinstance(x, tuple) else (x,) for x in (a, b))
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if NEW and x.shape[-1:] == (4,):
            x = turned(x)
        if NEW:
            assert torch.allclose(x, y, atol=2e-5), name
        else:
            assert torch.equal(x, y), name
