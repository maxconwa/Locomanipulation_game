"""The Isaac task's modules that need no Isaac Lab, loaded from their files: importing locomanipulation_game itself
registers its tasks, which needs Isaac Lab (evals/mujoco/sim.py loads them the same way)."""
import functools
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GAME = REPO / "source" / "locomanipulation_game" / "locomanipulation_game"
TASK = GAME / "tasks" / "locomanip_marl"
CL_ASSETS = REPO / "third_party" / "CL_Assets"


@functools.cache
def _load(path: Path):
    name = "lmg_shared_" + path.relative_to(GAME).with_suffix("").as_posix().replace("/", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses and torch.compile look modules up by name
    spec.loader.exec_module(module)
    return module


def asset(name: str):
    """assets/<name>.py, e.g. asset("h1_2_limits")."""
    return _load(GAME / "assets" / f"{name}.py")


def task(name: str):
    """tasks/locomanip_marl/<name>.py, e.g. task("mdp/joint_friction")."""
    return _load(TASK / f"{name}.py")


def literal(path: str, name: str):
    """A module-level constant of a task file that itself needs Isaac Lab, read from its source: literal("golem_safety",
    "GOLEM_RATES")."""
    import ast
    for node in ast.parse((TASK / f"{path}.py").read_text()).body:
        target = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
        if getattr(target, "id", None) == name:
            return ast.literal_eval(node.value)
    raise KeyError(f"{path}.py has no literal {name}")
