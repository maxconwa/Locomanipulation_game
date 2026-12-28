"""Hashes of the Isaac task's code that this package mirrors, so that a change on main shows without Isaac Lab.
Comments, docstrings and formatting don't count: the hash is of the syntax tree."""
import ast
import hashlib
import json

import yaml

from .shared import GAME, REPO

LAB = ("model", "motion", "motors", "robot", "usd")  # of main's lab/: what the robot is and what is read of it; the rest is Isaac Lab 3.x's
SKIP = ("skills", "arms_only", "legs_only", "whole_body", "run_files", "com_cache")  # other tasks, Isaac-only helpers


def _strip(tree):
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list):  # docstrings, and the bare strings after fields
            kept = [n for n in body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                                            and isinstance(n.value.value, str))]
            node.body = kept or [ast.Pass()]
    return tree


def digest(text: str) -> str:
    # Python 3.12 adds an empty type_params to every function and class
    return hashlib.sha256(ast.dump(_strip(ast.parse(text))).replace(", type_params=[]", "").encode()).hexdigest()[:16]


def digest_yaml(text: str) -> str:
    return hashlib.sha256(json.dumps(yaml.safe_load(text)).encode()).hexdigest()[:16]


def hashes() -> dict[str, str]:
    task = GAME / "tasks/locomanip_marl"
    files = [f for f in (*(GAME / "assets").glob("*.py"), *(GAME / f"lab/{n}.py" for n in LAB), *task.rglob("*.py")) if f.name != "__init__.py" and not any(s in f.stem for s in SKIP)]
    out = {f.relative_to(GAME).as_posix(): digest(f.read_text()) for f in sorted(files)}
    for f in sorted([*(GAME / "assets").glob("*.yaml"), task / "agents/skrl_mappo_cfg.yaml"]):
        out[f.relative_to(GAME).as_posix()] = digest_yaml(f.read_text())
    return out | {"scripts/skrl/train.py": digest((REPO / "scripts/skrl/train.py").read_text())}
