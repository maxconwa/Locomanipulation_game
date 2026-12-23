"""Hashes of the Isaac task's code that this package mirrors, so that a change on main shows without Isaac Lab.
Comments, docstrings and formatting don't count: the hash is of the syntax tree."""
import ast
import hashlib

from .shared import GAME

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
    return hashlib.sha256(ast.dump(_strip(ast.parse(text))).encode()).hexdigest()[:16]


def hashes() -> dict[str, str]:
    files = [*(GAME / "assets").glob("*.py"), *(GAME / "tasks/locomanip_marl").rglob("*.py")]
    return {f.relative_to(GAME).as_posix(): digest(f.read_text()) for f in sorted(files)
            if f.name != "__init__.py" and not any(s in f.stem for s in SKIP)}
