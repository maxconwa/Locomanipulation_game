"""Where evals write: logs/evals/<run>/<backend>/<body>/<kind>_<step>[<suffix>].{json,md,...}.

backend: isaac | mujoco | deploy; body: legs | arms. A file whose json exists is not scored again (get_scorecard's
cache); --force rescores.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVALS_ROOT = Path(os.environ.get("LMG_EVALS_DIR", str(REPO / "logs" / "evals")))
# GOLEM's recorded skill goals (skill_goals.npz) and Blank-task arm script (blank_script/): git-ignored inputs of the
# skills, stand-drift and golem-cell evals; copies of FatMan's logs/notes/align_tmp_2026-12/ (not under /tmp)
ALIGN_DIR = REPO / "logs" / "notes" / "align_tmp_2026-12"
SKILL_GOALS = str(ALIGN_DIR / "skill_goals.npz")
BLANK_SCRIPT = str(ALIGN_DIR / "blank_script")


def need(path: str | Path, what: str) -> str:
    """path, or exit naming what is missing and where it comes from."""
    if not Path(path).exists():
        raise SystemExit(f"[evals] {what} not found: {path} (copy FatMan's ~/Locomanipulation_game/logs/notes/"
                         f"align_tmp_2026-12/ to {ALIGN_DIR}, or pass the path)")
    return str(path)


def eval_dir(run_name: str, backend: str, body: str) -> Path:
    return EVALS_ROOT / run_name / backend / body


def base(run_name: str, backend: str, body: str, kind: str, step: int | None, suffix: str = "") -> Path:
    """The path without extension, e.g. logs/evals/<run>/isaac/legs/scorecard_200160."""
    return eval_dir(run_name, backend, body) / f"{kind}{'' if step is None else f'_{step}'}{suffix}"


def cached(path_base: Path) -> bool:
    """Whether the result is there already; says so when it was taken with another MuJoCo than evals/mujoco/version.py's."""
    path = Path(str(path_base) + ".json")
    if not path.is_file():
        return False
    c = json.loads(path.read_text()).get("conditions") or {}
    if c.get("backend") == "mujoco":
        from evals.mujoco.version import MUJOCO
        if c.get("mujoco") != MUJOCO:
            print(f"[evals] taken with MuJoCo {c.get('mujoco', '(version not recorded)')}, not {MUJOCO}; --force scores it again: {path}")
    return True
