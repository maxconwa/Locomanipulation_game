"""The H1-2's joint position limits: GolemSysID's measured stops, and the safety rule on them, identical in training
and deployment (Max, 2026-12-15):

    e-stop       1 deg inside each measured stop, 1 deg + 0.02 rad on the ankles (pitch and roll)
    target clip  2 deg inside, 2 deg + 0.02 rad on the ankles: always 1 deg inside the e-stop

Positions only; velocity and effort limits are unchanged (the URDF's). The stops are read from CL_Assets'
robots/h1_2/joint_limits.yaml (GOLEM's single source; `stop` keys) when it is there, else from the copy beside this file. Isaac keeps the USD and
overrides its joint limits at load (LocoManipMarlEnv); golem_safety.py's mirror, the MuJoCo evals and the export read
the same table through this module.

No Isaac Lab, torch or numpy: the MuJoCo evals and the export load this file by path.
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

DEG = math.pi / 180.0
ANKLE_PATTERN = r".*_ankle_(pitch|roll)_joint"
ANKLE_EXTRA = 0.02  # rad: the ankles' e-stop and clip sit this much further in (GOLEM's rule)
ESTOP_INSET_DEG, CLIP_INSET_DEG = 1.0, 2.0
# the arms' targets stay at least this far inside the stop (training's arm margin before the measured limits: 0.101,
# wider than the 2 deg clip; the alignment session's rollout keeps it)
ARM_PATTERN = r".*_(shoulder_(pitch|roll|yaw)|elbow|wrist_(roll|pitch|yaw))_joint"
ARM_TARGET_MIN_INSET = 0.101
TABLE_SHA256 = "38998d95ae2f4710e5cfa74026dd56ff8533d60f33ab90585c1544f84d50cb70"  # the copy beside this file

_REPO_ROOT = Path(__file__).resolve().parents[4]
CL_ASSETS_DIR = Path(os.environ.get("CL_ASSETS_DIR", _REPO_ROOT / "third_party" / "CL_Assets"))
CL_ASSETS_TABLE = CL_ASSETS_DIR / "robots" / "h1_2" / "joint_limits.yaml"
REPO_TABLE = Path(__file__).with_name("h1_2_joint_limits.yaml")


def table_path() -> Path:
    """CL_Assets' table when it has one, else this repo's copy."""
    return CL_ASSETS_TABLE if CL_ASSETS_TABLE.is_file() else REPO_TABLE


def load_stops(path: str | Path | None = None) -> dict[str, tuple[float, float]]:
    """joint name -> (low, high) rad, the measured stops."""
    import yaml
    data = yaml.safe_load(open(path or table_path()))
    return parse_stops(data)


def parse_stops(data) -> dict[str, tuple[float, float]]:
    """The stops from the table's YAML: joints.<name>.lower / upper.measured_stop (this repo's copy) or .stop (CL_Assets'), in the robot's reported frame (the
    right ankle pitch's encoder residual included, per side: no symmetrising)."""
    def stop(side):
        return float(side["measured_stop"] if "measured_stop" in side else side["stop"])
    return {name: (stop(j["lower"]), stop(j["upper"])) for name, j in data["joints"].items()}


def table_rule_values(data) -> dict[str, dict[str, tuple[float, float]]]:
    """The table's own e-stop and target clip per joint (target_clip_recommended where it gives one: the ankles), for
    checking this module's rule against it."""
    pick = lambda side, key: side.get("target_clip_recommended", side[key]) if key == "target_clip" else side[key]  # noqa: E731
    return {key: {name: (float(pick(j["lower"], key)), float(pick(j["upper"], key))) for name, j in data["joints"].items()}
            for key in ("estop", "target_clip")}


def estop_inset(joint: str) -> float:
    """rad: how far inside the stop the position e-stop sits."""
    return ESTOP_INSET_DEG * DEG + (ANKLE_EXTRA if re.fullmatch(ANKLE_PATTERN, joint) else 0.0)


def clip_inset(joint: str) -> float:
    """rad: how far inside the stop every joint target is clipped (1 deg inside the e-stop)."""
    return CLIP_INSET_DEG * DEG + (ANKLE_EXTRA if re.fullmatch(ANKLE_PATTERN, joint) else 0.0)


def estop_range(stops: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    return {j: (lo + estop_inset(j), hi - estop_inset(j)) for j, (lo, hi) in stops.items()}


def clip_range(stops: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    return {j: (lo + clip_inset(j), hi - clip_inset(j)) for j, (lo, hi) in stops.items()}


def target_inset(joint: str) -> float:
    """rad: how far inside the stop training (and the deploy) clip the joint's targets: the clip, or for an arm joint
    ARM_TARGET_MIN_INSET where that is wider."""
    inset = clip_inset(joint)
    return max(inset, ARM_TARGET_MIN_INSET) if re.fullmatch(ARM_PATTERN, joint) else inset


def target_envelope(stops: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """joint -> (low, high): where every joint target is clipped, in training (the action terms' joint_limits) and in
    the deploy (export.yaml target_limits)."""
    return {j: (lo + target_inset(j), hi - target_inset(j)) for j, (lo, hi) in stops.items()}
