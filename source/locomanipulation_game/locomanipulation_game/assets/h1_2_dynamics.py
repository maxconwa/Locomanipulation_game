"""The H1-2's measured per-joint passive dynamics, actuator armatures, bus/filter constants, and DR ranges.

Single source of truth from the 2026-12-16 real-robot SysID (82 bags, mode-1 zero-torque & single-joint
steps/sweeps/chirps; supersedes the invalid 2026-12-15 mode-0 brake coast-downs). Read from CL_Assets'
robots/h1_2/joint_dynamics.yaml when present, else from the copy beside this file.

No Isaac Lab, torch or numpy: the MuJoCo evals and parity tests load this file by path.
"""

from __future__ import annotations

import os
from pathlib import Path

TABLE_SHA256 = "c6b3c248ce482a8234c93a565c55de88caf44f44ddcf68ab6ff72368230de290"  # the copy beside this file

_REPO_ROOT = Path(__file__).resolve().parents[4]
CL_ASSETS_DIR = Path(os.environ.get("CL_ASSETS_DIR", _REPO_ROOT / "third_party" / "CL_Assets"))
CL_ASSETS_TABLE = CL_ASSETS_DIR / "robots" / "h1_2" / "joint_dynamics.yaml"
REPO_TABLE = Path(__file__).with_name("h1_2_joint_dynamics.yaml")


def table_path() -> Path:
    """CL_Assets' table when it has one, else this repo's copy."""
    return CL_ASSETS_TABLE if CL_ASSETS_TABLE.is_file() else REPO_TABLE


def load_raw(path: str | Path | None = None) -> dict:
    """Load the raw YAML dict from path, CL_Assets, or the repo copy."""
    import yaml
    with open(path or table_path()) as handle:
        return yaml.safe_load(handle)


def load_dynamics(path: str | Path | None = None) -> dict[str, dict[str, float]]:
    """joint name -> {'armature': kg*m^2, 'damping': N*m*s/rad, 'frictionloss': N*m}."""
    data = load_raw(path)
    return {
        name: {
            "armature": float(j["armature"]),
            "damping": float(j["damping"]),
            "frictionloss": float(j["frictionloss"]),
        }
        for name, j in data["joints"].items()
    }


def load_armatures(path: str | Path | None = None) -> dict[str, float]:
    """joint name -> armature (kg*m^2) for all 27 body joints."""
    return {name: vals["armature"] for name, vals in load_dynamics(path).items()}


def load_friction(
    path: str | Path | None = None,
    *,
    zero_hip_roll_viscous: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return (coulomb_nm, viscous_nms_rad) per joint for all 27 body joints.

    When zero_hip_roll_viscous is True (for Isaac training where SeriesElasticActuator already
    models gear damping c ~ U(5, 20) N*m*s/rad), hip-roll passive link viscous damping is set to 0.0
    to avoid double-damping the hip roll.
    """
    dyn = load_dynamics(path)
    coulomb = {name: vals["frictionloss"] for name, vals in dyn.items()}
    viscous = {
        name: (0.0 if (zero_hip_roll_viscous and name.endswith("_hip_roll_joint")) else vals["damping"])
        for name, vals in dyn.items()
    }
    return coulomb, viscous


def load_hip_roll_sea(path: str | Path | None = None) -> dict:
    """Return the hip_roll_sea section (nominal_sim, hung_chirp_step_fit, dr_ranges)."""
    return load_raw(path)["hip_roll_sea"]


def load_dr_ranges(path: str | Path | None = None) -> dict:
    """Return the dr_ranges section (frictionloss_nm, damping_nms_rad)."""
    return load_raw(path)["dr_ranges"]


def load_velocity_lowpass_hz(path: str | Path | None = None) -> float:
    """Nominal 2nd-order Butterworth cutoff (Hz) for rt/lowstate dq on hip/knee/torso."""
    return float(load_raw(path)["sensors"]["ls_dq_lowpass_butter2_hz"]["nominal_hz"])


def load_gripper_gravcomp(path: str | Path | None = None) -> int:
    """Gripper gravcomp flag (0: real Magpie grippers are not gravity-compensated)."""
    return int(load_raw(path).get("gripper", {}).get("gravcomp", 0))
