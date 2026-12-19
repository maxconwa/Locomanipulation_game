"""Command-conditioned motion library, preprocessing, and differentiable full-body H1-2 kinematics.

Pure PyTorch / NumPy / SciPy (no Isaac Lab import), so both offline scripts, Isaac Lab tasks,
and the world-model trainer (`wm/`) can import these modules directly.
"""

from .kinematics import (
    ALL_JOINT_NAMES,
    GRASP_OFFSET,
    LEG_TRACKED_BODIES,
    MIRROR_PERM,
    MIRROR_SIGN,
    SOLE_OFFSET,
    TRACKED_BODIES,
    UPPER_TRACKED_BODIES,
    H12Kinematics,
)
from .library import MotionLibrary, ReturnSampler

__all__ = [
    "ALL_JOINT_NAMES",
    "GRASP_OFFSET",
    "H12Kinematics",
    "LEG_TRACKED_BODIES",
    "MIRROR_PERM",
    "MIRROR_SIGN",
    "MotionLibrary",
    "ReturnSampler",
    "SOLE_OFFSET",
    "TRACKED_BODIES",
    "UPPER_TRACKED_BODIES",
]
