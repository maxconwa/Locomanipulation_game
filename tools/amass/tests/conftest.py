"""Put tools/amass and this directory on sys.path and share the H1-2 model and stand-in clips."""

import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import h12kin  # noqa: E402
import pkl_to_clip  # noqa: E402
import standins  # noqa: E402


@pytest.fixture(scope="session")
def h12():
    """Return the H1-2 model, loaded once."""
    return h12kin.H12()


@pytest.fixture(scope="session")
def walk_motion(h12):
    """Return the synthetic 10-s walk as a GMR pkl dict (30 fps, GMR's grounding)."""
    return standins.gmr_motion(*standins.gait(h12), h12)


@pytest.fixture(scope="session")
def walk_clip(h12, walk_motion):
    """Return the synthetic walk as a re-grounded kinematic clip."""
    return pkl_to_clip.pkl_to_clip(walk_motion, h12)[0]
