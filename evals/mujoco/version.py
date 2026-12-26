"""The one MuJoCo version the evals run with. Importing this with another one installed stops the program: the version is part of
the test. Before 3.13.0 each foot of the robot stood on 2 or 3 contact points, from then on on 4, and the same policy swayed by
11 mm with 3.8.0 and by 3 mm with 3.17.0 (25 Dec 2026): a verdict changed and no result said why.

LMG_MUJOCO=<version> runs with that one instead, for a comparison between versions; the results name the version either way.
"""

import os

import mujoco

WANTED = "3.17.0"  # GOLEM's stacking simulator's (docker/RobocasaDockerfile); a change there belongs here too
MUJOCO = mujoco.__version__

if MUJOCO != os.environ.get("LMG_MUJOCO", WANTED):
    raise ImportError(f"MuJoCo {MUJOCO} ({os.path.dirname(mujoco.__file__)}), but the evals run with {os.environ.get('LMG_MUJOCO', WANTED)}: "
                      "use the python README.md sets up for them, or LMG_MUJOCO=<version> to compare versions")
