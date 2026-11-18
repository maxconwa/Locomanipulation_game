"""Stand-ins for retarget_amass.retarget_file that succeed, raise, hang or kill their worker, by motion name.

Module-level functions, so the spawned pool workers can unpickle them by reference.
"""

import os
import pathlib
import signal
import time

import numpy as np


def by_name(src, robot, body_models):
    """Return a small GMR-like motion, or misbehave when the file name says so.

    `raise` in the name raises ValueError, `hang` sleeps for an hour, `killme` kills
    its own worker with SIGKILL (as the kernel's out-of-memory killer would).
    """
    name = pathlib.Path(src).name
    if "raise" in name:
        raise ValueError("bad motion")
    if "hang" in name:
        time.sleep(3600)
    if "killme" in name:
        os.kill(os.getpid(), signal.SIGKILL)
    n = 10
    return {
        "fps": 30.0,
        "root_pos": np.zeros((n, 3)),
        "root_rot": np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)),
        "dof_pos": np.zeros((n, 27)),
        "local_body_pos": np.zeros((n, 28, 3)),
        "link_body_list": [],
    }
