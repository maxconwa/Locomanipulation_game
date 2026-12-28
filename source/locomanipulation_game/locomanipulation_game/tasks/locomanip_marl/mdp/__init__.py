"""MDP terms for the two-agent task, in one `mdp` namespace: Isaac Lab's built-ins, the locomotion ones from
isaaclab_tasks, the legs' gait terms (legs_rewards.py), then the task's own."""

from isaaclab.envs.mdp import *  # noqa: F401, F403
try:
    from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403
except ModuleNotFoundError:  # Isaac Lab 3.x
    from isaaclab_tasks.core.velocity.mdp import *  # noqa: F401, F403

from .legs_rewards import *  # noqa: F401, F403
from .actions import *  # noqa: F401, F403
from .commands import *  # noqa: F401, F403
from .curriculums import *  # noqa: F401, F403
from .dynamics import *  # noqa: F401, F403
from .joint_friction import *  # noqa: F401, F403
from .imu import *  # noqa: F401, F403
from .observations import *  # noqa: F401, F403
from .payload import *  # noqa: F401, F403
from .prepose import *  # noqa: F401, F403
from .rewards import *  # noqa: F401, F403
from .terminations import *  # noqa: F401, F403
from .skill_goals import *  # noqa: F401, F403
