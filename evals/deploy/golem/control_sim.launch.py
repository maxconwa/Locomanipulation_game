"""golem_bringup's lmg_sim.launch.py with golem_control's whole-body node in the place of lmg_deploy's (run.sh, CONTROLLER=golem_control).

lmg_sim includes its policy as one launch file, GAME. That include alone is replaced; the rest of lmg_sim starts as it is, with
its own arguments. Refuses to start when lmg_sim does not include GAME exactly once: then golem_bringup has changed, and
this file must follow it rather than start two controllers, or none."""
import importlib.util
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

GAME = "h12_locomanipulationgame.launch.py"
POLICY = "/home/code/core_ws/src/golem_control/policies/lmg_h12"   # controllers.py: where run.sh mounts the export


def _file(action) -> str:
    """The file an include action names, or '' for another action."""
    if not isinstance(action, IncludeLaunchDescription):
        return ""
    where = action.launch_description_source._LaunchDescriptionSource__location   # as written: substitutions, not yet performed
    return os.path.basename("".join(getattr(part, "text", "") for part in where) if isinstance(where, (list, tuple)) else str(where))


def generate_launch_description():
    path = os.path.join(get_package_share_directory("golem_bringup"), "launch", "h12", "lmg_sim.launch.py")
    spec = importlib.util.spec_from_file_location("lmg_sim_launch", path)
    lmg_sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lmg_sim)
    actions = lmg_sim.generate_launch_description().entities
    game = [i for i, action in enumerate(actions) if _file(action) == GAME]
    if len(game) != 1:
        raise RuntimeError(f"control_sim: {path} includes {GAME} {len(game)} times, not once: update evals/deploy/golem/control_sim.launch.py")
    actions = list(actions)
    actions[game[0]] = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("golem_control"), "launch", "whole_body_control.launch.py")),
        launch_arguments={"robot": "h12", "sim": "true", "use_sim_time": LaunchConfiguration("use_sim_time"),
                          "start_position_verified": LaunchConfiguration("start_position_verified"),
                          # as lmg_sim has them for lmg_deploy: the operator's confirm, and the sim's band let go once engaged
                          "wait_for_confirm": "true", "disable_elastic_band": "true", "calibration_key": "h12_sim",
                          "policy_dir": POLICY}.items())
    return LaunchDescription(actions)
