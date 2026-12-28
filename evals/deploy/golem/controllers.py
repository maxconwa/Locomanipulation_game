"""The whole-body controllers the GOLEM runs can start (run.sh's CONTROLLER, gate.py --controller), and what the drivers call them by.

golem_control: whole_body_control_node, as golem_bringup's lmg_sim starts it since GOLEM #232; on a GOLEM just before that, put in
the old node's place by control_sim.launch.py. lmg_deploy: marl_deploy_node, for a GOLEM whose lmg_sim starts it (46a8ce6d). policy: where run.sh
mounts the export in the ros container. guard: how a line of launch.log about a stop by the arm guard is told; None: it has none."""
import os

SRC = "/home/code/core_ws/src"
CONTROLLERS = {
    "lmg_deploy": {"state": "/marl_deploy_node/state", "confirm": "/marl_deploy_node/confirm_engage",
                   "policy": f"{SRC}/lmg_deploy/policies/h12", "guard": "ARM GUARD: "},
    "golem_control": {"state": "/control/state", "confirm": "/control/confirm_engage",
                      "policy": f"{SRC}/golem_control/policies/lmg_h12", "guard": None},
}


def chosen() -> dict:
    """The names of the controller $CONTROLLER says (default: golem_control)."""
    return CONTROLLERS[os.environ.get("CONTROLLER") or "golem_control"]
