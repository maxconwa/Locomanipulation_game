"""The whole-body controllers the GOLEM runs can start (run.sh's CONTROLLER, gate.py --controller), and what the drivers call them by.

golem_control: whole_body_control_node, as golem_bringup's lmg_sim starts it since GOLEM #232; on a GOLEM just before that, put in
the old node's place by control_sim.launch.py. lmg_deploy: marl_deploy_node, for a GOLEM whose lmg_sim starts it (46a8ce6d). policy: where run.sh
mounts the export in the ros container. guard: how a line of launch.log about a stop by the arm guard is told; None: it has none (golem_control until its guard came
back; guard_of() reads what run.sh found in the GOLEM it ran)."""
import os
import re
from pathlib import Path

SRC = "/home/code/core_ws/src"
CONTROLLERS = {
    "lmg_deploy": {"state": "/marl_deploy_node/state", "confirm": "/marl_deploy_node/confirm_engage",
                   "policy": f"{SRC}/lmg_deploy/policies/h12", "guard": "ARM GUARD: "},
    "golem_control": {"state": "/control/state", "confirm": "/control/confirm_engage",
                      "policy": f"{SRC}/golem_control/policies/lmg_h12", "guard": None},
    # not an LMG policy: GOLEM's leg policy (almi) with its arm IK, golem_bringup's h12_sim, driven through the same moves and goals for
    # a comparison. Not in the gate (gate.py does not offer it). policy: the export whose command ranges the program takes
    "split": {"state": "/control/state", "confirm": "/control/confirm_engage", "policy": "/out/policy", "guard": None},
}
# what these tests ask of an LMG policy that says nothing about the split stack: left out there, by name
LEFT_OUT = {"split": [
    "parity and stress: they are about the whole-body policy and its controller",
    "the tick mark (10 ms): the legs' policy runs at 50 Hz and the arms' IK at 30 Hz; their own rates are reported instead",
    "stops by the arm guard, and the unsafe goals it must stop: this stack has no arm guard; its IK keeps clear with a collision barrier. How "
    "those goals end is reported",
    "the moves' marks (direction 0.85, turn sense 0.95) were set for LMG policies: shown, no verdict"]}


GUARD = "ARM GUARD: "


def guard_of(out_dir) -> str | None:
    """How launch.log tells the arm guard's stops in out_dir's run (lmg_evals.yaml's arm_guard); None: that controller had none."""
    about = Path(out_dir, "lmg_evals.yaml")
    said = re.search(r"^arm_guard: (yes|no)$", about.read_text(), re.M) if about.is_file() else None
    return chosen()["guard"] if said is None else GUARD if said.group(1) == "yes" else None


def left_out() -> list:
    """What the scoring leaves out for the controller $CONTROLLER says, by name."""
    return LEFT_OUT.get(os.environ.get("CONTROLLER"), [])


def chosen() -> dict:
    """The names of the controller $CONTROLLER says (default: golem_control)."""
    return CONTROLLERS[os.environ.get("CONTROLLER") or "golem_control"]
