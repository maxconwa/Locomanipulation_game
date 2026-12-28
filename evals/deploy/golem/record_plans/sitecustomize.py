"""Record from inside GOLEM's own programs: loaded by Python itself in each program started with this folder on PYTHONPATH (run.sh).

$GATE_TICKS: the whole-body controller's control ticks that ran a policy step, one row each of an npy (float64): the wall time
at its start (s), how long it took (s), and what went on (TICK_STATES). Written into a mapped file: no call in the tick.

$GATE_PLANS: every plan of golem_ompl's arm_planner_server (a line of JSON each). In the server, because who asks it differs: golem_skills
since GOLEM #227, before that lmg_deploy from a process of its own. It changes nothing of what the server does."""
import importlib.abc
import importlib.util
import json
import os
import sys
import time

TICK_STATES = ("fresh", "goal held", "goal searched", "walking")   # no arm goal yet since the engage; ...; a velocity command, whatever the arms do
TICK_ROWS = 600_000   # 100 min at 100 Hz
# module: (node class, its tick, its controller, the controller's step count, its velocity command)
NODES = {"golem_control.ros.whole_body_node": ("WholeBodyControlNode", "_on_tick", "_ctrl", "_step_count", "_cmd_raw"),
         "lmg_deploy.marl_deploy_node": ("MarlDeployNode", "_tick", "controller", "steps", "cmd_vel")}


# the split stack's steps, for $GATE_TICKS too, as <it>.<name>: module: [(class, method, name)]. Rows: start (s, wall), time (s), 0
STEPS = {"golem_control.controllers.lower_policy": [("PolicyRunner", "step", "legs")],
         "golem_control.controllers.upper_ik": [("UpperController", "control_step_reduced", "arms"), ("UpperController", "steady_state_step", "arms_hold")]}


def _time_steps(module):
    """Wrap the split stack's steps in module."""
    import numpy as np
    for owner, method, name in STEPS[module.__name__]:
        def wrap(run, path, state=None):
            state = {"n": 0, "rows": None}

            def timed(self, *args, **kwargs):
                if state["rows"] is None:   # made at the first step: the whole-body node loads some of these modules too
                    state["rows"] = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(TICK_ROWS, 3))
                wall, start = time.time(), time.perf_counter()
                try:
                    return run(self, *args, **kwargs)
                finally:
                    if state["n"] < TICK_ROWS:
                        state["rows"][state["n"]] = wall, time.perf_counter() - start, 0
                        state["n"] += 1
            return timed
        owner = getattr(module, owner)
        setattr(owner, method, wrap(getattr(owner, method), os.environ["GATE_TICKS"].removesuffix(".npy") + f".{name}.npy"))


def _time_ticks(module):
    """Wrap the node's tick in module. numpy is loaded by now, with the thread settings the node gave it."""
    import numpy as np
    node, tick, controller, steps, command = NODES[module.__name__]
    node = getattr(module, node)
    run = getattr(node, tick)
    rows = np.lib.format.open_memmap(os.environ["GATE_TICKS"], mode="w+", dtype=np.float64, shape=(TICK_ROWS, 3))
    count = [0]

    def timed(self):
        c = getattr(self, controller)
        before, wall, start = getattr(c, steps), time.time(), time.perf_counter()
        try:
            return run(self)
        finally:
            took = time.perf_counter() - start
            if getattr(c, steps) != before and count[0] < TICK_ROWS:
                walking = any(v != 0.0 for v in getattr(c, command))
                rows[count[0]] = wall, took, 3 if walking else 2 if getattr(c, "searching", False) else int(c.goal_arm.any())
                count[0] += 1
    setattr(node, tick, timed)


def _keep(server):
    """Wrap server.PlannerServer's service callback."""
    plan = server.PlannerServer.plan_callback

    def kept(self, request, response):
        asked = self.get_clock().now().nanoseconds * 1e-9
        response = plan(self, request, response)
        with open(os.environ["GATE_PLANS"], "a") as out:
            out.write(json.dumps({
                "asked": asked, "answered": self.get_clock().now().nanoseconds * 1e-9, "outcome": int(response.outcome),
                "planned": int(response.outcome) == type(response).PLANNED, "message": str(response.message),
                "measured": dict(zip(request.measured.name, map(float, request.measured.position))),
                "names": list(response.trajectory.joint_names),
                "path": [[float(v) for v in p.positions] for p in response.trajectory.points]}) + "\n")
        return response
    server.PlannerServer.plan_callback = kept


class _Finder(importlib.abc.MetaPathFinder):
    """Find one module as Python would, and wrap it once it is loaded."""

    def __init__(self, module, wrap):
        self.module, self.wrap = module, wrap

    def find_spec(self, name, path, target=None):
        if name != self.module:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            self.wrap(module)
        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("GATE_PLANS"):
    sys.meta_path.insert(0, _Finder("golem_ompl.planner_server", _keep))
if os.environ.get("GATE_TICKS"):
    for name in NODES:
        sys.meta_path.insert(0, _Finder(name, _time_ticks))
    for name in STEPS:
        sys.meta_path.insert(0, _Finder(name, _time_steps))
