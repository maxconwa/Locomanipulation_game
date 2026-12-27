"""Keep every plan of golem_ompl's arm_planner_server in $GATE_PLANS (a line of JSON each): loaded by Python itself in each
program started with this folder on PYTHONPATH (run.sh, PART=planned). In the server, because who asks it differs: golem_skills
since GOLEM #227, before that lmg_deploy from a process of its own. It changes nothing of what the server does."""
import importlib.abc
import importlib.util
import json
import os
import sys

MODULE = "golem_ompl.planner_server"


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
    """Find MODULE as Python would, and wrap it once it is loaded."""

    def find_spec(self, name, path, target=None):
        if name != MODULE:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            _keep(module)
        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("GATE_PLANS"):
    sys.meta_path.insert(0, _Finder())
