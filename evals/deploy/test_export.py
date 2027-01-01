"""What the gate exports: GOLEM can run it, a velocity policy's file has no waypoint in it, and a pose policy's says what it is.

    python -m evals.deploy.test_export --golem <GOLEM checkout> --velocity <checkpoint> [--pose <checkpoint>]

CPU. Loads GOLEM's controller (pinocchio, pink), so Isaac Lab's python."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import yaml

from evals.deploy import gate as G
from evals.deploy import parity_controllers as PC
from evals.deploy.export_cfg import DEFAULT_ASSETS, WAYPOINT_KEYS, WAYPOINT_TERMS, load_deploy_cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golem", default=os.path.expanduser("~/GOLEM"))
    ap.add_argument("--velocity", required=True)
    ap.add_argument("--pose")
    a = ap.parse_args()
    bad = []
    for kind, checkpoint in (("velocity", a.velocity), ("pose", a.pose)):
        if checkpoint is None:
            continue
        with tempfile.TemporaryDirectory() as t:
            out = Path(t, "lmg_h12")
            told = G.staged(checkpoint, out, Path(a.golem) / G.DEPLOYED, "as_deployed")
            export, cfg = yaml.safe_load((out / "export.yaml").read_text()), load_deploy_cfg(str(out))
            slots = {agent: cfg[f"{agent}_obs_terms"][2] for agent in ("legs", "arms")}
            sizes = {agent: sum(n.values()) for agent, n in PC.term_sizes(cfg).items()}
            want = WAYPOINT_TERMS if kind == "pose" else dict.fromkeys(WAYPOINT_TERMS, "velocity_commands")
            if slots != want:
                bad.append(f"{kind}: the third terms are {slots}")
            if set(export.get("waypoint", {})) != (set(WAYPOINT_KEYS) if kind == "pose" else set()):
                bad.append(f"{kind}: waypoint is {export.get('waypoint')}")
            if sizes != {agent: cfg[agent]["num_obs"] for agent in sizes}:
                bad.append(f"{kind}: the terms make {sizes} values")
            ctrl = PC.GolemControl(Path(a.golem) / "core_ws/src/golem_control", cfg, out, DEFAULT_ASSETS / "ros_assets/h1_2_magpie.urdf",
                                   {"roll_deg": 0.3, "pitch_deg": -2.4, "yaw_deg": 0.5, "rotate_gyro": False})
            takes_poses = hasattr(ctrl.W.WholeBodyController, "set_waypoint")
            if bool(ctrl.refused) != (kind == "pose" and not takes_poses):
                bad.append(f"{kind}: GOLEM's controller says {ctrl.refused}")
            print(f"{kind}: {told}; GOLEM's controller: {ctrl.refused or 'takes it'}; waypoint {export.get('waypoint')}")
    print("\n".join(["FAIL", *bad]) if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
