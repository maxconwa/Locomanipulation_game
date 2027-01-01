"""The gravity lead of an export with imu.orientation calibrated_lead: the one parity puts on training's side (export_cfg.lead_gravity)
against GOLEM's (golem_control/sensors/imu.py lead_gravity), on the same random inputs.

    python -m evals.deploy.test_gravity_lead --golem <GOLEM checkout>

CPU, numpy only beside GOLEM's own imports; exits 1 on a difference."""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evals.deploy.export_cfg import lead_gravity  # noqa: E402

TOLERANCE = 1e-12


def golem_lead(golem: str):
    """GOLEM's lead_gravity, from its own file."""
    pkg = Path(golem) / "core_ws/src/golem_control"
    sys.path.insert(0, str(pkg))
    spec = importlib.util.spec_from_file_location("golem_imu", pkg / "golem_control/sensors/imu.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module   # its dataclasses look themselves up
    spec.loader.exec_module(module)
    return module.lead_gravity


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golem", default=os.path.expanduser("~/GOLEM"))
    a = ap.parse_args()
    theirs, rng = golem_lead(a.golem), np.random.default_rng(0)
    g = rng.standard_normal((2000, 3))
    g, gyro, leads = g / np.linalg.norm(g, axis=1, keepdims=True), 3.0 * rng.standard_normal((2000, 3)), rng.uniform(0.001, 0.05, 2000)
    formula = max(np.abs(lead_gravity(x, w, s) - theirs(x, w, s)).max() for x, w, s in zip(g, gyro, leads))
    stacked = np.abs(lead_gravity(g, gyro, 0.03) - np.stack([theirs(x, w, 0.03) for x, w in zip(g, gyro)])).max()
    print(f"formulas: {formula:.1e}, stacked {stacked:.1e}")
    ok = max(formula, stacked) <= TOLERANCE
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
