"""The gravity lead of an export with imu.orientation calibrated_lead: evals' own (evals/mujoco/common.py lead_gravity, in the stress
simulator and on parity's training side) against GOLEM's (golem_control/sensors/imu.py lead_gravity).

    python -m evals.deploy.test_gravity_lead --golem <GOLEM checkout> --export <export with the lead> --plain <export without>

1. the two formulas on the same random inputs; 2. what the stress simulator gives the policy while the robot moves, against GOLEM's
formula on the simulator's own gravity and unfiltered gyro; 3. an export without the lead gets the simulator's gravity unchanged.
Needs mujoco, torch, numpy, scipy, pyyaml (the evals' python); exits 1 on a difference."""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evals.deploy import stress_mujoco as S  # noqa: E402
from evals.deploy.export_cfg import gravity_lead_s, lead_gravity, load_deploy_cfg  # noqa: E402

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


def moving(export: str, steps: int):
    """A StressMujoco under export's policy, asked to walk: yields it after each policy step."""
    import torch
    torch.set_num_threads(1)
    actors = {a: S.Recurrent(torch.jit.load(os.path.join(export, f"{a}.pt"), map_location="cpu").eval()) for a in ("legs", "arms")}
    rng = np.random.default_rng(0)
    sim = S.StressMujoco(actors, dict(S.NOMINAL, **S.CONDITIONS["hw"]), load_deploy_cfg(export), "robocasa", rng)
    sim.reset(rng)
    obs, sim.vel_cmd = sim.observations(), np.array([0.3, 0.0, 0.2])
    with torch.no_grad():
        for _ in range(steps):
            yield sim
            obs = sim.step(obs)


def policy_gravity(sim) -> tuple[np.ndarray, np.ndarray]:
    """imu()'s gravity as it is, and with the lead off, from the same draws of noise."""
    state = sim.rng.bit_generator.state
    with_lead = sim.imu()[1]
    sim.rng.bit_generator.state = state
    lead, sim.gravity_lead_s = sim.gravity_lead_s, 0.0
    plain = sim.imu()[1]
    sim.rng.bit_generator.state, sim.gravity_lead_s = state, lead
    return with_lead, plain


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golem", default=os.path.expanduser("~/GOLEM"))
    ap.add_argument("--export", required=True)
    ap.add_argument("--plain", required=True)
    a = ap.parse_args()
    theirs, rng = golem_lead(a.golem), np.random.default_rng(0)
    g = rng.standard_normal((2000, 3))
    g, gyro, leads = g / np.linalg.norm(g, axis=1, keepdims=True), 3.0 * rng.standard_normal((2000, 3)), rng.uniform(0.001, 0.05, 2000)
    formula = max(np.abs(lead_gravity(x, w, s) - theirs(x, w, s)).max() for x, w, s in zip(g, gyro, leads))
    stacked = np.abs(lead_gravity(g, gyro, 0.03) - np.stack([theirs(x, w, 0.03) for x, w in zip(g, gyro)])).max()
    lead = gravity_lead_s(load_deploy_cfg(a.export)["imu"])
    in_sim, moved, filtered = 0.0, 0.0, 0.0
    for sim in moving(a.export, 150):
        got, plain = policy_gravity(sim)
        in_sim = max(in_sim, np.abs(got - theirs(plain, sim.reported_gyro, lead)).max())
        moved, filtered = max(moved, np.abs(got - plain).max()), max(filtered, np.abs(sim.reported_gyro - sim._gyro).max())
    same = max(np.abs(np.subtract(*policy_gravity(sim))).max() for sim in moving(a.plain, 30))
    print(f"formulas: {formula:.1e}, stacked {stacked:.1e}; stress simulator, {1000 * lead:g} ms: {in_sim:.1e} (the lead moves gravity by up to"
          f" {moved:.3f}; the unfiltered gyro is up to {filtered:.2f} rad/s off the filtered); without a lead: {same:.1e}")
    ok = max(formula, stacked, in_sim) <= TOLERANCE and same == 0.0 and moved > 1e-3 and filtered > 1e-3 and lead > 0.0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
