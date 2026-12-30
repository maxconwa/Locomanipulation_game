"""Is parity's comparison (parity_controllers.py) able to find a wrong controller? Without Isaac: lmg_deploy's controller, which parity
holds to within 2e-5 of training, stands in for the env.

    python -m evals.deploy.test_control_parity --golem <GOLEM checkout> --export <export> [--controller golem_control]

Without --controller: the reference against itself must agree, and against itself with one fault at a time (quaternions as wxyz, no
velocity limit, a gait clock one step ahead, joint speeds filtered twice, gravity's sign, an integral 10 % too weak) must not, by the terms the fault is in.
With --controller: that controller against the reference; prints every term, exits 1 when one is over the tolerance.
Needs numpy, torch, pinocchio (golem_control: pink), e.g. env_isaaclab's python."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evals.deploy import parity_controllers as PC  # noqa: E402
from evals.deploy.export_cfg import load_deploy_cfg  # noqa: E402

TOLERANCE = 2.0e-3   # gate.yaml's parity.tolerance
CALIBRATION = {"roll_deg": 0.3, "pitch_deg": -2.4, "yaw_deg": 0.5, "rotate_gyro": False}
STEPS = 400


def drive(cfg: dict, controller, rng):
    """STEPS steps of made-up but smooth inputs: (State, Sync, the legs' action, the arms' action) each."""
    n, dt = len(cfg["joint_names"]), float(cfg["control_dt"])
    default = np.asarray(cfg["default_joint_pos"], dtype=np.float64)
    upper = n - int(cfg["arms"]["num_actions"])
    keep = np.exp(-dt / float(cfg["command_filter_tau"])) if cfg.get("command_filter_tau") else 0.0
    wave = [(rng.uniform(0.3, 4.0, k), rng.uniform(0, 6.28, k)) for k in (n, 3, n - upper)]
    move = lambda i, t: np.sin(2 * np.pi * wave[i][0] * t + wave[i][1])  # noqa: E731
    filtered = np.zeros(3)
    for k in range(STEPS):
        t = k * dt
        cmd = np.zeros(3) if k < 60 else np.array([0.4, -0.2, 0.5]) * (1 if k < 250 else -1)
        filtered = keep * filtered + (1 - keep) * cmd
        tilt = 0.05 * move(1, t)
        quat = np.array([1.0, tilt[0] / 2, tilt[1] / 2, tilt[2] / 2])
        q = default + 0.1 * move(0, t)
        dq = 0.1 * 2 * np.pi * wave[0][0] * np.cos(2 * np.pi * wave[0][0] * t + wave[0][1])
        ik_q = default[upper:] + 0.08 * move(2, t)
        arrived = k % 100 >= 50   # half the time at the goal: the integral runs
        seed = ik_q + (0.002 if arrived else 0.1) * np.cos(np.arange(n - upper))
        command = controller.wrist_poses(np.concatenate([default[:upper], seed]))
        yield (PC.State(q, dq, quat / np.linalg.norm(quat), 0.3 * move(1, 2 * t)),
               PC.Sync(arm_mode=k >= 100, believed=command, seed_q=seed, seed_error=0.001 if arrived else 0.05, cmd=cmd,
                       cmd_filtered=filtered.copy(), steps=k, reward_share={"legs": 0.5, "arms": 0.5},
                       legs_last=0.3 * move(0, t)[:upper], arms_last=0.2 * move(2, t), residual=0.2 * move(2, t), ik_q=ik_q,
                       traj_v=0.1 * move(2, 2 * t), integral=0.02 * move(2, t / 2), frozen=False, settled_steps=0),
               0.5 * move(0, 3 * t)[:upper], 0.5 * move(2, 3 * t))


def differences(cfg: dict, reference, other) -> dict:
    """{term: the largest difference} over drive()'s steps, and each controller's velocity-limit error."""
    sizes, worst = PC.term_sizes(cfg), {}
    default = np.asarray(cfg["default_joint_pos"], dtype=np.float64)

    def note(name, a, b):
        worst[name] = max(worst.get(name, 0.0), float(np.abs(np.asarray(a) - np.asarray(b)).max()))
    note("rest_pose", reference.rest_pose, other.rest_pose)
    note("kin/rest_pose", reference.wrist_poses(default), other.wrist_poses(default))
    worst["rule/velocity_limits"] = PC.command_limit_error(other, cfg)
    drift = 0.0
    for k, (state, sync, legs, arms) in enumerate(drive(cfg, reference, np.random.default_rng(0))):
        if k == 0:
            reference.reset(state), other.reset(state)
        (obs_a, legs_a, arms_a, int_a), (obs_b, legs_b, arms_b, int_b) = (c.compute(state, sync, legs, arms) for c in (reference, other))
        for agent in ("legs", "arms"):
            i = 0
            for term, size in sizes[agent].items():
                note(f"{agent}/{term}", obs_a[agent][i:i + size], obs_b[agent][i:i + size])
                i += size
        note("target/legs", legs_a, legs_b), note("target/arms", arms_a, arms_b)
        drift = drift + int_b - int_a
        note("target/arms_integral_sum", drift, 0.0)
    # an engage as on the robot: the arms and legs hang a little off the pose they are held at, and nothing is written in after it
    steps = list(drive(cfg, reference, np.random.default_rng(1)))[:200]
    start = PC.dataclasses.replace(steps[0][0], q=default + 0.04, dq=np.zeros(len(default)))
    reference.engage(start, default), other.engage(start, default)
    for k, (state, sync, legs, arms) in enumerate(steps):
        state = start if k == 0 else PC.dataclasses.replace(state, q=default + 0.04 + 0.1 * (state.q - default))
        (obs_a, legs_a, arms_a), (obs_b, legs_b, arms_b) = (c.free(state, sync.cmd, legs, arms) for c in (reference, other))
        for agent in ("legs", "arms"):
            i = 0
            for term, size in sizes[agent].items():
                note(f"engage/{agent}/{term}", obs_a[agent][i:i + size], obs_b[agent][i:i + size])
                i += size
        note("engage/target/legs", legs_a, legs_b), note("engage/target/arms", arms_a, arms_b)
        if k == 0:
            note("engage/first target/legs", legs_a, legs_b), note("engage/first target/arms", arms_a, arms_b)
    return worst


def faulty(kind: str):
    """LmgDeploy with one fault."""
    class Faulty(PC.LmgDeploy):
        clock, dq = 0, None

        def settled_command(self, cmd):
            return np.asarray(cmd) if kind == "no_velocity_limit" else super().settled_command(cmd)

        def compute(self, state, s, legs, arms):
            if kind == "gait_ahead":
                s = PC.dataclasses.replace(s, steps=s.steps + 1)
            if kind == "filtered_twice":
                self.dq = state.dq if self.dq is None else self.dq + 0.7 * (state.dq - self.dq)
                state = PC.dataclasses.replace(state, dq=self.dq)
            if kind == "gravity_sign":
                offset = self.ctrl._gravity_offset
                self.ctrl._gravity_offset = lambda *a: -offset(*a)
            obs, a, b, integral = super().compute(state, s, legs, arms)
            if kind == "weak_integral":   # too small to see in one step
                integral = s.integral + 0.9 * (integral - s.integral)
            if kind == "gravity_sign":
                del self.ctrl._gravity_offset
            if kind == "wxyz":
                sizes = PC.term_sizes(self.cfg)
                for agent in obs:
                    i = 0
                    for term, size in sizes[agent].items():
                        if size == 14:
                            for arm in (0, 7):
                                v = obs[agent][i + arm + 3:i + arm + 7]
                                obs[agent][i + arm + 3:i + arm + 7] = np.roll(v, 1).copy()
                        i += size
            return obs, a, b, integral
    return Faulty


FAULTS = {"wxyz": {"legs/ee_targets", "arms/ee_targets", "arms/wrist_poses"}, "no_velocity_limit": {"rule/velocity_limits"},
          "gait_ahead": {"legs/gait_phase", "legs/gait_phase_cos"}, "filtered_twice": {"legs/joint_vel", "arms/joint_vel", "target/arms"},
          "gravity_sign": {"target/arms"}, "weak_integral": {"target/arms_integral_sum"}}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golem", default=str(Path.home() / "GOLEM"))
    ap.add_argument("--export", required=True)
    ap.add_argument("--urdf", default=str(Path.home() / "GOLEM/CL_Assets/ros_assets/h1_2_magpie.urdf"))
    ap.add_argument("--controller", choices=sorted(PC.CONTROLLERS))
    a = ap.parse_args()
    cfg, src = load_deploy_cfg(a.export), Path(a.golem, "core_ws/src")
    build = lambda cls: cls(src / (cls.name), cfg, a.export, a.urdf, CALIBRATION)  # noqa: E731
    reference = build(PC.LmgDeploy)
    assert not reference.refused, reference.refused
    if a.controller:
        other = build(PC.CONTROLLERS[a.controller])
        if other.refused:
            sys.exit(f"[FAIL] {a.controller} refused the export: {other.refused}")
        worst = differences(cfg, reference, other)
        over = {k: float(f"{v:.3g}") for k, v in worst.items() if v > TOLERANCE}
        print(json.dumps({k: float(f"{v:.3g}") for k, v in worst.items()}, indent=1))
        print(f"[{'FAIL' if over else 'PASS'}] {a.controller} against lmg_deploy; over {TOLERANCE:g}: {over or 'none'}")
        print(f"not checked: {', '.join(other.not_checked) or 'nothing left out'}")
        sys.exit(1 if over else 0)
    same = differences(cfg, reference, build(PC.LmgDeploy))
    assert same.pop("rule/velocity_limits") < 1e-4 and max(same.values()) < 1e-9, same   # the low-pass has not quite settled
    print("[PASS] the reference agrees with itself")
    for kind, terms in FAULTS.items():
        worst = differences(cfg, reference, build(faulty(kind)))
        assert {k for k, v in worst.items() if v > TOLERANCE and not k.startswith("engage/")} == terms, (kind, worst)
        print(f"[PASS] {kind} found in {', '.join(sorted(terms))}")
