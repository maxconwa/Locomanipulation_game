"""The arms' trajectory: GOLEM's (golem_control, ArmPipeline) and the training's (mdp/actions.py _synchronized_step) on the same
random goals, also goals replaced during the move. No simulator, no graphics card, but Isaac Lab's Python:

    python -m evals.deploy.test_golem_arm_path [--golem <GOLEM checkout>]      (or pytest, with GOLEM_CHECKOUT; a minute)

Prints the largest difference between the two in rad.
"""

import argparse
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from locomanipulation_game.tasks.locomanip_marl.mdp import actions

GOLEM = Path(os.environ.get("GOLEM_CHECKOUT", "~/GOLEM")).expanduser()
CONTROL = "core_ws/src/golem_control"
TOLERANCE = {torch.float64: 1e-9, torch.float32: 1e-4}  # rad; the training computes in float32, parity's tolerance is 0.002
DT, JOINTS, MOVES, SECONDS = 0.01, 15, 300, 5.0
CASES = {"one goal": 0, "replaced once": 1, "replaced four times": 4}  # during the move


def golem_constant(name: str, file: str) -> float:
    """A constant of GOLEM's, read from its source."""
    found = re.search(rf"^{name} = ([\d.]+)", (GOLEM / CONTROL / "golem_control" / file).read_text(), re.M)
    assert found, f"{GOLEM}: no {name} in {file}: a GOLEM from before the gentle start (b76ee763 has it)"
    return float(found.group(1))


def goals(replaced: int, rng: np.random.Generator, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """((replaced + 1, MOVES, JOINTS) goals, (replaced, MOVES) steps at which the next one comes): moves of any size, and a
    fifth of the joints held."""
    size = 10.0 ** rng.uniform(-3.0, 0.2, (replaced + 1, MOVES, 1))
    g = np.clip(np.cumsum(size * rng.uniform(-1.0, 1.0, (replaced + 1, MOVES, JOINTS)), axis=0), low, high)
    held = rng.random((1, MOVES, JOINTS)) < 0.2
    return np.where(held, 0.0, g), np.sort(rng.integers(5, int(2.5 / DT), (replaced, MOVES)), axis=0)


def both(goal: np.ndarray, when: np.ndarray, gentle: float, acc: float, dtype=torch.float64, low=-1.5, high=1.5) -> tuple[np.ndarray, np.ndarray]:
    """(steps, MOVES, JOINTS) angles the training's and GOLEM's trajectories go through from rest at 0."""
    if str(GOLEM / CONTROL) not in sys.path:
        sys.path.insert(0, str(GOLEM / CONTROL))
    from golem_control.ik.arm_pipeline import GENTLE_PAST, ArmPipeline, ArmPipelineConfig

    assert GENTLE_PAST == actions.GENTLE_PAST
    steps, every = round(SECONDS / DT), np.arange(MOVES)
    which = np.stack([(when <= k).sum(axis=0) for k in range(steps)])
    low, high = np.full(JOINTS, low), np.full(JOINTS, high)
    term = SimpleNamespace(
        cfg=SimpleNamespace(trajectory_max_vel=2.0, trajectory_max_acc=acc, trajectory_gentle_acc=gentle),
        _env=SimpleNamespace(step_dt=DT), _torso_col=0, _upper_cols=list(range(JOINTS)), _arm_cols=None,
        _ik_q=torch.zeros(MOVES, JOINTS, dtype=dtype), _traj_v=torch.zeros(MOVES, JOINTS, dtype=dtype))
    pipes = [ArmPipeline(ArmPipelineConfig(
        dt=DT, lower=low, upper=high, ik_lower=low, ik_upper=high, kp=np.ones(JOINTS), kd=np.ones(JOINTS),
        effort_limits=np.ones(JOINTS), trajectory_max_vel=2.0, trajectory_max_acc=acc, trajectory_gentle_acc=gentle,
        torque_headroom=None)) for _ in range(MOVES)]
    ours, golem = np.zeros((steps, MOVES, JOINTS)), np.zeros((steps, MOVES, JOINTS))
    zero = np.zeros(JOINTS)
    for k in range(steps):
        want = goal[which[k], every]
        term._posture = torch.tensor(want, dtype=dtype)
        term._ik_q = actions.IKPostureArmAction._synchronized_step(term).clamp(float(low[0]), float(high[0]))  # as process_actions
        ours[k] = term._ik_q.numpy()
        for i, pipe in enumerate(pipes):
            pipe.step(want[i], pipe.ik_q, zero, zero)
            golem[k, i] = pipe.ik_q
    return ours, golem


def test_the_constants_are_golems():
    cfg = actions.IKPostureArmActionCfg()
    assert cfg.trajectory_gentle_acc == golem_constant("GENTLE_ACC", "controllers/whole_body.py")
    assert actions.GENTLE_PAST == golem_constant("GENTLE_PAST", "ik/arm_pipeline.py")


def test_the_trajectories_are_golems():
    cfg, rng = actions.IKPostureArmActionCfg(), np.random.default_rng(0)
    for name, dtype in ((name, dtype) for name in CASES for dtype in TOLERANCE):
        ours, golem = both(*goals(CASES[name], rng, -1.5, 1.5), cfg.trajectory_gentle_acc, cfg.trajectory_max_acc, dtype)
        worst = np.abs(ours - golem).max()
        print(f"{name}, {dtype}: {MOVES} moves of {SECONDS:g} s, the trajectories part by {worst:.1e} rad at most")
        assert worst < TOLERANCE[dtype], name
        assert np.abs(golem[-1]).max() > 0.5  # they moved


def test_a_lower_limit_bounds_the_gentle_start():
    """max_acc under the gentle acceleration: that limit holds."""
    ours, golem = both(*goals(1, np.random.default_rng(1), -1.5, 1.5), 3.0, 1.5)
    assert np.abs(ours - golem).max() < TOLERANCE[torch.float64]


def test_the_comparison_sees_the_old_start():
    """Training's rule before (the gentle acceleration as high as the limit) is far from GOLEM's."""
    goal, when = goals(1, np.random.default_rng(2), -1.5, 1.5)
    old, gentle = both(goal, when, 10.0, 10.0)[0], both(goal, when, 3.0, 10.0)[1]
    worst = np.abs(old - gentle).max()
    print(f"without the gentle start: {worst:.2f} rad")
    assert worst > 0.1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--golem", type=Path, default=GOLEM, help="Its golem_control is compared.")
    GOLEM = parser.parse_args().golem.expanduser()
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
