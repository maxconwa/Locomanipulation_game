"""golem_step.py against the functions of GOLEM's step skill it copies, and a walk with a perfect robot (CPU only). GOLEM's
source is read from $GOLEM, else ~/GOLEM; without it those tests are skipped."""

import ast
import math
import os
import random
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from evals.isaac import golem_step as S

SKILLS = Path(os.environ.get("GOLEM", os.path.expanduser("~/GOLEM"))) / "core_ws/src/golem_skills"
POLICY = "PPO-2026-12-21_0347_PaperV3_100Hz/agent_124800"


def _golem():
    """(names of step.py's functions and constants, the config the skill runs the policy with)."""
    source = SKILLS / "golem_skills/skills/step.py"
    if not source.is_file():
        pytest.skip(f"no GOLEM at {SKILLS}")
    yaml = pytest.importorskip("yaml")
    names = {"math": math, "np": np, "deque": deque, "dataclass": dataclass, "replace": replace, "__name__": "golem_step_source"}
    for node in ast.parse(source.read_text()).body:
        plain = isinstance(node, (ast.FunctionDef, ast.Assign)) or getattr(node, "name", "") in ("StepConfig", "StallWatch")
        if plain and getattr(node, "name", "")[:1] != "_" or getattr(node, "name", "") in ("_lmg_cap_vy", "_lmg_heading_wz"):
            try:
                exec(compile(ast.Module([node], []), str(source), "exec"), names)
            except NameError:
                pass  # needs ROS: not one of those compared
    measured = yaml.safe_load((SKILLS / "config/h12/step_gaits.yaml").read_text())[POLICY]
    cfg = replace(names["default_config"](), **{k.removeprefix("step_"): tuple(v) if isinstance(v, list) else v
                                               for k, v in measured.items()})
    return names, names["profile_config"](cfg)


def test_settings_are_golems():
    _, cfg = _golem()
    for name, value in asdict(S.StepCfg()).items():
        golem = getattr(cfg, {"lmg_stall_sec": "stall_sec"}.get(name, name))
        assert value == (tuple(golem) if isinstance(value, tuple) else golem), name


def test_functions_are_golems():
    g, gcfg = _golem()
    cfg, rng = S.StepCfg(), random.Random(0)
    pose = lambda: (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-3.1, 3.1))  # noqa: E731
    for _ in range(300):
        a, b = pose(), pose()
        assert S.compose(a, *b) == pytest.approx(g["compose"](a, *b))
        assert S.pose_command(a, b, cfg, 0.1) == pytest.approx(g["lmg_pose_command"](a, b, gcfg, 0.1))
        near = S.compose(a, *(0.5 * v for v in pose()[:2]), rng.uniform(-0.15, 0.15))
        mine, golem = S.aim(a, near, cfg), g["lmg_aim"](a, near, gcfg)
        assert (mine is None) == (golem is None)
        if mine is not None:
            assert [*mine[0], *mine[1], mine[2]] == pytest.approx([*golem[0], *golem[1], golem[2]])
        walk = [(0.05 * i, a[0] + 0.01 * i, a[1] - 0.005 * i, S.wrap_angle(a[2] + 0.02 * i)) for i in range(12)]
        for kind, cmd in (("turn", (0.0, 0.0, rng.choice((-0.3, 0.3)))), ("translate", (0.2, rng.uniform(-0.2, 0.2), 0.0))):
            assert S.hold_left(kind, cmd, a, b, walk, 0.3) == pytest.approx(g["lmg_hold_left"](kind, cmd, a, b, walk, 0.3))
        assert S.is_still(walk, 0.3, 0.06, 0.1) == g["is_still"](walk, 0.3, 0.06, 0.1)
        way = S.travel_direction(a, *b)
        assert way == g["travel_direction"](a, *b)
        assert S.overshoot_retarget(b, a, way) == g["overshoot_retarget"](b, a, way)


def _walk(offset, cfg=S.StepCfg(), coast=True, limit=120.0):
    """A robot that does as it is told and coasts as the skill expects: (how it ended, its pose, the time)."""
    pose, t, last, dt = (0.3, -0.2, 2.9), 0.0, S.ZERO, 1.0 / S.RATE_HZ
    run = S.StepRun(cfg, offset, t, pose)
    steps = run.run()
    target = S.compose(pose, *offset)
    try:
        cmd = next(steps)
        while t < limit:
            if coast and cmd == S.ZERO and last != S.ZERO:
                turn = cfg.lmg_coast_turn_left if last[2] > 0 else cfg.lmg_coast_turn_right
                c, s = abs(last[0]), abs(last[1])
                ahead = cfg.lmg_coast_forward if last[0] >= 0 else cfg.lmg_coast_back
                side = cfg.lmg_coast_left if last[1] >= 0 else cfg.lmg_coast_right
                pose = S.compose(pose, *(turn if c + s == 0 else [(c * p + s * q) / (c + s) for p, q in zip(ahead, side)]))
            pose = S.compose(pose, *(v * dt for v in cmd))
            t, last = t + dt, cmd
            cmd = steps.send((t, pose))
    except StopIteration as end:
        return end.value, S.relative(pose, target), t
    raise AssertionError("never ended")


def test_short_goals_are_not_walked():
    assert _walk((0.05, 0.0, 0.0))[0] == "nothing to move"


@pytest.mark.parametrize("offset", [(0.3, 0, 0), (-0.6, 0, 0), (0, 0.6, 0), (0, -1.0, 0), (0.7, -0.7, 0), (0, 0, 0.26), (0, 0, -1.57),
                                    (0, 0, math.pi)])
def test_perfect_robot_arrives(offset):
    how, err, _ = _walk(offset)
    assert how in ("reached", "overshot"), (how, err)
    assert math.hypot(err[0], err[1]) < 0.12 and abs(err[2]) < 0.16
