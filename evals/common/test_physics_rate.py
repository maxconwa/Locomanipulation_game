"""CPU checks (no simulator) of the physics rate: training defaults to 100 Hz physics and a 100 Hz policy, train.py
refuses another rate the command line does not ask for, and a run is rebuilt at the rate it trained at.

    python -m pytest evals/common/test_physics_rate.py -q        (or: python evals/common/test_physics_rate.py)
"""

import ast
import importlib.util
import sys
import types
from pathlib import Path

TASK = (Path(__file__).resolve().parents[2]
        / "source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl")
_spec = importlib.util.spec_from_file_location("locomanip_run_files", TASK / "run_files.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def _constants() -> dict:
    out = {}
    for node in ast.parse((TASK / "locomanip_marl_env_cfg.py").read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def test_default_is_100hz_physics_and_policy():
    c = _constants()
    assert (c["SIM_DT"], c["DECIMATION"]) == (0.01, 1) == (R.TRAINING_PHYSICS_DT, 1)
    assert R.physics_rate_error(c["SIM_DT"], c["DECIMATION"], []) is None


def test_no_variant_sets_its_own_rate():
    for path in TASK.glob("*_env_cfg.py"):
        if path.name != "locomanip_marl_env_cfg.py":
            text = path.read_text()
            assert "sim.dt =" not in text and "decimation =" not in text and "SimulationCfg(" not in text, path.name


def test_another_rate_must_be_asked_for():
    assert "500 Hz" in R.physics_rate_error(0.002, 5, [])  # a changed default
    assert R.physics_rate_error(0.002, 5, ["env.goal_bonus=2.0", "agent.trainer.timesteps=10"])
    assert R.physics_rate_error(0.002, 5, ["env.sim.dt=0.002", "env.decimation=5"]) is None
    assert R.physics_rate_error(0.005, 2, ["env.sim.dt=0.005", "env.decimation=2"]) is None


def test_the_policy_rate_is_not_changed_by_accident():
    assert "decimation=5" in R.physics_rate_error(0.002, 1, ["env.sim.dt=0.002"])
    assert R.physics_rate_error(0.01, 2, [])
    assert R.physics_rate_error(0.01, 2, ["env.decimation=2"]) is None


def _cfg():
    cfg = types.SimpleNamespace(sim=types.SimpleNamespace(dt=0.01), decimation=1, synced=[])
    cfg.sync_derived = lambda: cfg.synced.append((cfg.sim.dt, cfg.decimation))
    return cfg


def _run(tmp_path, text):
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / "env.yaml").write_text(text)
    return str(tmp_path)


def test_a_run_is_rebuilt_at_its_own_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval"])
    cfg = _cfg()
    R.run_physics_rate(cfg, _run(tmp_path, "sim:\n  dt: 0.002\ndecimation: 5\n"))
    assert (cfg.sim.dt, cfg.decimation) == (0.002, 5) and cfg.synced == [(0.002, 5)]


def test_the_command_lines_rate_stays(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval", "env.sim.dt=0.005", "env.decimation=2"])
    cfg = _cfg()
    cfg.sim.dt, cfg.decimation = 0.005, 2
    R.run_physics_rate(cfg, _run(tmp_path, "sim:\n  dt: 0.002\ndecimation: 5\n"))
    assert (cfg.sim.dt, cfg.decimation) == (0.005, 2)


def test_train_checks_the_rate():
    text = (TASK.parents[4] / "scripts/skrl/train.py").read_text()
    assert "physics_rate_error(env_cfg.sim.dt, env_cfg.decimation, hydra_args)" in text


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
