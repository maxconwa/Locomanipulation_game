"""The port against main: fails when main's task changes under it. After porting the change, renew the snapshot with
scripts/dump_config.py (its --check compares the whole config, in Isaac Lab's env)."""
import ast
import copy

import pytest

from locomanipulation_mjx import config, sources
from locomanipulation_mjx.shared import GAME, REPO

HZ = [100]


@pytest.mark.parametrize("hz", HZ)
def test_mirrored_sources_unchanged(hz):
    diff = config.differences(config.load(hz)["sources"], sources.hashes())
    assert not diff, "main's task changed since the snapshot; port it, then run dump_config.py:\n" + "\n".join(diff)


@pytest.mark.parametrize("hz", HZ)
def test_snapshot_is_the_paper_task(hz):
    cfg = config.load(hz)
    assert cfg["sim"]["dt"] == pytest.approx(1.0 / hz) and cfg["decimation"] == hz // 100
    assert config.terms(cfg["rewards"]["legs"]) and config.terms(cfg["rewards"]["arms"])
    assert "/home/" not in config._read(hz)


def test_where_the_port_is_behind_main_is_written_down():
    """config.OLDER: the snapshot has these values, main's defaults are others. One that main shares again has to leave the list."""
    main = ast.parse((GAME / "tasks/locomanip_marl/locomanip_marl_env_cfg.py").read_text())
    fields = next(n for n in main.body if isinstance(n, ast.ClassDef) and n.name == "LocoManipMarlEnvCfg").body
    now = {n.target.id: ast.literal_eval(n.value) for n in fields if isinstance(n, ast.AnnAssign) and n.target.id in config.OLDER}
    text = (REPO / "docs/isaac_jax_parity.md").read_text()
    for name, value in config.OLDER.items():
        assert now[name] != value, f"main has {name} = {value} too: take it out of config.OLDER"
        assert all(config.load(hz)[name] == value for hz in HZ) and f"`{name}`" in text


def test_differences_reports_a_changed_weight_range_and_term():
    a = config.load(100)
    b = copy.deepcopy(a)
    name = next(iter(config.terms(b["rewards"]["legs"])))
    b["rewards"]["legs"][name]["weight"] += 0.5
    del b["rewards"]["arms"]["alive"]
    diff = config.differences(a, b)
    assert len(diff) == 2 and any(name in d for d in diff) and any("alive" in d for d in diff)


def test_digest_ignores_comments_and_docstrings_only():
    base = 'X = 1\ndef f(a):\n    """doc"""\n    return a\n'
    assert sources.digest(base) == sources.digest('X = 1  # note\ndef f(a):\n    return a\n')
    assert sources.digest(base) != sources.digest(base.replace("X = 1", "X = 2"))


def test_yaml_digest_reads_values_not_comments():
    assert sources.digest_yaml("a: 1  # note\n") == sources.digest_yaml("a: 1\n") != sources.digest_yaml("a: 2\n")
    assert {"assets/h1_2_joint_limits.yaml", "tasks/locomanip_marl/agents/skrl_mappo_cfg.yaml", "scripts/skrl/train.py"} <= set(sources.hashes())
