"""CPU checks (no simulator): the feet's shape, the friction and the joint speed changed on 2026-12-28; an older run is rebuilt, and its results
are named, as before.

    python -m pytest evals/common/test_plant.py -q
"""

import sys
import types

import pytest

from evals.common import conditions as C
from evals.common.test_colliders import R, TASK, _run

NEW = {"feet": "block", "one_friction": True, "one_joint_speed": True}


def cfg():
    out = types.SimpleNamespace(**NEW, synced=[])
    out.sync_derived = lambda: out.synced.append({k: getattr(out, k) for k in NEW})
    return out


@pytest.mark.parametrize("text, want", [("decimation: 1\n", R.OLDER_PLANT), ("feet: block\none_friction: true\none_joint_speed: true\n", NEW),
                                        ("feet: block\n", {**R.OLDER_PLANT, "feet": "block"})])
def test_a_run_is_rebuilt_with_its_own(tmp_path, monkeypatch, text, want):
    monkeypatch.setattr(sys, "argv", ["eval"])
    c = cfg()
    R.run_plant(c, _run(tmp_path, text))
    assert c.synced == [want]


def test_the_command_line_stays(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval", "env.feet=block"])
    c = cfg()
    R.run_plant(c, _run(tmp_path, "decimation: 1\n"))
    assert c.synced == [{**R.OLDER_PLANT, "feet": "block"}]


def test_the_defaults_are_the_new_ones_and_every_rebuild_reads_the_run():
    text = (TASK / "locomanip_marl_env_cfg.py").read_text()
    assert all(line in text for line in ('    feet: str = "block"\n', "    one_friction: bool = True\n", "    one_joint_speed: bool = True\n"))
    assert "run_plant(env_cfg, run_dir)" in (TASK / "run_files.py").read_text().split("def evaluation_cfgs")[1].split("\ndef ")[0]
    assert C.OLDER_PLANT == R.OLDER_PLANT


def test_older_results_keep_their_hash_and_file():
    old = dict(num_envs=84, seed=7)
    assert C.plant_condition(types.SimpleNamespace(**R.OLDER_PLANT)) == {} and C.plant_condition(types.SimpleNamespace(**NEW)) == NEW
    assert C.conditions_hash({**old, **C.plant_condition(cfg())}) != C.conditions_hash(old)
    assert C.plant_override_suffix(["env.seed=3", "env.colliders=old"]) == "" and C.plant_override_suffix(["env.one_friction=true", "+env.feet=block"]) == "_feet_block_one_friction_true"
