"""The gate judges only what its own programs wrote in this run (evals/deploy/gate.py), and the evals refuse another MuJoCo
than the tests' (evals/mujoco/version.py). No simulator: run() is replaced. python -m evals.deploy.test_gate_own_results"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import yaml

from evals.deploy import gate as G

CFG = yaml.safe_load(open(G.HERE / "gate.yaml"))
GOOD = {"parity": ("parity.json", {"worst_abs_diff": {"legs": 1e-7}, "controller_refused": None, "over": {}}),
        "golem": ("score.json", {"passed": True, "checks": [], "moves": []}),
        "stress": ("summary.json", {"cells": {}, "pp_cells": {}})}
CHECKS = {"parity": G.check_parity, "golem": G.check_golem, "stress": G.check_stress}


def judge(d: Path, check: str, code: int, writes: bool):
    """The check's (status, detail) in d when its program ends with code and writes a good result or none."""
    name, result = GOOD[check]

    def program(cmd, log, env=None, cwd=None):
        out = d / "golem" if check == "golem" else Path(cmd[cmd.index("--out") + 1])
        if check == "golem" and out.exists() and any(out.iterdir()):
            return 2                                             # as GOLEM's tests/sim/common.sh: it takes an empty folder only
        if writes:
            out.mkdir(parents=True, exist_ok=True)
            (out / name).write_text(json.dumps(result))
        return code
    was, G.run = G.run, program
    try:
        a = argparse.Namespace(checkpoint="c", golem="g", isaac_python="p", workers=1, drive="off", imu_calibration_file=None,
                               controller="lmg_deploy", mirrored_legs=False)
        return CHECKS[check](a, CFG, d, Path("export"))[:2]
    finally:
        G.run = was


def test_an_old_result_is_never_judged():
    for check in CHECKS:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            assert judge(d, check, 0, True)[0] == G.PASS
            assert judge(d, check, 1, False)[0] == G.NOT_RUN, check          # the program crashed: the PASS before it doesn't count
            assert judge(d, check, 0, False)[0] == G.NOT_RUN, check
            assert judge(d, check, 0, True)[0] == G.PASS, check              # and the same folder can be used again, GOLEM's too
            kept = [p for p in d.iterdir() if ".before_" in p.name]
            assert kept and all((p / GOOD[check][0]).is_file() for p in kept)     # nothing is deleted


def test_a_pass_needs_a_good_end():
    for check in CHECKS:
        with tempfile.TemporaryDirectory() as t:
            assert judge(Path(t), check, 1, True)[0] == G.NOT_RUN, check


def judged_as(check: str, code: int, **change):
    """The check's (status, detail) when its program ends with code and writes the good result changed so."""
    name, good = GOOD[check]
    GOOD[check] = name, {**good, **change}
    try:
        with tempfile.TemporaryDirectory() as t:
            return judge(Path(t), check, code, True)
    finally:
        GOOD[check] = name, good


def test_a_real_fail_stays_a_fail():
    assert judged_as("golem", 1, passed=False, checks=[{"check": "falls", "pass": False, "detail": "1 fall"}]) == (G.FAIL, "falls: 1 fall")
    status, detail = judged_as("parity", 1, over={"arms/wrist_poses": 1.2})   # parity.py exits 1 on a difference
    assert status == G.FAIL and "arms/wrist_poses" in detail


def test_parity_compares_what_the_export_does():
    with tempfile.TemporaryDirectory() as t:
        assert G.as_exported(Path(t)) == []
        for scales, wanted in ("[0.0, 0.0]", ["env.actions.arm_pos.residual_gain=0.0"]), ("[0.0, 0.1]", []):
            Path(t, "export.yaml").write_text(f"arm_residual_scales: {scales}\n")
            assert G.as_exported(Path(t)) == wanted


def test_a_mark_nobody_could_judge_is_no_pass():
    status, detail = judged_as("golem", 0, not_checked=["the arm guard's stops"])
    assert status == G.NOT_RUN and "NOT CHECKED: the arm guard's stops" in detail


def test_a_stopped_gate_leaves_no_verdict():
    def stopped(*_):
        raise KeyboardInterrupt
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "report.json").write_text('{"verdict": "PASS"}')
        was, argv = G.check_golem, sys.argv
        G.check_golem, sys.argv = stopped, ["gate", "--export", t, "--out", t, "--only", "golem"]
        try:
            G.main()
        except KeyboardInterrupt:
            pass
        finally:
            G.check_golem, sys.argv = was, argv
        assert not (Path(t) / "report.json").exists() and len(list(Path(t).glob("report.json.before_*"))) == 1


def test_a_part_that_does_not_decide_is_told_and_nothing_more():
    """The verdict with a failed planned part: reported only (gate.yaml's decides), and told above the table; with decides true it fails."""
    was, argv = (G.check_golem, G.check_planned), sys.argv
    G.check_golem, G.check_planned = (lambda *_: (G.PASS, "fine", {})), (lambda *_: (G.FAIL, "fell", {}))
    try:
        for decides, verdict in ((False, "PASS"), (True, "FAIL")):
            with tempfile.TemporaryDirectory() as t:
                marks = yaml.safe_load(open(G.HERE / "gate.yaml"))
                assert marks["planned"]["decides"] is False
                marks["planned"]["decides"] = decides
                Path(t, "gate.yaml").write_text(yaml.safe_dump(marks))
                sys.argv = ["gate", "--export", t, "--out", t, "--only", "golem,planned", "--gate", f"{t}/gate.yaml"]
                assert G.main() == (0 if verdict == "PASS" else 1)
                page = Path(t, "report.md").read_text()
                assert json.loads(Path(t, "report.json").read_text())["verdict"] == verdict and "fell" in page
                assert ("The verdict does not cover `planned`: it ended FAIL" in page) == (not decides) and ("(reported only)" in page) == (not decides)
        with tempfile.TemporaryDirectory() as t:   # nothing but the reported part: no verdict to give
            sys.argv = ["gate", "--export", t, "--out", t, "--only", "planned"]
            assert G.main() == 1
    finally:
        (G.check_golem, G.check_planned), sys.argv = was, argv


def test_another_mujoco_is_refused():
    go = lambda **env: subprocess.run([sys.executable, "-c", "import evals.mujoco.sim"], cwd=G.REPO, capture_output=True, text=True,  # noqa: E731
                                      env={**{k: v for k, v in os.environ.items() if k != "LMG_MUJOCO"}, **env})
    other = go(LMG_MUJOCO="0.0.1")
    assert other.returncode != 0 and f"MuJoCo {mujoco.__version__}" in other.stderr and "0.0.1" in other.stderr
    assert go(LMG_MUJOCO=mujoco.__version__).returncode == 0
    from evals.mujoco.version import WANTED
    assert (go().returncode == 0) == (mujoco.__version__ == WANTED)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"[PASS] {name}")
