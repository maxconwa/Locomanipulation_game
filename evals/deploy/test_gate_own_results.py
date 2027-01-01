"""The gate judges only what its own programs wrote in this run (evals/deploy/gate.py), and never passes what it
did not judge. No simulator: run() is replaced. python -m evals.deploy.test_gate_own_results"""
import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

import yaml

from evals.deploy import gate as G

MARKS = yaml.safe_load(open(G.HERE / "gate.yaml"))
CFG = copy.deepcopy(MARKS)   # with every mark set: BEST's are filled in by hand
for _parts in CFG["stress"]["marks"].values():
    for _marks in _parts.values():
        _marks.update({k: 2 for k, v in _marks.items() if v is None})
CFG["stress"]["pushes"]["falls"] = {k: 2 for k in CFG["stress"]["pushes"]["falls"]}
CLEAN = {"fell": 0, "estop": 0, "stance_pitch_max_deg": 1.0, "lean_deg": 1.0, "pitch_p95_deg": 1.0, "roll_p95_deg": 1.0, "end_pos_err_mean_mm": 1.0}
PARTS = ("stand", "small60", "moves", "hands_standing", "hands_walking", "short_moves")
CFG["stress"]["goal_pool_sum"] = 7.0
STRESS = {"goal_pool_sum": 7.0, "parts": {"engage": {"partial_engage": CLEAN, "perturbed_lower_release": CLEAN}, **{p: CLEAN for p in PARTS}}}
PUSHES = {"pushes": {str(n): {"falls": 0, "of": 4098} for n in (10, 20, 30, 40, 50)}}
GOOD = {"parity": ("parity.json", {"worst_abs_diff": {"legs": 1e-7}, "controller_refused": None, "over": {}}),
        "golem": ("score.json", {"passed": True, "checks": [], "moves": []}),
        "stress": ("stress.json", STRESS)}
CHECKS = {"parity": G.check_parity, "golem": G.check_golem, "stress": G.check_stress}


def judge(d: Path, check: str, code: int, writes: bool, marks=None, checkpoint="/here/run/checkpoints/agent_5.pt"):
    """The check's (status, detail) in d when its program ends with code and writes a good result or none."""
    name, result = GOOD[check]

    def program(cmd, log, env=None, cwd=None):
        out = d / "golem" if check == "golem" else Path(cmd[cmd.index("--out") + 1])
        if check == "golem" and out.exists() and any(out.iterdir()):
            return 2                                             # as GOLEM's tests/sim/common.sh: it takes an empty folder only
        if writes:
            out.mkdir(parents=True, exist_ok=True)
            told = dict(result)
            if check == "stress":
                condition = cmd[cmd.index("--condition") + 1]
                told.setdefault("robot", {**CFG["stress"]["robot"], **CFG["stress"]["robot_in"].get(condition, {})})
                if "pushes" in cmd:
                    told["parts"] = PUSHES
            (out / name).write_text(json.dumps(told))
        return code
    (d / "export.yaml").write_text("arm_residual_scales: [0.1]\nsource: {checkpoint: /there/run/checkpoints/agent_5.pt}\n")
    (d / "h12.yaml").write_text("arm_goal_sampler: {}\n")
    was, G.run = G.run, program
    try:
        a = argparse.Namespace(checkpoint=checkpoint, golem="g", isaac_python="p", seed=42, imu_calibration_file=None,
                               controller="lmg_deploy", mirrored_legs=False)
        return CHECKS[check](a, CFG if marks is None else marks, d, d)[:2]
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
            assert kept and all(len(list(p.iterdir())) == 1 for p in kept)     # nothing is deleted


def test_a_pass_needs_a_good_end():
    for check in CHECKS:
        with tempfile.TemporaryDirectory() as t:
            assert judge(Path(t), check, 1, True)[0] == G.NOT_RUN, check


def judged_as(check: str, code: int, marks=None, **change):
    """The check's (status, detail) when its program ends with code and writes the good result changed so."""
    name, good = GOOD[check]
    GOOD[check] = name, {**good, **change}
    try:
        with tempfile.TemporaryDirectory() as t:
            return judge(Path(t), check, code, True, marks)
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
    names = ("check_metric_code", "check_parity", "check_stress", "check_golem", "check_planned")
    was, argv = [getattr(G, n) for n in names], sys.argv
    for n in names:
        setattr(G, n, (lambda *_: (G.FAIL, "fell", {})) if n == "check_planned" else (lambda *_: (G.PASS, "fine", {})))
    try:
        for decides, verdict in ((False, "PASS"), (True, "FAIL")):
            with tempfile.TemporaryDirectory() as t:
                marks = yaml.safe_load(open(G.HERE / "gate.yaml"))
                assert marks["planned"]["decides"] is False
                marks["planned"]["decides"] = decides
                Path(t, "gate.yaml").write_text(yaml.safe_dump(marks))
                sys.argv = ["gate", "--export", t, "--out", t, "--gate", f"{t}/gate.yaml"]
                assert G.main() == (0 if verdict == "PASS" else 1)
                page = Path(t, "report.md").read_text()
                assert json.loads(Path(t, "report.json").read_text())["verdict"] == verdict and "fell" in page
                assert ("The verdict does not cover `planned`: it ended FAIL" in page) == (not decides) and ("(reported only)" in page) == (not decides)
        with tempfile.TemporaryDirectory() as t:   # nothing but the reported part: no verdict to give
            sys.argv = ["gate", "--export", t, "--out", t, "--only", "planned"]
            assert G.main() == 1
    finally:
        for n, f in zip(names, was):
            setattr(G, n, f)
        sys.argv = argv


def stress_as(part: str, condition="hw", marks=None, **change):
    """check_stress's (status, detail) when one part's result is changed so, in every condition's file."""
    parts = json.loads(json.dumps(STRESS["parts"]))   # no two parts the same object
    (parts["engage"] if part in parts["engage"] else parts)[part].update(change)
    return judged_as("stress", 0, marks, parts=parts)


def test_stress_fails_on_each_mark():
    for part, change in (("stand", {"fell": 1}), ("small60", {"estop": 1}), ("partial_engage", {"stance_pitch_max_deg": 2.1}), ("stand", {"lean_deg": 2.9}), ("partial_engage", {"pitch_p95_deg": 5.1}), ("moves", {"fell": 3}),
                         ("hands_walking", {"end_pos_err_mean_mm": 2.1}), ("hands_standing", {"end_pos_err_mean_mm": float("nan")})):
        status, detail = stress_as(part, **change)
        assert status == G.FAIL and f"hw {part}: {next(iter(change))}" in detail, (part, status, detail)
    PUSHES["pushes"]["20"]["falls"] = 3
    try:
        status, detail = judged_as("stress", 0)
        assert status == G.FAIL and "push 20 N" in detail
    finally:
        PUSHES["pushes"]["20"]["falls"] = 0


def test_stress_needs_every_mark_part_and_the_right_robot():
    open_marks = copy.deepcopy(CFG)
    open_marks["stress"]["marks"]["nominal"]["stand"]["fell"] = None
    status, detail = judged_as("stress", 0, open_marks)
    assert status == G.NOT_RUN and "marks not set in gate.yaml: nominal stand fell" in detail
    assert judged_as("stress", 0, parts={k: v for k, v in STRESS["parts"].items() if k != "moves"})[0] == G.FAIL
    assert judged_as("stress", 0, robot={**CFG["stress"]["robot"], "feet": "mesh"})[0] == G.NOT_RUN
    assert judged_as("stress", 0, robot=CFG["stress"]["robot"])[0] == G.NOT_RUN   # hw without its late targets
    assert judged_as("stress", 0, goal_pool_sum=8.0)[0] == G.NOT_RUN
    with tempfile.TemporaryDirectory() as t:
        status, detail = judge(Path(t), "stress", 0, True, checkpoint="/here/run/checkpoints/agent_6.pt")
        assert status == G.NOT_RUN and "made from" in detail


def test_what_was_left_out_is_no_pass():
    was, argv, commit = G.check_golem, sys.argv, G.commit
    G.commit = lambda repo: "main abc1234"
    G.check_golem = lambda *_: (G.PASS, "fine", {})
    try:
        with tempfile.TemporaryDirectory() as t:
            export = Path(t, "lmg_h12")
            export.mkdir()
            (export / "export.yaml").write_text("a: 1\n")
            sys.argv = ["gate", "--export", str(export), "--out", f"{t}/there", "--only", "golem"]
            assert G.main() == 1 and json.loads(Path(t, "there/report.json").read_text())["verdict"] == G.INCOMPLETE
            take = ["gate", "--export", str(export), "--out", f"{t}/here", "--only", "planned", "--take", f"{t}/there/report.json"]
            sys.argv = take
            G.main()
            assert json.loads(Path(t, "here/report.json").read_text())["checks"]["golem"]["status"] == G.PASS

            def refused(why):
                try:
                    G.main()
                except SystemExit as e:
                    assert why in str(e), e
                else:
                    raise AssertionError(f"took it: {why}")
            there = Path(t, "there/report.json")
            good = there.read_text()
            there.write_text(json.dumps({**json.loads(good), "gate": {}}))
            refused("other marks")
            there.write_text(json.dumps({**json.loads(good), "golem": "main abc9999"}))
            refused("GOLEM at abc9999")
            there.write_text(good)
            G.commit = lambda repo: "main abc1234-dirty"
            refused("committed")
            G.commit = lambda repo: "main abc1234"
            (export / "export.yaml").write_text("a: 2\n")   # another export than the one judged there
            refused("another export")
    finally:
        G.check_golem, sys.argv, G.commit = was, argv, commit


def test_a_failed_export_leaves_no_verdict():
    was, argv = G.staged, sys.argv

    def fails(*_):
        raise RuntimeError("no export")
    G.staged = fails
    try:
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "report.json").write_text('{"verdict": "PASS"}')
            sys.argv = ["gate", "--checkpoint", f"{t}/run/checkpoints/agent_5.pt", "--out", t]
            try:
                G.main()
            except RuntimeError:
                pass
            assert not (Path(t) / "report.json").exists()
    finally:
        G.staged, sys.argv = was, argv


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"[PASS] {name}")
