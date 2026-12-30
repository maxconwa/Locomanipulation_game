"""The deploy gate: is an export ready for the robot? Runs every deploy check, judges each against gate.yaml, and
writes one report: PASS only if every check ran and passed (a check that could not run is NOT RUN, and fails).

    python -m evals.deploy.gate --checkpoint <run>/checkpoints/agent_<N>.pt [--skip golem,parity,...] [--only ...]
    python -m evals.deploy.gate --export <export dir> --out <dir>         (no parity: it needs the checkpoint)
        [--drive on|off]   the stress check with GOLEM's hip-roll drive model (evals/mujoco/drive.py) or rigid joints

Checks (gate.yaml has their thresholds):
  metric_code  test_sportmode_metrics.py: the scorecards' metric code reproduces the sport-mode report (CPU)
  parity       parity.py: the whole-body controller (--controller) against the training env, step by step; a controller that
               refuses the export fails (Isaac, GPU; --isaac_python). What it leaves out is named in its line
  stress       stress_mujoco.py: the policy in LMG's own copy of the training's control, none of GOLEM's code: it says something
               about the controller that will run only when parity passes for that one. The hardware-perturbation grid (no falls in its zero-fall cells; gate.yaml's
               report_only conditions run and reported, never gated), the 180 s stands,
               a small command after a 60 s stand (no falls), the pre-pose engage grid (every cell: no fall, no
               e-stop, the stance's pitch within its balance limit); with gate.yaml stress.no_estop, no run of those
               cells tripping GOLEM's safety-layer e-stop (gate.yaml stress.safety_config: a reported angle past 1 deg
               inside its measured stop, the ankles 1 deg + 0.02, or a |dq| or motor |tau| past the config's limits)
               from its first foot contact on, falls included: what the safety layer would not stop passes; --drive on: every job with the
               robot's hip-roll drive (the hang_contact_hw_drive cells, the real engage, always have it) (CPU)
  golem        golem/run.sh: the export under --controller in GOLEM's RoboCasa sim, THE command program and arm goals sent
               straight to the policy (docker, GPU)
  planned      golem/run.sh with PART=planned: arm moves golem_skills plans through golem_ompl, some round a cube; the arms must
               stay by the path that was checked, in every round (docker, GPU). Not the last approach to an object, the descent
               or the lift, which golem_skills does not plan. Skipped for an export that takes no arm goals

A check is judged only by what its own program wrote in this run and only if that ended well: an earlier run's folder of a
check is moved beside it first (<check>.before_<time>), and PASS needs exit 0. A mark that could not be judged because the
controller lacks what it is about (golem_control without an arm guard) makes its check NOT RUN, never PASS. A check with
"decides: false" in gate.yaml runs and is reported, but is no part of the verdict; the report says so above its table.

Uses ~/GOLEM as checked out ($GOLEM); the report records its commit. Writes logs/evals/<run>/deploy/gate_<N>/
(report.md, report.json, each check's own folder and log); exit 0 on PASS, 1 otherwise. Run from the repo root with
a python that has mujoco, torch, numpy, scipy and pyyaml.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # the repo root
from evals.common import conditions, outputs, runs  # noqa: E402
from evals.mujoco import colliders as COL  # noqa: E402
from evals.mujoco.version import MUJOCO  # noqa: E402  (refuses another MuJoCo than the tests')

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CHECKS = ("metric_code", "parity", "stress", "golem", "planned")
PASS, FAIL, NOT_RUN = "PASS", "FAIL", "NOT RUN"
# what a verdict without the part must not be taken for
TOLD = {"planned": "A PASS says nothing about whether the arms keep to a planned path, or stay clear of what the path was planned around. Read the "
                   "part's own page also for falls, faults and late control ticks."}


def isaac_python() -> str:
    """$ISAAC_PYTHON, else the env_isaaclab python of the conda install that has one."""
    found = [p for p in (os.path.expanduser(f"~/{conda}/envs/env_isaaclab/bin/python") for conda in ("miniconda3", "anaconda3"))
             if os.path.isfile(p)]
    return os.environ.get("ISAAC_PYTHON") or (found[0] if found else "python")


def run(cmd, log: Path, env=None, cwd=REPO) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[gate] {' '.join(str(c) for c in cmd)}  > {log}", flush=True)
    with open(log, "w") as f:
        return subprocess.call([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=str(cwd),
                               env={**os.environ, **(env or {})})


def empty_place(path: Path) -> Path:
    """path, with nothing there: an earlier run's result is moved beside it (<name>.before_<its time>), or this run could be
    judged by it when its own program does not get to writing one."""
    if path.is_dir() and any(path.iterdir()) or path.is_file():
        name = f"{path.name}.before_{datetime.datetime.fromtimestamp(path.stat().st_mtime):%Y-%m-%d_%H%M%S}"
        old, n = path.with_name(name), 1
        while old.exists():
            old, n = path.with_name(f"{name}_{n}"), n + 1
        path.rename(old)
        print(f"[gate] an earlier result is now {old}", flush=True)
    return path


def tail(log: Path, n=3) -> str:
    """The log's last error line (an exception's message), else its last n lines."""
    try:
        lines = open(log, errors="replace").read().strip().splitlines()
    except OSError:
        return "(no log)"
    errors = [ln.strip() for ln in lines if ln.lstrip().split(":")[0].endswith(("Error", "Exception", "SystemExit"))]
    return errors[-1][:400] if errors else " / ".join(ln.strip() for ln in lines[-n:])


def check_metric_code(d: Path):
    log = d / "metric_code.log"
    code = run([sys.executable, "-m", "evals.deploy.test_sportmode_metrics"], log)
    text = open(log, errors="replace").read()
    if "FileNotFoundError" in text or "no data/" in text:
        return NOT_RUN, "the sport-mode analysis dir (bags) is not on this machine", {}
    return (PASS if code == 0 else FAIL), tail(log, 1), {}


def as_exported(export: Path) -> list:
    """The training env's settings that make it do what the export does: an export with the arms' residual switched off by hand
    (arm_residual_scales all 0; the checkpoint trained with it on) is compared with training without it."""
    path = Path(export) / "export.yaml"
    scales = (yaml.safe_load(path.read_text()).get("arm_residual_scales") or [1.0]) if path.is_file() else [1.0]
    return [] if any(scales) else ["env.actions.arm_pos.residual_gain=0.0"]


def check_parity(a, g, d: Path, export: Path):
    if a.checkpoint is None:
        return NOT_RUN, "parity needs the checkpoint (--checkpoint)", {}
    out = empty_place(d / "parity")
    log = d / "parity.log"
    code = run([a.isaac_python, "-m", "evals.deploy.parity", "--checkpoint", a.checkpoint, "--export", export,
                "--controller", a.controller, "--deploy_pkg", Path(a.golem) / "core_ws/src" / a.controller, "--tolerance", g["parity"]["tolerance"],
                "--solve_fail_share", g["parity"]["solve_fail_share"], "--out", out, *as_exported(export), *(["--mirrored_legs"] if a.mirrored_legs else [])], log)
    pj = out / "parity.json"
    if not pj.is_file():
        return NOT_RUN, f"parity did not finish (exit {code}): {tail(log)}", {}
    result = json.load(open(pj))
    worst, refused = result["worst_abs_diff"], result["controller_refused"]
    over = result["over"] if "over" in result else {k: v for k, v in worst.items() if v > g["parity"]["tolerance"]}
    problems = ([f"{a.controller}'s controller refused the export ({refused}); not compared: {result['not_compared']}"]
                if refused else []) + ([f"over {g['parity']['tolerance']:g}: {over}"] if over else [])
    if code != 0 and not problems:   # parity.py exits 1 on a difference; anything else is not its verdict
        return NOT_RUN, f"parity ended with exit {code} after writing its result: {tail(log)}", {}
    detail = "; ".join(problems) or f"worst {max(worst.values(), default=0):.1e}"
    detail += "".join(f"; NOT CHECKED: {n}" for n in result.get("not_checked", []))
    return (FAIL if problems else PASS), detail, {"worst": worst, "controller_refused": refused}


def check_stress(a, g, d: Path, export: Path):
    s = g["stress"]
    jobs = {
        "grid": ["--seeds", s["seeds"]],
        "long": ["--conditions", ",".join(s["long_conditions"]), "--profiles", "zero", "--seeds", s["seeds"],
                 "--seconds", 180],
        "small60": ["--conditions", ",".join(s["small60_conditions"]), "--profiles", "small60", "--seeds", s["seeds"],
                    "--seconds", 80],
        "prepose": ["--conditions", "pp", "--plants", "robocasa", "--seeds", s["pp_seeds"]],
    }
    problems, details, missing = [], {}, []
    for name, extra in jobs.items():
        out = empty_place(d / f"stress_{name}")
        code = run([sys.executable, "-m", "evals.deploy.stress_mujoco", "--export", export, "--label", name,
                    "--out", out, "--workers", a.workers, "--drive", a.drive,
                    "--safety_config", s.get("safety_config", "relax_safety_split"), "--golem", a.golem] + extra,
                   d / f"stress_{name}.log")
        f = out / "summary.json"
        if code != 0 or not f.is_file():
            missing.append(f"{name} (exit {code}: {tail(d / f'stress_{name}.log', 1)})")
            continue
        summ = json.load(open(f))
        cells, pp = summ.get("cells", {}), summ.get("pp_cells", {})
        estop = lambda v: {k: v.get(k) for k in ("estop_pct", "estop_margin_ankle_roll", "estop_margin_hip_roll", "estop_margin_other",  # noqa: E731
                                                 "estop_all_pct", "estop_margin_ankle_roll_all", "estop_margin_hip_roll_all",
                                                 "estop_velocity_share", "estop_velocity_joint",
                                                 "estop_torque_share", "estop_torque_joint")}
        details[name] = {"cells": {k: v.get("fell_pct") for k, v in cells.items()},
                         "pp": {k: v.get("pass") for k, v in pp.items()},
                         "estop": {k: estop(v) for k, v in {**cells, **pp}.items()}}
        if name == "grid":
            gated = {k: v for k, v in cells.items() if k.split("/")[0] in s["zero_fall_cells"]}
            problems += [f"{k} fell {v['fell_pct']:.0f}%" for k, v in gated.items() if (v.get("fell_pct") or 0) > 0]
        elif name in ("long", "small60"):  # every cell but the report-only conditions'
            gated = {k: v for k, v in cells.items() if k.split("/")[0] not in s.get("report_only", [])}
            problems += [f"{name} {k} fell {v['fell_pct']:.0f}%" for k, v in gated.items() if (v.get("fell_pct") or 0) > 0]
        else:
            gated = pp
            problems += [f"engage {k}: " + ", ".join(
                ([f"fell {v['fell_pct']:.0f}%"] if v.get("fell_pct") else [])
                + ([f"e-stop {v['estop_pct']:.0f}%"] if v.get("estop_pct") else [])
                + ([f"stance pitch {v.get('stance_pitch_range')} deg"] if not (v.get("fell_pct") or v.get("estop_pct")) else []))
                for k, v in pp.items() if not v.get("pass")]
        if s.get("no_estop"):
            problems += [f"{name} {k} e-stop {v['estop_pct']:.0f}%" for k, v in gated.items()
                         if (v.get("estop_pct") or 0) > 0]
    if missing:
        return NOT_RUN, "did not finish: " + "; ".join(missing), details
    return (FAIL if problems else PASS), ("; ".join(problems[:8]) + (" ..." if len(problems) > 8 else "")
                                          if problems else "no falls in the gated cells; every engage cell passed"), details


def check_planned(a, g, d: Path, export: Path):
    from evals.mujoco import common
    if not common.load_deploy_cfg(str(export))["arm_goals"]:
        return "skipped", "the export takes no arm goals", {}
    from evals.deploy.golem.planned_score import SCOPE
    rounds = a.planned_rounds or g["planned"]["rounds"]
    results = [check_golem(a, g, d, export, "planned", f"planned_{n}") for n in range(1, rounds + 1)]
    worst = next((status for status in (FAIL, NOT_RUN) if status in [r[0] for r in results]), PASS)
    return worst, f"{SCOPE} " + " ".join(f"Round {n}: {r[0]}, {r[1]}." for n, r in enumerate(results, 1)), {
        f"round_{n}": {"status": r[0], **r[2]} for n, r in enumerate(results, 1)}


def check_golem(a, g, d: Path, export: Path, part: str = "program", name: str = "golem"):
    out = empty_place(d / name)
    log = d / f"{name}.log"
    env = {"GOLEM": a.golem, "SCORE_PYTHON": sys.executable, "PART": part, "CONTROLLER": a.controller}
    if a.imu_calibration_file:
        env["IMU_CALIBRATION_FILE"] = str(Path(a.imu_calibration_file).resolve())
    code = run(["bash", HERE / "golem" / "run.sh", export, out], log, env=env)
    sj = out / "score.json"
    if not sj.is_file():
        return NOT_RUN, f"the GOLEM run did not reach its scoring (exit {code}): {tail(log)}", {}
    s = json.load(open(sj))
    if s.get("invalid"):   # the harness, not the policy (score.py, planned_score.py)
        return NOT_RUN, "the GOLEM run is INVALID (harness): " + "; ".join(s["invalid"])[:600], {
            "invalid": s["invalid"], "checks": s["checks"], "moves": s.get("moves")}
    failed = [c for c in s["checks"] if not c["pass"]]
    if s["passed"] and code != 0:   # the driver or a container failed, whatever was scored (run.sh exits 0 only when both went well)
        return NOT_RUN, f"the GOLEM run ended with exit {code} although its scoring passed: {tail(log)}", {"checks": s["checks"]}
    detail = "; ".join(f"{c['check']}: {c['detail']}" for c in failed)[:600] if failed else "every check passed"
    detail += "".join(f"; NOT CHECKED: {n}" for n in s.get("not_checked", []))
    # a mark nobody could judge is no pass
    status = FAIL if not s["passed"] else NOT_RUN if s.get("not_checked") else PASS
    return status, detail, {"checks": s["checks"], "moves": s.get("moves")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint")
    ap.add_argument("--export")
    ap.add_argument("--out")
    ap.add_argument("--skip", default="", help="Comma list of checks to leave out (reported as skipped, not a pass).")
    ap.add_argument("--only", default="", help="Comma list: run only these.")
    ap.add_argument("--gate", default=str(HERE / "gate.yaml"))
    ap.add_argument("--golem", default=os.environ.get("GOLEM", os.path.expanduser("~/GOLEM")))
    ap.add_argument("--isaac_python", default=isaac_python(),
                    help="The python parity runs in (default: $ISAAC_PYTHON, else conda's env_isaaclab).")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument("--drive", default="off", choices=["on", "off"],
                    help="The stress check with GOLEM's hip-roll drive model (on) or rigid joints (off).")
    ap.add_argument("--imu_calibration_file", default=None,
                    help="The robot's torso-IMU calibration for the GOLEM run (default: GOLEM's"
                         " <controller>/config/imu_calibration.yaml, as the node reads it).")
    ap.add_argument("--controller", default="golem_control", choices=["golem_control", "lmg_deploy"],
                    help="The whole-body controller the GOLEM runs start and parity compares; lmg_deploy only for a GOLEM that has it (46a8ce6d).")
    ap.add_argument("--mirrored_legs", action="store_true", help="The export's legs are the mean of the checkpoint's legs and their mirror image: parity"
                    " mirrors the checkpoint's legs the same way (parity.py).")
    ap.add_argument("--planned_rounds", type=int, default=0, help="Rounds of the planned moves (default: gate.yaml's).")
    COL.add_argument(ap)
    a = ap.parse_args()
    if not (a.checkpoint or a.export):
        ap.error("--checkpoint or --export")
    g = yaml.safe_load(open(a.gate))
    from evals.mujoco.policy import export_for
    if a.checkpoint:
        a.checkpoint = os.path.abspath(a.checkpoint)
        run_dir = runs.run_dir_of(a.checkpoint)
        export = Path(a.export).resolve() if a.export else export_for(
            a.checkpoint, outputs.eval_dir(runs.name(run_dir), "mujoco", "exports"))
        d = Path(a.out) if a.out else outputs.eval_dir(runs.name(run_dir), "deploy", f"gate_{runs.step_of(a.checkpoint)}")
    else:
        export = Path(a.export).resolve()
        if not a.out:
            ap.error("--out with --export")
        d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    for old in ("report.json", "report.md"):   # a gate stopped half-way leaves no verdict, not the one before
        empty_place(d / old)
    selected = [c for c in CHECKS if (not a.only or c in a.only.split(",")) and c not in a.skip.split(",")]
    fns = {"parity": check_parity, "stress": check_stress, "golem": check_golem, "planned": check_planned}
    results = {}
    for name in CHECKS:
        if name not in selected:
            results[name] = {"status": "skipped", "detail": "--skip / --only"}
            continue
        try:
            status, detail, extra = check_metric_code(d) if name == "metric_code" else fns[name](a, g, d, export)
        except Exception as e:  # noqa: BLE001  (a check's own failure to run is NOT RUN, with why)
            status, detail, extra = NOT_RUN, f"{type(e).__name__}: {e}", {}
        results[name] = {"status": status, "detail": detail, **extra}
        print(f"[gate] {name}: {status} — {detail}", flush=True)
    told = [c for c in results if not g.get(c, {}).get("decides", True) and results[c]["status"] != "skipped"]   # reported, no part of the verdict
    for c in told:
        results[c]["decides"] = False
    ran = [r["status"] for c, r in results.items() if r["status"] != "skipped" and c not in told]
    verdict = PASS if ran and all(s == PASS for s in ran) else FAIL
    golem_commit = subprocess.run(["git", "-C", a.golem, "rev-parse", "--short", "HEAD"], capture_output=True,
                                  text=True).stdout.strip()
    golem_branch = subprocess.run(["git", "-C", a.golem, "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                                  text=True).stdout.strip()
    report = {"verdict": verdict, "checkpoint": a.checkpoint, "export": str(export),
              "time": datetime.datetime.now().isoformat(timespec="seconds"), "code_commit": conditions.commit(),
              "golem": f"{golem_branch} {golem_commit}", "skipped": [c for c in CHECKS if c not in selected],
              "checks": results, "gate": g, "stress_drive": a.drive, "mujoco_colliders": a.colliders, "mujoco": MUJOCO}
    json.dump(report, open(d / "report.json", "w"), indent=1, default=str)
    lines = [f"# Deploy gate: {verdict}", "", f"Export `{export}`" + (f", checkpoint `{a.checkpoint}`" if a.checkpoint else ""),
             f"GOLEM {report['golem']}; code {report['code_commit']}; {report['time']}; stress hip-roll drive {a.drive}; MuJoCo {MUJOCO}, colliders {a.colliders}.",
             "" if not report["skipped"] else f"**Skipped (not judged): {', '.join(report['skipped'])}.**", "",
             *(f"**The verdict does not cover `{c}`: it ended {results[c]['status']} and is only reported (gate.yaml, {c}.decides).**" + (
                 f" {TOLD[c]}" if c in TOLD else "") + "\n" for c in told),
             "| Check | Result | Detail |", "| --- | --- | --- |"]
    lines += [f"| {k} | {'**' + v['status'] + '**' if v['status'] != PASS else v['status']}{' (reported only)' if k in told else ''} | {v['detail']} |"
              for k, v in results.items()]
    lines += ["", "Thresholds: evals/deploy/gate.yaml. Each check's output is in its folder beside this report."]
    open(d / "report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if verdict == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
