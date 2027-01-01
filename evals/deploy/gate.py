"""The deploy gate: is an export ready for the robot? Runs every deploy check, judges each against gate.yaml, and
writes one report: PASS only if every check that decides ran and passed (a check that could not run is NOT RUN, and fails; a
gate with such a check left out is INCOMPLETE, whatever the others say).

    python -m evals.deploy.gate --checkpoint <run>/checkpoints/agent_<N>.pt [--skip golem,parity,...] [--only ...]
    python -m evals.deploy.gate --export <export dir> --out <dir> --only golem,planned     (on another computer: see --take)

Checks (gate.yaml has their thresholds):
  metric_code  test_sportmode_metrics.py: the GOLEM part's metric code reproduces the sport-mode report (CPU; it reads the robot's
               sport-mode recordings)
  parity       parity.py: GOLEM's whole-body controller against the training env, step by step; a controller that refuses the
               export fails (PhysX, GPU; --isaac_python). What it leaves out is named in its line
  stress       stress_physx.py: the checkpoint in PhysX on a harder robot than it will meet, and light
               pushes. None of GOLEM's code: it says something about the controller that will run only when parity passes (GPU)
  golem        golem/run.sh: the export under GOLEM's controller in its RoboCasa sim, THE command program and arm goals sent
               straight to the policy (docker, GPU)
  planned      golem/run.sh with PART=planned: arm moves golem_skills plans through golem_ompl, some round a cube; the arms must
               stay by the path that was checked, in every round (docker, GPU). Not the last approach to an object, the descent
               or the lift, which golem_skills does not plan. Skipped for an export that takes no arm goals

The export it makes (<out>/lmg_h12) is the folder to put into GOLEM: the exporter's files with what GOLEM's policy in use has set by hand
(staged()); the report names what was taken over. parity and stress switch the arms' residual off when the export has it off.

A check is judged only by what its own program wrote in this run and only if that ended well: an earlier run's folder of a
check is moved beside it first (<check>.before_<time>), and PASS needs exit 0. A mark that could not be judged because the
controller lacks what it is about (golem_control without an arm guard) makes its check NOT RUN, never PASS; so does a mark that
gate.yaml does not set yet. A check with "decides: false" in gate.yaml runs and is reported, but is no part of the verdict; the
report says so above its table.

Uses ~/GOLEM as checked out ($GOLEM); the report records its commit. Writes logs/evals/<run>/deploy/gate_<N>/
(report.md, report.json, lmg_h12/, each check's own folder and log); exit 0 on PASS, 1 otherwise. Run from the repo root with
Isaac Lab's python (it has all that the checks need).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # the repo root
from evals.deploy.export_cfg import load_deploy_cfg, read_prepose_ranges  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CHECKS = ("metric_code", "parity", "stress", "golem", "planned")
PASS, FAIL, NOT_RUN, INCOMPLETE = "PASS", "FAIL", "NOT RUN", "INCOMPLETE"
DEPLOYED = "core_ws/src/golem_control/policies/lmg_h12"  # in GOLEM: the policy in use
METRIC_CODE = {  # sha256 of what metric_code checks, as at 9910248, before it moved here
    "sportmode.py": "d0fc742bbbd9eae956820fba3788096a851ce10ea874fc1cd5fc63fcd92873dc",
    "legs_metrics.py": "220b5404e9bedd0ab16f14e9e08c002a123061ffb2c62553ae44c92dfaea4ef7"}
# what a verdict without the part must not be taken for
TOLD = {"planned": "A PASS says nothing about whether the arms keep to a planned path, or stay clear of what the path was planned around. Read the "
                   "part's own page also for falls, faults and late control ticks."}


def isaac_python() -> str:
    """$ISAAC_PYTHON, else the Isaac Lab 3.1 in the home folder, else this python."""
    there = os.path.expanduser("~/isaaclab_3_1/IsaacLab/.venv/bin/python")
    return os.environ.get("ISAAC_PYTHON") or (there if os.path.isfile(there) else sys.executable)


def isaac_env() -> dict:
    """PYTHONPATH for the Isaac programs: this checkout's package first, whatever checkout is installed."""
    paths = [str(REPO / "source" / "locomanipulation_game"), os.path.expanduser("~/isaaclab_3_1/lib"), os.environ.get("PYTHONPATH", "")]
    return {"PYTHONPATH": os.pathsep.join(p for p in paths if p and (os.pathsep in p or os.path.isdir(p)))}


def commit(repo) -> str:
    """The checkout's branch and commit, with -dirty when tracked files were changed."""
    git = lambda *args: subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()  # noqa: E731
    dirty = "-dirty" if git("status", "--porcelain", "--untracked-files=no") else ""
    return f"{git('rev-parse', '--abbrev-ref', 'HEAD')} {git('rev-parse', '--short', 'HEAD')}{dirty}"


def fingerprint(export: Path) -> str:
    """One hash over an export folder's files: two gate reports with the same one judged the same policy and settings."""
    total = hashlib.sha256()
    for f in sorted(p for p in Path(export).iterdir() if p.is_file()):
        total.update(f"{f.name} {hashlib.sha256(f.read_bytes()).hexdigest()}\n".encode())
    return total.hexdigest()


def staged(checkpoint: str, out: Path, deployed: Path, residual: str) -> list[str]:
    """Export checkpoint into out (lmg_h12) as GOLEM can run it, and say what was taken over from the policy GOLEM has in use (deployed): the keys of
    its h12.yaml that the exporter's template lacks (GOLEM refuses an export without them) and, with residual "as_deployed", the arms'
    learned correction switched off if it is off there."""
    empty_place(out)
    subprocess.run([sys.executable, str(REPO / "scripts/skrl/export_marl.py"), "--checkpoint", checkpoint, "--out", str(out)], check=True)
    settings = yaml.safe_load((out / "h12.yaml").read_text())
    used = yaml.safe_load((deployed / "h12.yaml").read_text())
    by_hand = {k: v for k, v in used.items() if k not in settings and k != "prepose_ranges"}
    starts = read_prepose_ranges(Path(checkpoint).parents[1])   # the policy's own, not the last one's
    with open(out / "h12.yaml", "a") as f:
        f.write("# set by hand in GOLEM's policy before this one\n" + yaml.safe_dump(by_hand, sort_keys=False)
                + "# the starts this run trained from (its params/env.yaml, events.prepose joint_ranges)\n" + yaml.safe_dump({"prepose_ranges": starts}, sort_keys=False))
    told = [f"{', '.join(by_hand)} from GOLEM's h12.yaml"] if by_hand else []
    other = [n for n, v in starts.items() if not np.allclose(v, used["prepose_ranges"].get(n, [np.nan] * 2))]
    if other:
        told.append(f"NOTE: trained from other starts than GOLEM's policy ({', '.join(other)}): its own are in the export")
    last, export = (yaml.safe_load((folder / "export.yaml").read_text()) for folder in (deployed, out))
    ends = max(abs(a - b) for k in ("low", "high") for a, b in zip(last["arm_ik"]["solve"][k], export["arm_ik"]["solve"][k]))
    if "arm_range" in by_hand and ends > 1e-6:
        told.append(f"NOTE: arm_range was chosen for GOLEM's policy, whose joint ends are up to {ends:.3f} rad from this one's")
    scales = last.get("arm_residual_scales") or [1.0]
    if residual == "as_deployed" and not any(scales):
        export["arm_residual_scales"] = [0.0] * len(export["arm_residual_scales"])
        export["source"]["note"] = "arm residual off (arm_residual_scales 0; the checkpoint trained with it on)"
        (out / "export.yaml").write_text(yaml.safe_dump(export, sort_keys=False))
        told.append("the arms' learned correction off, as in GOLEM's policy")
    return told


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
        same = all(hashlib.sha256((HERE / "golem" / f).read_bytes()).hexdigest() == h for f, h in METRIC_CODE.items())
        return NOT_RUN, "the sport-mode analysis dir (bags) is not on this machine" + (
            "; the code it checks (sportmode.py, legs_metrics.py) is byte for byte that of 9910248" if same else ""), {}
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
                "--solve_fail_share", g["parity"]["solve_fail_share"], "--out", out, *as_exported(export), *(["--mirrored_legs"] if a.mirrored_legs else [])], log,
               env=isaac_env())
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


def over_marks(found: dict, marks: dict) -> tuple[list[str], list[str]]:
    """(what is over its mark, the marks that are not set) of one part of the stress check. A value that is missing or not a number is over."""
    over, unset = [], []
    for key, most in marks.items():
        value = found.get(key)
        if most is None:
            unset.append(key)
        elif value is None or not math.isfinite(value) or value > most:
            over.append(f"{key} {value if value is None else format(value, '.4g')} (at most {most:g})")
    return over, unset


def check_stress(a, g, d: Path, export: Path):
    if a.checkpoint is None:
        return NOT_RUN, "stress needs the checkpoint (--checkpoint)", {}
    if a.mirrored_legs:
        return NOT_RUN, "stress runs the checkpoint's own legs, not their mean with the mirror image", {}
    s = g["stress"]
    made_from = Path(yaml.safe_load((export / "export.yaml").read_text())["source"]["checkpoint"])
    if made_from.name != Path(a.checkpoint).name or made_from.parents[1].name != Path(a.checkpoint).parents[1].name:
        return NOT_RUN, f"the export was made from {made_from}, not from {a.checkpoint}", {}
    same = ["--checkpoint", a.checkpoint, "--engine", "physx", "--headless", "--seed", a.seed]
    results, missing, problems, unset = {}, [], [], []

    def job(name: str, condition: str, args: list):
        """The parts' results, or None with why in missing: it did not finish, or not on gate.yaml's robot or hand goals."""
        out = empty_place(d / f"stress_{name}")
        code = run([a.isaac_python, "-m", "evals.deploy.stress_physx", *same, "--condition", condition, "--out", out, *args, *as_exported(export)],
                   d / f"stress_{name}.log", env=isaac_env())
        if code != 0 or not (out / "stress.json").is_file():
            missing.append(f"{name} (exit {code}: {tail(d / f'stress_{name}.log', 1)})")
            return None
        result = json.load(open(out / "stress.json"))
        want = {**s["robot"], **s["robot_in"].get(condition, {})}
        if result["robot"] != want:
            missing.append(f"{name} ran on another robot: " + ", ".join(f"{k} {result['robot'].get(k)}, not {v}" for k, v in want.items() if result["robot"].get(k) != v))
            return None
        if s["goal_pool_sum"] is None:
            unset.append(f"goal_pool_sum (here {result['goal_pool_sum']})")
        elif abs(result["goal_pool_sum"] - s["goal_pool_sum"]) > 0.01:
            missing.append(f"{name} drew its hand goals from another pool ({result['goal_pool_sum']}, not {s['goal_pool_sum']})")
            return None
        return result["parts"]
    for condition, parts in s["marks"].items():
        found = job(condition, condition, ["--num_envs", s["num_envs"], "--goals", s["goals"]])
        if found is None:
            continue
        found = results[condition] = {**found.pop("engage", {}), **found}
        for part, marks in parts.items():
            over, open_marks = over_marks(found.get(part, {}), marks)
            problems += [f"{condition} {part}: {o}" for o in over]
            unset += [f"{condition} {part} {k}" for k in open_marks]
    light = s["pushes"]
    found = job("pushes", "nominal", ["--parts", "pushes", "--num_envs", light["num_envs"], "--max_push_n", max(light["falls"])])
    if found is not None:
        levels = results["pushes"] = {int(k): v for k, v in found["pushes"].items()}
        for force, most in light["falls"].items():
            over, open_marks = over_marks(levels.get(int(force), {}), {"falls": most})
            problems += [f"push {force} N: {o}" for o in over]
            unset += [f"push {force} N" for _ in open_marks]
    unset = list(dict.fromkeys(unset))
    hands = {c: {how: results[c].get(f"hands_{how}", {}).get("end_pos_err_mean_mm") for how in ("standing", "walking")}
             for c in results if c != "pushes"}
    told = "hand error standing / walking, mm: " + ", ".join(
        f"{c} {' / '.join('?' if v is None else f'{v:.1f}' for v in h.values())}" for c, h in hands.items())
    details = {"results": results, "over": problems, "marks_not_set": unset}
    if problems:
        return FAIL, "; ".join(problems[:10]) + (f" ... and {len(problems) - 10} more" if len(problems) > 10 else "") + (
            f"; did not finish: {'; '.join(missing)}" if missing else "") + f". {told}", details
    if missing or unset:
        return NOT_RUN, "; ".join([*(f"did not finish: {m}" for m in missing), *([f"marks not set in gate.yaml: {', '.join(unset)}"] if unset else [])]) + f". {told}", details
    return PASS, f"every mark met. {told}", details


def check_planned(a, g, d: Path, export: Path):
    if not load_deploy_cfg(str(export))["arm_goals"]:
        return "skipped", "the export takes no arm goals", {}
    from evals.deploy.golem.planned_score import SCOPE
    rounds = a.planned_rounds or g["planned"]["rounds"]
    results = [check_golem(a, g, d, export, "planned", f"planned_{n}") for n in range(1, rounds + 1)]
    worst = next((status for status in (FAIL, NOT_RUN) if status in [r[0] for r in results]), PASS)
    return worst, f"{SCOPE} " + " ".join(f"Round {n}: {r[0]}, {r[1]}." for n, r in enumerate(results, 1)), {
        f"round_{n}": {"status": r[0], **r[2]} for n, r in enumerate(results, 1)}


def check_golem(a, g, d: Path, export: Path, part: str = "program", name: str = "golem"):
    if part == "program" and load_deploy_cfg(str(export)).get("waypoint"):
        return NOT_RUN, "the export is a pose policy, and golem/drive.py orders velocities only", {}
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
                    help="The python parity and stress run in (default: $ISAAC_PYTHON, else ~/isaaclab_3_1's, else this one).")
    ap.add_argument("--residual", choices=["as_deployed", "as_trained"], default="as_deployed",
                    help="The arms' learned correction in the export: as in GOLEM's policy in use (off there: off here), or as trained.")
    ap.add_argument("--take", default=None, help="Another gate's report.json (--export <this gate's export folder> on another computer): its"
                    " results stand for the checks left out here. Refused unless it judged the same export.")
    ap.add_argument("--seed", type=int, default=42, help="The stress check's seed; gate.yaml's marks are for 42.")
    ap.add_argument("--imu_calibration_file", default=None,
                    help="The robot's torso-IMU calibration for the GOLEM run (default: GOLEM's"
                         " <controller>/config/imu_calibration.yaml, as the node reads it).")
    ap.add_argument("--controller", default="golem_control", choices=["golem_control", "lmg_deploy"],
                    help="The whole-body controller the GOLEM runs start and parity compares; lmg_deploy only for a GOLEM that has it (46a8ce6d).")
    ap.add_argument("--mirrored_legs", action="store_true", help="The export's legs are the mean of the checkpoint's legs and their mirror image: parity"
                    " mirrors the checkpoint's legs the same way (parity.py).")
    ap.add_argument("--planned_rounds", type=int, default=0, help="Rounds of the planned moves (default: gate.yaml's).")
    a = ap.parse_args()
    if not (a.checkpoint or a.export):
        ap.error("--checkpoint or --export")
    g = yaml.safe_load(open(a.gate))
    told_export = []
    if a.checkpoint:
        a.checkpoint = os.path.abspath(a.checkpoint)
        step = re.search(r"(\d+)\.pt$", a.checkpoint)
        d = Path(a.out) if a.out else REPO / "logs/evals" / Path(a.checkpoint).parents[1].name / "deploy" / f"gate_{step.group(1) if step else Path(a.checkpoint).stem}"
    elif not a.out:
        ap.error("--out with --export")
    else:
        d = Path(a.out)
    d = d.resolve()
    d.mkdir(parents=True, exist_ok=True)
    for old in ("report.json", "report.md"):   # a gate stopped half-way, in the export too, leaves no verdict, not the one before
        empty_place(d / old)
    if a.export:
        export = Path(a.export).resolve()
    else:
        export = d / "lmg_h12"
        told_export = staged(a.checkpoint, export, Path(a.golem) / DEPLOYED, a.residual)
    selected = [c for c in CHECKS if (not a.only or c in a.only.split(",")) and c not in a.skip.split(",")]
    fns = {"parity": check_parity, "stress": check_stress, "golem": check_golem, "planned": check_planned}
    print_of = fingerprint(export)
    taken = {}
    if a.take:
        other = json.load(open(a.take))
        if other.get("export_sha256") != print_of:
            raise SystemExit(f"{a.take} judged another export ({other.get('export_sha256')}), not this one ({print_of})")
        for what, there, here in (("GOLEM", other["golem"], commit(a.golem)), ("this code", other["code_commit"], commit(REPO))):
            there, here = there.split()[-1], here.split()[-1]   # the commit: the branch may be called otherwise
            if there != here or here.endswith("-dirty"):
                raise SystemExit(f"{a.take} used {what} at {there}, here it is at {here}: both parts of a gate need the same, committed")
        if other["gate"] != json.loads(json.dumps(g)) or other["controller"] != a.controller:
            raise SystemExit(f"{a.take} was judged by other marks or with another controller")
        # the GOLEM runs only: parity and stress are what ties the export to the checkpoint, and belong to one gate
        taken = {c: v for c, v in other["checks"].items() if v["status"] != "skipped" and c in ("golem", "planned")}
    results = {}
    for name in CHECKS:
        if name not in selected:
            results[name] = {"status": "skipped", "detail": "--skip / --only"}
            if name in taken:
                results[name] = {**taken[name], "detail": f"[{a.take}] {taken[name]['detail']}"}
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
    left = [c for c in CHECKS if results[c]["status"] == "skipped" and results[c]["detail"] == "--skip / --only" and g.get(c, {}).get("decides", True)]
    verdict = FAIL if any(s != PASS for s in ran) else INCOMPLETE if left or not ran else PASS
    report = {"verdict": verdict, "checkpoint": a.checkpoint, "export": str(export),
              "time": datetime.datetime.now().isoformat(timespec="seconds"), "code_commit": commit(REPO), "controller": a.controller, "seed": a.seed, "export_sha256": print_of, "taken_over": told_export,
              "golem": commit(a.golem), "taken_from": a.take and {"report": a.take, "golem": other["golem"], "code_commit": other["code_commit"]},
              "skipped": [c for c in CHECKS if results[c]["status"] == "skipped"], "checks": results, "gate": g}
    json.dump(report, open(d / "report.json", "w"), indent=1, default=str)
    lines = [f"# Deploy gate: {verdict}", "", f"Export `{export}`" + (f", checkpoint `{a.checkpoint}`" if a.checkpoint else ""),
             f"GOLEM {report['golem']}; code {report['code_commit']}; {report['time']}; export sha256 {print_of[:16]}.",
             *([f"Taken over into the export: {'; '.join(told_export)}."] if told_export else []),
             *([f"Checks from `{a.take}`: GOLEM {other['golem']}; code {other['code_commit']}."] if a.take else []),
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
