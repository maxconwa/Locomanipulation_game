"""The Skills-v0 acceptance bar on GOLEM's real skill goals, per checkpoint: c6's real-skills replay
(evals.mujoco.arms.get_skill_replay, which exports the checkpoint itself) free-standing, with the arms policy and with
its residual 0 (the base controller alone), the goals reactive (each held until GoalJudge's verdict or its timeout:
how the skills wait in deployment) and at the recorded holds (the skills' pace), the solve's limits the export's.

Reached is GoalJudge's (each grasp frame within 15 mm / 0.1 rad for 0.5 s) over every replayed goal. The bar (12-15,
Max: the arms judged with time): free, residual on, reactive > 91% and no fall in either residual-on replay. Holds
(the recorded upper_ik pace) is reported as speed and does not gate (12-13's bar also asked holds > 53%). Both
timings keep the residual-0 column beside the residual-on one (the paper's comparison).

    python -m evals.mujoco.arms.skills_acceptance --checkpoint <run>/checkpoints/agent_<N>.pt
    python -m evals.mujoco.arms.skills_acceptance --run <run> --every 50000      # every checkpoint near a multiple
                                                                                  # of 50k steps not yet scored

--drive on: the replay with the robot's hip-roll drive (evals/mujoco/drive.py; GOLEM's sim's default), into its own
skills_acceptance_drive.{jsonl,md}; off (default): rigid joints, as the bar was set.

Appends one row per checkpoint to logs/evals/<run>/mujoco/arms/skills_acceptance[_drive].{jsonl,md}; each row records
the torch version (the networks' rounding moves an 11 s rollout by ~cm between torch 2.4 and 2.7). CPU only (MuJoCo);
needs get_skill_replay (fix/settle-diag) and a mujoco python (CL_ASSETS_DIR set as for the other MuJoCo evals).
"""

from __future__ import annotations

import argparse
import shlex
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from evals.common import conditions as C  # noqa: E402
from evals.common import outputs  # noqa: E402
from evals.mujoco import colliders as COL  # noqa: E402
BAR = {"reactive": 0.91}
"""The bar: residual on, reactive above this, and no falls in the residual-on replays (reactive and holds)."""
GOALS = outputs.SKILL_GOALS  # GOLEM's skill_goals.npz (evals/common/outputs.py)


def step_of(path: Path) -> int:
    m = re.search(r"agent_(\d+)\.pt$", path.name)
    if not m:
        raise ValueError(f"{path}: not an agent_<step>.pt checkpoint")
    return int(m.group(1))


def replay(checkpoint: Path, timing: str, a) -> dict:
    """Run the replay for one timing; {residual: (reached, goals, falls)} and {residual: {kind: (the smallest margin
    deg, its joint)}} (kind: clip, the target clip; estop, GOLEM's e-stop) from its 'all' row."""
    cmd = [sys.executable, "-m", "evals.mujoco.arms.get_skill_replay", "--checkpoint", str(checkpoint),
           "--goals", a.goals, "--seq", a.seq, "--mode", "free", "--residual", "on,0", "--timing", timing,
           "--workers", str(a.workers), "--drive", a.drive, "--colliders", a.colliders] + shlex.split(a.replay_args)
    print("[acceptance]", " ".join(cmd), flush=True)
    out = subprocess.run(cmd, cwd=a.repo, capture_output=True, text=True)
    if out.returncode != 0:
        sys.stderr.write(out.stdout[-4000:] + out.stderr[-4000:])
        raise RuntimeError(f"get_skill_replay failed ({timing}) on {checkpoint}")
    written = re.findall(r"\[evals\] wrote (\S+)\.json", out.stdout)
    if not written:
        raise RuntimeError(f"get_skill_replay wrote no json ({timing}) on {checkpoint}")
    res = json.load(open(written[-1] + ".json"))
    rates, margins = {}, {}
    for residual in ("on", "0"):
        rows = res["results"][f"free_residual_{residual}"]["per_goal"]
        row = next(r for r in rows if r["goal"] == "all") if len(rows) > 1 else rows[0]
        rates[residual] = (row["reached_deploy"], row["episodes"], row["falls"])
        margins[residual] = {kind: (row.get(f"{kind}_margin_deg"), row.get(f"{kind}_margin_joint"))
                             for kind in ("clip", "estop")}
    return {"rates": rates, "margins": margins, "json": written[-1] + ".json"}


def score(checkpoint: Path, a) -> dict:
    import torch
    row = {"checkpoint": str(checkpoint), "step": step_of(checkpoint), "goals": a.goals, "seq": a.seq, "drive": a.drive,
           "colliders": a.colliders, "torch": torch.__version__}
    for timing in ("reactive", "holds"):
        r = replay(checkpoint, timing, a)
        for residual, (hit, n, falls) in r["rates"].items():
            row[f"{timing}_{residual}"] = hit / n if n else float("nan")
            row[f"{timing}_{residual}_n"] = n
            row[f"{timing}_{residual}_falls"] = falls
            for kind, (deg, joint) in r["margins"][residual].items():
                row[f"{timing}_{residual}_{kind}_margin_deg"], row[f"{timing}_{residual}_{kind}_margin_joint"] = deg, joint
        row[f"{timing}_json"] = r["json"]
    row["pass"] = passes(row)
    return row


def passes(row: dict) -> bool:
    """The bar (module doc) on a scored row: residual on, reactive > BAR['reactive'] and no fall."""
    return row["reactive_on"] > BAR["reactive"] and row["reactive_on_falls"] + row["holds_on_falls"] == 0


TAG = ""  # the --replay_args tag (main sets it): rows with replay options go to their own files


def stem(drive: str) -> str:
    return "skills_acceptance" + ("_drive" if drive == "on" else "") + C.colliders_suffix(COL.selected()) + TAG


def write(run_dir: Path, row: dict):
    out = REPO / "logs" / "evals" / run_dir.name / "mujoco" / "arms"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{stem(row['drive'])}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    md = out / f"{stem(row['drive'])}.md"
    if not md.exists():
        md.write_text(
            "# Skills-v0 acceptance: real skills replay, free-standing, GoalJudge 15 mm / 0.1 rad"
            + (", the hip-roll drive model" if row["drive"] == "on" else "") + "\n\n"
            f"Bar: residual on, reactive > {100 * BAR['reactive']:.0f}% and 0 falls. Speed (the recorded holds' pace) is "
            "reported, not gating. Residual 0: the base controller alone (the reference).\n\n"
            "| step | reactive on | reactive 0 | speed on | speed 0 | falls (on: reactive / speed) | pass |\n"
            "|---|---|---|---|---|---|---|\n")
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    with open(md, "a") as f:
        f.write(f"| {row['step']} | {pct(row['reactive_on'])} | {pct(row['reactive_0'])} | {pct(row['holds_on'])} | "
                f"{pct(row['holds_0'])} | {row['reactive_on_falls']} / {row['holds_on_falls']} | "
                f"{'PASS' if row['pass'] else 'fail'} |\n")
    print(f"[acceptance] step {row['step']}: reactive {pct(row['reactive_on'])} (base {pct(row['reactive_0'])}), "
          f"speed {pct(row['holds_on'])} (base {pct(row['holds_0'])}), falls {row['reactive_on_falls']} / "
          f"{row['holds_on_falls']}, min margin (on, reactive / speed) to the e-stop "
          f"{row.get('reactive_on_estop_margin_deg')} ({row.get('reactive_on_estop_margin_joint')}) / "
          f"{row.get('holds_on_estop_margin_deg')} ({row.get('holds_on_estop_margin_joint')}) deg, to the clip "
          f"{row.get('reactive_on_clip_margin_deg')} / {row.get('holds_on_clip_margin_deg')} deg: "
          f"{'PASS' if row['pass'] else 'fail'}"
          f" -> {md}", flush=True)


def scored_steps(run_dir: Path, drive: str) -> set[int]:
    path = REPO / "logs" / "evals" / run_dir.name / "mujoco" / "arms" / f"{stem(drive)}.jsonl"
    if not path.exists():
        return set()
    return {json.loads(line)["step"] for line in open(path) if line.strip()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", help="One checkpoint (agent_<step>.pt).")
    p.add_argument("--run", help="A run folder: its checkpoints nearest each multiple of --every not yet scored.")
    p.add_argument("--every", type=int, default=50_000, help="Env steps between scored checkpoints (--run).")
    p.add_argument("--goals", default=GOALS, help="GOLEM's skill_goals.npz.")
    p.add_argument("--seq", default="left_only", help="The skill sequence whose runs are replayed.")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--repo", default=str(REPO), help="The checkout whose get_skill_replay runs (default: this one).")
    p.add_argument("--replay_args", default="",
                   help="Extra get_skill_replay options, e.g. '--posture_hold_mm 5' (evaluation-only guards).")
    p.add_argument("--drive", default="off", choices=["on", "off"],
                   help="on: the replay with the robot's hip-roll drive model (its own files); off: rigid joints.")
    COL.add_argument(p)
    a = p.parse_args()
    outputs.need(a.goals, "GOLEM's skill goals (--goals)")
    global TAG
    TAG = "".join("_" + re.sub(r"[^A-Za-z0-9.]+", "", x) for x in shlex.split(a.replay_args))
    if bool(a.checkpoint) == bool(a.run):
        p.error("give --checkpoint or --run")
    if a.checkpoint:
        ckpt = Path(a.checkpoint).resolve()
        write(ckpt.parents[1], score(ckpt, a))
        return
    run_dir = Path(a.run).resolve()
    ckpts = {step_of(c): c for c in (run_dir / "checkpoints").glob("agent_*.pt")}
    if not ckpts:
        sys.exit(f"no checkpoints in {run_dir}/checkpoints")
    done = scored_steps(run_dir, a.drive)
    targets = sorted({min(ckpts, key=lambda s: abs(s - k * a.every))
                      for k in range(1, max(ckpts) // a.every + 1)})
    for step in targets:
        if step not in done:
            write(run_dir, score(ckpts[step], a))


if __name__ == "__main__":
    main()
