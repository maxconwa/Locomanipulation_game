"""The paper's MuJoCo evaluations of one checkpoint, over the reward-share grid: every scorecard the tables and the
lambda figures of the paper are built from (evals/paper/report.py builds them).

    python -m evals.paper.run --checkpoint <run>/checkpoints/agent_<N>.pt [--lambdas 0,0.5,1] [--workers 4]
        [--only locomotion,workspace,ik,crouch] [--quick] [--force] [--no_report]

Per checkpoint, in logs/evals/<run>/paper/<N>/ (one json + md each; a file that exists is not scored again):

  locomotion_L<l>           the paper's locomotion evaluation (Sec. LocoMotion): the legs scorecard on commands drawn
                            as training draws them, the arms held at rest with no upper-body policy, lambda_L = l
                            (1000 commands). One per lambda: the upper body's lambda has no part in it.
  arms_L<l>_U<u>            the workspace (standing) and loco-manipulation (walking) evaluations (Sec. Workspace,
                            LocoManipulation): the arms scorecard with the checkpoint's own legs, lambda_L = l and
                            lambda_U = u (1000 goals per phase). All pairs of the lambdas (nine by default).
  ik_L<l>                   the IK Upper baseline: the same with the base controller alone (no residual), lambda_L = l.
  crouch_L<l>_U<u>          the crouch test (evals/mujoco/arms/get_crouch.py) at each pair.

--quick: a few robots and goals per scorecard, into .../paper/<N>_quick/: a check that everything runs, not a result.
The sizes are evals/common/conditions.py's (the scorecards' defaults). CPU only.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # the repo root
from evals.common import outputs, runs  # noqa: E402

KINDS = ("locomotion", "workspace", "ik", "crouch")


def out_dir(checkpoint: str, quick: bool = False) -> str:
    """logs/evals/<run>/paper/<N>[_quick]."""
    name = runs.name(runs.run_dir_of(checkpoint))
    return str(outputs.eval_dir(name, "paper", f"{runs.step_of(checkpoint)}{'_quick' if quick else ''}"))


def share(legs: float, arms: float) -> str:
    """--reward_share's value: v when both are equal, else legs/arms."""
    return f"{legs:g}" if legs == arms else f"{legs:g}/{arms:g}"


def jobs(checkpoint: str, lambdas: list[float], base: str, kinds: set[str], quick: bool) -> list[tuple[str, list[str]]]:
    """(out base, command) per scorecard, the cheap ones first."""
    # the paper's numbers are with the MJCF's own colliders and the earlier seeding
    py, ck = sys.executable, ["--checkpoint", checkpoint, "--colliders", "old", "--seeding", "offset"]
    small_arms = ["--num_envs", "8", "--goals", "4"] if quick else []
    small_legs = ["--num_envs", "8", "--segments_per_env", "3"] if quick else []
    out = []
    if "locomotion" in kinds:
        out += [(f"{base}/locomotion_L{lg:g}", [py, "-m", "evals.mujoco.legs.get_scorecard", *ck, "--training_commands",
                                                "--reward_share", share(lg, lg), *small_legs]) for lg in lambdas]
    if "crouch" in kinds:
        out += [(f"{base}/crouch_L{lg:g}_U{am:g}", [py, "-m", "evals.mujoco.arms.get_crouch", *ck, "--reward_share",
                                                    share(lg, am), *(["--num_envs", "8", "--repeats", "1"] if quick else [])])
                for lg in lambdas for am in lambdas]
    if "ik" in kinds:
        out += [(f"{base}/ik_L{lg:g}", [py, "-m", "evals.mujoco.arms.get_scorecard", *ck, "--legs_checkpoint", "same",
                                        "--ik_only", "--reward_share", share(lg, lg), *small_arms]) for lg in lambdas]
    if "workspace" in kinds:
        out += [(f"{base}/arms_L{lg:g}_U{am:g}", [py, "-m", "evals.mujoco.arms.get_scorecard", *ck, "--legs_checkpoint",
                                                  "same", "--reward_share", share(lg, am), *small_arms])
                for lg in lambdas for am in lambdas]
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--lambdas", default="0,0.5,1", help="Comma list: lambda_L and lambda_U each take every value.")
    p.add_argument("--only", default=",".join(KINDS), help=f"Comma list of {', '.join(KINDS)}.")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--quick", action="store_true", help="A few robots and goals: a check that everything runs.")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no_report", action="store_true", help="Do not build the tables and figures at the end.")
    a = p.parse_args()
    checkpoint = os.path.abspath(a.checkpoint)
    lambdas = [float(v) for v in a.lambdas.split(",")]
    kinds = set(a.only.split(","))
    if kinds - set(KINDS):
        p.error(f"--only: unknown {sorted(kinds - set(KINDS))}")
    base = out_dir(checkpoint, a.quick)
    os.makedirs(base, exist_ok=True)
    todo = jobs(checkpoint, lambdas, base, kinds, a.quick)
    failed = []
    for i, (out, cmd) in enumerate(todo, 1):
        if os.path.isfile(out + ".json") and not a.force:
            print(f"[paper] {i}/{len(todo)} cached: {os.path.basename(out)}", flush=True)
            continue
        print(f"[paper] {i}/{len(todo)} {os.path.basename(out)}", flush=True)
        cmd = cmd + ["--out", out, "--workers", str(a.workers)] + (["--force"] if a.force else [])
        with open(out + ".log", "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        if rc != 0 or not os.path.isfile(out + ".json"):
            failed.append(os.path.basename(out))
            print(f"[paper]   failed (exit {rc}): see {out}.log", flush=True)
    print(f"[paper] {len(todo) - len(failed)} of {len(todo)} scorecards in {base}" + (f"; failed: {failed}" if failed else ""))
    if not a.no_report:
        from evals.paper import report
        report.build(checkpoint, quick=a.quick)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
