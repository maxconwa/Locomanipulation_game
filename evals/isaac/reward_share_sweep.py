"""The reward-share sweep: a two-agent checkpoint's legs and arms scorecards with both lambdas pinned at each value
(default 0, 0.5, 1), one Isaac process per scorecard.

    python -m evals.isaac.reward_share_sweep --checkpoint <run>/checkpoints/agent_<N>.pt [--values 0,0.5,1]
        [--grid] [--bodies legs,arms] [--no_reference] [any other option or override, passed to every scorecard]

--grid: every (lambda_legs, lambda_arms) pair of the values (3 x 3 by default) instead of both at each value; the
equal pairs keep the _share<v> names; --skip_equal leaves them out (a --checkpoint scorecard scores again even when
its file exists, so after a plain sweep this saves rescoring the diagonal).

The legs scorecards hold the arms at rest; the arms scorecards run the checkpoint's own legs on the free pelvis
(--reward_share implies --legs_checkpoint same).

Writes the scorecards' usual files with a _share<v> suffix (evals/isaac/{legs,arms}/get_scorecard.py --reward_share)
and lists what ran. Before each arms scorecard, its IK-only reference at the same lambda (--ik_only: zero arms
actions, the same legs), as get_scorecard --run does; --no_reference skips it. Options only one body's
scorecard has (--goals, --segments_per_env, ...) must go with --bodies of that body alone: the other scorecard would
take them for Hydra overrides and stop.
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # the repo root

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--values", default="0,0.5,1", help="Comma list of lambdas, both agents' pinned to each.")
parser.add_argument("--bodies", default="legs,arms")
parser.add_argument("--grid", action="store_true", help="Every (legs, arms) pair of the values, not both equal.")
parser.add_argument("--skip_equal", action="store_true", help="With --grid: leave out the pairs with legs == arms.")
parser.add_argument("--no_reference", action="store_true", help="No IK-only reference before the arms scorecards.")


def main() -> int:
    args, passthrough = parser.parse_known_args()
    values = [float(v) for v in args.values.split(",")]
    pairs = [(lg, am) for lg in values for am in values if not (args.skip_equal and lg == am)] if args.grid \
        else [(v, v) for v in values]
    code, written = 0, []
    for body in args.bodies.split(","):
        module = f"evals.isaac.{body}.get_scorecard"
        for lg, am in pairs:
            v = f"{lg:g}" if lg == am else f"{lg:g}/{am:g}"
            base = [sys.executable, "-m", module, "--checkpoint", args.checkpoint, "--reward_share", v] + passthrough
            passes = [("", base)]
            if body == "arms" and not args.no_reference:
                passes.insert(0, (" IK-only reference", base + ["--ik_only"]))
            for label, cmd in passes:
                print(f"[sweep] {' '.join(cmd)}", flush=True)
                rc = subprocess.call(cmd)
                code |= rc != 0
                written.append((body + label, v, rc))
    print("\n[sweep] done:")
    for body, v, rc in written:
        print(f"  {body} lambda (legs/arms) {v}: {'ok' if rc == 0 else f'exit {rc}'}")
    return 1 if code else 0


if __name__ == "__main__":
    sys.exit(main())
