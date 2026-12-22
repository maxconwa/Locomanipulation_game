"""Tune IKPlusPrediction (variants.py PREDICTION) on WalkingSteadyHand's program with TUNING_SEED's episodes, which no test
uses, one part after the other: the acceleration's gain, the lead, the gait correction's gain and lead. Lowest mean of the walk and turn groups' p95 error, relative to
plain ik, among settings whose p95 shake is no more than 5% above ik's in either group.

    python -m evals.mujoco.arms.tune_prediction --export <dir> --out <file.json> [--episodes 32] [--workers 12]
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ACCELS = (0.5, 1.0, 1.5, 2.0)
LEADS = (0.02, 0.04)  # 0.06-0.12 s were worse still (2026-12-21): the gyro's 8 Hz low-pass is late
GAINS, GAIT_LEADS = (0.05, 0.1, 0.2), (0.12, 0.16, 0.20, 0.24, 0.28)


def main() -> int:
    from evals.mujoco.arms import variants as V
    from evals.mujoco.arms import walking_steady_hand as W
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    export, rows = os.path.abspath(a.export), []
    with ProcessPoolExecutor(a.workers) as pool:
        def score(variant, prediction=None):
            r = W.summarise(list(pool.map(W.job, [(e, export, export, variant, V.TUNING_SEED, prediction) for e in range(a.episodes)])))
            rows.append({"variant": variant, "prediction": prediction, **r})
            return r
        base = score("ik")

        def cost(r):
            e, s = ([r["groups"][g][k] / base["groups"][g][k] for g in ("walk", "turn")] for k in ("error_p95_mm", "shake_p95"))
            return sum(e) / 2 if max(s) <= 1.05 and r["falls"] <= base["falls"] else float("inf"), e, s

        def best(options, start):
            top, top_cost = start, cost(score("ik_prediction", start))[0]
            for o in options:
                c, e, s = cost(score("ik_prediction", o))
                print(o, "p95 error x" + "/".join(f"{x:.3f}" for x in e), "p95 shake x" + "/".join(f"{x:.3f}" for x in s), flush=True)
                if c < top_cost:
                    top, top_cost = o, c
            return top, top_cost
        top, c1 = best([{**V.PREDICTION, "accel_gain": x} for x in ACCELS], dict(V.PREDICTION))
        top, c2 = best([{**top, "lead_s": x} for x in LEADS], top)
        top, c3 = best([{**top, "gait_gain": g, "gait_lead_s": x} for g in GAINS for x in GAIT_LEADS], top)
    print("ik:", json.dumps(base["groups"]))
    print(f"cost after accel {c1:.3f}, lead {c2:.3f}, gait {c3:.3f}: best {top}")
    json.dump({"export": export, "seed": V.TUNING_SEED, "best": top, "cost": c3, "rows": rows}, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
