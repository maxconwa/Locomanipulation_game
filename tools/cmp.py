"""Compare TensorBoard scalars across the runs in ../runs at given env steps (mean of the last 10 points).
usage: python tools/cmp.py 25000,30000,45000 [tag substring ...]   (needs: pip install tensorboard)"""
import sys, glob, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs")
short = {"RewardShare200k_s42": "RS", "Paperv1_s42": "v1", "Paperv1_s43": "v1s43", "Paperv2_s42": "v2", "Paperv3_s42": "v3"}
eas = {}
for d in sorted(glob.glob(os.path.join(root, "*"))):
    k = next(v for s, v in short.items() if d.endswith(s))
    ea = EventAccumulator(glob.glob(os.path.join(d, "events.out*"))[0], size_guidance={"scalars": 0}); ea.Reload(); eas[k] = ea
steps = [int(s) for s in sys.argv[1].split(",")]
pats = sys.argv[2:] or ["sport/cos", "lin_stage", "feet_swing", "Termination/fell", "arm_targets/pelvis_drop"]
tags = sorted({t for ea in eas.values() for t in ea.Tags()["scalars"] if any(p in t for p in pats)})
def at(ea, t, s):
    try: ev = [e for e in ea.Scalars(t) if e.step <= s][-10:]
    except KeyError: return float("nan")
    return sum(e.value for e in ev) / len(ev) if ev else float("nan")
for s in steps:
    print(f"--- {s}")
    for t in tags:
        print(f"{t[-40:]:40s} " + "  ".join(f"{k}:{at(ea, t, s):8.3f}" for k, ea in eas.items()))
