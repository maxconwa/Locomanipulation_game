"""The task's values, from the Isaac task's resolved config: data/paper_v0_<hz>hz.json, written by
scripts/dump_config.py. No weight, range or gain is typed into this package."""
import functools
import json
from pathlib import Path

# Where this port is behind main: it trains on the feet's mesh, with a static and a dynamic friction, and its motors, rewards and critic read the simulator's joint
# speed, as main did until 2026-12-28. dump_config.py writes the snapshot with these values, so a run's params/env.yaml says what it had.
# Port one, then take it out here and renew the snapshot; tests/test_drift.py fails as soon as main has the same value.
OLDER = {"feet": "mesh", "one_friction": False, "one_joint_speed": False}
DATA = Path(__file__).with_name("data")
GROUPS = ("events", "commands", "actions", "observations", "rewards", "terminations", "curriculum")


@functools.cache
def _read(hz: int) -> str:
    return (DATA / f"paper_v0_{hz}hz.json").read_text()


def load(hz: int = 100) -> dict:
    return json.loads(_read(hz))


def terms(group: dict) -> dict[str, dict]:
    """The group's active terms: those with a function, and for rewards a weight."""
    return {k: v for k, v in group.items() if isinstance(v, dict) and (v.get("func") or v.get("class_type"))
            and v.get("weight", 1.0) != 0.0}


def used_functions(cfg: dict) -> set[str]:
    """Every term function and class the config uses, as module:name."""
    out = set()
    def walk(x):
        if isinstance(x, dict):
            for key in ("func", "class_type"):
                if isinstance(x.get(key), str) and x.get("weight", 1.0) != 0.0:
                    out.add(x[key])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for g in GROUPS:
        walk(cfg[g])
    return out


def differences(a, b, path="") -> list[str]:
    """Where two configs differ, one line per leaf."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            here = f"{path}.{k}" if path else k
            if k not in a:
                out.append(f"{here}: only in the second")
            elif k not in b:
                out.append(f"{here}: only in the first")
            else:
                out += differences(a[k], b[k], here)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]
