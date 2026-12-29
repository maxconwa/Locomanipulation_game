"""Changes to the task for one run (train.py --set), so that every run's difference stands in its command line and in its params/env.yaml.

{"rewards.legs.orientation.weight": -5.0} sets a value that must exist already; {"rewards.legs.<new name>": {"func": "<a term of rewards.py>", "weight": .., "params": {..}}}
adds a term. Nothing else is accepted, so that a misspelt name can't pass silently."""
from .rewards import TERMS

NEW = {"commands.arm_targets.low": {"share", "drops"}}   # arm_goals.py low_goals


def apply(cfg: dict, changes: dict) -> dict:
    for path, value in changes.items():
        if path in NEW:
            if not isinstance(value, dict) or set(value) != NEW[path]:
                raise ValueError(f"--set {path}: needs {sorted(NEW[path])}")
            cfg["commands"]["arm_targets"]["low"] = value
            continue
        *way, last = path.split(".")
        at = cfg
        for k in way:
            if not isinstance(at, dict) or k not in at:
                raise ValueError(f"--set {path}: no {k}")
            at = at[k]
        new_term = way[:1] == ["rewards"] and len(way) == 2 and isinstance(value, dict)
        if new_term:
            if last in at and at[last] is not None:
                raise ValueError(f"--set {path}: there is a term of that name")
            if set(value) != {"func", "weight", "params"} or value["func"] not in TERMS:
                raise ValueError(f"--set {path}: a term needs func (one of rewards.py's), weight and params")
        elif last not in at or isinstance(at[last], dict):
            raise ValueError(f"--set {path}: no such value")
        at[last] = value
    return cfg
