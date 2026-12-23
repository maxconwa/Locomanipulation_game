"""Two policies on the same cases: the differences with a 95 % range from resampling the robots, per simulator.

    python -m evals.policy_tests.compare --names JAX Isaac --out <file.md> <a's result_on.json> <b's result_on.json>

Robots are drawn within each test, the same ones for both policies (each case is one robot, the same for both)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evals.policy_tests.score import LABEL

PER_TEST = 100


def numbers(each: dict, draw: np.ndarray) -> dict:
    """The judged numbers of one policy on the drawn robots: draw (4, 100), rows of each test."""
    at = lambda key, name: np.asarray(each[name][key], float)  # noqa: E731
    walk = [each["walk"][i] for i in draw[0]]

    def mean(key, seconds):   # score.py pools the steps: a case weighs its seconds
        w = np.array([c[seconds] for c in walk])
        return float((np.array([c[key] for c in walk])[w > 0] * w[w > 0]).sum() / w.sum()) if w.sum() else np.nan
    cases = (draw + PER_TEST * np.arange(4)[:, None]).ravel()
    moves = np.sort(np.asarray(each["moves"], float)[draw[3]])
    return {"falls": int(np.asarray(each["fell"])[cases].sum()), "trips": int(np.asarray(each["tripped"])[cases].sum()),
            "walk.speed_error": mean("lin_err_mean", "seconds"), "walk.direction": mean("cos_mean", "cos_seconds"),
            "walk.turn_error": mean("ang_err_mean", "seconds"), "reach.reached": float(at("reached", "reach")[draw[1]].mean()),
            "reach.end_error_mm": float(np.median(at("end", "reach")[draw[1]])),
            "reach_walk.error_mm": float(np.median(at("during", "reach_walk")[draw[2]])),
            "moves.miss_cm": float(moves[int(np.ceil(len(moves) / 2)) - 1])}


def differences(a: dict, b: dict, draws: int = 2000, seed: int = 0) -> dict:
    """{number: (a, b, low, high)}: the two values and the 95 % range of a - b."""
    rng, everyone = np.random.default_rng(seed), np.tile(np.arange(PER_TEST), (4, 1))
    va, vb = numbers(a, everyone), numbers(b, everyone)
    got = {k: [] for k in va}
    for _ in range(draws):
        d = rng.integers(0, PER_TEST, (4, PER_TEST))
        x, y = numbers(a, d), numbers(b, d)
        for k in got:
            got[k].append(x[k] - y[k])
    return {k: (va[k], vb[k], *np.nanpercentile(got[k], [2.5, 97.5])) for k in got}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--names", nargs=2, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("results", type=Path, nargs=2)
    a = p.parse_args()
    one, two = ({r["simulator"]: r for r in json.loads(f.read_text())} for f in a.results)
    lines = []
    for sim in ("mujoco", "isaac"):
        if sim not in one or sim not in two:
            raise SystemExit(f"no {sim} result of both policies")
        if (one[sim]["cases"], one[sim]["correction"]) != (two[sim]["cases"], two[sim]["correction"]):
            raise SystemExit(f"{sim}: other cases or another correction")
        lines += [f"## {sim}, cases {one[sim]['cases']}, correction {one[sim]['correction']}", "",
                  f"| | {a.names[0]} | {a.names[1]} | Difference, 95 % range | |", "|---|---|---|---|---|"]
        for key, (x, y, low, high) in differences(one[sim]["each"], two[sim]["each"]).items():
            clear = "differ" if low > 0 or high < 0 else "not told apart"
            lines.append(f"| {LABEL[key]} | {x:.3g} | {y:.3g} | {low:+.3g} to {high:+.3g} | {clear} |")
        lines.append("")
    a.out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
