"""The arms' success rate by goal height (isaac): each arms scorecard of one checkpoint, the share of goals reached
in 10 cm bins of the goal's height, standing and (scorecards with the legs walking) walking, with each one's IK-only
reference dashed.

    python -m evals.isaac.arms.get_height_plot --run <run name or dir> [--step N] [--bin 0.1] [--cards <json> ...]

A goal's height is both wrists' goal heights above the ground, averaged, as drawn; reached is the scorecard's headline
(both wrists within 5 cm / 20 deg for 1 s); a goal whose env reset (a fall) counts as not reached.
The band is the 95% Wilson interval; n is the goals in the bin. The shaded span is the run's standing goal heights
(commands.arm_targets z_min..z_max): goals outside it were lowered or raised past what the arms reach standing.

Reads the scorecards' "per_goal" records (get_scorecard writes them; nothing is scored here): by default every
scorecard_<step>*.json of the run's newest step that has them, and scorecard_ik_only*.json. Writes
logs/evals/<run>/isaac/arms/plot_success_by_height_<step>.png and prints the table. Needs matplotlib and numpy.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root
from evals.common import outputs, runs  # noqa: E402
from evals.common.plots import DASH, GRID, INK, MUTED, SERIES, SPINE, SURFACE, _style  # noqa: E402


def wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def label_of(path: str) -> tuple[str, str]:
    """(series key, label): the lambda suffix names the series; IK-only scorecards are its reference."""
    name = os.path.basename(path)[:-5]
    share = re.search(r"_share([\d.]+(?:-[\d.]+)?)$", name)
    key = f"lambda {share.group(1).replace('-', '/')}" if share else "no lambda"
    if "_offtable" in name:
        key += ", off-table"
    return key, ("IK only, " if "_ik_only" in name else "policy, ") + key


def standing_span(run_dir) -> tuple[float, float] | None:
    try:
        text = open(os.path.join(run_dir, "params", "env.yaml")).read()
        block = text[text.index("  arm_targets:"):]
        lo = float(re.search(r"\n    z_min: ([\d.]+)", block).group(1))
        hi = float(re.search(r"\n    z_max: ([\d.]+)", block).group(1))
        return lo, hi
    except (OSError, ValueError, AttributeError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--step", type=int, default=None, help="Default: the newest step with per-goal records.")
    parser.add_argument("--bin", type=float, default=0.1, help="Bin width (m).")
    parser.add_argument("--cards", nargs="*", default=None, help="These scorecard jsons instead.")
    a = parser.parse_args()
    run_dir = runs.resolve(a.run)
    folder = outputs.eval_dir(runs.name(run_dir), "isaac", "arms")
    cards = {}
    for path in a.cards or sorted(glob.glob(str(folder / "scorecard_*.json"))):
        d = json.load(open(path))
        if "per_goal" in d:
            cards[path] = d
    steps = sorted({d.get("step") for d in cards.values() if not d.get("ik_only") and d.get("step") is not None})
    step = a.step if a.step is not None else (steps[-1] if steps else None)
    if not a.cards:
        cards = {p: d for p, d in cards.items() if d.get("ik_only") or d.get("step") == step}
    if not any(not d.get("ik_only") for d in cards.values()):
        print(f"[height plot] no policy scorecard with per-goal records in {folder} (step {step}): rescore with"
              " evals.isaac.arms.get_scorecard")
        return 1

    phases = [("standing", lambda d: d.get("per_goal"))]
    if any("per_goal" in (d.get("walk") or {}) for d in cards.values()):
        phases.append(("walking", lambda d: (d.get("walk") or {}).get("per_goal")))
    heights = np.concatenate([np.asarray(f(d)["height_m"]) for d in cards.values() for _, f in phases if f(d)])
    lo, hi = np.floor(heights.min() / a.bin) * a.bin, np.ceil(heights.max() / a.bin) * a.bin
    edges = np.arange(lo, hi + a.bin / 2, a.bin)
    mids = (edges[:-1] + edges[1:]) / 2
    keys = sorted({label_of(p)[0] for p in cards}, key=lambda k: (k == "no lambda", k))
    colour = {k: SERIES[i % len(SERIES)] for i, k in enumerate(keys)}
    span = standing_span(run_dir)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(phases), figsize=(6.4 * len(phases), 4.2), squeeze=False, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    lines = [f"success rate by goal height: {runs.name(run_dir)} @ {step}, bins of {a.bin:g} m"]
    for ax, (phase, get) in zip(axes[0], phases):
        _style(ax, f"Goals reached by goal height, {phase}", "goal height above the ground (m)")
        if span:
            ax.axvspan(*span, color=GRID, alpha=0.6, lw=0)
            ax.text(span[0] + 0.01, 1.07, "standing goal heights", fontsize=7, color=MUTED, va="top")
        counts = None
        for path, d in sorted(cards.items(), key=lambda kv: (label_of(kv[0])[1].startswith("IK"), label_of(kv[0])[1])):
            g = get(d)
            if not g:
                continue
            key, label = label_of(path)
            h, ok = np.asarray(g["height_m"]), np.asarray(g["reached"], bool)
            idx = np.clip(np.digitize(h, edges) - 1, 0, len(mids) - 1)
            n = np.bincount(idx, minlength=len(mids)).astype(float)
            k = np.bincount(idx, weights=ok, minlength=len(mids))
            n_safe = np.where(n > 0, n, np.nan)
            rate = k / n_safe
            ik = d.get("ik_only")
            c = colour[key]
            ax.plot(mids, rate, color=c, lw=2 if not ik else 1.5, ls=DASH if ik else "-", marker=None if ik else "o",
                    ms=4, label=label)
            if not ik:
                low, high = wilson(k, n_safe)
                ax.fill_between(mids, low, high, color=c, alpha=0.12, lw=0)
                counts = n if counts is None else counts
            lines.append(f"  {phase:8s} {label:28s} " + "  ".join(
                f"{m:.2f}:{r:4.0%}" if np.isfinite(r) else f"{m:.2f}:  - " for m, r in zip(mids, rate))
                         + f"   overall {ok.mean():.0%} of {len(ok)}")
        if counts is not None:
            for m, n in zip(mids, counts):
                ax.text(m, -0.1, f"{int(n)}", fontsize=6, color=MUTED, ha="center", va="top")
            ax.text(edges[0], -0.1, "n", fontsize=6, color=MUTED, ha="right", va="top")
        ax.set_ylim(-0.15, 1.1)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_yticklabels([f"{v:.0%}" for v in np.linspace(0, 1, 6)])
        ax.set_xlim(edges[0], edges[-1])
        ax.axhline(0, color=SPINE, lw=0.6)
    axes[0][0].set_ylabel("goals reached (both wrists 5 cm / 20 deg, 1 s)", fontsize=8, color=MUTED)
    axes[0][-1].legend(fontsize=7, frameon=False, loc="lower left", labelcolor=INK)
    fig.suptitle(f"{runs.name(run_dir)} @ {step}: success rate by goal height (band: 95% interval; a fall counts as a"
                 " miss)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    out = folder / f"plot_success_by_height_{step}.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print("\n".join(lines))
    print(f"[height plot] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
