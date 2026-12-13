"""One image per metric of the paper's reward-share grid: lambda_L (rows) x lambda_U (columns), the metric's value in
each cell.

    python -m evals.paper.lambda_grids --checkpoint <run>/checkpoints/agent_<N>.pt [--quick]

Reads the scorecards evals/paper/run.py wrote to logs/evals/<run>/paper/<N>/ (through evals/paper/report.py's collect)
and writes to .../paper/<N>/lambda_grids/:

  <evaluation>_<metric>.png and .pdf   one grid each: workspace (standing), locomanipulation (walking), crouch
  overview_<evaluation>.png            that evaluation's grids side by side
  <evaluation>_pelvis_height_range.png and .pdf   workspace and locomanipulation: the highest minus the lowest pelvis
                                       height over the evaluation's goals (every policy step of every goal without a
                                       fall), the two heights under it. From the arms scorecards' per-goal pelvis
                                       records; scorecards written before those were kept are read from
                                       .../paper/<N>/pelvis_height/arms_L<l>_U<u>.json if they were run again there.

Each grid has its own color scale, lightest at its smallest value and darkest at its largest, so a grid whose cells
differ by less than the evaluation resolves still spans the whole ramp: read the numbers in the cells. The hue says
which way is better, with the line under the title: blue where lower is better, orange where higher is better, aqua
where neither is (a height); the pelvis height range, in m, is drawn in the blue too. Darker is always the larger value, not the better one. The locomotion evaluation has no
grid: it runs no upper-body policy, so it has one value per lambda_L (report.py's fig_lambda_locomotion).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # the repo root
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from evals.paper.report import INK, INK2, RAMP, collect  # noqa: E402
from evals.paper.run import out_dir  # noqa: E402

LOWER, HIGHER = "lower is better", "higher is better"
# one hue per direction (light to dark = small to large in each): (the ramp, the color of the direction's line)
ORANGE = LinearSegmentedColormap.from_list("orange", ["#fbe0d3", "#f4ab8a", "#eb6834", "#b0481f", "#6e2a10"])
AQUA = LinearSegmentedColormap.from_list("aqua", ["#d2f1e4", "#8fd9bb", "#1baf7a", "#127a55", "#0a4a33"])
HUES = {LOWER: (RAMP, "#1c5cab"), HIGHER: (ORANGE, "#b0481f")}
NEITHER = (AQUA, "#127a55")
# the one grid whose axes say what each lambda is; every other grid's axes carry the symbol alone
DESCRIBED = ("locomanipulation", "lin_err")
# (field, file name, title, unit, scale, digits, which way is better)
ARMS = [("ee_pos_m", "ee_position_error", "End-effector position error", "m", 1.0, 4, LOWER),
        ("ee_rot_rad", "ee_orientation_error", "End-effector orientation error", "rad", 1.0, 3, LOWER),
        ("fall_rate", "fall_rate", "Fall rate", "% of goals", 100.0, 1, LOWER),
        ("reached_5cm_20deg", "reached_5cm_20deg", "Goals reached, 5 cm / 20 deg held 1 s", "%", 100.0, 1, HIGHER),
        ("reached_5mm_5deg", "reached_5mm_5deg", "Goals reached, 5 mm / 5 deg held 1 s", "%", 100.0, 1, HIGHER),
        ("lin_err", "linear_velocity_error", "Linear velocity error", "m/s", 1.0, 3, LOWER),
        ("ang_err", "angular_velocity_error", "Angular velocity error", "rad/s", 1.0, 3, LOWER)]
WALK_ONLY = [("cos", "direction_cosine", "Direction cosine", "", 1.0, 3, HIGHER),
             ("turn_sense", "turn_sense", "Turn sense", "share", 1.0, 3, HIGHER)]
CROUCH = [("crouch_gain", "crouch_gain", "Crouch gain", "pelvis m lowered per m of drop needed", 1.0, 2, HIGHER),
          ("stand_height_m", "standing_pelvis_height", "Pelvis height, goals in standing reach", "m", 1.0, 3,
           "stance 0.98 m"),
          ("fall_rate", "fall_rate", "Fall rate", "% of goals", 100.0, 1, LOWER)]
EVALUATIONS = {"workspace": ("Workspace (standing)", ARMS),
               "locomanipulation": ("Loco-manipulation", ARMS + WALK_ONLY),
               "crouch": ("Crouch test (standing)", CROUCH)}


def values(res: dict, lambdas: list[float], field: str, scale: float) -> np.ndarray:
    """(lambda_L, lambda_U) values of one field, NaN where a scorecard or the field is missing."""
    def cell(lg, am):
        v = (res.get(f"L{lg:g}_U{am:g}") or {}).get(field)
        return np.nan if v is None else float(v) * scale
    return np.array([[cell(lg, am) for am in lambdas] for lg in lambdas], float)


def pelvis_range(base: str, lambdas: list[float], walking: bool) -> tuple[np.ndarray, np.ndarray]:
    """The (lowest, highest) pelvis height (m) at each (lambda_L, lambda_U), over every policy step of the goals
    without a fall of the arms scorecard's walking (or standing) phase; NaN where no scorecard has the records."""
    lo, hi = (np.full((len(lambdas), len(lambdas)), np.nan) for _ in range(2))
    for i, lg in enumerate(lambdas):
        for j, am in enumerate(lambdas):
            for path in (os.path.join(base, f"arms_L{lg:g}_U{am:g}.json"),
                         os.path.join(base, "pelvis_height", f"arms_L{lg:g}_U{am:g}.json")):
                if not os.path.isfile(path):
                    continue
                card = json.load(open(path))
                goals = (card.get("walk", {}) if walking else card).get("per_goal", {})
                if "pelvis_min_m" in goals:
                    lo[i, j] = min(v for v in goals["pelvis_min_m"] if v is not None)
                    hi[i, j] = max(v for v in goals["pelvis_max_m"] if v is not None)
                    break
    return lo, hi


def draw(ax, data: np.ndarray, lambdas: list[float], title: str, unit: str, digits: int, better: str,
         short: bool = False, under: list[list[str]] | None = None, hue: tuple | None = None):
    """One grid on ax; short: the axes labelled with the symbols alone; under: a second, smaller line per cell;
    hue: the (ramp, line color) to use instead of the direction's."""
    lo, hi = np.nanmin(data), np.nanmax(data)
    ramp, ink = hue or HUES.get(better, NEITHER)
    ax.imshow(data, cmap=ramp, vmin=lo, vmax=hi if hi > lo else lo + 1e-9, origin="lower", aspect="equal")
    for i in range(len(lambdas)):
        for j in range(len(lambdas)):
            if np.isfinite(data[i, j]):
                dark = hi > lo and (data[i, j] - lo) / (hi - lo) > 0.55
                ax.text(j, i + (0.1 if under else 0.0), f"{data[i, j]:.{digits}f}", ha="center", va="center",
                        color="#ffffff" if dark else INK, fontsize=10)
                if under:
                    ax.text(j, i - 0.2, under[i][j], ha="center", va="center", color="#ffffff" if dark else INK2,
                            fontsize=6.5)
    # a surface gap between the cells
    ax.set_xticks(np.arange(len(lambdas) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(lambdas) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.set_xticks(range(len(lambdas)), [f"{v:g}" for v in lambdas])
    ax.set_yticks(range(len(lambdas)), [f"{v:g}" for v in lambdas])
    ax.set_xlabel(r"$\lambda_U$" if short else r"$\lambda_U$ (upper body's share of the lower body's reward)",
                  color=INK2)
    ax.set_ylabel(r"$\lambda_L$" if short else r"$\lambda_L$ (lower body's share)", color=INK2)
    ax.set_title(f"{title}{f' ({unit})' if unit else ''}\n", loc="left", fontsize=9)
    ax.text(0.0, 1.02, better, transform=ax.transAxes, color=ink, fontsize=7.5, va="bottom")
    for s in ax.spines.values():
        s.set_visible(False)


def build(checkpoint: str, quick: bool = False) -> list[str]:
    base = out_dir(checkpoint, quick)
    res = collect(base)
    lambdas = res["lambdas"]
    out = os.path.join(base, "lambda_grids")
    os.makedirs(out, exist_ok=True)
    written = []
    for key, (name, metrics) in EVALUATIONS.items():
        have = [(m, values(res[key], lambdas, m[0], m[4])) for m in metrics]
        have = [(m, d) for m, d in have if np.isfinite(d).any()]
        missing = [m[1] for m in metrics if m[1] not in [h[0][1] for h in have]]
        if missing:
            print(f"[grids] {key}: no values for {missing}")
        if not have:
            continue
        for (field, fname, title, unit, _, digits, better), data in have:
            fig, ax = plt.subplots(figsize=(3.6, 3.7))
            draw(ax, data, lambdas, f"{name}\n{title}", unit, digits, better, short=(key, field) != DESCRIBED)
            for ext in ("png", "pdf"):
                path = os.path.join(out, f"{key}_{fname}.{ext}")
                fig.savefig(path, dpi=300)
                written.append(path)
            plt.close(fig)
        if key in ("workspace", "locomanipulation"):
            lo, hi = pelvis_range(base, lambdas, walking=key == "locomanipulation")
            if np.isfinite(lo).any():
                under = [[f"{lo[i, j]:.3f} to {hi[i, j]:.3f} m" if np.isfinite(lo[i, j]) else "" for j in
                          range(len(lambdas))] for i in range(len(lambdas))]
                fig, ax = plt.subplots(figsize=(3.6, 3.7))
                draw(ax, hi - lo, lambdas, f"{name}\nPelvis height range", "m", 3,
                     HIGHER, short=True, under=under, hue=HUES[LOWER])
                for ext in ("png", "pdf"):
                    path = os.path.join(out, f"{key}_pelvis_height_range.{ext}")
                    fig.savefig(path, dpi=300)
                    written.append(path)
                plt.close(fig)
            else:
                print(f"[grids] {key}: no pelvis records in the arms scorecards")
        cols = min(4, len(have))
        rows = -(-len(have) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(3.7 * cols, 3.9 * rows), squeeze=False)
        for ax in axes.ravel()[len(have):]:
            ax.axis("off")
        for ax, ((_, _, title, unit, _, digits, better), data) in zip(axes.ravel(), have):
            draw(ax, data, lambdas, title, unit, digits, better, short=True)
        fig.suptitle(name + r": $\lambda_L$ (lower body's share, rows) x $\lambda_U$ (upper body's share, columns)",
                     x=0.01, y=0.995, ha="left", fontsize=11)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=2.5, w_pad=2.0)
        path = os.path.join(out, f"overview_{key}.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)
    print(f"[grids] wrote {len(written)} files to {out}")
    return written


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--quick", action="store_true", help="The --quick suite's folder.")
    a = p.parse_args()
    build(os.path.abspath(a.checkpoint), a.quick)
    return 0


if __name__ == "__main__":
    sys.exit(main())
