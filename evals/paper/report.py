"""The paper's tables and figures from evals/paper/run.py's scorecards.

    python -m evals.paper.report --checkpoint <run>/checkpoints/agent_<N>.pt [--ours 0.5/0.5] [--quick]
        [--efficiency <label>=<run> ...]

Reads logs/evals/<run>/paper/<N>/ and writes there:

  results.json                   every number below, by evaluation and (lambda_L, lambda_U)
  tables.tex                     the paper's results table (tab:results, booktabs): Locomotion (linear and angular
                                 velocity error, fall rate), Workspace (end-effector position and rotation error,
                                 fall rate) and Loco-manipulation (all five) side by side. Rows: ours at --ours
                                 (lambda_L/lambda_U) and IK Upper (no locomotion entries: that evaluation runs no
                                 upper-body policy); the baselines this repo does not train (whole-body, ALMI, cold
                                 start) are left as empty rows. Under it, the same columns for every pair scored.
  fig_lambda_locomotion.pdf      the locomotion errors and fall rate against lambda_L
  fig_lambda_workspace.pdf       lambda_L x lambda_U grids: end-effector error, goals reached, crouch gain (standing)
  fig_lambda_locomanipulation.pdf  the same grids while walking: end-effector error, linear velocity error, fall rate
  fig_sample_efficiency.pdf      with --efficiency: each named run's training scorecards (the ones get_scorecard writes
                                 beside its checkpoints, default lambdas) against environment steps: goals reached
                                 standing, end-effector error, linear velocity error

The numbers: the velocity errors are the stride-mean pelvis velocity against the command the policy sees, mean over
the program (m/s, rad/s); the end-effector errors are the wrists' mean error over each goal's last 0.25 s (m, rad),
goals with a fall left out; fall rate is the share of robots (locomotion) or goals (the others) with a fall.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # the repo root
from evals.common import outputs, runs  # noqa: E402
from evals.paper.run import out_dir  # noqa: E402

# series colors in a fixed order (validated as a colorblind-safe set on a light surface) and their markers; a
# single-hue ramp for the grids; ink for every word and number
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]
RAMP = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d2"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8, "axes.titleweight": "normal", "pdf.fonttype": 42, "savefig.bbox": "tight"})


def _load(path: str) -> dict | None:
    return json.load(open(path)) if os.path.isfile(path) else None


def _arms(res: dict | None) -> dict | None:
    """The workspace (standing) and loco-manipulation (walking) numbers of one arms scorecard."""
    if res is None:
        return None
    walk = res.get("walk") or {}

    def phase(r: dict) -> dict:
        legs = r.get("legs_tracking") or {}
        return {"ee_pos_m": r["end_error_m"]["mean"], "ee_rot_rad": r["end_rot_error_rad"]["mean"],
                "fall_rate": r["fall_rate"], "reached_5cm_20deg": r["reached_at"]["5cm_20deg"],
                "reached_5mm_5deg": r["reached_at"]["5mm_5deg"], "lin_err": legs.get("lin_err_mean"),
                "ang_err": legs.get("ang_err_mean"), "cos": legs.get("cos_mean"),
                "turn_sense": legs.get("turn_sense"), "goals": r["num_envs"] * r["goals"]}
    return {"workspace": phase(res), "locomanipulation": phase(walk) if walk else None}


def collect(base: str) -> dict:
    """{evaluation: {"L<l>_U<u>" or "L<l>": numbers}} from the scorecards in base."""
    out = {"locomotion": {}, "workspace": {}, "locomanipulation": {}, "ik_workspace": {}, "ik_locomanipulation": {},
           "crouch": {}, "lambdas": []}
    lambdas = set()
    for path in sorted(glob.glob(os.path.join(base, "*.json"))):
        name = os.path.basename(path)[:-5]
        m = re.fullmatch(r"(locomotion|ik|arms|crouch)_L([0-9.]+)(?:_U([0-9.]+))?", name)
        if not m:
            continue
        kind, lg, am = m.group(1), float(m.group(2)), m.group(3)
        res = _load(path)
        lambdas.add(lg)
        if kind == "locomotion":
            t = res["command_tracking"]
            out["locomotion"][f"L{lg:g}"] = {"lin_err": t["lin_err_mean"], "ang_err": t["ang_err_mean"],
                                             "cos": t.get("cos_mean"), "turn_sense": t.get("turn_sense"),
                                             "fall_rate": res["fall_rate"], "robots": res["num_envs"],
                                             "commands": res["num_envs"] * res["conditions"].get("segments_per_env", 0)}
        elif kind == "ik":
            a = _arms(res)
            out["ik_workspace"][f"L{lg:g}"], out["ik_locomanipulation"][f"L{lg:g}"] = a["workspace"], a["locomanipulation"]
        elif kind == "arms":
            a = _arms(res)
            key = f"L{lg:g}_U{float(am):g}"
            out["workspace"][key], out["locomanipulation"][key] = a["workspace"], a["locomanipulation"]
        else:
            out["crouch"][f"L{lg:g}_U{float(am):g}"] = {
                "crouch_gain": res["crouch_gain"], "crouch_gain_ci95": res["crouch_gain_ci95"],
                "stand_height_m": res["stand_height_m"], "rise_gain": res.get("rise_gain"),
                "goal_dependent": res["goal_dependent"], "fall_rate": res["fall_rate"]}
    out["lambdas"] = sorted(lambdas)
    return out


def _f(v, digits=3) -> str:
    return "" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"


def tables(res: dict, ours: tuple[float, float]) -> str:
    """The paper's results table (tab:results: Locomotion, Workspace and Loco-manipulation side by side) and, under
    it, the same columns for every (lambda_U, lambda_L) pair scored. ours: (lambda_L, lambda_U) of the main table's
    row for our method."""
    def cells(lg: float, am: float) -> list[str]:
        loco = res["locomotion"].get(f"L{lg:g}")
        ws, lm = res["workspace"].get(f"L{lg:g}_U{am:g}"), res["locomanipulation"].get(f"L{lg:g}_U{am:g}")
        return (walk(loco) + [_f(loco["fall_rate"])] if loco else [""] * 5) + \
               ([_f(ws["ee_pos_m"], 4), _f(ws["ee_rot_rad"]), _f(ws["fall_rate"])] if ws else [""] * 3) + \
               (walk(lm) + [_f(lm["ee_pos_m"], 4), _f(lm["ee_rot_rad"]), _f(lm["fall_rate"])] if lm else [""] * 7)

    def walk(d: dict) -> list[str]:  # scorecards from before the two measures were added leave them blank
        return [_f(d["lin_err"]), _f(d["ang_err"]), _f(d.get("cos")), _f(d.get("turn_sense"))]

    def row(name: str, values: list[str]) -> str:
        return f"{name} & " + " & ".join(values) + r" \\"
    lg, am = ours
    iws, ilm = res["ik_workspace"].get(f"L{lg:g}"), res["ik_locomanipulation"].get(f"L{lg:g}")
    ik = ["--"] * 5 + ([_f(iws["ee_pos_m"], 4), _f(iws["ee_rot_rad"]), _f(iws["fall_rate"])] if iws else [""] * 3) + \
        (walk(ilm) + [_f(ilm["ee_pos_m"], 4), _f(ilm["ee_rot_rad"]), _f(ilm["fall_rate"])] if ilm else [""] * 7)
    head = [r"\toprule",
            r" & \multicolumn{5}{c}{Locomotion} & \multicolumn{3}{c}{Workspace}",
            r" & \multicolumn{7}{c}{Loco-manipulation} \\",
            r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){10-16}",
            r"Model & Lin.$\downarrow$ & Ang.$\downarrow$ & Cos$\uparrow$ & Turn$\uparrow$ & Fall$\downarrow$"
            r" & Pos.$\downarrow$ & Ori.$\downarrow$ & Fall$\downarrow$"
            r" & Lin.$\downarrow$ & Ang.$\downarrow$ & Cos$\uparrow$ & Turn$\uparrow$ & Pos.$\downarrow$"
            r" & Ori.$\downarrow$ & Fall$\downarrow$ \\", r"\midrule"]

    def table(caption: str, tag: str, body: list[str]) -> str:
        return "\n".join([r"\begin{table*}[b]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{tag}}}",
                          r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l ccccc ccc ccccccc}", *head,
                          *body, r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    units = (r"Lin.\ in m/s, Ang.\ in rad/s, Pos.\ in m, Ori.\ in rad; Cos is the direction cosine and Turn the turn "
             r"sense of Sec.~\ref{sec:curriculum}. Arrows give the better direction.")
    main = table(r"MuJoCo results over 1000 commands or goals per evaluation. " + units, "tab:results", [
        row(r"$\pi_{wb}$", [""] * 15), row("ALMI", [""] * 15), row("IK Upper", ik),
        row(rf"Ours, $\lambda_U{{=}}{am:g},\ \lambda_L{{=}}{lg:g}$", cells(lg, am))])
    lambdas = res["lambdas"]
    grid = table(r"Our method at each pair of reward-sharing weights. " + units, "tab:lambda_grid", [
        row(rf"$\lambda_U{{=}}{u:g},\ \lambda_L{{=}}{l:g}$", cells(l, u)) for u in lambdas for l in lambdas])
    return main + "\n\n" + grid + "\n"


def _grid(ax, res: dict, lambdas: list[float], field: str, title: str, scale: float = 1.0, digits: int = 2,
          source: str | None = None):
    """One lambda_L x lambda_U grid: a single-hue ramp, every cell's value printed in it."""
    def cell(lg, am):
        v = (res.get(f"L{lg:g}_U{am:g}") or {}).get(field)
        return np.nan if v is None else v
    data = np.array([[cell(lg, am) for am in lambdas] for lg in lambdas], float) * scale
    if np.isfinite(data).any():
        lo, hi = np.nanmin(data), np.nanmax(data)
        ax.imshow(data, cmap=RAMP, vmin=lo, vmax=hi if hi > lo else lo + 1e-9, origin="lower", aspect="equal")
        for i in range(len(lambdas)):
            for j in range(len(lambdas)):
                if np.isfinite(data[i, j]):
                    dark = hi > lo and (data[i, j] - lo) / (hi - lo) > 0.55
                    ax.text(j, i, f"{data[i, j]:.{digits}f}", ha="center", va="center",
                            color="#ffffff" if dark else INK, fontsize=8)
    ax.set_xticks(range(len(lambdas)), [f"{v:g}" for v in lambdas])
    ax.set_yticks(range(len(lambdas)), [f"{v:g}" for v in lambdas])
    ax.set_xlabel(r"$\lambda_U$")
    ax.set_ylabel(r"$\lambda_L$")
    ax.set_title(title, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(lambdas), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, len(lambdas), 1.0), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)  # a gap between the cells
    ax.tick_params(which="both", length=0)


def figures(res: dict, base: str) -> list[str]:
    lambdas, written = res["lambdas"], []
    if res["locomotion"]:
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.9))
        for ax, (field, title) in zip(axes, [("lin_err", "Linear velocity error (m/s)"),
                                             ("ang_err", "Angular velocity error (rad/s)"), ("fall_rate", "Fall rate")]):
            ys = [(res["locomotion"].get(f"L{v:g}") or {}).get(field) for v in lambdas]
            ax.plot(lambdas, ys, color=SERIES[0], marker=MARKERS[0], markersize=5, linewidth=2)
            for x, y in zip(lambdas, ys):
                if y is not None:
                    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", color=INK)
            top = max([y for y in ys if y is not None] + [0.05 if field == "fall_rate" else 1e-3])
            ax.set_ylim(0, top * 1.35)
            ax.set_xticks(lambdas)
            ax.set_xlim(min(lambdas) - 0.3, max(lambdas) + 0.3)
            ax.set_xlabel(r"$\lambda_L$")
            ax.set_title(title, loc="left")
            ax.grid(axis="y", color=GRID, linewidth=0.5)
        fig.tight_layout()
        written.append(os.path.join(base, "fig_lambda_locomotion.pdf"))
        fig.savefig(written[-1])
        fig.savefig(written[-1][:-4] + ".png", dpi=200)
        plt.close(fig)
    for name, key, panels in [
        ("workspace", "workspace", [("ee_pos_m", "End-effector error (cm)", 100.0, 1, None),
                                    ("reached_5cm_20deg", "Goals reached, 5 cm / 20° (%)", 100.0, 0, None),
                                    ("crouch_gain", "Crouch gain", 1.0, 2, "crouch")]),
        ("locomanipulation", "locomanipulation", [("ee_pos_m", "End-effector error (cm)", 100.0, 1, None),
                                                  ("lin_err", "Linear velocity error (m/s)", 1.0, 3, None),
                                                  ("fall_rate", "Goals with a fall (%)", 100.0, 1, None)])]:
        if not res[key]:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
        for ax, (field, title, scale, digits, source) in zip(axes, panels):
            _grid(ax, res[source or key], lambdas, field, title, scale, digits)
        fig.tight_layout()
        written.append(os.path.join(base, f"fig_lambda_{name}.pdf"))
        fig.savefig(written[-1])
        fig.savefig(written[-1][:-4] + ".png", dpi=200)
        plt.close(fig)
    return written


def _training_scorecards(run: str) -> dict:
    """{"legs": [(step, json)], "arms": [(step, json)]}: a run's training-time MuJoCo scorecards at the default
    lambdas (the legs' on training's commands; the arms' with the run's own legs, not the IK-only reference). One set of
    colliders and seeding per run, never mixed: the paper's ("old", "offset"), else the first that the run has."""
    name = runs.name(runs.resolve(run))
    for full in ("", "_full", "_ind", "_full_ind"):
        out = {"legs": [], "arms": []}
        for path in glob.glob(str(outputs.eval_dir(name, "mujoco", "legs") / f"scorecard_*_traincmd{full}.json")):
            m = re.fullmatch(rf"scorecard_(\d+)_traincmd{full}\.json", os.path.basename(path))
            if m:
                out["legs"].append((int(m.group(1)), json.load(open(path))))
        for path in glob.glob(str(outputs.eval_dir(name, "mujoco", "arms") / f"scorecard_*_with_*{full}.json")):
            m = re.fullmatch(rf"scorecard_(\d+)_with_.*?_(\d+){full}\.json", os.path.basename(path))
            if m and m.group(1) == m.group(2):
                out["arms"].append((int(m.group(1)), json.load(open(path))))
        if out["legs"] or out["arms"]:
            if full:
                print(f"[report] {name}: scorecards taken as {full}, not as the paper's")
            break
    return {k: sorted(v, key=lambda x: x[0]) for k, v in out.items()}


def sample_efficiency(named_runs: list[tuple[str, str]], path: str) -> str | None:
    """Each named run's training scorecards against environment steps (thousands, per environment)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
    panels = [("arms", lambda r: 100.0 * r["reached_at"]["5cm_20deg"], "Standing goals reached, 5 cm / 20° (%)"),
              ("arms", lambda r: 100.0 * r["end_error_m"]["mean"], "End-effector error, standing (cm)"),
              ("legs", lambda r: r["command_tracking"]["lin_err_mean"], "Linear velocity error (m/s)")]
    drawn = False
    for i, (label, run) in enumerate(named_runs):
        cards = _training_scorecards(run)
        for ax, (body, value, _) in zip(axes, panels):
            pts = [(step / 1000.0, value(r)) for step, r in cards[body]]
            if not pts:
                continue
            drawn = True
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=SERIES[i % len(SERIES)], marker=MARKERS[i % len(MARKERS)], markersize=4, linewidth=2,
                    label=label)
    if not drawn:
        plt.close(fig)
        return None
    for ax, (_, _, title) in zip(axes, panels):
        ax.set_title(title, loc="left")
        ax.set_xlabel("Environment steps (thousands)")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(labels))
    fig.savefig(path)
    fig.savefig(path[:-4] + ".png", dpi=200)
    plt.close(fig)
    return path


def build(checkpoint: str, ours: tuple[float, float] = (0.5, 0.5), quick: bool = False,
          efficiency: list[tuple[str, str]] | None = None) -> dict:
    base = out_dir(checkpoint, quick)
    res = collect(base)
    res.update(checkpoint=checkpoint, ours={"lambda_L": ours[0], "lambda_U": ours[1]})
    with open(os.path.join(base, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(base, "tables.tex"), "w") as f:
        f.write(tables(res, ours))
    written = [os.path.join(base, "results.json"), os.path.join(base, "tables.tex")] + figures(res, base)
    if efficiency:
        path = sample_efficiency(efficiency, os.path.join(base, "fig_sample_efficiency.pdf"))
        written += [path] if path else []
    print("[paper] wrote:\n  " + "\n  ".join(written))
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--ours", default="0.5/0.5", help="lambda_L/lambda_U of the tables' row for our method.")
    p.add_argument("--quick", action="store_true", help="Read run.py --quick's scorecards.")
    p.add_argument("--efficiency", nargs="*", default=[], metavar="LABEL=RUN",
                   help="Runs for the sample-efficiency figure, each as label=<run folder or name>.")
    a = p.parse_args()
    lg, am = (float(v) for v in a.ours.split("/"))
    eff = [tuple(e.split("=", 1)) for e in a.efficiency]
    build(os.path.abspath(a.checkpoint), (lg, am), a.quick, eff)
    return 0


if __name__ == "__main__":
    sys.exit(main())
