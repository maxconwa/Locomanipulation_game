"""Parity of the joint limits: training's GOLEM mirror against GolemSysID's measured-stop table and GOLEM's own config.

    python -m evals.deploy.test_limits_parity [--golem ~/GOLEM] [--golem_ref <branch or commit>] [--table <yaml>]

Checks (each PASS / FAIL; exit 1 on any FAIL):
  table      the repo's copy (assets/h1_2_joint_limits.yaml) is the table h1_2_limits.TABLE_SHA256 names, and equals
             CL_Assets' ros_assets/h1_2_joint_limits.yaml when CL_Assets has it (--table: compare that file too)
  rule       h1_2_limits' rule (e-stop 1 deg inside each stop, the ankles 1 deg + 0.02; clip 2 deg, the ankles
             2 deg + 0.02) reproduces the table's own estop and target clip (target_clip_recommended on the ankles)
  mirror     golem_safety.GOLEM_LIMITS (what training clips and e-stops at) is the table's stops with the rule's clip and
             e-stop offsets, for every joint, and position_envelope is h1_2_limits.target_envelope
  golem      GOLEM's golem_safety (robots/h12.yaml positions, config/h12/relax_safety_split.yaml clip and e-stop
             position_offset, velocity and torque ratios) equals the mirror: read from --golem's working tree, or with
             --golem_ref from that commit (git show). Until GOLEM's measured-limits change lands it FAILs, naming
             the joints that differ.
CPU, no Isaac Lab (golem_safety.py is loaded with a stub for isaaclab.utils.configclass).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "source" / "locomanipulation_game" / "locomanipulation_game"
TOL = 2e-4  # rad: the table's values are rounded to 1e-4
GOLEM_SAFETY = "core_ws/src/golem_safety"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_mirror():
    """golem_safety.py without Isaac Lab: configclass stubbed, h1_2_limits as the package import it expects."""
    utils = types.ModuleType("isaaclab.utils")
    utils.configclass = lambda cls: cls
    sys.modules.setdefault("isaaclab", types.ModuleType("isaaclab"))
    sys.modules["isaaclab.utils"] = utils
    hl = load_module("locomanipulation_game.assets.h1_2_limits", PKG / "assets" / "h1_2_limits.py")
    assets = types.ModuleType("locomanipulation_game.assets")
    assets.h1_2_limits = hl
    sys.modules.setdefault("locomanipulation_game", types.ModuleType("locomanipulation_game"))
    sys.modules["locomanipulation_game.assets"] = assets
    return hl, load_module("golem_safety_mirror", PKG / "tasks" / "locomanip_marl" / "golem_safety.py")


def golem_file(a, rel: str) -> str:
    """A GOLEM file's text: its working tree's, or at --golem_ref."""
    if a.golem_ref:
        return subprocess.run(["git", "-C", a.golem, "show", f"{a.golem_ref}:{rel}"], capture_output=True, text=True,
                              check=True).stdout
    return (Path(a.golem) / rel).read_text()


def per_joint(value, n: int) -> list[float]:
    return [float(v) for v in value] if isinstance(value, list) else [float(value)] * n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golem", default=os.environ.get("GOLEM", os.path.expanduser("~/GOLEM")))
    ap.add_argument("--golem_ref", default=None, help="A GOLEM branch or commit to read instead of its working tree.")
    ap.add_argument("--table", default=None, help="Another copy of the table to compare with the repo's.")
    a = ap.parse_args()
    hl, gs = load_mirror()
    results = []

    def check(name: str, problems: list[str], ok_note: str = ""):
        results.append((name, not problems))
        print(f"[{'PASS' if not problems else 'FAIL'}] {name}" + (f": {ok_note}" if not problems and ok_note else ""))
        for p in problems[:30]:
            print(f"    {p}")
        if len(problems) > 30:
            print(f"    ... {len(problems) - 30} more")

    # table
    repo_bytes = hl.REPO_TABLE.read_bytes()
    problems = [] if hashlib.sha256(repo_bytes).hexdigest() == hl.TABLE_SHA256 else [
        f"{hl.REPO_TABLE} sha256 {hashlib.sha256(repo_bytes).hexdigest()} != TABLE_SHA256 {hl.TABLE_SHA256}"]
    for other in [p for p in (hl.CL_ASSETS_TABLE, Path(a.table) if a.table else None) if p and Path(p).is_file()]:
        if hl.parse_stops(yaml.safe_load(open(other))) != hl.parse_stops(yaml.safe_load(repo_bytes)):
            problems.append(f"{other}'s stops differ from the repo copy's")
    check("table", problems, f"{hl.REPO_TABLE.name} sha256 {hl.TABLE_SHA256[:12]}...; CL_Assets copy "
          f"{'equal' if hl.CL_ASSETS_TABLE.is_file() else 'not there yet'}")

    # rule
    data = yaml.safe_load(repo_bytes)
    stops, own = hl.parse_stops(data), hl.table_rule_values(data)
    problems = []
    for key, mine in (("estop", hl.estop_range(stops)), ("target_clip", hl.clip_range(stops))):
        for j, (lo, hi) in mine.items():
            d = max(abs(lo - own[key][j][0]), abs(hi - own[key][j][1]))
            if d > TOL:
                problems.append(f"{j} {key}: rule {lo:.4f} / {hi:.4f}, table {own[key][j][0]:.4f} / {own[key][j][1]:.4f}")
    check("rule", problems, f"{len(stops)} joints, e-stop and clip within {TOL} rad of the table's")

    # mirror
    problems = []
    for name, low, high, _, _, clip_off, q_off, _, _ in gs.GOLEM_LIMITS:
        s_lo, s_hi = stops[name]
        if abs(low - s_lo) > 1e-9 or abs(high - s_hi) > 1e-9:
            problems.append(f"{name} limits {low} / {high} != table {s_lo} / {s_hi}")
        if abs(clip_off - hl.clip_inset(name)) > 1e-9 or abs(q_off - hl.estop_inset(name)) > 1e-9:
            problems.append(f"{name} clip {clip_off} / e-stop {q_off} offsets != rule {hl.clip_inset(name)} / {hl.estop_inset(name)}")
    env = gs.position_envelope(gs.GolemEstopCfg())
    for name, (lo, hi) in hl.target_envelope(stops).items():
        if abs(env[name][0] - lo) > 1e-9 or abs(env[name][1] - hi) > 1e-9:
            problems.append(f"{name} position_envelope {env[name]} != target_envelope ({lo}, {hi})")
    if [r[0] for r in gs.GOLEM_LIMITS] != list(gs.GOLEM_RATES):
        problems.append("GOLEM_LIMITS is not in GOLEM_RATES' (LowCmd) order")
    check("mirror", problems, "golem_safety.GOLEM_LIMITS and position_envelope follow the table and the rule")

    # golem
    problems = []
    try:
        robot = yaml.safe_load(golem_file(a, f"{GOLEM_SAFETY}/robots/h12.yaml"))
        limits = yaml.safe_load(golem_file(a, f"{GOLEM_SAFETY}/config/h12/relax_safety_split.yaml"))["limits"]
    except (OSError, subprocess.CalledProcessError) as e:
        check("golem", [f"cannot read GOLEM's golem_safety at {a.golem} {a.golem_ref or '(working tree)'}: {e}"])
        return 1
    joints = {j["name"]: j for j in robot["joints"]}
    order = [r[0] for r in gs.GOLEM_LIMITS]
    n = len(order)
    golem_order = [j["name"] for j in sorted(robot["joints"], key=lambda j: j["slot"])]
    if golem_order != order:
        problems.append(f"GOLEM's slot order {golem_order} != the mirror's")
    clip_off = per_joint(limits["clip"]["position_offset"], n)
    est = {k: per_joint(limits["estop"][k], n) for k in ("position_offset", "velocity_ratio", "torque_ratio")}
    for i, (name, low, high, vel, tau, m_clip, m_est, m_vr, m_tr) in enumerate(gs.GOLEM_LIMITS):
        g = joints.get(name)
        if g is None:
            problems.append(f"{name}: not in GOLEM's robots/h12.yaml")
            continue
        g_lo, g_hi = map(float, g["position"])
        if abs(g_lo - low) > TOL or abs(g_hi - high) > TOL:
            problems.append(f"{name} limits: GOLEM {g_lo:.4f} / {g_hi:.4f}, mirror (table) {low:.4f} / {high:.4f}")
        if abs(clip_off[i] - m_clip) > TOL:
            problems.append(f"{name} clip offset: GOLEM {clip_off[i]:.4f}, mirror {m_clip:.4f}")
        if abs(est["position_offset"][i] - m_est) > TOL:
            problems.append(f"{name} e-stop offset: GOLEM {est['position_offset'][i]:.4f}, mirror {m_est:.4f}")
        if abs(float(g["velocity"]) - vel) > 1e-9 or abs(float(g["effort"]) - tau) > 1e-9:
            problems.append(f"{name} velocity / effort: GOLEM {g['velocity']} / {g['effort']}, mirror {vel} / {tau}")
        if abs(est["velocity_ratio"][i] - m_vr) > 1e-9 or abs(est["torque_ratio"][i] - m_tr) > 1e-9:
            problems.append(f"{name} e-stop ratios: GOLEM {est['velocity_ratio'][i]} / {est['torque_ratio'][i]},"
                            f" mirror {m_vr} / {m_tr}")
    check("golem", problems, f"GOLEM {a.golem} {a.golem_ref or '(working tree)'} equals the mirror on every joint")
    print(f"[{'PASS' if all(ok for _, ok in results) else 'FAIL'}] {sum(ok for _, ok in results)}/{len(results)} checks")
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
