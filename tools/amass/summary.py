"""Print the AMASS pipeline's totals: motions retargeted, clips, passed, selected and hours.

Usage:
  python summary.py <out dir>     (the run_amass.sh output directory)
"""

import csv
import pathlib
import sys


def read_rows(path):
    """Return the rows of a CSV, or [] when it does not exist."""
    path = pathlib.Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def hours(rows, key):
    """Return the sum of a seconds column over rows, in hours (blank cells, e.g. load_error rows, count 0)."""
    return sum(float(r.get(key) or 0.0) for r in rows) / 3600


def counts(values):
    """Return 'a 3, b 1' for the values, most frequent first, or 'none'."""
    out = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return ", ".join(f"{k} {n}" for k, n in sorted(out.items(), key=lambda kv: -kv[1])) or "none"


def summary(out):
    """Return the summary lines for an output directory."""
    out = pathlib.Path(out)
    pkls = sum(1 for _ in (out / "amass_pkl").rglob("*.pkl"))
    failed = [line.partition("\t")[2] for line in read_lines(out / "amass_pkl" / "_failed.tsv")]
    clips = sum(1 for _ in (out / "clips" / "all").rglob("*.npz"))
    report = read_rows(out / "reports" / "filter_report.csv")
    passed = [r for r in report if r["passed"] == "1"]
    failing = [r for r in report if r["passed"] != "1"]
    manifest = read_rows(out / "reports" / "manifest.csv")
    originals = [m for m in manifest if m["mirrored"] == "0"]
    lines = [
        f"retargeted motions (pkl): {pkls}  (failed: {len(failed)}: {counts(e.split(':', 1)[0] for e in failed)})",
        f"clips in:                 {clips}  ({hours(report, 'duration_s'):.2f} h)",
        f"passed the filter:        {len(passed)}  ({hours(passed, 'seg_duration_s'):.2f} h after trimming)",
        f"  failures: {counts(r['reason'] for r in failing)}",
    ]
    at_limit = [r.get("worst_limit_joint", "") for r in failing if r["reason"] == "at_limit"]
    if at_limit:
        lines.append(f"  at_limit by joint: {counts(at_limit)}")
    lines.append(
        f"selected:                 {len(originals)} clips ({hours(originals, 'duration_s'):.2f} h), "
        f"{len(manifest)} with mirrors ({hours(manifest, 'duration_s'):.2f} h)"
    )
    for t in ("0", "1", "2"):
        rows = [m for m in originals if m["tier"] == t]
        if rows:
            arms = sum(1 for m in rows if m.get("arms") == "1")
            lines.append(f"  tier {t}: {len(rows)} clips, {hours(rows, 'duration_s'):.2f} h ({arms} with arm activity)")
    lines.append(f"outputs: {out}/clips/selected, {out}/reports")
    return lines


def read_lines(path):
    """Return the lines of a text file, or [] when it does not exist."""
    path = pathlib.Path(path)
    return path.read_text().splitlines() if path.exists() else []


if __name__ == "__main__":
    print("\n".join(summary(sys.argv[1])))
