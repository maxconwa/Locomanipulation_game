"""Print scripts/wm/test_roundtrip.py's per-group table from its roundtrip.json. No Isaac.

    python scripts/wm/roundtrip_table.py <dir>/roundtrip.json [--step 1] [--rewards]

Each cell: max / mean over dims and pairs of |diff| over the group's one-step delta std (worst kind of env).
baseline: the same env rewound (PhysX's own floor); floor_x: two foreign envs both given the source's whole state
(PhysX across envs: their contact warm-start histories differ); copy: the spec's s and xi written into another env;
copy_all: every per-env tensor written. copy close to copy_all (and both near floor_x) = nothing missing from s.
"""

import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("json")
ap.add_argument("--step", default="1")
ap.add_argument("--rewards", action="store_true")
a = ap.parse_args()
rows = json.load(open(a.json))["rows"]
modes = ("baseline", "floor_x", "copy", "copy_all")
print(f"{'group':58s} {'sz':>3s} " + " ".join(f"{m + '@' + a.step:>17s}" for m in modes))
for r in rows:
    if r["group"].startswith("r/") and not a.rewards:
        continue
    cells = [r.get(f"{m}@{a.step}") for m in modes]
    if all(c is None or c["max"] == 0 for c in cells):
        continue
    fmt = lambda c: f"{c['max']:7.1e}/{c['mean']:7.1e}" if c else "-"  # noqa: E731
    print(f"{r['group'][-58:]:58s} {r['size']:3d} " + " ".join(f"{fmt(c):>17s}" for c in cells))
