"""Re-render a fit's report (report.md / .png) from its report.json and log.json, e.g. with the PhysX round-trip floor
once it exists:

    python scripts/wm/report.py logs/wm/<fit> [--floor /home/max/wm_data/roundtrip_v5/floor_nmse.json]
"""

import argparse
import json
import os

import _nosim  # noqa: F401

from locomanipulation_game.wm.fit import FitCfg, load_floor, write_report

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("fit_dir")
p.add_argument("--floor", default=FitCfg.floor)
a = p.parse_args()
report = json.load(open(os.path.join(a.fit_dir, "report.json")))
hist = json.load(open(os.path.join(a.fit_dir, "log.json")))
floor = load_floor(a.floor)
write_report(report, hist, a.fit_dir, floor)
print(f"{os.path.join(a.fit_dir, 'report.md')} ({'with' if floor else 'without'} the floor: {a.floor})")
