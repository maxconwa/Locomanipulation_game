"""One video of the same program in both simulators: MuJoCo left, Isaac right.

    python -m evals.mujoco.get_video --legs <ckpt> --arms <ckpt> --elbows_out 0 --save_program --out <dir>/mujoco.mp4
    PYTHONPATH=source/locomanipulation_game python -m evals.isaac.get_video --legs <ckpt> --arms same \\
        --program <dir>/mujoco.program.json --out <dir>/isaac.mp4 env.colliders=full
    python -m evals.policy_tests.side_by_side --mujoco <dir>/mujoco.mp4 --isaac <dir>/isaac.mp4 --out <dir>/both.mp4

The two traces must agree on the step times, the velocity commands and the rope's share, step by step; otherwise no
video is made. Needs ffmpeg."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

SHARE_TOL = 0.02   # of the weight: a policy step of the 1 s release is 0.01


def check(a: dict, b: dict) -> str:
    """Stops where the two videos did not run the same program; else the falls and hand errors of both."""
    if len(a["t"]) != len(b["t"]) or not np.allclose(a["t"], b["t"], atol=1e-6):
        raise SystemExit(f"different step times: {len(a['t'])} steps in MuJoCo, {len(b['t'])} in Isaac")
    for key, tol in (("cmd", 1e-6), ("share", SHARE_TOL)):
        off = np.abs(a[key] - b[key]).reshape(len(a["t"]), -1).max(1)
        if not off.max() <= tol:
            raise SystemExit(f"{key} differs by up to {off.max():.3g}, first at {a['t'][np.flatnonzero(~(off <= tol))[0]]:.2f} s")
    has = [np.isfinite(x["wrist_mm"]).all(1) for x in (a, b)]
    if not (has[0] == has[1]).all() and not (a["falls"][-1] or b["falls"][-1]):
        raise SystemExit(f"arm goals at different times, first at {a['t'][np.flatnonzero(has[0] != has[1])[0]]:.2f} s")
    return "; ".join(f"{name}: {int(x['falls'][-1])} falls, median hand error {np.nanmedian(x['wrist_mm']):.0f} mm"
                     for name, x in (("MuJoCo", a), ("Isaac", b)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("mujoco", "isaac", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    traces = [dict(np.load(f.with_suffix(".trace.npz"))) for f in (a.mujoco, a.isaac)]
    print(f"[policy tests] same program in both; {check(*traces)}")
    # MuJoCo's left tile is the camera Isaac's is set to
    join = "[0:v]crop=iw/2:ih:0:0,scale=960:540[l];[1:v]scale=960:540[r];[l][r]hstack=inputs=2:shortest=1[v]"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "4", "-i", str(a.mujoco), "-i", str(a.isaac),
                    "-filter_complex", join, "-map", "[v]", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", str(a.out)],
                   check=True)
    print(f"[policy tests] wrote {a.out}")


if __name__ == "__main__":
    main()
