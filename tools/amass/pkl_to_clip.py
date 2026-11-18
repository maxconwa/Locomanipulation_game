"""Convert GMR H1-2 retarget pkls into kinematic clips (`.npz`, docs/supermimic/plan.md).

Usage:
  python pkl_to_clip.py <src> <out dir> [--workers N] [--overwrite] [--no-reground]

<src> is a directory (every *.pkl under it, the tree mirrored under <out dir>), a
single .pkl, or a quoted glob (paths kept relative to the glob's fixed prefix).
Existing clips are skipped unless --overwrite; each clip is written atomically.

A GMR pkl holds `fps` (float), `root_pos` (T, 3) m, `root_rot` (T, 4) xyzw,
`dof_pos` (T, 27) rad in the model's joint order, and `local_body_pos` /
`link_body_list` (unused here). The clip gets `root_quat` in wxyz with sign
continuity, the model's joint names, and the same fps.

GMR grounds a clip by putting the lowest body *origin* over the whole clip at
z = 0; the H1-2's soles are 0.045 m below the ankle-roll origin, so its pkls have
the feet in the floor. Unless --no-reground, the clip is shifted in z so that the
median over frames of the lowest foot point (foot mesh hulls) is 0.
"""

import argparse
import glob
import multiprocessing as mp
import os
import pathlib
import pickle
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import h12kin  # noqa: E402

_H12 = None


def _h12():
    """Return this process's H12 model, loading it once."""
    global _H12
    if _H12 is None:
        _H12 = h12kin.H12()
    return _H12


def list_inputs(src, suffix):
    """Return [(input path, path relative to the source root)] for a dir, a file or a glob."""
    src = str(src)
    if os.path.isdir(src):
        root = pathlib.Path(src)
        files = sorted(p for p in root.rglob(f"*{suffix}") if p.is_file())
        return [(p, p.relative_to(root)) for p in files]
    if os.path.isfile(src):
        p = pathlib.Path(src)
        return [(p, pathlib.Path(p.name))]
    prefix = []
    for part in pathlib.Path(src).parts:
        if glob.has_magic(part):
            break
        prefix.append(part)
    root = pathlib.Path(*prefix) if prefix else pathlib.Path(".")
    files = sorted(pathlib.Path(p) for p in glob.glob(src, recursive=True) if os.path.isfile(p))
    return [(p, p.relative_to(root)) for p in files]


def pkl_to_clip(motion, h12, reground=True):
    """Return (clip dict, z shift applied in m) from a loaded GMR motion dict."""
    root_pos = np.asarray(motion["root_pos"], dtype=np.float64).copy()
    dof = np.asarray(motion["dof_pos"], dtype=np.float64)
    if dof.ndim != 2 or dof.shape[1] != len(h12.joint_names):
        raise ValueError(f"dof_pos shape {dof.shape}, expected (T, {len(h12.joint_names)})")
    if len(root_pos) != len(dof):
        raise ValueError(f"root_pos has {len(root_pos)} frames, dof_pos {len(dof)}")
    clip = {
        "fps": float(np.asarray(motion["fps"]).item()),
        "root_pos": root_pos,
        "root_quat": h12kin.continuous_quats(h12kin.xyzw_to_wxyz(motion["root_rot"])),
        "joint_names": list(h12.joint_names),
        "joint_pos": dof,
    }
    shift = 0.0
    if reground:
        foot, _, _ = h12.clip_lowest(clip)
        shift = float(np.median(foot))
        clip["root_pos"][:, 2] -= shift
    return clip, shift


def convert_one(args):
    """Convert one pkl to its clip; return (relative path, status, z shift or error)."""
    src, dst, reground = args
    h12 = _h12()  # outside the try: a model that does not load stops the stage
    try:
        with open(src, "rb") as f:
            motion = pickle.load(f)
        clip, shift = pkl_to_clip(motion, h12, reground)
        h12kin.save_clip(dst, **clip)
        return str(src), "ok", shift
    except Exception as e:  # one bad file must not stop a batch of thousands
        return str(src), "error", f"{type(e).__name__}: {e}"


def main(argv=None):
    """Convert every pkl under the source into the output tree; return 1 when no clip exists or was made."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-reground", action="store_true")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    if not os.path.exists(a.src) and not glob.has_magic(a.src):
        print(f"pkl_to_clip: {a.src} does not exist", file=sys.stderr)
        return 2
    h12kin.H12()  # load the model (and its limits) here first, so a missing file stops the stage
    jobs, skipped = [], 0
    for src, rel in list_inputs(a.src, ".pkl"):
        dst = out / rel.with_suffix(".npz")
        if dst.exists() and not a.overwrite:
            skipped += 1
            continue
        jobs.append((src, dst, not a.no_reground))
    ok, errors = 0, []
    with mp.Pool(a.workers, maxtasksperchild=200) as pool:
        for src, status, info in pool.imap_unordered(convert_one, jobs, chunksize=8):
            if status == "ok":
                ok += 1
            else:
                errors.append((src, info))
                print(f"pkl_to_clip: {src}: {info}", file=sys.stderr)
    print(f"pkl_to_clip: {ok} converted, {skipped} already there, {len(errors)} failed -> {out}")
    return 1 if errors and not ok and not skipped else 0


if __name__ == "__main__":
    sys.exit(main())
