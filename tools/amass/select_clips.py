"""Build the training set from the clips that passed the filter, with velocity and end-effector coverage reports.

Usage:
  python select_clips.py <report.csv> <clip dir> <selected dir> <reports dir>
      [--max-tier 0|1|2] [--mirror] [--workers N] [--min-bin-seconds S]

Both agents train on the same clips, whole-body, so each passing clip (its trimmed
segment) gets two taggings and is selected when it is useful for either:

  legs  the body-frame velocity command SuperMimic's velocity task would see (the
        clip resampled to 50 Hz as mjlab's csv_to_npz does, root linear and angular
        velocity averaged over a centered 25-frame window clamped to the clip's own
        frames, rotated into the root frame: [vx, vy, wz]), with name hints from the
        AMASS path, gives a tier:
          0  locomotion: walk, run, backward, sidestep or turn in the commands;
          1  standing / idle (in the commands, or a locomotion name that does not move);
          2  everything else;
  arms  the Magpie tool frames (h12kin.TOOL_OFFSET on each wrist_yaw_link) in the
        pelvis frame while the base is slow: `arms` = 1 when, for one hand, they
        visit at least ARM_MIN_CELLS cells of ARM_CELL_M and move faster than
        ARM_MIN_SPEED at the 90th percentile, over at least SLOW_MIN_S of slow base.

A clip is selected when its tier is at most --max-tier (default 1) or `arms` is 1,
unless its AMASS path names an activity the robot cannot learn from a flat-floor
reference (NAME_EXCLUDE: sitting, lying, crawling, kneeling, climbing, stairs,
treadmills, handstands and acrobatics, ...; matched on whole words). Selected clips
are written trimmed, joints clamped into the retarget model's range intersected with
golem_safety's position-target range, to <selected dir> (tree mirrored; with --mirror
also a left-right mirrored copy `<name>_mirror.npz`), and listed in
<reports dir>/manifest.csv, tier 0 first. Selection refuses to run (exit 2) on a
missing filter report or one in which no clip passed; a selected file whose clip could
not be read is kept, others no longer selected are removed.

Coverage of the selected set (seconds of 50-Hz frames):
  coverage.png, coverage_bins.csv        3-D bins over vx +-1.5 m/s, vy +-0.5 m/s,
                                         wz +-3.14 rad/s (`thin` under --min-bin-seconds)
  coverage_regions.csv                   named regions (pure sidestep, backward, turn in
                                         place, ...), share of the in-box seconds (`thin` under 2 %)
  ee_coverage.png, ee_coverage_bins.csv  left and right tool-frame positions in the pelvis
                                         frame on EE_EDGES' 10-cm grid (occupied cells only)
"""

import argparse
import csv
import multiprocessing as mp
import os
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import filter_clips
import h12kin
import mirror

FPS = 50.0  # Hz, mjlab motion rate
WINDOW = 25  # frames, SuperMimic's VelocityTaskCfg.window_frames
BOX = ((-1.5, 1.5), (-0.5, 0.5), (-3.14, 3.14))  # SuperMimic's command ranges: vx, vy m/s, wz rad/s
EDGES = (np.linspace(-1.5, 1.5, 13), np.linspace(-0.5, 0.5, 9), np.linspace(-3.14, 3.14, 9))
AXES = ("vx", "vy", "wz")
SUSTAIN_S = 1.0  # s, how long a kinematic tag's condition must hold; GUESS

# Arms tagging; all GUESS until checked on retargeted AMASS.
SLOW_SPEED = 0.3  # m/s, base linear command below which the base is slow
SLOW_YAW = 0.5  # rad/s, base yaw-rate command below which the base is slow
SLOW_MIN_S = 1.0  # s of slow base a clip needs for the arms tag
ARM_CELL_M = 0.1  # m, cell size of the tool-frame workspace count
ARM_MIN_CELLS = 6  # cells one tool frame must visit while the base is slow
ARM_MIN_SPEED = 0.25  # m/s, 90th-percentile tool-frame speed (pelvis frame) while the base is slow
# m, pelvis frame: x forward, y left, z up; the end-effector coverage grid (10-cm cells).
EE_EDGES = (np.linspace(-0.5, 1.0, 16), np.linspace(-1.0, 1.0, 21), np.linspace(-0.8, 1.2, 21))
SIDES = ("left", "right")


def _words(*alternatives):
    """Return a regex matching any of the alternatives as whole words of `words()` output."""
    return r"\b(?:" + "|".join(alternatives) + r")\b"


# Name hints, matched on the lower-cased path split into words (camelCase, digits and
# punctuation split). AMASS file names are free text per dataset; CMU's are numbers, so
# the kinematics carry the tagging there.
NAME_LOCO = {
    "walk": _words("walk", "walks", "walking", "walked"),
    "run": _words("run", "runs", "running", "jog", "jogs", "jogging", "sprint", "sprints", "sprinting"),
    "turn": _words("turn", "turns", "turning", "pivot", "pivots", "pivoting"),
    "sidestep": _words("side ?steps?", "sidestepping", "sideways", "lateral", "strafe", "side walk", "cross ?steps?"),
    "backward": _words("backward", "backwards", "walk back", "back walk", "retro"),
    "stand": _words("stand", "stands", "standing", "idle", "rest", "still", "wait", "waits", "waiting"),
    "startstop": _words("start", "starts", "starting", "stop", "stops", "stopping"),
}
NAME_EXCLUDE = _words(
    "sit", "sits", "sitting", "sitdown", "seated", "chair", "chairs", "wheelchair", "stool", "bench",
    "sofa", "couch", "bed", "lie", "lies", "lying", "liedown", "laying", "crawl", "crawls", "crawling",
    "kneel", "kneels", "kneeling", "climb", "climbs", "climbing", "ladder", "stair", "stairs",
    "upstairs", "downstairs", "staircase", "treadmill", "handstand", "handstands", "cartwheel",
    "cartwheels", "somersault", "somersaults", "flip", "flips", "backflip", "frontflip", "breakdance",
    "breakdancing", "acrobatic", "acrobatics", "push ?ups?", "fall", "falls", "falling", "ski", "skis",
    "skiing", "skate", "skates", "skating", "skateboard", "bicycle", "bike", "cycling", "motorcycle",
    "horse", "moonwalk",
)  # fmt: skip


def words(path):
    """Return the path as lower-case words: camelCase, digits and punctuation split."""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(path))
    s = re.sub(r"[^A-Za-z]+", " ", s)
    return " " + s.lower() + " "


def name_tags(path):
    """Return (locomotion tags from the name, True when the name names an excluded activity)."""
    w = words(path)
    tags = [f"name_{k}" for k, rx in NAME_LOCO.items() if re.search(rx, w)]
    return tags, re.search(NAME_EXCLUDE, w) is not None


def longest_run(mask):
    """Return the length of the longest True run."""
    return max((e - s for s, e in filter_clips.runs(mask)), default=0)


def motion_tags(cmd):
    """Return kinematic tags of 50-Hz commands (T, 3) [vx m/s, vy m/s, wz rad/s].

    A tag needs its condition held for SUSTAIN_S without a break, so the pelvis
    sway of in-place motions (weight shifts, stretching) does not count as stepping.
    """
    vx, vy, wz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
    speed = np.hypot(vx, vy)
    idle = (speed < 0.1) & (np.abs(wz) < 0.2)
    moving = (speed > 0.25) | (np.abs(wz) > 0.5)
    conditions = {
        "walk": (speed > 0.25) & (speed <= 1.6) & (vx > 0.1),
        "run": speed > 1.6,
        "backward": vx < -0.25,
        "sidestep": (np.abs(vy) > 0.25) & (np.abs(vy) > np.abs(vx)),
        "turn": np.abs(wz) > 0.6,
        "turn_in_place": (np.abs(wz) > 0.6) & (speed < 0.25),
    }
    tags = [k for k, m in conditions.items() if longest_run(m) >= SUSTAIN_S * FPS]
    if idle.mean() >= 0.3:
        tags.append("idle")
    if longest_run(idle) >= 0.5 * FPS and longest_run(moving) >= 0.5 * FPS:
        tags.append("startstop")
    return tags


def tier_of(motion, name_loco):
    """Return the clip's legs tier (0 locomotion, 1 standing, 2 other) from its tags."""
    if set(motion) & {"walk", "run", "backward", "sidestep", "turn", "turn_in_place"}:
        return 0
    if "idle" in motion or name_loco:
        return 1
    return 2


def resampled(clip):
    """Return the clip resampled to FPS (positions lerped, orientations slerped)."""
    pos, quat, q = h12kin.resample(clip, FPS)
    return dict(clip, fps=FPS, root_pos=pos, root_quat=quat, joint_pos=q)


def clip_commands(clip):
    """Return the 50-Hz body-frame velocity commands (T, 3) of a clip."""
    pos, quat, _ = h12kin.resample(clip, FPS)
    return h12kin.velocity_commands(pos, quat, FPS, WINDOW)


def tool_track(clip, h12):
    """Return the tool-frame positions (T, 2, 3), m, in the pelvis frame of a clip at its own rate."""
    xpos, xmat = h12.fk(clip["root_pos"], clip["root_quat"], h12.to_model_order(clip))
    return h12.tool_positions_pelvis(xpos, xmat)


def arm_metrics(tools, cmd):
    """Return the arms tagging of 50-Hz tool positions (T, 2, 3) m and commands (T, 3).

    Keys: `slow_s` s of slow base, `arm_cells` and `arm_speed_p90` m/s for the hand
    with more cells, and `arms` 1 when they pass the ARM_* thresholds.
    """
    slow = (np.hypot(cmd[:, 0], cmd[:, 1]) < SLOW_SPEED) & (np.abs(cmd[:, 2]) < SLOW_YAW)
    slow_s = float(slow.sum() / FPS)
    if len(tools) > 1:
        speed = np.linalg.norm(np.gradient(tools, 1.0 / FPS, axis=0), axis=-1)
    else:
        speed = np.zeros(tools.shape[:2])
    best = (0, 0.0)
    if slow.any():
        for side in range(len(SIDES)):
            cells = len({tuple(c) for c in np.floor(tools[slow, side] / ARM_CELL_M).astype(int)})
            best = max(best, (cells, float(np.percentile(speed[slow, side], 90))))
    arms = int(slow_s >= SLOW_MIN_S and best[0] >= ARM_MIN_CELLS and best[1] >= ARM_MIN_SPEED)
    return {"slow_s": slow_s, "arm_cells": best[0], "arm_speed_p90": best[1], "arms": arms}


def coverage(cmd):
    """Return (seconds per 3-D bin inside the command box, seconds outside it, seconds per REGIONS entry)."""
    h, _ = np.histogramdd(cmd, bins=EDGES)
    vx, vy, wz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
    regions = np.array([f(vx, vy, wz).sum() for f in REGIONS.values()]) / FPS
    return h / FPS, (len(cmd) - h.sum()) / FPS, regions


def ee_coverage(tools):
    """Return (seconds per EE_EDGES cell (2, nx, ny, nz), seconds outside the grid (2,)) of 50-Hz tool positions."""
    hists = np.stack([np.histogramdd(tools[:, s], bins=EE_EDGES)[0] for s in range(len(SIDES))])
    return hists / FPS, (len(tools) - hists.reshape(len(SIDES), -1).sum(axis=1)) / FPS


def clamp_joints(clip, h12):
    """Return the clip with every joint clamped into the model range intersected with golem_safety's target range."""
    lo = np.maximum(h12.lower, h12.golem_lower)
    hi = np.minimum(h12.upper, h12.golem_upper)
    idx = h12.joint_index(clip["joint_names"])
    return dict(clip, joint_pos=np.clip(clip["joint_pos"], lo[idx], hi[idx]))


_H12, _MAP = None, None


def _model():
    """Return this process's H12 model and mirror map, built once."""
    global _H12, _MAP
    if _H12 is None:
        _H12 = h12kin.H12()
        _MAP = mirror.mirror_map(_H12)
    return _H12, _MAP


def tag_clip(clip, rel, h12, max_tier):
    """Return (tags dict, 50-Hz commands (T, 3), 50-Hz tool positions (T, 2, 3)) of a clip; see the module docstring."""
    cmd = clip_commands(clip)
    tools = tool_track(resampled(clip), h12)
    loco, excluded = name_tags(rel)
    mtags = motion_tags(cmd)
    arms = arm_metrics(tools, cmd)
    tier = tier_of(mtags, loco)
    tags = dict(
        tier=tier,
        excluded=excluded,
        selected=(not excluded) and (tier <= max_tier or arms["arms"] == 1),
        tags=" ".join(mtags + loco + (["arms"] if arms["arms"] else []) + (["name_excluded"] if excluded else [])),
        **arms,
    )
    return tags, cmd, tools


def process(args):
    """Tag one passing clip, write it (and its mirror) when selected; return (manifest rows, coverage, status)."""
    src, rel, start, end, out, max_tier, do_mirror = args
    h12, mapping = _model()
    try:
        clip = clamp_joints(h12kin.slice_clip(h12kin.load_clip(src), start, end), h12)
        tags, cmd, tools = tag_clip(clip, rel, h12, max_tier)
    except Exception as e:  # one unreadable clip must not stop the batch
        print(f"select_clips: {src}: {type(e).__name__}: {e}", file=sys.stderr)
        return [], None, "error"
    if not tags["selected"]:
        return [], None, "excluded" if tags["excluded"] else "not selected"
    variants = [("", clip, cmd, tools)]
    if do_mirror:
        mclip = mirror.mirror_clip(clip, h12, mapping)
        variants.append(("_mirror", mclip, clip_commands(mclip), tool_track(resampled(mclip), h12)))
    rows, cov = [], None
    for suffix, c, cm, tl in variants:
        dst_rel = pathlib.Path(rel).with_name(pathlib.Path(rel).stem + suffix + ".npz")
        # Always rewritten: a re-run with new thresholds can move the segment of an unchanged clip.
        h12kin.save_clip(out / dst_rel, **c)
        c_cov = coverage(cm) + ee_coverage(tl)
        cov = c_cov if cov is None else tuple(a + b for a, b in zip(cov, c_cov))
        rows.append(
            dict(
                clip=str(dst_rel),
                source=rel,
                dataset=pathlib.Path(rel).parts[0],
                duration_s=round((len(c["root_pos"]) - 1) / c["fps"], 3),
                tier=tags["tier"],
                arms=tags["arms"],
                tags=tags["tags"],
                mirrored=int(bool(suffix)),
                seg_start=start,
                seg_end=end,
                vx_mean=round(float(cm[:, 0].mean()), 3),
                vy_mean=round(float(cm[:, 1].mean()), 3),
                wz_mean=round(float(cm[:, 2].mean()), 3),
                speed_mean=round(float(np.hypot(cm[:, 0], cm[:, 1]).mean()), 3),
                slow_s=round(tags["slow_s"], 2),
                arm_cells=tags["arm_cells"],
                arm_speed_p90=round(tags["arm_speed_p90"], 3),
            )
        )
    return rows, cov, "selected"


REGIONS = {
    "stand (|v|<0.1, |wz|<0.2)": lambda vx, vy, wz: (np.hypot(vx, vy) < 0.1) & (np.abs(wz) < 0.2),
    "forward slow (0.1<vx<=0.8)": lambda vx, vy, wz: (vx > 0.1) & (vx <= 0.8) & (np.abs(vy) < 0.25),
    "forward fast (vx>0.8)": lambda vx, vy, wz: vx > 0.8,
    "forward top (vx>1.25)": lambda vx, vy, wz: vx > 1.25,
    "backward (vx<-0.2)": lambda vx, vy, wz: vx < -0.2,
    "backward fast (vx<-0.6)": lambda vx, vy, wz: vx < -0.6,
    "sidestep left (vy>0.2, |vx|<0.3)": lambda vx, vy, wz: (vy > 0.2) & (np.abs(vx) < 0.3),
    "sidestep right (vy<-0.2, |vx|<0.3)": lambda vx, vy, wz: (vy < -0.2) & (np.abs(vx) < 0.3),
    "turn in place left (wz>0.5, |v|<0.2)": lambda vx, vy, wz: (wz > 0.5) & (np.hypot(vx, vy) < 0.2),
    "turn in place right (wz<-0.5, |v|<0.2)": lambda vx, vy, wz: (wz < -0.5) & (np.hypot(vx, vy) < 0.2),
    "walk and turn left (wz>0.5, |v|>=0.2)": lambda vx, vy, wz: (wz > 0.5) & (np.hypot(vx, vy) >= 0.2),
    "walk and turn right (wz<-0.5, |v|>=0.2)": lambda vx, vy, wz: (wz < -0.5) & (np.hypot(vx, vy) >= 0.2),
    "fast turn (|wz|>1.5)": lambda vx, vy, wz: np.abs(wz) > 1.5,
}
REGION_MIN_SHARE = 0.02  # share of the set's in-box seconds; GUESS


def region_table(region_seconds, total):
    """Return [(region, seconds, share of total, thin)] from per-region seconds and in-box seconds."""
    out = []
    for name, s in zip(REGIONS, region_seconds):
        share = float(s) / total if total > 0 else 0.0
        out.append((name, float(s), share, share < REGION_MIN_SHARE))
    return out


def write_coverage(hist, outside, region_seconds, reports, min_bin_seconds):
    """Write coverage_bins.csv, coverage_regions.csv and coverage.png; return the region table."""
    with open(reports / "coverage_bins.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["vx_lo", "vx_hi", "vy_lo", "vy_hi", "wz_lo", "wz_hi", "seconds", "thin"])
        for i, j, k in np.ndindex(hist.shape):
            bounds = [round(float(EDGES[a][c + d]), 3) for a, c in enumerate((i, j, k)) for d in (0, 1)]
            w.writerow(bounds + [round(float(hist[i, j, k]), 2), int(hist[i, j, k] < min_bin_seconds)])
    regions = region_table(region_seconds, hist.sum())
    with open(reports / "coverage_regions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", "seconds", "share", "thin"])
        for name, s, share, thin in regions:
            w.writerow([name, round(s, 1), round(share, 4), int(thin)])
        w.writerow(["outside the command box", round(outside, 1), "", ""])
    plot_coverage(hist, reports / "coverage.png")
    return regions


def write_ee_coverage(ee_hist, ee_outside, reports):
    """Write ee_coverage_bins.csv (occupied cells) and ee_coverage.png; return the occupied cells per side."""
    with open(reports / "ee_coverage_bins.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["side", "x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi", "seconds"])
        for s, side in enumerate(SIDES):
            for i, j, k in zip(*np.nonzero(ee_hist[s])):
                bounds = [round(float(EE_EDGES[a][c + d]), 3) for a, c in enumerate((i, j, k)) for d in (0, 1)]
                w.writerow([side] + bounds + [round(float(ee_hist[s, i, j, k]), 2)])
        for s, side in enumerate(SIDES):
            w.writerow([side, "outside the grid", "", "", "", "", "", round(float(ee_outside[s]), 1)])
    plot_ee_coverage(ee_hist, reports / "ee_coverage.png")
    return [int((ee_hist[s] > 0).sum()) for s in range(len(SIDES))]


def _plt():
    """Return matplotlib's pyplot on the Agg backend and LogNorm."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    return plt, LogNorm


def plot_coverage(hist, path):
    """Save pairwise 2-D and 1-D marginal histograms (seconds) of the velocity coverage as a PNG."""
    plt, LogNorm = _plt()
    labels = ("vx (m/s)", "vy (m/s)", "wz (rad/s)")
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), facecolor="white")
    pairs = ((0, 1), (0, 2), (1, 2))
    vmax = max(1.0, max(hist.sum(axis=tuple({0, 1, 2} - set(p))).max() for p in pairs))
    for col, (a, b) in enumerate(pairs):
        h2 = hist.sum(axis=tuple({0, 1, 2} - {a, b}))
        im = ax[0, col].pcolormesh(
            EDGES[a],
            EDGES[b],
            np.where(h2 > 0, h2, np.nan).T,
            cmap="Blues",
            norm=LogNorm(vmin=1.0, vmax=vmax),
            edgecolors="white",
            linewidth=1.0,
        )
        ax[0, col].set_facecolor("#f2f2f2")
        ax[0, col].set_xlabel(labels[a])
        ax[0, col].set_ylabel(labels[b])
        ax[0, col].set_title(f"{AXES[a]} vs {AXES[b]} (s; grey = none)", fontsize=10)
        fig.colorbar(im, ax=ax[0, col], label="seconds")
    for a in range(3):
        h1 = hist.sum(axis=tuple({0, 1, 2} - {a}))
        centers = 0.5 * (EDGES[a][1:] + EDGES[a][:-1])
        ax[1, a].bar(centers, h1, width=0.9 * np.diff(EDGES[a]), color="#2a6fb0")
        ax[1, a].set_xlabel(labels[a])
        ax[1, a].set_ylabel("seconds")
        ax[1, a].grid(axis="y", color="#dddddd", linewidth=0.8)
        ax[1, a].set_axisbelow(True)
        for s in ("top", "right"):
            ax[1, a].spines[s].set_visible(False)
    fig.suptitle(
        f"Velocity-command coverage of the selected clips: {hist.sum() / 3600:.2f} h in the "
        "command box (50 Hz, 25-frame centered mean, root frame)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_ee_coverage(ee_hist, path):
    """Save the left and right tool-frame position histograms (seconds) as top, side and front projections."""
    plt, LogNorm = _plt()
    labels = ("x forward (m)", "y left (m)", "z up (m)")
    views = (("top", 0, 1), ("side", 0, 2), ("front", 1, 2))
    fig, ax = plt.subplots(2, 3, figsize=(15, 9), facecolor="white")
    vmax = max(1.0, max(ee_hist[s].sum(axis=3 - a - b).max() for s in range(len(SIDES)) for _, a, b in views))
    for s, side in enumerate(SIDES):
        for col, (view, a, b) in enumerate(views):
            h2 = ee_hist[s].sum(axis=3 - a - b)
            im = ax[s, col].pcolormesh(
                EE_EDGES[a],
                EE_EDGES[b],
                np.where(h2 > 0, h2, np.nan).T,
                cmap="Blues",
                norm=LogNorm(vmin=1.0, vmax=vmax),
            )
            ax[s, col].set_facecolor("#f2f2f2")
            ax[s, col].set_aspect("equal")
            ax[s, col].set_xlabel(labels[a])
            ax[s, col].set_ylabel(labels[b])
            ax[s, col].set_title(f"{side} tool frame, {view} view (s; grey = none)", fontsize=10)
            fig.colorbar(im, ax=ax[s, col], label="seconds")
    fig.suptitle("End-effector coverage of the selected clips: Magpie tool frames in the pelvis frame (50 Hz)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


MANIFEST_COLUMNS = [
    "clip",
    "source",
    "dataset",
    "duration_s",
    "tier",
    "arms",
    "tags",
    "mirrored",
    "seg_start",
    "seg_end",
    "vx_mean",
    "vy_mean",
    "wz_mean",
    "speed_mean",
    "slow_s",
    "arm_cells",
    "arm_speed_p90",
]


def remove_stale(out, keep, unread):
    """Delete the .npz files under out that are not in keep, except the copies of unreadable clips; return them."""
    stale = []
    if out.exists():
        for p in out.rglob("*.npz"):
            rel = str(p.relative_to(out))
            if rel in keep or rel.removesuffix(".npz").removesuffix("_mirror") in unread:
                continue
            stale.append(p)
    for p in stale:
        p.unlink()
    return stale


def main(argv=None):
    """Select, write and report the training clips; return 2 when the filter report is missing or passes nothing."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report")
    ap.add_argument("clips")
    ap.add_argument("selected")
    ap.add_argument("reports")
    ap.add_argument("--max-tier", type=int, default=1, choices=(0, 1, 2))
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--min-bin-seconds", type=float, default=5.0)
    a = ap.parse_args(argv)
    clips, out, reports = pathlib.Path(a.clips), pathlib.Path(a.selected), pathlib.Path(a.reports)
    rows = filter_clips.read_report(a.report)
    if not rows:
        print(
            f"select_clips: the filter report {a.report} is missing or empty; run the filter first "
            f"({out} is left as it is)",
            file=sys.stderr,
        )
        return 2
    jobs = [
        (clips / r["clip"], r["clip"], int(r["seg_start"]), int(r["seg_end"]), out, a.max_tier, a.mirror)
        for r in rows.values()
        if str(r["passed"]) == "1"
    ]
    if not jobs:
        print(
            f"select_clips: no clip of the {len(rows)} in {a.report} passed the filter; check its reasons "
            f"({out} is left as it is)",
            file=sys.stderr,
        )
        return 2
    _model()  # load the model here first, so a missing file stops selection before any clip is touched
    reports.mkdir(parents=True, exist_ok=True)
    manifest, unread, status_count = [], set(), {}
    hist, outside, region_seconds = np.zeros([len(e) - 1 for e in EDGES]), 0.0, np.zeros(len(REGIONS))
    ee_hist, ee_outside = np.zeros([len(SIDES)] + [len(e) - 1 for e in EE_EDGES]), np.zeros(len(SIDES))
    with mp.Pool(a.workers, maxtasksperchild=500) as pool:
        for job, (r, cov, status) in zip(jobs, pool.imap(process, jobs, chunksize=4)):
            status_count[status] = status_count.get(status, 0) + 1
            if status == "error":
                unread.add(job[1].removesuffix(".npz"))
            manifest.extend(r)
            if cov is not None:
                hist += cov[0]
                outside += cov[1]
                region_seconds += cov[2]
                ee_hist += cov[3]
                ee_outside += cov[4]
    stale = remove_stale(out, {m["clip"] for m in manifest}, unread)
    manifest.sort(key=lambda m: (m["tier"], m["dataset"], m["clip"]))
    tmp = reports / ".manifest.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(manifest)
    os.replace(tmp, reports / "manifest.csv")
    regions = write_coverage(hist, outside, region_seconds, reports, a.min_bin_seconds)
    ee_cells = write_ee_coverage(ee_hist, ee_outside, reports)
    hours = sum(m["duration_s"] for m in manifest) / 3600
    per_tier = {t: sum(1 for m in manifest if m["tier"] == t) for t in range(3)}
    arms_only = sum(1 for m in manifest if m["arms"] == 1 and m["tier"] > a.max_tier)
    print(
        f"select_clips: {len(jobs)} passing clips -> {len(manifest)} selected files "
        f"(tier 0: {per_tier[0]}, tier 1: {per_tier[1]}, tier 2: {per_tier[2]}, {arms_only} of them for the arms "
        f"only; {'mirrors included, ' if a.mirror else ''}{hours:.2f} h); not selected: "
        f"{status_count.get('not selected', 0)}, excluded by name: {status_count.get('excluded', 0)}, "
        f"unreadable: {len(unread)}; {len(stale)} stale files removed"
    )
    print(
        f"select_clips: {int((hist < a.min_bin_seconds).sum())} of {hist.size} velocity bins under "
        f"{a.min_bin_seconds:g} s; {outside:.0f} s outside the command box"
    )
    for name, s, share, thin in regions:
        print(f"  {'THIN ' if thin else '     '}{name:42s} {s:9.1f} s  {100 * share:5.1f} %")
    print(
        f"select_clips: 10-cm tool-frame cells occupied: left {ee_cells[0]}, right {ee_cells[1]} "
        f"(of {ee_hist[0].size}); {ee_outside[0]:.0f} s / {ee_outside[1]:.0f} s outside the grid"
    )
    print(f"select_clips: manifest and coverage in {reports}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
