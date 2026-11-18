"""Retarget an AMASS SMPL-X directory to the H1-2 with GMR, on the CPU, resumably.

Usage (GMR's environment; run_amass.sh does this):
  cd third_party/GMR && uv run python ../../tools/amass/retarget_amass.py <AMASS dir> <pkl dir>
      [--robot unitree_h1_2] [--workers N] [--body-models DIR] [--min-free-gb G]
      [--motion-timeout S] [--stagger-s S] [--skip-hard] [--retry-failed] [--limit N]
      [--dry-run] [--check-input]

Per motion it does what GMR's scripts/smplx_to_robot_dataset.py's process_file
does — load_smplx_file, get_smplx_data_offline_fast at 30 fps,
GeneralMotionRetargeting frame by frame, KinematicsModel FK for local_body_pos
and the grounding (lowest body origin over the clip at z = 0), root started at
x = y = 0 — and writes the same pkl keys (`fps`, `root_pos`, `root_rot` xyzw,
`dof_pos`, `local_body_pos`, `link_body_list`). It differs from that script in:
  - KinematicsModel runs on the CPU (the script hard-codes cuda:0);
  - the SMPL-X body model runs in chunks of CHUNK frames without autograd or
    vertex output (load_smplx_chunked; the same arguments as GMR's
    load_smplx_file), so a long 120-fps motion does not need tens of GB;
  - workers first start --stagger-s apart, and each waits before a motion while
    less than --min-free-gb (default 4 GB) is available; the script waits for 30 GB
    free, which a 31 GB machine never has;
  - each worker runs one thread (torch, OpenMP, MKL, OpenBLAS) and its stdout (GMR's
    prints) goes to /dev/null; this process prints one line per motion;
  - it does not drop BMLrub and EKUT by dataset name; the H1-2 filter decides;
  - each pkl is written to a temporary file and renamed, so an interrupted run
    leaves no truncated pkl for the next run to skip as done;
  - failures are listed in <pkl dir>/_failed.tsv and not retried unless --retry-failed.
It needs GMR's working tree patched to the H1-2 URDF's shoulder-roll limits
(gmr_patch.py) and stops with the command that applies the patch otherwise.

Each motion in progress has a marker in <pkl dir>/_inflight/ (its path, the worker's
pid and creation time, the start time). A motion whose worker dies (e.g. killed by the
kernel out of memory) or that gives no result within --motion-timeout (its worker is
killed) is recorded in _failed.tsv and the run goes on. Markers left by a run that was
itself killed are recorded in _failed.tsv at the next start. The run aborts (exit 3,
the markers of the motions it stopped removed) on SIGINT, SIGTERM or SIGHUP, after
MAX_DEATHS worker deaths in a row with no motion finishing, or when no result arrives
for --motion-timeout + STALL_GRACE_S with no motion in progress (a stuck pool).

Before any work it checks the input: no motions, archives not unpacked, or first files
without the SMPL-X N keys (an SMPL+H download has `poses` and `mocap_framerate`) stop
it with exit 2 and the fix. --check-input does only that.

Motions whose names contain crawl, _lie, upstairs or downstairs (any case) are
skipped, as GMR's script does; --skip-hard also skips GMR's assets/hard_motions lists
(matched on the flattened relative path, e.g. ACCAD_Male2Walking_c3d_B18_..._stageii).
Inputs are *.npz (and *.pkl) except *_stagei.npz shape files. --limit N retargets an
evenly spaced sample of N of the motions still to do (a probe); every run ends with
its rate, the peak memory per worker and the time the motions left would take.

Exit codes:
  0  every motion retargeted (or already there)
  1  the run completed and some motions failed (listed in _failed.tsv)
  2  bad arguments or input (no motions, archives not unpacked, not SMPL-X N), or
     GMR's shoulder-roll patch missing
  3  aborted: interrupted, workers dying repeatedly, or a stuck pool; re-run to resume
"""

import argparse
import hashlib
import multiprocessing as mp
import os
import pathlib
import pickle
import signal
import sys
import time
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gmr_patch

GMR_ROOT = gmr_patch.GMR_ROOT
NAME_EXCLUDE = ("crawl", "_lie", "upstairs", "downstairs")
TGT_FPS = 30
CHUNK = 1000  # frames per SMPL-X forward pass; LBS holds ~0.7 MB per frame
MAX_DEATHS = 3  # worker deaths in a row (no motion finishing between) that abort the run
POLL_S = 5.0  # s between checks of the in-flight markers while waiting for results
STALL_GRACE_S = 60.0  # s beyond --motion-timeout without results or markers that abort the run
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
# Keys GMR reads from an AMASS SMPL-X N motion, and the keys of AMASS's SMPL+H downloads.
SMPLX_KEYS = ("pose_body", "root_orient", "trans", "betas", "gender", "mocap_frame_rate")
SMPLH_KEYS = ("poses", "mocap_framerate")
ARCHIVES = ("*.tar.bz2", "*.tar.gz", "*.tgz", "*.tar", "*.zip")
EXIT_OK, EXIT_SOME_FAILED, EXIT_BAD_INPUT, EXIT_ABORTED = 0, 1, 2, 3


def hard_motions():
    """Return the set of flattened motion names in GMR's assets/hard_motions/*.txt."""
    names = set()
    for p in sorted((GMR_ROOT / "assets" / "hard_motions").glob("*.txt")):
        for line in p.read_text().splitlines():
            if line.startswith("Motion:"):
                names.add(line.split(":", 1)[1].split(",")[0].strip().rsplit(".", 1)[0])
    return names


def list_motions(src):
    """Return [(path, path relative to src)] of the motion files under src, sorted."""
    src = pathlib.Path(src)
    out = []
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.suffix not in (".npz", ".pkl") or p.name.startswith("."):
            continue
        if p.name.endswith("_stagei.npz") or p.stem in ("shape", "neutral_stagei"):
            continue
        out.append((p, p.relative_to(src)))
    return out


def list_jobs(src, tgt, skip_hard=False, retry_failed=False):
    """Return ([(source path, target pkl path, relative path)], {reason: count} of skipped motions)."""
    tgt = pathlib.Path(tgt)
    hard = hard_motions() if skip_hard else set()
    failed = set() if retry_failed else set(read_failed(tgt))
    jobs, skipped = [], {}

    def skip(reason):
        """Count one motion skipped for reason."""
        skipped[reason] = skipped.get(reason, 0) + 1

    for p, rel in list_motions(src):
        dst = tgt / rel.with_suffix(".pkl")
        if any(s in p.stem.lower() for s in NAME_EXCLUDE):
            skip("name excluded")
        elif str(rel.with_suffix("")).replace(os.sep, "_") in hard:
            skip("hard motion")
        elif dst.exists():
            skip("already retargeted")
        elif str(rel) in failed:
            skip("failed before")
        else:
            jobs.append((p, dst, str(rel)))
    return jobs, skipped


def sample(jobs, limit):
    """Return an evenly spaced sample of limit jobs (all of them when limit is 0 or not smaller)."""
    if not limit or limit >= len(jobs):
        return list(jobs)
    return [jobs[i * len(jobs) // limit] for i in range(limit)]


def read_failed(tgt):
    """Return {relative path: error} from <tgt>/_failed.tsv."""
    path = pathlib.Path(tgt) / "_failed.tsv"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        rel, _, err = line.partition("\t")
        out[rel] = err
    return out


def write_failed(tgt, failed):
    """Write {relative path: error} to <tgt>/_failed.tsv atomically, sorted (removed when empty)."""
    path = pathlib.Path(tgt) / "_failed.tsv"
    if not failed:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_name("._failed.tsv.tmp")
    tmp.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(failed.items())))
    os.replace(tmp, path)


def gender_of(value):
    """Return an AMASS `gender` entry (str, bytes, or a 0-d or 1-element array of either) as a lower-case str."""
    import numpy as np

    v = np.asarray(value)
    v = v.reshape(-1)[0] if v.size == 1 else value
    if isinstance(v, bytes):
        v = v.decode()
    return str(v).strip().lower()


def check_input(src, body_models, n_check=3):
    """Return '' when src holds unpacked AMASS SMPL-X N motions GMR can read, else the problem and its fix.

    Reads the first motion of each of the first n_check datasets (top-level directories).
    """
    import numpy as np

    src = pathlib.Path(src)
    motions = list_motions(src)
    archives = sorted({p for pattern in ARCHIVES for p in src.rglob(pattern)})
    if not motions:
        if archives:
            return (
                f"{src} holds {len(archives)} archive(s) ({archives[0].name}, ...) and no unpacked motions. "
                f'Unpack them into it first:\n  for f in {src}/*.tar.bz2; do tar -xjf "$f" -C {src}; done'
            )
        return f"{src} holds no motions (*.npz): is it the directory the AMASS archives were unpacked into?"
    firsts = {}
    for p, rel in motions:
        firsts.setdefault(rel.parts[0], p)
    for p in list(firsts.values())[:n_check]:
        try:
            with np.load(p, allow_pickle=True) as z:
                keys = set(z.files)
                gender = gender_of(z["gender"]) if "gender" in keys else None
        except Exception as e:
            return f"{p} could not be read as an AMASS motion: {type(e).__name__}: {e}"
        missing = [k for k in SMPLX_KEYS if k not in keys]
        if all(k in keys for k in SMPLH_KEYS) and "pose_body" not in keys:
            return (
                f"{p} is an AMASS SMPL+H motion (keys {', '.join(SMPLH_KEYS)}), not SMPL-X: download the "
                "'SMPL-X N' column of each dataset on https://amass.is.tue.mpg.de (not 'SMPL+H G')"
            )
        if missing:
            return (
                f"{p} lacks the SMPL-X N keys {', '.join(missing)} (has {', '.join(sorted(keys))}): download "
                "the 'SMPL-X N' column on https://amass.is.tue.mpg.de"
            )
        if gender not in ("neutral", "male", "female"):
            return f"{p}: gender {gender!r} is not neutral, male or female"
        model = pathlib.Path(body_models) / "smplx" / f"SMPLX_{gender.upper()}.npz"
        if gender != "neutral" and not model.exists():
            return (
                f"{p} is gender {gender!r} (AMASS's SMPL-X G column?) and {model} is missing: "
                "use the SMPL-X N download, or add the gendered SMPL-X models"
            )
    if archives:
        print(
            f"retarget_amass: warning: {len(archives)} archive(s) under {src} beside the unpacked motions "
            "(not unpacked yet?)",
            file=sys.stderr,
        )
    return ""


def wait_for_memory(min_free_gb, max_wait_s=1800):
    """Block while less than min_free_gb of memory is available, up to max_wait_s."""
    import psutil

    waited = 0
    while psutil.virtual_memory().available / 2**30 < min_free_gb and waited < max_wait_s:
        time.sleep(10)
        waited += 10


def load_smplx_chunked(path, body_models, create=None):
    """Return (smplx data, body model, output, human height) as GMR's load_smplx_file, in chunks.

    The output carries only what get_smplx_data_offline_fast reads: `joints`
    (N, J, 3), `global_orient` (N, 3) and `full_pose` (N, 165), as torch tensors.
    `gender` is normalised (bytes or arrays to a lower-case str) before it picks the model.
    """
    import types

    import numpy as np
    import torch

    if create is None:
        import smplx

        create = smplx.create
    with np.load(path, allow_pickle=True) as z:
        data = dict(z)
    data["gender"] = np.array(gender_of(data["gender"]))
    body_model = create(body_models, "smplx", gender=str(data["gender"]), use_pca=False)
    n = data["pose_body"].shape[0]
    betas = torch.tensor(data["betas"]).float().view(1, -1)
    parts = {"joints": [], "global_orient": [], "full_pose": []}
    with torch.no_grad():
        for s in range(0, n, CHUNK):
            m = min(n, s + CHUNK) - s
            out = body_model(
                betas=betas,
                global_orient=torch.tensor(data["root_orient"][s : s + m]).float(),
                body_pose=torch.tensor(data["pose_body"][s : s + m]).float(),
                transl=torch.tensor(data["trans"][s : s + m]).float(),
                left_hand_pose=torch.zeros(m, 45),
                right_hand_pose=torch.zeros(m, 45),
                jaw_pose=torch.zeros(m, 3),
                leye_pose=torch.zeros(m, 3),
                reye_pose=torch.zeros(m, 3),
                return_full_pose=True,
                return_verts=False,
            )
            for k in parts:
                parts[k].append(getattr(out, k))
    output = types.SimpleNamespace(**{k: torch.cat(v) for k, v in parts.items()})
    b = data["betas"]
    height = 1.66 + 0.1 * (b[0] if b.ndim == 1 else b[0, 0])  # GMR's height estimate, m
    return data, body_model, output, height


def retarget_file(src, robot, body_models):
    """Return GMR's pkl dict for one SMPL-X motion, computed on the CPU."""
    import numpy as np
    import torch
    from general_motion_retargeting import GeneralMotionRetargeting, KinematicsModel
    from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast

    smplx_data, body_model, smplx_output, height = load_smplx_chunked(str(src), body_models)
    frames, fps = get_smplx_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=TGT_FPS)
    retargeter = GeneralMotionRetargeting(src_human="smplx", tgt_robot=robot, actual_human_height=height, verbose=False)
    qpos = np.array([retargeter.retarget(f).copy() for f in frames])
    root_pos = qpos[:, :3].copy()
    root_rot = qpos[:, 3:7][:, [1, 2, 3, 0]].copy()  # MuJoCo wxyz -> xyzw, as GMR stores it
    dof_pos = qpos[:, 7:].copy()
    km = KinematicsModel(retargeter.xml_file, device="cpu")
    n = len(qpos)
    ident = torch.zeros((n, 4))
    ident[:, -1] = 1.0
    dof = torch.from_numpy(dof_pos).float()
    local_body_pos, _ = km.forward_kinematics(torch.zeros((n, 3)), ident, dof)
    body_pos, _ = km.forward_kinematics(torch.from_numpy(root_pos).float(), torch.from_numpy(root_rot).float(), dof)
    root_pos[:, 2] -= torch.min(body_pos[..., 2]).item()
    root_pos[:, :2] -= root_pos[0, :2]
    return {
        "fps": fps,
        "root_pos": root_pos,
        "root_rot": root_rot,
        "dof_pos": dof_pos,
        "local_body_pos": local_body_pos.numpy(),
        "link_body_list": km.body_names,
    }


def marker_path(markers, rel):
    """Return the in-flight marker file of a motion (named by a hash of its relative path)."""
    return pathlib.Path(markers) / (hashlib.sha1(rel.encode()).hexdigest() + ".inflight")


def read_markers(markers):
    """Return [(marker path, relative path, worker pid, worker creation time, start time)] under markers."""
    out = []
    for p in sorted(pathlib.Path(markers).glob("*.inflight")):
        try:
            rel, pid, created, start = p.read_text().rstrip("\n").split("\t")
            out.append((p, rel, int(pid), float(created), float(start)))
        except (OSError, ValueError):
            continue
    return out


def worker_alive(pid, created):
    """Return True when the process pid, created at `created` (s since the epoch), exists and is not a zombie."""
    import psutil

    try:
        proc = psutil.Process(pid)
        return abs(proc.create_time() - created) < 0.01 and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def _init_worker(counter, stagger_s, workers):
    """Set up a pool worker: start it stagger_s after the previous one, one thread, stdout to /dev/null, no SIGINT.

    SIGINT is the parent's to handle (Ctrl-C reaches the whole process group).
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with counter.get_lock():
        slot = counter.value
        counter.value += 1
    if slot < workers:
        time.sleep(slot * stagger_s)
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    # GMR's KinematicsModel uses torch.jit.script, deprecated in this torch: one warning per worker.
    warnings.filterwarnings("ignore", category=FutureWarning)
    import torch

    torch.set_num_threads(1)


def run_job(args):
    """Retarget one motion and write its pkl atomically; return (relative path, error or '', s, frames, peak RSS GiB).

    The motion's in-flight marker exists from before the work starts until the pkl is
    written or the error caught.
    """
    import resource

    import psutil

    src, dst, rel, robot, body_models, min_free_gb, markers, fn = args
    marker = marker_path(markers, rel)
    created = psutil.Process().create_time()
    marker.write_text(f"{rel}\t{os.getpid()}\t{created}\t{time.time()}\n")
    frames, err = 0, ""
    wait_for_memory(min_free_gb)
    t0 = time.time()
    # Restarted after the wait, so --motion-timeout counts the work only.
    marker.write_text(f"{rel}\t{os.getpid()}\t{created}\t{t0}\n")
    try:
        motion = fn(src, robot, body_models)
        frames = len(motion["dof_pos"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(motion, f)
        os.replace(tmp, dst)
    except Exception as e:  # one bad motion must not stop a batch of thousands
        err = f"{type(e).__name__}: {e}".replace("\n", " ").replace("\t", " ")
    marker.unlink(missing_ok=True)
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KiB -> GiB
    return rel, err, time.time() - t0, frames, rss_gb


class Interrupted(Exception):
    """Raised in the main process on SIGTERM or SIGHUP, as KeyboardInterrupt is on SIGINT."""


def _raise_interrupted(signum, frame):
    """Turn a termination signal into Interrupted."""
    raise Interrupted(signal.Signals(signum).name)


def recover_markers(markers, failed):
    """Record in failed the motions a killed run left in flight (their worker is gone); return how many."""
    n = 0
    for p, rel, pid, created, start in read_markers(markers):
        if worker_alive(pid, created):
            continue
        since = time.strftime("%Y-%m-%d %H:%M", time.localtime(start))
        failed[rel] = f"WorkerLost: in flight since {since} when its run was killed (out of memory?)"
        p.unlink(missing_ok=True)
        n += 1
    return n


def retarget_all(jobs, tgt, robot, body_models, workers, min_free_gb, motion_timeout, stagger_s, fn=None):
    """Retarget jobs [(src, dst, rel)] in a worker pool; return (exit code, stats dict).

    fn(src, robot, body_models) -> motion dict is the per-motion work (retarget_file
    unless given; a module-level function, as it is pickled to the workers). A motion
    that succeeds leaves _failed.tsv; one that fails, times out or loses its worker
    enters it.
    """
    tgt = pathlib.Path(tgt)
    markers = tgt / "_inflight"
    markers.mkdir(parents=True, exist_ok=True)
    failed = read_failed(tgt)
    fn = fn or retarget_file
    args = [(s, d, r, robot, body_models, min_free_gb, str(markers), fn) for s, d, r in jobs]
    stats = dict(done=0, failed=0, lost=0, frames=0, busy_s=0.0, rss_gb=0.0, wall_s=0.0)
    total = len(args)
    if not total:
        return EXIT_OK, stats
    for var in THREAD_VARS:
        os.environ[var] = "1"  # inherited by the spawned workers before they import numpy or torch
    ctx = mp.get_context("spawn")  # torch and MuJoCo are not fork-safe once initialised
    counter = ctx.Value("i", 0)
    old = {s: signal.signal(s, _raise_interrupted) for s in (signal.SIGTERM, signal.SIGHUP)}
    t0 = last_progress = time.time()
    deaths, code = 0, EXIT_OK
    pool = ctx.Pool(workers, initializer=_init_worker, initargs=(counter, stagger_s, workers), maxtasksperchild=20)

    def record(rel, err):
        """Record one finished motion (err '' = success) in _failed.tsv."""
        if err:
            failed[rel] = err
            stats["failed"] += 1
        elif failed.pop(rel, None) is None:
            return
        write_failed(tgt, failed)

    try:
        it = pool.imap_unordered(run_job, args)
        while stats["done"] + stats["failed"] < total:
            try:
                rel, err, secs, frames, rss = it.next(timeout=POLL_S)
            except mp.TimeoutError:
                now = time.time()
                for p, rel, pid, created, start in read_markers(markers):
                    if not worker_alive(pid, created):
                        err = "WorkerDied: its worker process died (killed, e.g. out of memory)"
                        deaths += 1
                    elif now - start > motion_timeout:
                        os.kill(pid, signal.SIGKILL)
                        err = f"Timeout: no result in {motion_timeout:.0f} s (worker killed)"
                    else:
                        continue
                    p.unlink(missing_ok=True)
                    stats["lost"] += 1
                    last_progress = now
                    record(rel, err)
                    print(f"[{stats['done'] + stats['failed']}/{total}] FAILED {err}: {rel}", flush=True)
                if deaths >= MAX_DEATHS:
                    print(
                        f"retarget_amass: {deaths} workers died in a row; stopping. Out of memory? Lower "
                        "--workers (AMASS_WORKERS) or raise --min-free-gb, then re-run.",
                        file=sys.stderr,
                    )
                    code = EXIT_ABORTED
                    break
                if now - last_progress > motion_timeout + STALL_GRACE_S and not read_markers(markers):
                    print(
                        f"retarget_amass: no result for {now - last_progress:.0f} s and no motion in progress "
                        "(a stuck worker pool); stopping. Re-run to resume.",
                        file=sys.stderr,
                    )
                    code = EXIT_ABORTED
                    break
                continue
            last_progress = time.time()
            stats["rss_gb"] = max(stats["rss_gb"], rss)
            record(rel, err)
            if not err:
                deaths = 0
                stats["done"] += 1
                stats["frames"] += frames
                stats["busy_s"] += secs
            i = stats["done"] + stats["failed"]
            rate = i / max(time.time() - t0, 1e-6)
            status = f"FAILED {err}" if err else f"ok {secs:.0f} s, {frames} frames"
            print(f"[{i}/{total}] {status}: {rel} (eta {(total - i) / rate / 60:.0f} min)", flush=True)
    except (KeyboardInterrupt, Interrupted) as e:
        print(f"retarget_amass: interrupted ({type(e).__name__} {e}); stopping. Re-run to resume.", file=sys.stderr)
        code = EXIT_ABORTED
    finally:
        pool.terminate()
        pool.join()
        for s, h in old.items():
            signal.signal(s, h)
        stats["wall_s"] = time.time() - t0
    if code == EXIT_ABORTED:
        # The motions this run stopped are not at fault: forget their markers.
        for p, *_ in read_markers(markers):
            p.unlink(missing_ok=True)
        return code, stats
    return (EXIT_SOME_FAILED if stats["failed"] else EXIT_OK), stats


def duration(seconds):
    """Return seconds as '2 h 05 min' or '7 min'."""
    minutes = int(round(seconds / 60))
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def probe_report(stats, workers, rest, rest_bytes, run_bytes, min_free_gb):
    """Return the lines reporting a run's rate and memory and the time the motions left would take.

    rest is the number of motions left and rest_bytes their file size; run_bytes is the
    file size of the motions this run retargeted.
    """
    import psutil

    n = stats["done"]
    lines = [
        f"retarget_amass: {n} motions ({stats['frames'] / TGT_FPS / 60:.1f} min at {TGT_FPS} fps) in "
        f"{stats['wall_s'] / 60:.1f} min with {workers} worker(s); peak RSS per worker {stats['rss_gb']:.2f} GB"
    ]
    if not n or stats["busy_s"] <= 0:
        return lines
    per_motion = stats["busy_s"] / n  # s of one worker per motion
    lines.append(
        f"retarget_amass: {per_motion:.1f} s of one worker per motion, "
        f"{stats['frames'] / stats['busy_s']:.0f} frames/s per worker, {n / stats['wall_s']:.3f} motions/s overall"
    )
    if rest:
        total_gb = psutil.virtual_memory().total / 2**30
        fit = max(1, int((total_gb - min_free_gb) // max(stats["rss_gb"], 0.1)))
        by_count = rest * per_motion
        by_size = rest_bytes / max(run_bytes, 1) * stats["busy_s"]
        for w in sorted({workers, fit}):
            note = f" (as many as fit in {total_gb:.0f} GB at the peak RSS)" if w == fit else ""
            lines.append(
                f"retarget_amass: ETA for the other {rest} motions with {w} worker(s){note}, if the rate "
                f"scales with workers: ~{duration(by_count / w)} by count, ~{duration(by_size / w)} by file size"
            )
    return lines


def main(argv=None):
    """Check the input, then retarget every motion under the AMASS directory that is not done yet."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("tgt")
    ap.add_argument("--robot", default="unitree_h1_2")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--body-models", default=str(GMR_ROOT / "assets" / "body_models"))
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--motion-timeout", type=float, default=1800.0, help="s one motion may take before it fails")
    ap.add_argument("--stagger-s", type=float, default=10.0, help="s between the first starts of the workers")
    ap.add_argument("--skip-hard", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="retarget an evenly spaced sample of this many motions")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-input", action="store_true", help="only check the input and exit")
    a = ap.parse_args(argv)
    if not pathlib.Path(a.src).is_dir():
        print(f"retarget_amass: {a.src} is not a directory", file=sys.stderr)
        return EXIT_BAD_INPUT
    problem = check_input(a.src, a.body_models)
    if problem:
        print(f"retarget_amass: {problem}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if a.check_input:
        print(f"retarget_amass: {a.src} holds AMASS SMPL-X N motions")
        return EXIT_OK
    tgt = pathlib.Path(a.tgt)
    if not a.dry_run:
        msg = gmr_patch.problem(GMR_ROOT)
        if msg:
            print(f"retarget_amass: {msg}", file=sys.stderr)
            return EXIT_BAD_INPUT
        tgt.mkdir(parents=True, exist_ok=True)
        failed = read_failed(tgt)
        lost = recover_markers(tgt / "_inflight", failed)
        if lost:
            write_failed(tgt, failed)
            print(f"retarget_amass: {lost} motion(s) in flight when an earlier run was killed: recorded in _failed.tsv")
    all_jobs, skipped = list_jobs(a.src, tgt, a.skip_hard, a.retry_failed)
    jobs = sample(all_jobs, a.limit)
    print(
        f"retarget_amass: {len(jobs)} to retarget"
        + (f" (an evenly spaced sample of {len(all_jobs)})" if len(jobs) < len(all_jobs) else "")
        + "; skipped: "
        + (", ".join(f"{k} {v}" for k, v in skipped.items()) or "none")
    )
    if a.dry_run:
        for _, dst, rel in jobs:
            print(f"  {rel} -> {dst}")
        return EXIT_OK
    code, stats = retarget_all(
        jobs, tgt, a.robot, a.body_models, a.workers, a.min_free_gb, a.motion_timeout, a.stagger_s
    )
    in_run = {r for _, _, r in jobs}
    rest = [s for s, _, r in all_jobs if r not in in_run]
    for line in probe_report(
        stats,
        a.workers,
        len(rest),
        sum(p.stat().st_size for p in rest),
        sum(s.stat().st_size for s, _, _ in jobs),
        a.min_free_gb,
    ):
        print(line)
    print(
        f"retarget_amass: {stats['done']} retargeted, {stats['failed']} failed "
        f"({stats['lost']} of them timed out or lost their worker) -> {tgt}"
        + ("; ABORTED, re-run to resume" if code == EXIT_ABORTED else "")
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
