"""Build a 100 Hz command-conditioned motion library cache under `logs/motion_cache/`.

Ingests Unitree LAFAN1 H1-2 CSV clips (30 Hz) and/or internal AMASS `h12_amass` .npz clips (50 Hz),
resamples to 100 Hz, enforces 2026-12-16 measured CL_Assets joint limits & cuRobo Magpie collision
filtering, extracts heading-frame velocity commands, contact-aligned gait phases, and pelvis-frame
wrist/grasp poses, applies L-R mirroring + optional walk time-stretching + synthetic pre-pose/stand
transition clips, and writes a single contiguous binary `.pt` cache for fast GPU loading.

Never commit derived motion caches to git (LAFAN1 is CC BY-NC-ND; AMASS is non-commercial).

Example:
    python scripts/motion/build_motion_lib.py \
        --lafan1 data/lafan1_retargeting_h1_2/h1_2 \
        --out logs/motion_cache/lafan1_100hz.pt

    python scripts/motion/build_motion_lib.py \
        --lafan1 data/lafan1_retargeting_h1_2/h1_2 \
        --amass logs/motion_cache/h12_amass \
        --out logs/motion_cache/combined_100hz.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import os
import random
from pathlib import Path

# Bypass locomanipulation_game/__init__.py so this runs cleanly without Isaac Sim.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "wm"))
import _nosim  # noqa: F401, E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from locomanipulation_game.motion.dataset import (  # noqa: E402
    PreprocessCfg,
    discover_motion_files,
    generate_prepose_and_stand_clips,
    load_amass_npz,
    load_curobo_collider,
    load_lafan1_csv,
    load_measured_target_limits,
    mirror_raw_clip,
    pack_motion_library,
    process_clip_to_segments,
)
from locomanipulation_game.motion.kinematics import H12Kinematics  # noqa: E402
from locomanipulation_game.motion.smplx_retarget import retarget_smplx_npz  # noqa: E402


_WORKER_STATE: dict = {}


def _init_smplx_worker(cfg_dict: dict, lo_lim: np.ndarray, hi_lim: np.ndarray) -> None:
    torch.set_num_threads(1)
    cfg = PreprocessCfg(**cfg_dict)
    _WORKER_STATE["cfg"] = cfg
    _WORKER_STATE["lo"] = lo_lim
    _WORKER_STATE["hi"] = hi_lim
    _WORKER_STATE["kin"] = H12Kinematics(device="cpu")
    _WORKER_STATE["collider"] = load_curobo_collider(device="cpu") if cfg.check_curobo_collision else None


def _process_smplx_batch(paths: list[str]) -> list[dict]:
    cfg = _WORKER_STATE["cfg"]
    lo, hi = _WORKER_STATE["lo"], _WORKER_STATE["hi"]
    kin, collider = _WORKER_STATE["kin"], _WORKER_STATE["collider"]
    out: list[dict] = []
    for p in paths:
        raw = retarget_smplx_npz(p, kin=kin, min_duration_s=cfg.min_segment_s)
        if raw is None:
            continue
        segs = process_clip_to_segments(raw, cfg, kin, lo, hi, collider=collider, speed_scale=1.0)
        if segs:
            out.extend(segs)
            if cfg.mirror:
                m_segs = process_clip_to_segments(mirror_raw_clip(raw), cfg, kin, lo, hi, collider=collider, speed_scale=1.0)
                out.extend(m_segs)
    return out


def _classify_segment(seg: dict) -> str:
    cmd = seg["cmd_vel"]
    spd = np.hypot(cmd[:, 0], cmd[:, 1])
    if (spd < 0.08).mean() >= 0.12 and (spd > 0.25).mean() >= 0.15:
        return "transition"
    vx_m, vy_m, wz_m = float(np.mean(cmd[:, 0])), float(np.mean(np.abs(cmd[:, 1]))), float(np.mean(np.abs(cmd[:, 2])))
    if vx_m <= -0.10:
        return "bwd"
    if vy_m >= 0.12 and vy_m >= 0.5 * abs(vx_m):
        return "lat"
    if wz_m >= 0.25:
        return "turn"
    if vx_m >= 0.08 and vx_m <= 0.58:
        return "fwd_slow"
    if vx_m > 0.58:
        return "fwd_fast"
    ee_std = float(np.linalg.norm(np.std(seg["ee_pos_b"], axis=0), axis=-1).max())
    return "stand_arm" if ee_std >= 0.06 else "stand_calm"


def _stratify_amass_segments(segs: list[dict], max_minutes: float, fps: float) -> list[dict]:
    if max_minutes <= 0.0:
        return segs
    total_min = sum(len(s["joint_pos"]) for s in segs) / (fps * 60.0)
    if total_min <= max_minutes:
        return segs
    buckets: dict[str, list[dict]] = {}
    for s in segs:
        buckets.setdefault(_classify_segment(s), []).append(s)
    # Balanced target shares prioritizing Paper-v0 command coverage + stand-to-walk transitions + arm reaches
    shares = {
        "transition": 0.22,
        "fwd_slow": 0.18,
        "bwd": 0.12,
        "lat": 0.12,
        "turn": 0.14,
        "stand_arm": 0.12,
        "fwd_fast": 0.06,
        "stand_calm": 0.04,
    }
    rng = random.Random(42)
    kept: list[dict] = []
    leftover: list[dict] = []
    used_min = 0.0
    for bname, share in shares.items():
        items = buckets.get(bname, [])
        rng.shuffle(items)
        cap = max_minutes * share
        b_min = 0.0
        for s in items:
            m = len(s["joint_pos"]) / (fps * 60.0)
            if b_min + m <= cap:
                kept.append(s)
                b_min += m
                used_min += m
            else:
                leftover.append(s)
        print(f"    bucket {bname:11s}: kept {b_min:5.1f} / avail {sum(len(x['joint_pos']) for x in items)/(fps*60.0):6.1f} min")
    # Fill any unused budget from leftover priority buckets
    rng.shuffle(leftover)
    for s in leftover:
        m = len(s["joint_pos"]) / (fps * 60.0)
        if used_min + m <= max_minutes:
            kept.append(s)
            used_min += m
    return kept


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build 100 Hz H1-2 motion library cache for Stage-1 pretraining.")
    p.add_argument("--lafan1", type=str, default=str(REPO_ROOT / "data" / "lafan1_retargeting_h1_2" / "h1_2"),
                   help="Directory of Unitree LAFAN1 H1-2 CSV clips (empty string to skip).")
    p.add_argument("--amass", type=str, default="",
                   help="Optional directory of internal retargeted AMASS h12_amass .npz clips.")
    p.add_argument("--amass_smplx", type=str, default="",
                   help="Optional directory of raw SMPL-X N AMASS (*_stageii.npz) for direct SO(3) H1-2 retargeting.")
    p.add_argument("--max_amass_minutes", type=float, default=360.0,
                   help="Stratified cap on AMASS clean minutes in the cache (keeps VRAM comfortable; 0 = unlimited).")
    p.add_argument("--workers", type=int, default=8, help="CPU worker processes for SMPL-X retargeting.")
    p.add_argument("--out", type=str, default=str(REPO_ROOT / "logs" / "motion_cache" / "lafan1_100hz.pt"),
                   help="Output binary .pt cache path (must live under logs/ or /tmp).")
    p.add_argument("--max_amass", type=int, default=0, help="Optional cap on number of AMASS clips (0 = all).")
    p.add_argument("--no_mirror", action="store_true", help="Disable L-R bilateral mirroring.")
    p.add_argument("--time_stretch", type=float, default=0.60,
                   help="Add slow time-stretched copies of clean walk clips (0 to disable).")
    p.add_argument("--n_prepose", type=int, default=16, help="Number of synthetic pre-pose -> upright stand clips.")
    p.add_argument("--n_stand_reach", type=int, default=16, help="Number of synthetic stationary stand+reach clips.")
    p.add_argument("--no_curobo", action="store_true", help="Skip cuRobo Magpie gripper self-collision check.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def _guard_out_path(out_path: Path) -> None:
    resolved = out_path.resolve()
    logs_dir = (REPO_ROOT / "logs").resolve()
    tmp_dir = Path("/tmp").resolve()
    if not (str(resolved).startswith(str(logs_dir)) or str(resolved).startswith(str(tmp_dir))):
        raise ValueError(f"Refusing to write derived motion cache outside logs/ or /tmp: {resolved}")


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    _guard_out_path(out_path)

    t0 = time.time()
    cfg = PreprocessCfg(
        mirror=not args.no_mirror,
        time_stretch_walks=args.time_stretch,
        check_curobo_collision=not args.no_curobo,
    )
    lo_lim, hi_lim = load_measured_target_limits()
    kin = H12Kinematics(device=args.device)
    collider = load_curobo_collider(device=args.device) if cfg.check_curobo_collision else None

    files = discover_motion_files(args.lafan1 or None, args.amass or None)
    if args.max_amass > 0:
        lafan = [f for f in files if f[0] == "lafan1"]
        amass = [f for f in files if f[0] == "amass"][: args.max_amass]
        files = lafan + amass
    print(f"[build_motion_lib] Discovered {len(files)} input files "
          f"(lafan1={sum(k == 'lafan1' for k, _ in files)}, amass={sum(k == 'amass' for k, _ in files)})")

    segments: list[dict] = []
    skipped = 0
    for i, (kind, path) in enumerate(files):
        try:
            raw = load_lafan1_csv(path) if kind == "lafan1" else load_amass_npz(path)
        except Exception as exc:
            print(f"  [warn] failed loading {path}: {exc}")
            skipped += 1
            continue

        variants = [(raw, 1.0)]
        if cfg.mirror:
            variants.append((mirror_raw_clip(raw), 1.0))
        if cfg.time_stretch_walks > 0 and kind == "lafan1" and raw.name.startswith(("walk1_", "walk2_", "walk3_")):
            variants.append((raw, cfg.time_stretch_walks))
            if cfg.mirror:
                variants.append((mirror_raw_clip(raw), cfg.time_stretch_walks))

        for clip_v, sp in variants:
            segs = process_clip_to_segments(clip_v, cfg, kin, lo_lim, hi_lim, collider=collider, speed_scale=sp)
            segments.extend(segs)

        if (i + 1) % 20 == 0 or (i + 1) == len(files):
            tot_min = sum(len(s["joint_pos"]) for s in segments) / (cfg.target_fps * 60.0)
            print(f"  [{i + 1}/{len(files)}] segments={len(segments)}, clean_min={tot_min:.1f} min "
                  f"({time.time() - t0:.1f}s)")

    # Optional direct SO(3) retargeting of raw SMPL-X N AMASS (*_stageii.npz)
    amass_smplx_segs: list[dict] = []
    if args.amass_smplx:
        smplx_root = Path(args.amass_smplx)
        smplx_files = sorted(
            str(p)
            for p in smplx_root.rglob("*_stageii.npz")
            if p.is_file()
            and "treadmill" not in str(p).lower()
            and "cal_" not in p.stem.lower()
            and "shape" not in p.stem.lower()
        )
        if args.max_amass > 0:
            rng = random.Random(42)
            rng.shuffle(smplx_files)
            smplx_files = smplx_files[: args.max_amass]
        print(f"[build_motion_lib] Retargeting {len(smplx_files)} raw SMPL-X AMASS clips on {args.workers} CPU workers...")
        import dataclasses
        cfg_dict = dataclasses.asdict(cfg)
        batch_size = 32
        batches = [smplx_files[k : k + batch_size] for k in range(0, len(smplx_files), batch_size)]
        done_files = 0
        with ProcessPoolExecutor(
            max_workers=max(1, args.workers),
            initializer=_init_smplx_worker,
            initargs=(cfg_dict, lo_lim, hi_lim),
        ) as ex:
            for b_segs in ex.map(_process_smplx_batch, batches):
                amass_smplx_segs.extend(b_segs)
                done_files = min(len(smplx_files), done_files + batch_size)
                if done_files % 640 == 0 or done_files == len(smplx_files):
                    a_min = sum(len(s["joint_pos"]) for s in amass_smplx_segs) / (cfg.target_fps * 60.0)
                    print(f"  [SMPL-X {done_files}/{len(smplx_files)}] segments={len(amass_smplx_segs)}, "
                          f"raw_clean_min={a_min:.1f} min ({time.time() - t0:.1f}s)", flush=True)
        print(f"[build_motion_lib] Stratifying {len(amass_smplx_segs)} AMASS segments -> cap {args.max_amass_minutes:.0f} min:")
        amass_smplx_segs = _stratify_amass_segments(amass_smplx_segs, args.max_amass_minutes, cfg.target_fps)
        segments.extend(amass_smplx_segs)

    # Synthetic pre-pose -> upright stand transitions and stationary arm-reach clips
    if args.n_prepose > 0 or args.n_stand_reach > 0:
        syn_clips = generate_prepose_and_stand_clips(
            kin, lo_lim, hi_lim, fps=cfg.target_fps, n_prepose_transitions=args.n_prepose, n_stand_reaches=args.n_stand_reach
        )
        for sc in syn_clips:
            segments.extend(process_clip_to_segments(sc, cfg, kin, lo_lim, hi_lim, collider=None, speed_scale=1.0))

    meta = {
        "lafan1_dir": args.lafan1,
        "amass_dir": args.amass,
        "mirror": cfg.mirror,
        "time_stretch_walks": cfg.time_stretch_walks,
        "n_prepose": args.n_prepose,
        "n_stand_reach": args.n_stand_reach,
        "skipped_files": skipped,
    }
    packed = pack_motion_library(segments, out_path, fps=cfg.target_fps, meta=meta)

    # Coverage summary
    cmd = packed["cmd_vel"].numpy()
    q = packed["joint_pos"].numpy()
    total_frames = len(cmd)
    total_min = total_frames / (cfg.target_fps * 60.0)
    in_box = (np.abs(cmd[:, 0]) <= 0.5) & (np.abs(cmd[:, 1]) <= 0.5) & (np.abs(cmd[:, 2]) <= 1.0)
    stand = (np.hypot(cmd[:, 0], cmd[:, 1]) <= 0.05) & (np.abs(cmd[:, 2]) <= 0.05)
    fwd = (cmd[:, 0] >= 0.1) & (cmd[:, 0] <= 0.5) & (np.abs(cmd[:, 1]) <= 0.15) & (np.abs(cmd[:, 2]) <= 0.2)
    bwd = (cmd[:, 0] <= -0.1) & (cmd[:, 0] >= -0.5) & (np.abs(cmd[:, 1]) <= 0.15) & (np.abs(cmd[:, 2]) <= 0.2)
    lat = (np.abs(cmd[:, 1]) >= 0.1) & (np.abs(cmd[:, 1]) <= 0.5) & (np.abs(cmd[:, 0]) <= 0.15) & (np.abs(cmd[:, 2]) <= 0.2)
    turn = (np.abs(cmd[:, 2]) >= 0.2) & (np.abs(cmd[:, 2]) <= 1.0) & (np.hypot(cmd[:, 0], cmd[:, 1]) <= 0.15)
    limit_viol = ((q < lo_lim - 1e-6) | (q > hi_lim + 1e-6)).sum()

    print("\n=== Motion Library Built ===")
    print(f"Path: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Segments: {len(segments)} | Total frames: {total_frames} ({total_min:.2f} min @ {cfg.target_fps:.0f} Hz)")
    by_src = {}
    for s in segments:
        by_src[s["source"]] = by_src.get(s["source"], 0) + len(s["joint_pos"])
    for src, nf in sorted(by_src.items()):
        print(f"  source={src:10s}: {nf / (cfg.target_fps * 60.0):6.2f} min")
    print(f"In Paper-v0 vel box: {in_box.sum() / (cfg.target_fps * 60.0):.2f} min ({100 * in_box.mean():.1f}%)")
    print(f"  stand={stand.sum() / 6000:.2f}m, fwd={fwd.sum() / 6000:.2f}m, bwd={bwd.sum() / 6000:.2f}m, "
          f"lat={lat.sum() / 6000:.2f}m, turn={turn.sum() / 6000:.2f}m")
    print(f"Measured target-limit violations: {limit_viol}")
    print(f"Elapsed: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
