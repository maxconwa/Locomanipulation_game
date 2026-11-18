#!/usr/bin/env bash
# Turn an unpacked AMASS (SMPL-X N) directory into selected H1-2 kinematic clips.
#
# Usage:
#   tools/amass/run_amass.sh <AMASS dir> [out dir]
#   tools/amass/run_amass.sh --help
#
# Arguments:
#   <AMASS dir>  unpacked AMASS SMPL-X N archives, one directory per dataset
#                (e.g. ~/Downloads/amass/CMU/..., ~/Downloads/amass/KIT/...)
#   [out dir]    default data/ at the repository root (gitignored); writes
#                  amass_pkl/        GMR retarget pkls, AMASS tree mirrored; _failed.tsv
#                                    lists the motions that failed, _inflight/ marks the
#                                    ones being retargeted
#                  clips/all/        every pkl as a kinematic clip (.npz)
#                  clips/selected/   the training set, trimmed (and mirrored copies)
#                  reports/          filter_report.csv, manifest.csv, coverage.png,
#                                    coverage_bins.csv, coverage_regions.csv,
#                                    ee_coverage.png, ee_coverage_bins.csv
#
# Every stage skips work already done, so an interrupted run is resumed by
# running the same command again. Before the retarget stage it checks the input
# (motions unpacked, SMPL-X N keys), the SMPL-X body models, and that GMR's
# working tree has the H1-2 URDF's shoulder-roll limits (applied by
# `python3 tools/amass/gmr_patch.py apply`).
#
# Environment:
#   AMASS_WORKERS         retarget processes (default 8; each holds a SMPL-X model, ~1-2 GB)
#   AMASS_LIMIT           retarget only an evenly spaced sample of this many motions (a probe;
#                         default 0 = all); every retarget run ends with its rate, the peak
#                         memory per worker and the time the motions left would take
#   AMASS_RETRY_FAILED    1 retries the motions listed in amass_pkl/_failed.tsv (default 0)
#   AMASS_MOTION_TIMEOUT  s one motion may take before it is recorded as failed (default 1800)
#   AMASS_MIN_FREE_GB     a worker waits before a motion while less memory is available (default 4)
#   AMASS_BODY_MODELS     directory holding smplx/SMPLX_*.npz (default third_party/GMR/assets/body_models)
#   AMASS_SKIP_HARD       1 skips GMR's assets/hard_motions lists (default 0)
#   CLIP_WORKERS          processes for conversion, filter and selection (default: CPUs - 2)
#   AMASS_KEEP_AT_LIMIT   1 keeps clips that sit at a joint limit (the filter only reports it;
#                         selection clamps every clip into range either way) (default 0)
#   AMASS_MIRROR          1 (default) adds a left-right mirrored copy of each selected clip; 0 does not
#   AMASS_MAX_TIER        highest legs tier selected: 0 locomotion, 1 + standing (default), 2 + all
#                         passing; clips with arm activity are selected at any tier
#   AMASS_STAGES          stages to run, comma-separated (default retarget,convert,filter,select);
#                         e.g. AMASS_STAGES=filter,select re-runs the filter and selection after a
#                         threshold change (delete reports/filter_report.csv first to re-measure)
#
# Exit codes:
#   0  done (motions that failed to retarget are listed in amass_pkl/_failed.tsv and skipped)
#   1  a stage failed, or the retarget stage aborted (interrupted, workers dying repeatedly,
#      a stuck worker pool): later stages are not run; re-run to resume
#   2  bad arguments or input (no motions, archives not unpacked, not SMPL-X N), SMPL-X body
#      models missing, or GMR's shoulder-roll patch not applied
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }

if [[ $# -ge 1 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  usage
  exit 0
fi
if [[ $# -lt 1 || $# -gt 2 ]]; then
  usage >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
GMR="$REPO/third_party/GMR"
AMASS="$(realpath -m "$1")"
OUT="$(realpath -m "${2:-$REPO/data}")"
CLIP_WORKERS="${CLIP_WORKERS:-$(( $(nproc) > 3 ? $(nproc) - 2 : 1 ))}"
BODY_MODELS="$(realpath -m "${AMASS_BODY_MODELS:-$GMR/assets/body_models}")"
AMASS_STAGES=",${AMASS_STAGES:-retarget,convert,filter,select},"
stage() { [[ "$AMASS_STAGES" == *",$1,"* ]]; }
# Print a message and exit (default code 1).
fail() { echo "run_amass: $1" >&2; exit "${2:-1}"; }

[[ -d "$AMASS" ]] || fail "$1 is not a directory" 2

# One Python environment for every stage: GMR's (MuJoCo, torch, smplx), plus
# matplotlib for the coverage plots.
py() { (cd "$GMR" && uv run --quiet --with matplotlib python "$@"); }

if stage retarget; then
  # The input first: motions unpacked, SMPL-X N keys in the first files.
  py "$HERE/retarget_amass.py" "$AMASS" "$OUT/amass_pkl" --body-models "$BODY_MODELS" --check-input \
    || exit 2

  # The SMPL-X body models. smplx.create in GMR's environment opens
  # SMPLX_<GENDER>.npz (its default ext); AMASS SMPL-X N motions are gender
  # "neutral", so NEUTRAL is required and FEMALE/MALE only for gendered data.
  MODELS="$BODY_MODELS/smplx"
  if [[ ! -f "$MODELS/SMPLX_NEUTRAL.npz" ]]; then
    cat >&2 <<EOF
run_amass: the SMPL-X body models are not in place.
  Download "SMPL-X v1.1" (models_smplx_v1_1.zip) from https://smpl-x.is.tue.mpg.de
  (registration, non-commercial licence), unzip it, and copy
      models/smplx/SMPLX_NEUTRAL.npz
      models/smplx/SMPLX_FEMALE.npz
      models/smplx/SMPLX_MALE.npz
  into
      $MODELS/
  (only the .npz files are needed: GMR's smplx package opens .npz by default;
  .pkl files would need ext='pkl' in smplx's body_models.py, which this script does not set).
EOF
    if ls "$MODELS"/SMPLX_*.pkl >/dev/null 2>&1; then
      echo "  Found .pkl models in $MODELS but no SMPLX_NEUTRAL.npz: copy the .npz files too." >&2
    fi
    exit 2
  fi
  for g in FEMALE MALE; do
    [[ -f "$MODELS/SMPLX_$g.npz" ]] || echo "run_amass: warning: $MODELS/SMPLX_$g.npz missing (gendered motions will fail)" >&2
  done

  # GMR's IK clamps at its MJCF ranges: the retarget needs the URDF shoulder-roll limits there.
  python3 "$HERE/gmr_patch.py" check || exit 2
fi

mkdir -p "$OUT/amass_pkl" "$OUT/clips/all" "$OUT/clips/selected" "$OUT/reports"

# 1. Retarget every AMASS motion to the H1-2 with GMR (CPU), skipping done ones.
#    Exit 1 there means the run completed and some motions failed (listed in
#    _failed.tsv): the later stages go on. 2 is bad input; anything else an abort.
if stage retarget; then
  ARGS=(--workers "${AMASS_WORKERS:-8}" --body-models "$BODY_MODELS"
        --motion-timeout "${AMASS_MOTION_TIMEOUT:-1800}" --min-free-gb "${AMASS_MIN_FREE_GB:-4}"
        --limit "${AMASS_LIMIT:-0}")
  [[ "${AMASS_SKIP_HARD:-0}" == "1" ]] && ARGS+=(--skip-hard)
  [[ "${AMASS_RETRY_FAILED:-0}" == "1" ]] && ARGS+=(--retry-failed)
  set +e
  py "$HERE/retarget_amass.py" "$AMASS" "$OUT/amass_pkl" "${ARGS[@]}"
  rc=$?
  set -e
  case $rc in
    0|1) ;;
    2) exit 2 ;;
    *) fail "the retarget stage stopped (exit $rc); later stages not run. Re-run to resume." ;;
  esac
fi

# 2. GMR pkls -> kinematic clips (wxyz root quaternion, joint names, feet re-grounded).
if stage convert; then
  py "$HERE/pkl_to_clip.py" "$OUT/amass_pkl" "$OUT/clips/all" --workers "$CLIP_WORKERS" \
    || fail "the convert stage failed"
fi

# 3. Feasibility filter: per-clip metrics, pass/fail with the reason, the kept segment.
if stage filter; then
  KEEP=()
  [[ "${AMASS_KEEP_AT_LIMIT:-0}" == "1" ]] && KEEP=(--keep-at-limit)
  py "$HERE/filter_clips.py" "$OUT/clips/all" "$OUT/reports/filter_report.csv" --workers "$CLIP_WORKERS" \
    "${KEEP[@]}" || fail "the filter stage failed"
fi

# 4. Selection: trimmed (and mirrored) copies, manifest, velocity and end-effector coverage.
if stage select; then
  MIRROR=()
  [[ "${AMASS_MIRROR:-1}" == "1" ]] && MIRROR=(--mirror)
  py "$HERE/select_clips.py" "$OUT/reports/filter_report.csv" "$OUT/clips/all" \
    "$OUT/clips/selected" "$OUT/reports" --max-tier "${AMASS_MAX_TIER:-1}" --workers "$CLIP_WORKERS" \
    "${MIRROR[@]}" || fail "the select stage failed"
fi

# 5. Summary.
py "$HERE/summary.py" "$OUT"
