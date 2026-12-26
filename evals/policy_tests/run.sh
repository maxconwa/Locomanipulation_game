#!/usr/bin/env bash
# The tests after every training, for a policy trained in either simulator.
#
#   bash evals/policy_tests/run.sh <what> <run>/checkpoints/agent_<N>.pt
#     deploy   the stress test, the deploy sequence and the controller match (evals.deploy.gate; the match needs the GPU)
#     mujoco   the 400 shared cases in MuJoCo, the learned arm correction on, then off
#     isaac    the same in Isaac (GPU)
#     video    the same program in both simulators, side by side (GPU)
#     score    the table: result_on.md (its marks decide) and result_off.md (shown only), from what has been recorded
#     all      each of them, in that order; a failed step does not stop the next
#
# WORKERS=4 (MuJoCo processes), CORRECTIONS="on off" (or one of them), CPU_PY and ISAAC_PY (the two pythons), CASES (another case file), OUT (another folder).
# Results: logs/evals/<run>/policy_tests/<N>/. A recording that exists is kept: delete it to run it again. Exits 1 when a
# step failed or a mark is missed or not set.
set -uo pipefail
cd "$(dirname "$0")/../.."
WHAT=${1:?what: deploy, mujoco, isaac, video, score or all}
CKPT=$(realpath "${2:?a checkpoint}")
STEP=$(basename "$CKPT" .pt); STEP=${STEP#agent_}
RUN=$(basename "$(dirname "$(dirname "$CKPT")")")
OUT=$(realpath -m "${OUT:-logs/evals/$RUN/policy_tests/$STEP}")
CASES=${CASES:-evals/policy_tests/cases.npz}
CONDA=$([ -d "$HOME/miniconda3" ] && echo "$HOME/miniconda3" || echo "$HOME/anaconda3")
CPU_PY=${CPU_PY:-$CONDA/bin/python}
ISAAC_PY=${ISAAC_PY:-$CONDA/envs/env_isaaclab/bin/python}
WORKERS=${WORKERS:-4}
CORRECTIONS=${CORRECTIONS:-on off}
export CL_ASSETS_DIR=${CL_ASSETS_DIR:-$PWD/third_party/CL_Assets}
export PYTHONPATH=$PWD/source/locomanipulation_game${PYTHONPATH:+:$PYTHONPATH} OMP_NUM_THREADS=1
mkdir -p "$OUT"
FAILED=0

step() {  # $1 its log's name, the rest: the command
  local log=$OUT/$1.log
  shift
  echo "$(date '+%F %T') $*"
  "$@" > "$log" 2>&1 || { echo "FAILED (exit $?): $log"; tail -5 "$log"; FAILED=1; return 1; }
}
export_dir() { "$CPU_PY" -c "
import sys
from pathlib import Path
from evals.mujoco.policy import export_for
export_for(sys.argv[1], Path(sys.argv[2]))" "$CKPT" "$OUT"; }

deploy() { step deploy "$CPU_PY" -m evals.deploy.gate --checkpoint "$CKPT" --only parity,stress --workers "$WORKERS" --out "$OUT/gate"; }
mujoco() {
  step export export_dir || return
  for c in $CORRECTIONS; do
    [ -f "$OUT/mujoco_$c.npz" ] || step "mujoco_$c" "$CPU_PY" -m evals.policy_tests.mujoco --cases "$CASES" \
      --export "$OUT/export_$STEP" --out "$OUT/mujoco_$c.npz" --correction $c --workers "$WORKERS"
  done
}
isaac() {
  for c in $CORRECTIONS; do
    [ -f "$OUT/isaac_$c.npz" ] || step "isaac_$c" "$ISAAC_PY" -m evals.policy_tests.isaac --cases "$CASES" \
      --checkpoint "$CKPT" --out "$OUT/isaac_$c.npz" --correction $c
  done
}
video() {
  step video_mujoco "$CPU_PY" -m evals.mujoco.get_video --legs "$CKPT" --arms "$CKPT" --elbows_out 0 --save_program \
    --out "$OUT/video_mujoco.mp4" || return
  step video_isaac "$ISAAC_PY" -m evals.isaac.get_video --legs "$CKPT" --arms same \
    --program "$OUT/video_mujoco.program.json" --out "$OUT/video_isaac.mp4" env.colliders=full \
    env.scene.terrain.terrain_generator.sub_terrains.rough.height_per_difficulty=0.0 || return   # flat, as in MuJoCo
  step video "$CPU_PY" -m evals.policy_tests.side_by_side --mujoco "$OUT/video_mujoco.mp4" \
    --isaac "$OUT/video_isaac.mp4" --out "$OUT/video.mp4"
}
score() {
  local c s got
  for c in $CORRECTIONS; do
    got=()
    for s in mujoco isaac; do
      if [ -f "$OUT/${s}_$c.npz" ]; then got+=("$OUT/${s}_$c.npz"); else
        echo "NOT RUN: $s, correction $c"; [ $c = on ] && FAILED=1; fi
    done
    [ ${#got[@]} -gt 0 ] || continue
    "$CPU_PY" -m evals.policy_tests.score --cases "$CASES" --out "$OUT/result_$c" "${got[@]}" || { [ $c = on ] && FAILED=1; }
  done
}
case $WHAT in
  deploy|mujoco|isaac|video|score) "$WHAT" ;;
  all) deploy; mujoco; isaac; video; score ;;
  *) echo "unknown: $WHAT"; exit 2 ;;
esac
exit $FAILED
