#!/bin/bash
# candidate.sh <name> <export folder> <lead ms> [workers] : a policy on the fresh cases of 29 December 2026 in C MuJoCo, processor only.
# Needs: PY (a python with mujoco 3.17.0 and torch), CL_ASSETS_DIR, BEST (BEST's export folder, for drawing the cases). Cases and results go to logs/candidates/; a finished part is kept.
# ONLY_CASES=1: draw and check the cases, no test.
# chain: walking, hands, short moves. nav, nav2: long ways, turns, short moves (nav2: within GOLEM's Nav2 limits). robust: hand force, load, arms anywhere. sway, back: standing, shoves backwards.
set -e; cd "$(dirname "$0")/../.."; O=logs/candidates; mkdir -p $O/cases $O/$1; W=${4:-10}; X=$(realpath $2); C=$O/cases; export PYTHONPATH=$PWD:$PYTHONPATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D="--run paper_results/100hz_baseline_124800 --export $BEST"; L="--lag_ms 24 33"; T="$PY -m evals.policy_tests"
[ -f $C/nav.npz ] || $T.navigation draw $D --out $C/nav.npz --seed 3101 $L
[ -f $C/nav2.npz ] || $T.navigation draw $D --out $C/nav2.npz --seed 3105 $L --nav2
[ -f $C/robust.npz ] || $T.robust draw $D --out $C/robust.npz --seed 3108 $L
[ -f $C/plain.npz ] || $T.cases $D --out $C/plain.npz --seed 3102 > /dev/null
[ -f $C/chain.npz ] || $PY -c "
import numpy as np; from evals.policy_tests import cases as K
c = K.load('$C/plain.npz'); c['imu_lag_s'] = np.random.default_rng(3103).uniform(.024, .033, len(c['imu_lag_s'])); np.savez_compressed('$C/chain.npz', **c)"
$PY -c "
from evals.policy_tests import cases as K
want = dict(nav='94d6b06b42336793', nav2='5d0aa05250d23eed', robust='0631656dbc0a5e15', chain='1530d326f4f8e078')
bad = [k for k, v in want.items() if K.digest(K.load(f'$C/{k}.npz')) != v]
raise SystemExit(f'other cases than on white5070: {bad}' if bad else 0)"
echo "the cases are white5070's"; [ -z "$ONLY_CASES" ] || exit 0
for c in nav2 robust chain nav; do [ -f $O/$1/$c.npz ] || $T.mujoco --cases $C/$c.npz --export $X --out $O/$1/$c.npz --correction off --lead_ms $3 --workers $W | tail -1; done
[ -f $O/$1/sway.npz ] || $T.standing --export $X --out $O/$1/sway.npz --test --seed 3104 --lead_ms $3 --workers $W | tail -1
[ -f $O/$1/back.npz ] || $T.standing --export $X --out $O/$1/back.npz --backward --seed 3106 --lead_ms $3 --workers $W | tail -1
for c in nav2 nav; do $T.navigation score --cases $C/$c.npz $O/$1/$c.npz; done; $T.robust score --cases $C/robust.npz $O/$1/robust.npz; $T.score --cases $C/chain.npz --out $O/$1/score $O/$1/chain.npz
