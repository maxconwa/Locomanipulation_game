#!/usr/bin/env bash
# PaperAbl (2026-11-29): Paperv1_s42 never learned to step (cos 0.10 at 120k vs RewardShare200k 0.93; lin_stage stuck
# at 2; deep crouch). Short ablations, seed 42, 45k steps (938 updates x 48), the split from the baseline shows by 45k
# (cos 0.22 vs 0.82). Pass: cos > 0.6 and lin_stage >= 3 at 45k.
#   PaperNoCurr_s42  Paper task, the goal curriculum off (no out-of-reach goals; world flags, wait, IMU, no height kept)
#   PaperHeight_s42  LocoManip-Marl-PaperHeight-v0: Paper task with base_height + knee_standing back
# RUNS="PaperHeight_s42" bash run.sh to run one.
set -u
cd /home/max/Locomanipulation_game_paper
source ~/anaconda3/etc/profile.d/conda.sh && conda activate env_isaaclab
export CL_ASSETS_DIR=/home/max/Locomanipulation_game/third_party/CL_Assets
export PYTHONPATH=$PWD/source/locomanipulation_game:$PWD
D=logs/candidates/PaperAbl
git rev-parse HEAD > $D/code_commit.txt
note() { echo "$(date '+%F %T') $*" | tee -a $D/status.txt; }
declare -A TASK=( [PaperNoCurr_s42]=LocoManip-Marl-Paper-v0 [PaperHeight_s42]=LocoManip-Marl-PaperHeight-v0
                  [DirectCtl_s42]=LocoManip-Marl-Direct-v0 )
declare -A EXTRA=( [PaperNoCurr_s42]="env.commands.arm_targets.curriculum=false" [PaperHeight_s42]="" [DirectCtl_s42]="" )
for name in ${RUNS:-PaperNoCurr_s42 PaperHeight_s42}; do
  note "$name: training (${TASK[$name]} ${EXTRA[$name]})"
  python scripts/skrl/train.py --headless --name $name --seed 42 --max_iterations 938 --task ${TASK[$name]} \
    agent.agent.experiment.checkpoint_interval=15000 ${EXTRA[$name]} >> $D/train_$name.log 2>&1
  note "$name: train exit $?"
done
note "done"
