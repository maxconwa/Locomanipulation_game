#!/usr/bin/env bash
# Paperv3 (2026-11-29): Paperv2 (knee_standing back) also failed to step by 40k; the user removed the legs' and critic's arm_goal flag (the goal is the rest pose while lowering). The paper's recipe, LocoManip-Marl-Paper-v0 (marl_paper_env_cfg.py; branch paper-recipe), from
# scratch, 120k steps (2500 updates x 48), checkpoints every 10000; seed 42 then its evals, then seed 43 and its evals.
# A failed eval never blocks the next seed. SEEDS="43" bash run.sh to run one.
set -u
cd /home/max/Locomanipulation_game_paper
source ~/anaconda3/etc/profile.d/conda.sh && conda activate env_isaaclab
export CL_ASSETS_DIR=/home/max/Locomanipulation_game/third_party/CL_Assets
export PYTHONPATH=$PWD/source/locomanipulation_game:$PWD
D=logs/candidates/Paperv3
git rev-parse HEAD > $D/code_commit.txt
git diff HEAD > $D/code_$(date +%Y%m%d_%H%M).diff
note() { echo "$(date '+%F %T') $*" | tee -a $D/status.txt; }

evals() {  # $1 run dir, $2 checkpoint
  local run=$1 ck=$2 name; name=$(basename "$run")
  local E=$D/eval_$name; mkdir -p $E
  # the reward-share sweep (lambda 0 / 0.5 / 1), the goal curriculum pinned at its last level (flags as trained)
  python -m evals.isaac.reward_share_sweep --checkpoint "$ck" env.commands.arm_targets.curriculum_fixed_level=10 \
    > $E/sweep.log 2>&1; note "$name: sweep exit $?"
  # the legacy condition (no world flags, standing-reach goals: Coop200k / RewardShare200k's), lambda 0.5
  python -m evals.isaac.arms.get_scorecard --checkpoint "$ck" --reward_share 0.5 --out $E/arms_legacy_share0.5 \
    env.commands.arm_targets.curriculum_fixed_level=10 env.commands.arm_targets.world_frame_prob=0.0 \
    > $E/arms_legacy.log 2>&1; note "$name: legacy arms scorecard exit $?"
  # its IK-only reference in the same condition (the scorecard's Reference column is cached by file name, not condition)
  python -m evals.isaac.arms.get_scorecard --checkpoint "$ck" --reward_share 0.5 --ik_only --out $E/arms_legacy_ik_only_share0.5 \
    env.commands.arm_targets.curriculum_fixed_level=10 env.commands.arm_targets.world_frame_prob=0.0 \
    > $E/arms_legacy_ik.log 2>&1; note "$name: legacy IK-only scorecard exit $?"
  python -m evals.isaac.legs.get_plot --run "$run" > $E/legs_plot.log 2>&1; note "$name: legs plot exit $?"
  python -m evals.isaac.arms.get_plot --run "$run" > $E/arms_plot.log 2>&1; note "$name: arms plot exit $?"
  python -m evals.isaac.get_video --legs "$ck" --arms same --out $E/video.mp4 > $E/video.log 2>&1; note "$name: video exit $?"
}

for seed in ${SEEDS:-42 43}; do
  name=Paperv3_s$seed
  note "$name: training"
  python scripts/skrl/train.py --headless --name $name --seed $seed --max_iterations 2500 \
    --task LocoManip-Marl-Paper-v0 agent.agent.experiment.checkpoint_interval=10000 >> $D/train_s$seed.log 2>&1
  note "$name: train exit $?"
  run=$(ls -dt logs/skrl/locomanip_marl/*_${name} 2>/dev/null | head -1)
  ck=$(ls -t $run/checkpoints/agent_*.pt 2>/dev/null | head -1)
  if [ -n "$ck" ]; then evals "$run" "$ck"; else note "$name: no checkpoint, evals skipped"; fi
done
note "done"
