---
name: paper-recipe-paperv1
description: "11-29 paper recipe (LocoManip-Marl-Paper-v0, branch paper-recipe) and the Paperv1 runs; user decisions from the 11-28 night interview; paper due Fri 12-04"
metadata:
  node_type: memory
  type: project
  originSessionId: 292c18be-4e95-4bda-9500-f8980d0ed1f0
  modified: 2026-11-29T08:09:24.325Z
---

**Paper due Friday 2026-12-04.** Recipe finalized 11-28 night by interview. Code is on branch paper-recipe (worktree ~/Locomanipulation_game_paper, commit 347b50d): reward-share 52e9ae0 (committed 11-28 as 8c044c8 on reward-share, rebased onto main a2a52df), plus world-frame commit 230fae6, plus paper task 347b50d. Not pushed.

User decisions:
- Base = the reward-share branch (per-episode λ, two-head critics).
- Legs base_height AND knee_standing removed.
- Legs actor sees ee_targets plus the arm_goal flag. Arms actor gets lowstate gyro and gravity.
- Hidden world flag: p=0.5 per goal; seen by no policy and not by the critic. A flagged goal is world-fixed while the velocity command is still (zero_cmd_eps 0.03) and rides the pelvis while walking. It re-anchors on every switch.
- Arm goals wait for the gantry rope release (wait_for_release).
- Curriculum: levels 1–10, global, set by reach rate at 5 cm/20° (up ≥0.8, down <0.4, window 2000 goals).
  - Level 1: goals 10% of the way from rest. Level 10: full draw.
  - Out-of-reach heights (0.6–1.8 m) only for flagged goals drawn while still.
- Runs Paperv1_s42 then Paperv1_s43, 120k each, from scratch (user named them Paperv1). Deploy/MuJoCo export is out of scope.

Paperv1: tmux `paperv1`, launcher ~/Locomanipulation_game_paper/logs/candidates/Paperv1/run.sh, status.txt beside it. Evals run after each seed: λ sweep at level 10, legacy arms condition (flag 0), plots, video. s42 started 11-29 00:03.
- At 10k: level 6 (reach 98%), learning matches RewardShare200k at 10k.
- Speed: ~2.3 it/s while sharing the GPU with another session's RewardShare evals (alone ~6.9 it/s).
- At 30k (02:45): level 10 since ~13k; reach all 0.85 / in-reach 0.91 / needs-legs 0.53 (needs-legs share 17%). Versus RewardShare200k at 30k: cos 0.25 vs 0.37, lin_err 0.28 = 0.28, ang 0.30 vs 0.33, pelvis_drop 3.0 vs 2.7 cm. No NaN. Back to ~7 it/s alone.

Checks passed before launch (pinned pelvis, IK only):
- Flag 0: 1.38 mm. Flag 1: 1.50 mm.
- Level 1: 0.06 mm, 100%.
- Level 10, all flagged: 64% reached at 5 cm (heights out of reach).
- Command logic: no goal while held, 0 drift for world/pelvis-fixed goals, curriculum climbs.

**RESULT s42 (11-29 06:43): FAILED, legs never learned to step.** At 120k: cos 0.10 vs RewardShare200k's 0.93; lin_stage stuck at 2; feet_swing 0.17 vs 1.2; every env falls in the legs scorecard; pelvis_drop climbs to 17 cm (deep, wide crouch in the video). Configs differ from RewardShare only by the intended changes. Curves match to 25k; the split shows at 25–30k and is clear by 45k (cos 0.22 vs 0.82), so judge at 45k, not 10k/30k.
- Curriculum: reached level 10 by about 13k, while falls were still 100%.
- Arms, legacy condition (flag 0): policy 8.24 mm vs IK alone 1.86 mm standing (re-run, logs/candidates/Paperv1/eval_*s42/arms_legacy_ik_only_share0.5.md).
- Eval bug: the arms scorecard's Reference column is cached by file name, not by condition, so the legacy md's "37 mm" is the flag-0.5 reference.
- Ablations: LocoManip-Marl-PaperHeight-v0 (d2c3f43); launcher logs/candidates/PaperAbl/run.sh (PaperNoCurr_s42 = curriculum=false; PaperHeight_s42; DirectCtl_s42 fallback), 45k each, pass = cos > 0.6 and lin_stage ≥ 3.
- s43 failed the same way (cos 0.27, lin_stage 2 at 45k); stopped 09:57 at ~46k.
**Paperv2 (user 11-29: "If seed 43 fails add the knees standing reward back"):** Paper task now keeps knee_standing, base_height still off (bbeaa3b). Launcher logs/candidates/Paperv2/run.sh (tmux paperv2; same evals + a legacy IK-only reference). s42 started 09:59. Stopped at ~40k (cos 0.23, lin_stage 2).
**Paperv3 (user 11-29 noon: "remove the arm goal flag; the arm goal should just be the rest position while it lowers"):** no arm_goal obs for the legs or the critic (6d6b932; legs 94, critic 139); knee_standing kept, base_height off. tmux paperv3, logs/candidates/Paperv3/run.sh, s42 started 13:12; judge at 45k (cos > 0.6, lin_stage ≥ 3). **User 11-29 15:00: if it fails, pause (stop the run, keep checkpoints) and report; do NOT start the ablations or anything else without asking.** At 34k: feet_swing 0.32 (v1/v2 ~0.12, RS 0.69), cos 0.25 (RS 0.58); slowed to 3.6 it/s by GOLEM model servers on the GPU. At 45k: FAILED the check (cos 0.47, lin_stage 2; foot swing 0.61 vs RS 1.00; v1/v2 flat at 0.22). User then said keep training (the pause was cancelled before it ran), and asked for an investigation by another agent; the brief is logs/candidates/Paperv3/investigation_prompt.md, the report goes to investigation.md beside it (read-only, no GPU).
- Videos: the user wants world goals labelled and a closing squat goal the legs must reach. get_video does both (83ad884, 94279a5: --squat_height 0.7 m absolute).
- Old runs need the old obs layout: render them from the worktree ~/Locomanipulation_game_paperv2view (detached bbeaa3b plus a copied get_video.py).
- Neither Paperv1@120k nor Paperv2@40k squats: wrist errors at the squat goal are 17–27 cm.
- The goal draw is relative to the current pelvis, so a crouched robot's goals land lower.

Open: the curriculum climbs fast because the IK reaches near goals regardless of the legs. Related: [[arms-world-frame]], [[reward-share-lambdas]].
