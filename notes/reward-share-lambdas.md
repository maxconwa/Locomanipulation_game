---
name: reward-share-lambdas
description: "11-28 design for per-episode observed reward-share lambdas + split critic in Marl-Direct (worktree ~/Locomanipulation_game_share, branch reward-share)"
metadata:
  node_type: memory
  type: project
  originSessionId: ff8214aa-6f9a-44d2-a95a-bb1254eb59b8
  modified: 2026-11-28T07:11:05.825Z
---

2026-11-28 user decisions (replacing the fixed lambda_legs / lambda_arms 0.5 baked into reward weights):
- Two lambdas per env: lambda_legs = legs' share of the ARMS' command-following reward; lambda_arms = arms' share of
  the LEGS' command-following reward. Only command following is shared (today's ARM_TRACKING_TERMS incl. goal_reached
  bonus, LEG_TRACKING_TERMS), not penalties.
- Drawn uniform [0,1] per episode (a command term, reset-only); each actor observes its own lambda, critics both.
- "Use the other agent's critic": each critic has 2 heads (own-stream return O_i, tracking-stream return T_i);
  agent i's advantage uses V_O_i + lambda_i * V_T_j. R_i = clamp(own,0) + penalties + lambda_i * T_j (the shared
  stream now sits outside the floor, unlike before).
- Evals sweep lambda in {0, 0.5, 1}, both lambdas equal (3 settings); lambda in the conditions stamp + file name.
- Old checkpoints and deployment (lmg_deploy, MuJoCo/deploy evals) explicitly out of scope.

Status 11-28: implementation delegated to an agent in ~/Locomanipulation_game_share (branch reward-share off
origin/main 369de8b), with a CPU GAE unit test, reward-equality checks, smokes, eval sweep. No long run without asking.
11-28 10:14: implementation verified (unit test 5/5, lambda=0 bitwise vs main, smokes, sweep) and user approved the run:
RewardShare200k_s42 in tmux `rewardshare`, launcher ~/Locomanipulation_game_share/logs/candidates/run_rewardshare200k.sh
(code diff + untracked tgz saved beside it), ~5.5 h alone on the GPU. Branch still uncommitted. After: reward_share_sweep
(lambda 0/0.5/1) + plots + MuJoCo video (export not adapted for the lambda obs yet).
11-28 20:43 RESULT (Isaac scorecards, coupled, agent_200016; Coop200k coupled in brackets): legs better at every lambda:
ang err 0.060/0.064/0.068 at lambda 0/0.5/1 [0.081] (still misses 0.05), lin err 0.056 [0.062], cos .97 [.957], roll sd 1.25-1.44
[1.71]; falls 1-2/84 [0]. Arms standing WORSE: end error 4.38/4.86/5.20 mm [3.47] (now fails 4 mm), p90 9-11 [6.5]; walking
7.8-8.5 [8.9]. Training curves faster (cos .85 at 50k vs ~.3). Evals in ~/Locomanipulation_game_share/logs/evals/*RewardShare200k_s42,
plots/videos in logs/candidates/RewardShare200k_s42/eval/. Branch still uncommitted.
11-29 3x3 grid (evals --reward_share L/A, sweep --grid --skip_equal, uncommitted; eval/grid_3x3.{png,md}): each lambda
mostly moves only its own agent. lambda_legs 0->1: legs yaw err .060->.069, roll sd 1.44->1.25, arms WALKING error 8.45->7.59
(the intended cooperation). lambda_arms 0->1: arms standing 4.38->4.75 mm, rotation 1.57->1.92 deg; no effect on legs.
Best arms standing 4.38 (still > 4 and > Coop200k 3.47). Lin err/cos flat.
11-29: pushed to origin/main (fast-forward a2a52df..94279a5) from the paper-recipe branch, which holds reward-share
rebased (52e9ae0, same code as 8c044c8) + world-frame 230fae6 + the Paper task through Paperv3 (6d6b932) and its get_video commits.
Related: [[marl-direct-coexist]], [[legs-reward-never-negative]], [[push-main-no-pr]].
