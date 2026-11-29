---
name: arms-world-frame
description: "11-28 world-frame arm goals (arm_targets.world_frame) on branch arms-world-frame; IK-alone results and open issues (reach, integral gate)"
metadata:
  node_type: memory
  type: project
  originSessionId: 292c18be-4e95-4bda-9500-f8980d0ed1f0
  modified: 2026-11-29T06:10:37.967Z
---

User 11-28: soon wants world-frame arm targets tracked while the pelvis moves. They asked to revert to IKResidualArmAction; I advised against it (measured-angle IK step stalls on gravity sag, 10.8% reached, e-stops) and implemented a per-step re-solve instead; user said "implement that fix".

Branch arms-world-frame (worktree ~/Locomanipulation_game_worldarms, d2431ed, not pushed, off by default):
- ArmTargetsCommand.world_frame: goal held in world (goal_w), believed_b re-expressed each step, seed_q re-solved world_solve_iters (3) from last solution; rest goals stay on pelvis.
- IKPostureArmAction arrived_tol / arrived_vel cfg fields.
- Isaac arms scorecard --walk_scale.

IK-alone results with Coop200k@120k legs (scratchpad worldarms/):
- Pinned: 1.41 mm (pelvis frame) vs 2.11 mm (world frame).
- Standing on legs: 1.8 vs 15.6 mm (median 7.8, best half 4.0).
- Slow walk: 7.9 vs 134 mm.

Causes:
- Pelvis drifts 3–10 cm while "standing"; the worst tenth of goals leave the arms' reach (IK error 70 mm).
- Integral rarely runs because the posture moves every step; loosening the gate made it worse (likely wind-up).

Cost: ~3 ms per step at 4096 envs.

Context: the arms policy's residual is worse than IK alone (RewardShare 4.9 vs 1.6 mm). Compared with HERO/SEEC, the user was advised to give the arms the IMU and to use SEEC-style base perturbations. Related: [[reward-share-lambdas]], [[armsonly-task]].
