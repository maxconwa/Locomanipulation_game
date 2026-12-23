# Pass marks, written 2026-12-22 before any run with the foot fixes

Fixes under test together: rigid hip-roll reading (79c610b), points under the soles (--soles points), 4 MuJoCo steps per 10 ms (--inner 4).
Everything else as the failed run PPO-2026-12-22_0258_MJX_100Hz_full: seed 42, same recipe, 4096 envs.

## Gate before training: Isaac's agent_124800 in the port, nominal plant, GPU, 3 seeds, the same settings before and after
Isaac (4096 envs): mean actions cos 0.956, lin_err 0.096, ang_err 0.087, standing_ankle_vel -0.0024/s, feet_impact_vel -0.109/s;
sampled actions cos 0.946, lin_err 0.107, ang_err 0.141, standing_ankle_vel -0.0153/s, feet_impact_vel -0.256/s.
- Gap shrinks: with sampled actions, the gaps in cos AND in standing_ankle_vel both at least halve, and cos moves by more than the
  spread between seeds. Mean actions: cos no worse than before.
- Otherwise: tell the Orchestrator before using the GPU slot for training.

## The training run, to 25k steps: speed achieved / commanded (Metrics/sport/speed_ratio), mean over 24k-25k
Six Isaac runs: 0.61-0.97. The failed port run: 0.16.
- Walking: 0.61 or more, and feet_swing_height_tracking at 0.65/s or more (standing still pays about 0.5).
- Not walking: 0.25 or less.
- Unclear: anything else, including fast but without the swing. Then a second seed before any conclusion.
Not walking: no more fixes stacked. Next: float32 learner check at 4096 envs, then the sliding-friction question.
Also report: ms per env step against the failed run's 23.6 ms simulate + 7.6 ms learn, falls, episode length at 10k and 15k.

## Addendum, 2026-12-22, written before the 25k run on niraj (the marks above are unchanged)
The gate was not met (HANDOVER.md, "Correction"); the Orchestrator lifted the hold for this one run. Setup: all fixes in (rigid hip-roll reading, --soles
points, --inner 4, the XLA barrier, full matrix precision, no armature on the free pelvis), Isaac's colliders, 4096 envs, seed 42, the baseline's recipe, 25k steps.
Judged on Metrics/sport/speed_ratio and feet_swing_height_tracking, means over 24k-25k:
- Walking: speed 0.61 or more AND swing 0.65/s or more.
- Not walking: speed 0.25 or less, whatever the swing.
- Unclear: everything else: speed between 0.25 and 0.61; 0.61 or more without the swing; or a run that stops before 24k. Reported as unclear, not rounded
  to either side.
One run, whatever comes out. No second run here without the Orchestrator. One seed cannot show how often training succeeds, only that it can.
Also reported at the baseline's same steps: Feet/steps_per_s (a foot off the ground for 0.1 s after contact; 5 N) and robots_stepping, every leg term,
Reward_floor/legs (share of robot steps with the legs' reward cut to 0), action std, the warm start's state, wrist error, ms per step.
