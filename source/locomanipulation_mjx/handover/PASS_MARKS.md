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
The gate was not met (HANDOVER.md at 5ed91f8, in Git's history, "Correction"); the Orchestrator lifted the hold for this one run. Setup: all fixes in (rigid hip-roll reading, --soles
points, --inner 4, the XLA barrier, full matrix precision, no armature on the free pelvis), Isaac's colliders, 4096 envs, seed 42, the baseline's recipe, 25k steps.
Judged on Metrics/sport/speed_ratio and feet_swing_height_tracking, means over 24k-25k:
- Walking: speed 0.61 or more AND swing 0.65/s or more.
- Not walking: speed 0.25 or less, whatever the swing.
- Unclear: everything else: speed between 0.25 and 0.61; 0.61 or more without the swing; or a run that stops before 24k. Reported as unclear, not rounded
  to either side.
One run, whatever comes out. No second run here without the Orchestrator. One seed cannot show how often training succeeds, only that it can.
Also reported at the baseline's same steps: Feet/steps_per_s (a foot off the ground for 0.1 s after contact; 5 N) and robots_stepping, every leg term,
Reward_floor/legs (share of robot steps with the legs' reward cut to 0), action std, the warm start's state, wrist error, ms per step.

## Addendum, 2026-12-22, written before continuing the 25k run to 50k (the marks and the 25k result, "unclear", stand)
Question: is the port slow to start walking, or does it stay standing? Asked by the Orchestrator, because Isaac's PaperV2_SysID looked almost the same at 24.5k
(speed 0.30, swing 0.65, feet_pass 0.083; the port 0.26, 0.62, 0.089) and walked by 45k. The table of Isaac's runs is in the Orchestrator's message; its values are means over
+-500 steps. Judged on the port's means over 44.5k-45.5k:
- Walks: swing 1.39/s or more AND feet_pass 0.217/s or more AND speed_ratio 0.64 or more (at or just under the lowest of Isaac's seven walking runs: 1.39, 0.217, 0.67).
- Stands: swing 0.70/s or less AND feet_pass 0.11/s or less (Isaac's three standing runs: up to 0.58 and 0.048; PaperV2_SysID at 30k, before it walked: 0.70 and 0.109).
- Unclear: everything else, with the trend given. 50k is reported too, but Isaac's table stops at 45k, so it does not decide.
cos is reported and not judged: two walking Isaac runs have it below 0.
Limits, known beforehand: not an exact continuation. The 25k run didn't save Adam's moments, so they start at zero (learning rates 0.001, as at the end); episodes and
the tracking windows start afresh; networks, scalers, kernel stages (lin 2, ang 1), step count and robots carry over. If the first 1,000 steps are far worse than the
end of the 25k run, the restart did it. One seed. "Walks" would mean a slowdown against Isaac's same-recipe runs (swing 1.29 or more at 24.5k), not that the port is right.
No physics change goes in. If it stands: the swapped start, with the skeptic's changes (from 19,200, the same restart in Isaac as control, both ends measured by
the same evaluation).
Changed before the start: the legs' learning rate starts at 0.0001, not 0.001. In a trial with 256 robots Adam from zero at 0.001 moved the legs' policy 8 times
further than usual in its first update (KL 0.093 against about 0.012); the KL rule raises the rate again by itself. The arms' stays 0.001 (their actor is frozen, so the rule
doesn't move it, and their critic uses it).

### Result of the run to 50k, 2026-12-22: WALKS (PPO-2026-12-22_1849_MJX_100Hz_fixed_25k_to_50k)
Means over 44.5k-45.5k: swing 2.43/s (mark 1.39), feet_pass 0.229/s (0.217), speed_ratio 0.83 (0.64); cos 0.47, not judged. 49k-50k: 2.98, 0.238, 0.82, cos 0.71,
2.1 steps/s, 70 % of robots stepping. The restart cost nothing visible (speed_ratio 0.34 over 25.5k-26.5k, 0.26 before it).
So the port was slow, not stuck: its swing passes 1.65/s, which Isaac's baseline has at 20k, at about 42k, some 20k steps later. One seed, continued with a fresh Adam.
The warm start was not over at 50k (Isaac's baseline: about 39.7k). Why it is slower is not known.

## Written 2026-12-22, before the 30k run from scratch with the corrections
Question: do the corrections toward Isaac remove the delay? In: joint speed cap, Isaac's gripper mass, sliding friction (only if it passes the skeptic's review; if it is
left out, that is said with the result). Seed 42, 4096 envs, --inner 4 --soles points, the baseline's recipe, Adam from the start and saved, to 30k steps.
Judged on feet_swing_height_tracking, mean over 24k-25k, against Isaac's five runs of this recipe (1.29, 1.66, 1.77, 2.20, 2.40) and the uncorrected port (0.62):
- Delay gone: 1.29/s or more, with feet_pass 0.165/s or more (the lowest of the five).
- No change: 0.75/s or less.
- Faster but still late: anything between, or swing without feet_pass.
speed_ratio, cos, steps per second, both feet down, falls and what the speed cap does are reported, not judged; 30k is reported beside Isaac's values there (swing 2.10-2.82).
One seed: a small difference from the uncorrected run can't be told from chance (Isaac's own five differ by a factor of 1.9), and the three corrections are not separated.

## Written 2026-12-22, before the run from scratch with the corrections (replaces the plan for a 30k run; Max's plan, from the Orchestrator)
One run from scratch until 21:45, about 65,000 steps, seed 42, 4096 envs, --inner 4 --soles points --speed_cap --grippers isaac, and --friction stickslip only if
the skeptic approves it before the start. params/backend.txt says which. It can be continued later to 200,016.
1. The delay, over 24k-25k: the marks written above for the 30k run, unchanged: swing 1.29/s with feet_pass 0.165/s or more: gone; swing 0.75/s or less: no change; else faster but still late.
2. Walking at the end, over the last 1,000 steps, the same as for the run to 50k: swing 1.39/s, feet_pass 0.217/s and speed_ratio 0.64 or more. This, with every CPU test
   passing, is what "the policy is good" means for keeping it in paper_results/.
3. Against Isaac's baseline, reported and not judged. Baseline at 45k / 60k: cos 0.91 / 0.76, speed_ratio 0.90 / 0.74, lin_err 0.110 / 0.179, ang_err 0.182 / 0.237, swing 3.18 / 2.69,
   feet_pass 0.258 / 0.258. Its warm start ended at about 39.7k, and cos falls after that while the arm goals ramp in, so a dip after this run's warm start is no failure.
One seed. Several corrections at once: the run can't say which one mattered.

### Result of the run from scratch with the corrections, 2026-12-22 (PPO-2026-12-22_2023_MJX_100Hz_corrected, --friction stickslip included)
Stopped at 79,152 steps by the clock, as planned. One seed; the corrections are not separated.
- MARK 1, 24-25k: swing 2.826 pass 0.234 -> DELAY GONE
- MARK 2, last 1,000 steps: swing 2.386 pass 0.270 ratio 0.744 -> WALKS (good)
- The warm start ended at 37,824 steps (Isaac's baseline: about 39,700).

Means over +-500 steps; "uncorrected" is the 25k run and its continuation; "Isaac" the baseline:
```
last step 79152
                 1000    5000   10000   15000   20000   24500   30000   35000   40000   45000   50000   55000   60000   65000   70000
cos            -0.013   0.017   0.029   0.436   0.518   0.477   0.679   0.834   0.857   0.845   0.807   0.772   0.763   0.753   0.767
  uncorrected  -0.012   0.018   0.050   0.107   0.259   0.287   0.286   0.433   0.400   0.472   0.719       -       -       -       -
ratio           1.644   1.432   0.435   0.359   0.553   0.593   0.624   0.738   0.854   0.850   0.839   0.783   0.725   0.717   0.716
  uncorrected   1.713   1.573   0.333   0.157   0.217   0.261   0.404   0.487   0.657   0.826   0.808       -       -       -       -
lin_err         0.551   0.545   0.349   0.245   0.238   0.252   0.206   0.159   0.145   0.150   0.169   0.184   0.182   0.181   0.177
ang_err         0.364   0.358   0.363   0.349   0.371   0.330   0.262   0.205   0.189   0.215   0.229   0.246   0.256   0.243   0.232
swing           0.409   0.475   0.608   0.663   1.456   2.826   3.147   3.195   3.135   2.842   2.594   2.433   2.306   2.345   2.372
  uncorrected   0.423   0.472   0.488   0.558   0.596   0.619   0.691   0.802   1.277   2.431   3.000       -       -       -       -
pass            0.031   0.042   0.110   0.150   0.235   0.234   0.251   0.269   0.264   0.251   0.246   0.258   0.256   0.255   0.267
  uncorrected   0.029   0.037   0.050   0.070   0.085   0.089   0.118   0.130   0.164   0.229   0.240       -       -       -       -
steps/s         0.524   0.702   0.486   0.324   1.411   1.761   1.817   1.797   1.968   2.026   2.087   2.192   2.190   2.234   2.243
  uncorrected   0.488   0.690   0.369   0.028   0.070   0.115   0.194   0.367   0.873   1.919   2.107       -       -       -       -
stepping        0.150   0.186   0.132   0.098   0.464   0.607   0.623   0.609   0.664   0.685   0.702   0.739   0.747   0.763   0.768
both_down       0.701   0.707   0.772   0.788   0.640   0.562   0.521   0.513   0.463   0.452   0.465   0.466   0.476   0.471   0.476
orientation    -1.023  -0.832  -0.071  -0.047  -0.142  -0.150  -0.142  -0.126  -0.111  -0.097  -0.077  -0.060  -0.049  -0.041  -0.036
fell %/step     0.554   0.473   0.035   0.004   0.007   0.004   0.002   0.002   0.003   0.006   0.009   0.011   0.009   0.007   0.006
episode s       1.775   2.098  10.026  40.945  76.466  99.533 145.961 170.337 141.341 113.849  90.091  82.038  74.858  96.189  98.481
warm over       0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000   1.000   1.000   1.000   1.000   1.000   1.000   1.000
std             0.600   0.600   0.595   0.575   0.581   0.574   0.549   0.537   0.543   0.564   0.582   0.592   0.588   0.585   0.573
ms             56.749  56.940  59.574  59.866  58.360  57.756  57.008  56.950  57.210  57.384  57.328  57.777  57.963  57.964  58.125
cap ankles %    0.003   0.013   0.011   0.012   0.031   0.034   0.016   0.015   0.021   0.023   0.031   0.043   0.061   0.087   0.078
cap all %       0.000   0.002   0.002   0.002   0.005   0.006   0.003   0.002   0.004   0.004   0.006   0.007   0.010   0.013   0.012
cap run         3.143   4.952   5.143   6.000   5.048   5.619   4.524   5.095   5.667   6.550  11.000   9.667   7.095   7.333   7.524
slipping        0.713   0.715   0.662   0.659   0.652   0.633   0.596   0.577   0.573   0.588   0.608   0.611   0.608   0.605   0.598
broken          0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000   0.000
Isaac cos       0.000   0.020   0.050   0.120   0.160   0.390   0.800       -       -   0.910
Isaac ratio     1.620   1.510   0.400   0.530   0.750   0.620   0.740       -       -   0.900
Isaac swing     0.420   0.470   0.580   0.780   1.650   2.200   2.670       -       -   3.160
Isaac pass      0.032   0.036   0.081   0.171   0.190   0.208   0.221       -       -   0.263
```
