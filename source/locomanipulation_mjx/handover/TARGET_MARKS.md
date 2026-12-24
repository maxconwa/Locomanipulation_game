# Legs that walk to a target (x, y, heading): the run and its marks, written before the launch (24 Dec 2026)

Code: `target.py`, `mdp/target_law.py` (its docstrings say what the policy sees and how the speed comes about). Tests:
`evals/common/target_walk.py`, `target_cases.py`, `target_cases.npz`, `evals/mujoco/legs/get_targets.py`.

**Run.** `train.py --target --pool <pool> --seed 42 --envs 4096 --inner 4 --soles points --speed_cap --grippers isaac --friction stickslip
--steps 200016 --after_warm 100000`, from scratch. Differences from run 3 of the short moves: the target input, the reward terms
(track_asked_cycle_exp, target_closeness, pelvis_still_standing), the kernels' window (7,000), and the arm goal pool, rebuilt with main's
builder for the new wrist limits (sha256 da5380f3...; same settings, not the same rows). So a result says "better" or "worse", not why.

**First run, 24 Dec 13:57 (b32ea48), stopped at 37,488 steps in the warm start: it never turned** (right way .54 of the time, 2 % of the asked turn). It
stood with far targets at its side 41 % of the time: the law asks for no walking there yet, so standing was paid as perfect walking. Changed since:
1. walking and turning are paid by the share of the asked speed that is done; where only a turn is asked for, the walking's pay follows the turn;
2. a stretch narrows a kernel only if at least half of what was asked was also done over the whole of it, turns from .2 rad/s on; sideways stretches are
   judged apart (an error under half of the asked speed was too strict: the body's sway alone broke it, for the 22 Dec policy too);
3. the log shows the share done and the right way, forwards, sideways and turning, next to the kernels' stages.
The pay on a grid of 12,096 places of the target: following the law is the best of five ways to behave in every one, by 2.0 a second or more over standing.

**Stopped early** also if at 30,000 steps Metrics/sport/turn_sense is under .65, Target/right_way_sideways under .60 or Target/followed_forward under .40
(mean of 1,000 steps). And if at 20,000 steps the mean episode is under 30 s (22 Dec run: 34 s at 14,400), if the warm start isn't over by 60,000, or if
there is more than 1 fall per robot-minute at 60,000.
Arrivals too, as 1 - Target/missed_share (stood there 2 to 6 s in all before twice the nominal time was over), mean of 2,000 steps, "stay here" not
counted: expected 50 % just after the warm start with the wide zone (the 22 Dec policy driven by the law: 49 %), and 40 % when the zone is the law's own,
40,000 steps later (a guess: that policy, not trained for it, about 1 %). Stopped under half: 25 % and 20 %.

**Checks before the launch** (22 Dec policy driven by the law, simulation only). The reading of a robot at rest is off by more than 3 cm 2.9 % of the time, from where
the target was placed 8 to 13 % after 5 to 30 s. In the training env, 256 robots each, final zone, share of targets reached and held / arrived at least once:

| | held | once | | held | once |
|---|---|---|---|---|---|
| everything on | 0 % | 34 % | hand goals held | 0 % | 38 % |
| no exploration noise | 31 % | 68 % | no sensor noise | 0 % | 40 % |
| no pushes | 1 % | 38 % | everything off | 74 % | 97 % |
| no reading errors | 0 % | 28 % | everything off, the test's short moves | 67 % | 92 % |
| no robot variations | 1 % | 68 % | MuJoCo's test sim, the same moves and rule (96 each) | 74 to 78 % | 94 to 95 % |

So it is the exploration noise first, then the robots' variations; the log's arrivals are with both, the tests' without the noise. Standing at the target
earns the legs 10.0 a second, walking there 6.2; with the wide zone 7.8 and 5.3.

**Marks**, last checkpoint, no picking, MuJoCo, cases 1c0641d2f62c. Misses from where the user asked, off the true start pose, at a fixed time per case.

| | mark | known |
|---|---|---|
| walks up to 35 cm: miss, median / 95 % | <= 4.0 / 8.0 cm | run 3: 3.9 / 7.9 |
| all short moves within 4 cm and .08 rad | >= 80 % | run 3: 50 %, BEST: 6 % |
| turns: heading, 95 % | <= .10 rad | run 3: .06, BEST: .24 |
| short moves: no fall and at rest | >= 90 % | BEST: 91 %, run 3: 38 % |
| 2, 5 and 10 m, each: within 5 cm and .1 rad, at rest | >= 80 % (aim 90 %) | |
| goals: time to arrive | reported | |
| paths and follow: sideways, 95 % | no worse than the best of BEST, the standing policy, run 3 | |
| goals, paths, follow: falls | <= 1 % | |
| trips per minute, hands' error | <= 1.2 x BEST's | |

The "known" numbers are from LMG 4090's step test, where those policies followed velocity commands; on these cases they are measured again, driven by
the same law and odometry, each with its best gain, slowest speed and filter picked on other cases. PhysX (Isaac): the same cases and marks.
Also reported: the miss from the odometry's place, the share between 4 and 6 cm, corrections after arriving, the 400 cases' standing hand goals.

**Known limits.** Simulated odometry is off by about 1 cm and 10 mrad and never runs away; missing readings are not trained; one seed. The law has no time
limit: a robot that never arrives goes on stepping, and counts as not at rest.
