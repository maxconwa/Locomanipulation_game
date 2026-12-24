# Legs that walk to a target (x, y, heading): the run and its marks, written before the launch (24 Dec 2026)

Code: `target.py`, `mdp/target_law.py` (its docstrings say what the policy sees and how the speed comes about). Tests:
`evals/common/target_walk.py`, `target_cases.py`, `target_cases.npz`, `evals/mujoco/legs/get_targets.py`.

**Run.** `train.py --target --pool <pool> --seed 42 --envs 4096 --inner 4 --soles points --speed_cap --grippers isaac --friction stickslip
--steps 200016 --after_warm 100000`, from scratch. Differences from run 3 of the short moves: the target input, the reward terms
(track_asked_cycle_exp, target_closeness, pelvis_still_standing), the kernels' window (7,000), and the arm goal pool, rebuilt with main's
builder for the new wrist limits (sha256 da5380f3...; same settings, not the same rows). So a result says "better" or "worse", not why.

**Stopped early** if at 20,000 steps the mean episode is under 30 s (22 Dec run: 34 s at 14,400), if the warm start isn't over by 60,000, or if
there is more than 1 fall per robot-minute at 60,000.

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
