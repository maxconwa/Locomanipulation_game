# The MuJoCo/JAX port: handover to its new lead (2026-12-22)

**Goal.** Train the paper task (`LocoManip-Marl-Paper-v0`) faster by moving Isaac Lab + PyTorch to MuJoCo Warp + JAX, with the recipe
unchanged, and get policies as good as Isaac's.

**State.** The port is fast but its one full training run failed: it never learned to walk. A trained Isaac policy also tracks commands
worse in the port than in Isaac. Three faults are fixed (one bug, two in foot contact); they cured the ankles' shaking, not the tracking gap. The next
step is the one-step comparison (below). **No training until it explains the gap.**

"Baseline" or BEST: Isaac's run PPO-2026-12-21_0347_PaperV3_100Hz, step 124,800, in `paper_results/100hz_baseline_124800/`. It most likely trained at
commit 8620115 (by its start time; the run does not record it). The Isaac code on this branch is main 510f090, which is later.

## What is proven
Isaac's policy, nominal plant (no randomization, no sensor noise), sampled actions unless said. Sources: `results/`.

| | Isaac | port before the fixes | sole points only* | all three fixes |
|---|---|---|---|---|
| direction cos (each simulator's own metric) | 0.946 | 0.841 | 0.856 | 0.849 |
| linear / turning error, m/s, rad/s | 0.107 / 0.141 | 0.148 / 0.202 | 0.139 / 0.169 | 0.142 / 0.174 |
| standing ankle motion, penalty/s | -0.015 | -0.056 | -0.028 | -0.016 |
| foot impact, penalty/s | -0.256 | -0.395 | -0.386 | -0.300 |
| mean actions: cos | 0.956 | 0.870 (older, 40 envs) | - | 0.882 |

Port: 1024 envs, 3 seeds (*2 seeds; that column also has the hip-roll fix). Spread between seeds at most 0.006 in cos. Fully randomized: Isaac 0.862, port 0.707 (older, 40 envs, before the fixes).
By `scripts/probe_policy.py --off all --on sampling --one_plant --warmup 1200 --steps 1000 [--stale_hips | --soles points --inner 4]`.

**Correction, 2026-12-22 (niraj).** The port's numbers above include the start-up (the probe never cleared the metric's samples after the warm-up; Isaac's
recordings do), so they overstate the gap. probe_policy.py clears them now. Same machine, options and window, 1024 envs, 3 seeds; "arm fixes" = the XLA
barrier, full matrix precision, no armature on the free pelvis:

| | Isaac | all three foot/hip fixes | plus the arm fixes |
|---|---|---|---|
| sampled actions: cos | 0.946 | 0.897 | 0.910 |
| linear / turning error | 0.107 / 0.141 | 0.125 / 0.162 | 0.120 / 0.155 |
| mean actions: cos | 0.956 | 0.914 | 0.927 |
| one script on recordings of both (1024 envs, 1000 steps after 1200): cos | 0.954 | 0.920 | 0.933 |
| wrists' mean error, cm (same recordings) | 10.6 | 13.7 | 11.0 |

PASS_MARKS.md's gate is still not met: the cos gap closes by 27 %, not half.

- **The tracking gap is real, and part of it is measurement.** One script on both recordings (`diagnostics/tracking_split.py`): cos 0.857 port, 0.912 Isaac. Every
  command type is worse; standing robots drift 5.7 against 3.3 cm/s. Mean speed response is equal (about 0.72); the scatter is larger. Its split by time since
  the last command change is NOT valid (Isaac's file holds half-precision numbers).
- **The shaking was physics.** Isaac's motor targets replayed with no policy (`scripts/replay_isaac.py`, `results/replay_corrected.txt`), left ankle pitch speed, rad/s:
  noise as at the start of training 1.71 Isaac, 3.54 before, 1.95 fixed; standing 0.55 / 1.53 / 0.54; walking 1.24 / 2.02 / 1.35. Foot forces match after the fixes (99 %: 805 N, Isaac 793).
- **The sole rule.** MuJoCo Warp's plane-mesh contact keeps only vertices within 1 mm of the deepest. Measured in Warp, 667 N on one foot: the support point jumps 7 cm
  between 0.25 and 0.30 deg of tilt; with points it moves smoothly (`diagnostics/sole_static.py`).
- **The failed run** (seed 42, 200,016 steps, 1.80 h; Isaac's took 4.75 h on the same card): cos 0.06 at 30k steps against 0.78; the logs part by 6-10k steps, when Isaac starts
  stepping. MuJoCo scorecard at 200k: 125 of 125 robots fell, Isaac's 1 of 125. From about 56k it learned to sit back at 45 deg, inside the fall rule's
  limits; the floor of the step reward at 0 may keep it there (not tested).
- **Parity.** `tests/` (59) match main's own code: rewards, observations, commands, targets, goals, arm action, 3 learner updates in double precision.

## Ranked differences, with the skeptic's verdict
Fixed: 1-3. 2 and 3 are options, OFF by default: `--soles points`, `--inner 4`.

| | Difference | Real? | Could stop walking? |
|---|---|---|---|
| 1 | Rigid hip rolls observed one step (10 ms) late, every env in warm start. Fixed 79c610b, with a test | yes | unlikely alone |
| 2 | Sole loses its far edge at 0.3 deg | yes | plausible, not shown |
| 3 | One contact solve per 10 ms; PhysX's TGS substeps it (4) | yes | plausible, not shown |
| 4 | A sliding foot is held by static friction, about 40 % more | yes | undecided; cannot explain the nominal gap (there static = dynamic) |
| 5 | Right elbow bent more, also without learning (mean 0.66 rad, left 0.37) | yes | unlikely; cause unknown |
| 6 | No joint speed limits (Isaac 9 ankle, 14 knee, 23 hip rad/s) | yes, size unproven | unlikely |
| 7 | Pelvis free joint carries armature 0.1 | yes | no |
| 8 | Contact forces include friction; Isaac's are normal only | yes | no |
| 9 | Hip-roll spring torque clipped at 200 N m | yes | no in warm start (rigid); may matter after it |
| 10 | Arm kinematics without the payload (main's 91a5567, later than the baseline) | yes | unlikely |
| 11 | A random key shared by noise and resets | yes | no |
| - | "The learner cannot be the cause" | same rules found, NOT proven | float32 at 4096 envs untested |

Against 2 and 3: Isaac's policy walks in the port with both present. That says little about whether learning can discover steps.

## Suspected only
- Arms hold goals less precisely: the "near goal" terms are 2-5.6 times smaller than Isaac's. The arm solver treats both sides alike in isolation
  (`diagnostics/arm_solver.py`), so the elbow fault comes after it. Robots with a normal elbow still track worse (0.867).
- Ankle roll moves too little: walking 0.39 against 0.71 rad/s with the fixes (0.62 without). Under noise, hip yaw and torso too (torso 1.78 against 2.41).

## Withdrawn numbers
- The first replay (0.91 deg legs, 0.88 cm pelvis, 0.79 deg tilt, 98.1 % contact state; 1056 against 817 N; the solref runs): it used MuJoCo's default friction cone and the MJCF's
  damping on the pelvis, which training does not. Use `results/replay_corrected.txt`.
- "Walking should take off by 30k": the baseline is a fast run. Other Isaac runs have cos 0-0.2 at 30-60k.
- All CPU probes before 79c610b (`results/isaac_policy_in_port_cpu_old.txt`) had the hip-roll bug.

## Next: the one-step comparison
1. Record in Isaac: `scripts/record_steps.py` (its header has the command; `--envs 8 --warmup 20 --steps 5` first). It ran once, unchanged: 64 envs, 150 steps, 286 arrays, 52 MB, no
   resets. Use this branch's Isaac code, the original colliders, and a scratch `--log_dir` holding a copy of `arm_goal_pool.pt`.
2. `scripts/force_steps.py steps.npz --pool <arm_goal_pool.pt> --inner 4 --soles points`: puts Isaac's state in before every step, takes one step with Isaac's actions, compares everything, and marks
   `!!` where the gap is over 5 % of Isaac's spread. **It has never been run**: expect small errors, and check its own state mapping (`forced`) before believing a mismatch.
   The pose target is not forced (Isaac's is in world coordinates without the env origin), so pose_target and heading terms may differ for that reason.
3. Look first at the legs' observations (velocity_commands, projected_gravity, base_ang_vel, joint_vel), then `applied` targets, then `seed` and `residual` of the arms, then the rewards.

What each outcome would mean:
- An observation or target differs: a wiring bug, like the hip rolls'. Fix it with a test, rerun the gate in PASS_MARKS.md.
- Only `dq`, `joints` or pelvis differ: physics within one step. Look at ankle roll, then hip yaw and torso.
- All match: the gap builds up over steps. Compare longer forced windows, the filters' and the policy memory's state, or the metric's sampling.
- Only arm quantities differ: follow the elbow; check whether it disturbs the legs.

Already checked in the recording: leg scaling, offsets and the 1-3 step delay follow the port's rule; no leg low-pass; IMU lag 0; Isaac's 47th legs term (sport_gait) has weight 0.

## The training rule
No run until the comparison explains the gap and the gate in `PASS_MARKS.md` passes (it failed on 2026-12-22: shaking fixed, cos not). Then one 25,000-step run, seed 42, judged by speed
achieved / commanded: six Isaac runs 0.61-0.97, the failed run 0.16. Walking, not walking and unclear are defined there; unclear means a second seed. If it doesn't
walk, stack no more fixes. If it does, take the fixes out one at a time.
`scripts/train.py --name <name> --pool <arm_goal_pool.pt> --seed 42 --steps 25008 --soles points --inner 4 --note "..."`; SIGTERM stops it with a checkpoint; it cannot resume.

## Open items
- One contact solve or four: the points alone do much of the work; four cost time. Not measured.
- Speed with the fixes, on a quiet machine, both simulators on the same card. Never compare across cards.
- The learner in float32 at 4096 envs: one rollout through main's learner and the port's, compare updated weights (`audit/5_learner.md` describes it).
- Sliding friction: `Env(friction="dynamic")` with the elliptic cone and impratio 20.
- Full-body collisions: Isaac gets them; the port only once it matches the baseline as trained. Then estimate their cost per step.
- PhysX tests before any policy from here is called best or goes near a robot. Merge main at least daily and before training; `tests/test_drift.py` flags changed sources.
- A fall rule for sitting would change the recipe: that is Max's decision.

## The sub-agents
Five readers in parallel, then a skeptic who got the bare claims without rankings or confidence. `audit/PROMPTS.md` has the prompts, `audit/BRIEF.md` the shared rules
(change the paths for your machine), `audit/CLAIMS.md` what the skeptic got, `audit/1..6` the reports.

| Role | Found | Did not cover |
|---|---|---|
| 1 Physics | sole edge, one contact solve, sliding friction | PhysX's internals; effect on learning |
| 2 Actuators and actions | hip-roll bug, speed limits, armature, a flaw in the replay | exploring policies' joint speeds; arm goals |
| 3 Observations | the same bug, independently; the ankle and elbow leads | closed-loop effect of the lag |
| 4 Task logic | nothing that explains it; the runs part at 6-10k steps | joint friction as applied; Isaac's terms lag by an episode |
| 5 Learner | nothing; trips differ in the first rollout | float32 at 4096 envs; equal initial weights |
| 6 Skeptic | first-rollout trips overstated; 2 and 3 mask each other | its vertex rule was a numpy copy (since confirmed in Warp) |

Rules to keep: read-only, no edits, no simulation, no GPU, no further agents, one pinned low-priority core; the lead makes fixes one at a time, each with its own test.
Lessons: say explicitly that EVERY python call must be pinned; cap memory (one simulation grew to 3 GB and helped exhaust the machine's); watch what agents start.

## Where things are
- Code: this branch. 79c610b hip rolls; 408b4f8 sole points; 2a1a923 script options; e98d263 corrected replay; fc10ba8 record_steps.py; f8910dc the baseline's files.
- Scripts: `scripts/` (train, probe_policy, record_*, replay_isaac, force_steps), `handover/diagnostics/` (as run once; not tested).
- Not on GitHub, kept on the 5070 computer until you confirm: Isaac's recordings steps.npz 52 MB, noise.npz 52 MB, nominal_sampled.npz 83 MB, nominal_mean.npz 82 MB,
  randomized_sampled.npz 83 MB, replay.npz 49 MB; the port's port_sampled_0.npz 136 MB; the failed run 87 MB; its scorecards 23 MB. You can record your own; the summaries are in `results/`.
- `record_reference.py`, which made the nominal and randomized recordings, belongs to the LMG 5070 session and is not in this repo; `record_steps.py` sets up the same nominal plant.
