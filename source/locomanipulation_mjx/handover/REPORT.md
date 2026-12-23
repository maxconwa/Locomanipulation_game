# Report for Max: the JAX / MuJoCo Warp port, 2026-12-22

**The port now trains a walking policy from scratch, at about the pace of Isaac's run.** At 60,000 steps it is close to Isaac's best 100 Hz run. It is one run
with one seed, it stopped at 79,152 of 200,016 steps, and it has not been tested in PhysX or on a robot.

| At 60,000 steps | Port, corrected | Isaac's baseline |
|---|---|---|
| direction match (1 is perfect) | 0.76 | 0.76 |
| actual / commanded speed | 0.73 | 0.74 |
| turning error, rad/s | 0.26 | 0.24 |
| foot-swing reward, per second | 2.31 | 2.69 |
| warm start ended at step | 37,824 | about 39,700 |

## What was wrong
1. **The arms' positions were sometimes computed wrongly on the graphics card**, by up to 0.6 m at some batch sizes: a compiler fault in this JAX version. Worked around, with a test.
2. **Too little precision** in the graphics card's matrix products, which put the arm solver off slightly. Fixed.
3. **Extra inertia on the pelvis** that Isaac doesn't have. Removed; the pelvis's turning after one step then matched Isaac much better.
4. **No limit on joint speed.** Isaac limits it; ankles in the port reached 20 rad/s where Isaac's limit is 9. Added.
5. **Heavier grippers**: 1.01 kg for the pair, 0.90 in Isaac. Set to Isaac's. Neither figure looks measured.
6. **Sliding feet gripped too hard**, about 1.4 times Isaac's on average. A foot now gets Isaac's lower value once it slips. The rule is from memory and was not compared with PhysX.

Three earlier fixes to the hip and foot contact came from the session before.

## The runs (seed 42, marks written before each)
| Run | Result |
|---|---|
| fixes 1-3, to 25,000 steps | "unclear" by the marks: it stood and leaned |
| the same, continued to 50,000 | walks at 45,000, about 20,000 steps later than Isaac. On video without noise: no falls, turns at half the commanded rate |
| fixes 1-6, from scratch, to 79,152 | the delay is gone at 24,500 (foot swing 2.83 per second; 0.62 without fixes 4-6; Isaac 2.20) and it walks at the end (all three marks) |

## What I misread on the way
- I first blamed the arm fault on the solver; it was the compiler.
- My first tracking numbers included the start-up and made the port look worse than it was.
- I called the drift with Isaac's policy a difference between simulators. That isn't settled: about half of it is in Isaac too.
- I said the learning code was cleared. No fault was found, but its match with Isaac's was shown only at higher precision than training uses.
- I gave the gripper masses the wrong way round at first.
- The weaker ankle response I suspected turned out to be mostly scatter.

## What is open
- **Which of fixes 4-6 removed the delay, or whether luck played a part.** Next test: the same run without the friction fix, then a second seed.
- The rest of this run, to 200,016 steps, and a test of the policy in PhysX.
- Contacts are softer than Isaac's and the ankles roll less while walking. Drift is about twice Isaac's per direction (measured with Isaac's policy, before fixes 4-6).

## Speed
81 minutes for 79,152 steps on niraj's RTX 5070 Ti, 5 of them compiling: 58 ms a step with 4096 robots. A full run would take about 3.3 hours (extrapolated). Isaac's took 4.75 hours on another
computer, so that is not yet a fair comparison; the one on FatMan will be. The policy, with what is needed to continue it, is in `paper_results/100hz_mjx_corrected/`.
