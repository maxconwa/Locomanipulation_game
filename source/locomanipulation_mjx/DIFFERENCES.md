# Known differences from the Isaac Lab task

For the comparison with the Isaac-trained policies. Measured numbers are marked; the rest is by construction.

| What | Isaac | Here | Size |
|---|---|---|---|
| A new episode's first arm goal | age 0.01 s at its first observation | age 0 | 1 step |
| Envs that need an arm goal | all served at once | at most `slots` (96) a step, new episodes first | measured with random actions: none waited in 200 steps at 20 falls a step (58 at most); a learning policy is still to be measured |
| Leaving the terrain | a time-out near its edge | the floor has no edge | rare in Isaac |
| Ground friction | a static and a dynamic coefficient per collider | one, the dynamic (the lower of the two) | feet hold a little less |
| Friction between two links | the coefficients multiplied | the larger one | self-contacts only |
| Gripper hinges | stiff drives (100 N m/rad) | locked | - |
| Head camera, IMU, lidar, logo | 0.01 kg each | massless | 0.04 kg |
| Self-contacts | PhysX | MuJoCo, same 26 colliders, hulls cut to 64 vertices | measured on 4096 poses: same verdict in 99.2 %; more pairs and larger forces per contact |

**Waiting for an arm goal.** A new episode waits on the rest pose without an arm goal, as main's envs do while the pre-pose
gantry holds them. An env whose timer ran out keeps its old goal and is still paid for tracking it; the goal is judged
once, when its time ends, not again while it waits. Simulated queue with 4096 envs and 48 slots (40 s, not the real step):
no waiting with an episode of 3 s or longer, 0.04 % of env time and at most 50 ms with falls every 0.5-1.5 s. The start of a
run, every env at once, would take up to 0.85 s, so the first goals are to be drawn before the first step.

## Replaying Isaac's walking (2026-12-21)

`scripts/record_isaac.py` and `scripts/replay_isaac.py`: the 100 Hz baseline policy (PPO-2026-12-21_0347_PaperV3_100Hz,
agent_124800) on 256 envs in Isaac Lab, its motor targets replayed here from the recorded states in 1790 windows of 0.5 s.
Nominal plant in both: no randomization, friction 0.8, rigid hip rolls. Medians; "nudged" is this simulator against itself
from a start off by 0.003 rad and 0.03 rad/s.

| after 0.5 s | Isaac against here | nudged |
|---|---|---|
| leg joints | 0.91 deg | 0.27 deg |
| pelvis position | 0.88 cm | 0.35 cm |
| pelvis tilt | 0.79 deg | 0.32 deg |
| feet's contact state the same | 98.1 % | - |

| foot force | Isaac 100 Hz | here 100 Hz | here 500 Hz |
|---|---|---|---|
| total / weight | 0.997 | 0.999 | 1.000 |
| 99 % / 99.9 % | 817 / 995 N | 1056 / 1314 N | 890 / 1055 N |
| over 900 N, mean excess per step (`feet_contact_forces`) | 0.39 N | 5.94 N | 0.93 N |

Landings are harder here at 100 Hz. Softer contacts (solref 0.03, 0.04) don't help: every gap grows. The recipe's terms are
left as they are.

## Isaac's policy in this environment (2026-12-21): OPEN

`scripts/isaac_policy_here.py`, PaperV3_100Hz agent_124800, 4096 envs, 1100 steps after 900, sampled actions, training's
randomization, against what the run logged at that step. The policy walks here but worse, so the two environments are
not yet equivalent as a whole:

| | Isaac | here |
|---|---|---|
| cos of the walking direction | 0.854 | 0.615 |
| lin_err, m/s | 0.140 | 0.236 |
| ang_err, rad/s | 0.181 | 0.294 |
| `ang_vel_xy_standing`, per s | -0.13 | -0.45 |
| `standing_ankle_vel`, per s | -0.015 | -0.132 |
| `standing_action_rate`, per s | -0.09 | -0.22 |
| `feet_impact_vel`, per s | -0.33 | -0.95 |

Mostly jitter, standing above all. The nominal replay above agrees closely, so the randomized parts are the first suspects
(one friction coefficient, the lower, instead of two; the hip-roll drive; delay; noise; payload). Two known flaws of this
test: the envs' hip rolls start rigid (Isaac: 20 %), and the run predates 91a5567 (arm terms). To do before any run that
counts: switch the parts on one at a time against an Isaac rollout.
