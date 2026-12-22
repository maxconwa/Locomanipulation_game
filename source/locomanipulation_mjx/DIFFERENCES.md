# Known differences from the Isaac Lab task

For the comparison with the Isaac-trained policies. Measured numbers are marked; the rest is by construction.

| What | Isaac | Here | Size |
|---|---|---|---|
| A new episode's first arm goal | age 0.01 s at its first observation | age 0 | 1 step |
| Envs that need an arm goal | all served at once | at most `slots` (96) a step, new episodes first | measured with random actions: none waited in 200 steps at 20 falls a step (58 at most); a learning policy is still to be measured |
| Leaving the terrain | a time-out near its edge | the floor has no edge | rare in Isaac |
| Ground friction | a static and a dynamic coefficient per collider | one, the static | a sliding foot is held more |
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

## Isaac's policy in this environment (2026-12-22): OPEN

PaperV3_100Hz agent_124800 with parts of the task switched off (`scripts/probe_policy.py`, 40 envs, 1-3 seeds, 9 s after
3 s; cos varies by 0.02-0.05 between seeds). Pass mark, set beforehand: cos and lin_err within 0.02 of Isaac over 3 seeds on
the GPU. Rates per second, weighted.

| | cos | lin_err | `ang_vel_xy_standing` | `standing_ankle_vel` | `action_accel` | `feet_impact_vel` |
|---|---|---|---|---|---|---|
| Isaac's log, all on | 0.854 | 0.140 | -0.127 | -0.015 | -0.97 | -0.33 |
| all off | 0.884 | 0.116 | -0.010 | -0.002 | -0.20 | -0.14 |
| all on, first version | 0.643 | 0.210 | -0.447 | -0.130 | -1.66 | -0.84 |
| all on, friction fixed (now) | 0.707 | 0.182 | -0.358 | -0.098 | -1.62 | -0.57 |
| the same, 4 MuJoCo steps per 10 ms, torques held | 0.741 | 0.166 | -0.267 | -0.027 | -1.09 | -0.44 |
| the same, 500 Hz physics and PD | 0.714 | 0.166 | -0.151 | -0.014 | -1.03 | -0.33 |

- **Friction, fixed.** Alone it took cos from 0.89 to 0.67: the dynamic coefficient was used where PhysX holds a planted foot
  with the static one, and MuJoCo's default cone lets feet creep. Now the static coefficient, an elliptic cone and impratio
  20 (as `evals/mujoco/sim.py`): 0.87 alone.
- **Shaking from the sampled actions.** Isaac's level is reached with finer steps only. PhysX's TGS solver divides a step
  among its position iterations (4 here), which may be why; not confirmed. 100 solver iterations instead of 20 change nothing.
- **Tracking.** Still short of Isaac's log with the shaking gone. Not explained. Isaac's own value with all off is not
  known yet, so part of the gap may be there too.
- Every other part alone: cos 0.87-0.90 (joint noise, encoder, gains, IMU, payload, mass, joint friction, pre-pose, pushes,
  drive); sampling alone 0.84.
