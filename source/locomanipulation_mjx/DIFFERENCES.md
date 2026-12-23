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
| Gripper masses | the URDF's placeholders: 9 links a hand, each 0.05 kg at its frame's origin with 1e-5 kg m^2: 0.450 kg a hand, 0.90 both | the MJCF's by default: its meshes at 1000 kg/m^3, each counted twice (visual and collision geom), 0.506 kg a hand, 1.01 both; `grippers="isaac"` (`train.py --grippers isaac`) takes the URDF's | default: +0.056 kg a hand, its centre of mass 13 mm further out, +22 % gravity moment about the wrist (0.76 against 0.62 N m, wrist yaw link and gripper), which the arms' feed-forward, made from the URDF, does not hold. Neither is a measured mass |
| Joint speed limits | PhysX, inside its solver: ankles and shoulder pitch/roll 9, knees 14, shoulder yaw and elbow 20, hips and torso 23, wrists 31.4 rad/s (read back from PhysX for all 27) | none by default; `speed_cap=True` (`train.py --speed_cap`) cuts a joint to its limit after each MuJoCo step, its angle integrated at the cut speed | trained walking in Isaac, 1.02 M samples per joint: the ankle pitches at the limit in 0.02 % of them, at most 4.5 % above it (9.40, in another recording), the knees never above. The cut is not in the contact solve and has no reaction on the other joints or the pelvis: momentum is not kept in a step that cuts, PhysX's joint impulse is meant to. Computed for 40 N m held on one ankle in free flight, 0.1 s: the shin turns at 3.6 rad/s, with a momentum-keeping joint impulse at 0.5; 100 N m on a knee: the thigh at 19.6 against 4.7 |
| Contact forces read by the terms | normal force only | with friction | `feet_contact_forces`, self-contact threshold |
| Pelvis free joint | no armature | none (0.1 from the MJCF's default until 72b8a23) | - |
| Hip-roll spring torque | clipped at 10,000 N m | at 200 | sprung envs only |
| Arm integral's Jacobian | the baseline's: with the hand payload | main's since 91a5567: without | payload envs only |
| Contact solves per 10 ms | PhysX TGS, 4 position iterations | 1; `inner=4` as an option | see the handover |
| Sole on the floor | PhysX hull | vertices within 1 mm of the deepest; `soles="points"` as an option | see the handover |
| Head camera, IMU, lidar, logo | 0.01 kg each | massless | 0.04 kg |
| Self-contacts | PhysX | MuJoCo, same 26 colliders, hulls cut to 64 vertices | measured on 4096 poses: same verdict in 99.2 %; more pairs and larger forces per contact |

**Waiting for an arm goal.** A new episode waits on the rest pose without an arm goal, as main's envs do while the pre-pose
gantry holds them. An env whose timer ran out keeps its old goal and is still paid for tracking it; the goal is judged
once, when its time ends, not again while it waits. Simulated queue with 4096 envs and 48 slots (40 s, not the real step):
no waiting with an episode of 3 s or longer, 0.04 % of env time and at most 50 ms with falls every 0.5-1.5 s. The start of a
run, every env at once, would take up to 0.85 s, so the first goals are to be drawn before the first step.

## Replays, and Isaac's policy in this environment

Moved to `handover/HANDOVER.md` with the current numbers. The first replay's (2026-12-21) are withdrawn: it had MuJoCo's default friction cone
and damping on the pelvis. The first probes' had the hip-roll reading one step late.
