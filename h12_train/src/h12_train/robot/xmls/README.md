# h1_2_magpie.xml: how it was derived

`h1_2_magpie.xml` was derived from CL_Assets (`third_party/CL_Assets`, commit 082dc0b)
with MuJoCo's `MjSpec` (its number formatting shows it); the script that wrote it is not
in the repository, and nothing here regenerates it. A regeneration script would have to
reproduce the hand-placed collision primitives (step 3), so this file records the
derivation instead.
The tests check every derived quantity against CL_Assets and GOLEM instead:
`tests/test_robot_golem.py` (joint ranges, efforts, the gripper's mass, CoM and inertia,
the IMU site, the foot contacts) and `tests/test_tasks.py` (the keyframe's sole height).

Steps, from `mujoco_assets/h1_2_handless.xml`:

1. Kinematic tree, joints (axes, ranges), body frames, masses and inertias: copied
   unchanged. Joint damping, armature and frictionloss removed (`h12_constants.py` sets
   the actuators and armature); no actuators in the MJCF.
2. Meshes (`meshes/h1_2/*.STL`, copied to `assets/`) kept as visual geoms only (class
   `visual`, group 2, no contacts).
3. Collision geoms added by hand, named `*_collision` (class `collision`): capsules along
   each link and spheres where a capsule does not fit; four sole capsules per foot
   (`<side>_foot[1-4]_collision`, radius 0.01 m, from x = -0.076 to 0.164 m, y = ±0.011
   and ±0.033 m, z = -0.035 m in `<side>_ankle_roll_link`), fitted to the ankle-roll
   mesh's sole.
4. Each `<side>_wrist_yaw_link` gets a jointless `<side>_gripper` body at the wrist frame
   with the composite mass (0.5056 kg), CoM and inertia of `mujoco_assets/h1_2_magpie.xml`'s
   gripper subtree (mount, base and fingers at zero joint angles), computed by forward
   kinematics of that model in the wrist frame; a cylinder and a capsule as its collision
   shapes; and the tool-frame site `<side>_grasp_frame` at (0.231991, 0, 0.000625) m from
   `h1_2_magpie.xml`. That model gravity-compensates the gripper; this one does not.
5. Sites and sensors: `imu_in_pelvis` (pelvis origin; gyro, velocimeter, accelerometer
   and up vector, the critics') and `imu_in_torso` at CL_Assets URDF `imu_link`'s origin
   on `torso_link`, (-0.04452, -0.01891, 0.27756) m, unrotated (gyro and up vector, the
   actors': where the real `rt/lowstate` IMU is).
6. Contact exclusions: pelvis-torso, elbow-wrist pitch and shoulder yaw-wrist roll per
   side.
