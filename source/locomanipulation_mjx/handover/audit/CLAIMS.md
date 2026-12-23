# Claims to test. Port = commit 83310b9 (use `git show 83310b9:<path>`; the working tree has later edits). P = source/locomanipulation_mjx/locomanipulation_mjx, M = the Isaac task folder tasks/locomanip_marl.
C1  On envs with rigid hip rolls the port's actors observe hip-roll position and velocity from before the physics step, one policy step late; Isaac observes the current link state. (P/actuation.py HipRollDrive.__call__, P/env.py _reported; M/hip_roll_drive.py reported)
C2  With a flat sole on the ground plane, MuJoCo Warp's plane-convex contact keeps only hull vertices within about 1 mm of the deepest one, so under body weight the sole loses its far edge at about 0.3 deg of tilt and the centre of pressure jumps about 7 cm. (~/.venvs/lmg-jax/lib/python3.11/site-packages/**/mujoco_warp/_src/collision_primitive.py plane_convex)
C3  The port solves contact once per 10 ms where PhysX's TGS substeps the same 10 ms over its position iterations (4), and this makes the feet and ankles shake more in the port.
C4  A sliding foot in the port is held by the static friction coefficient, in Isaac by the lower dynamic one; so shuffling, the first form of locomotion a policy finds, is harder in the port.
C5  The port applies no joint velocity limits; Isaac passes 9 (ankles), 14 (knees), 23 (hips) rad/s to PhysX, which enforces them.
C6  The pelvis free joint has an armature of 0.1 on all six dofs in the port, none in Isaac.
C7  The port's foot-force and self-collision-force readings include friction; Isaac's contact sensor (net_forces_w, force_matrix_w) is the normal force only.
C8  The hip rolls' spring torque is clipped at 200 N m in the port, 10000 in Isaac.
C9  The port's arm base controller uses the arm kinematics of commit 91a5567 (centre of mass without the hand payload); the baseline (trained at about 8620115) used the payload-shifted one.
C10 In the port, `_observe` uses fold_in(key, 1), which equals a key the next step uses for resets, so observation noise and reset draws are correlated.
C11 From the logs: before any learning (first rollout) leg e-stop trips are 2.2x as frequent in the port, and ankle-pitch speed is 1.7-2.3x Isaac's through 10k steps. So the plant, not the learner, differs.
C12 Learner: every rule of the update is the same in both; the learner cannot be the cause.
C13 The port's stance is at fault rather than its rewards: the task logic (weights, clip at zero, curriculum, warm start, commands, resets, pushes) is the same in both.
