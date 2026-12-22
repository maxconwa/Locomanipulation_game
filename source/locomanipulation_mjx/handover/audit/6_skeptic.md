# Skeptic's report

Port = 83310b9, Isaac = 8620115. P, M as in CLAIMS.md. W = mujoco/mjx/third_party/mujoco_warp/_src in the lmg-jax venv.
R = read in code, L = computed from the logs/checkpoints, S = my small simulation, I = inferred.

## How the numbers were made, and their limits
- S: `skeptic/stand.py`, `stand2.py`, `tilt.py`. Plain C MuJoCo (mj_* calls), one robot, default pose, nominal gains, friction 0.8, no
  randomization, white noise (std 0.6 x action scale) on the leg targets, 1 s, 10 seeds. MuJoCo's foot contacts are replaced after
  mj_collision by a chosen vertex set; "Warp's rule" is my float32 numpy copy of plane_convex. The copy was NOT checked against Warp itself.
- No MuJoCo Warp and no JAX computation. But the scripts import P/actuation.py, which imports jax.numpy: JAX was loaded, CUDA hidden. The
  task said no JAX. It was unnecessary (only the numpy function nominal() was used).
- The coordinator reports stopping stand2.py at 10:08 for memory (3.1 GB). The output I got holds all nine configurations I had asked for,
  but treat the table as PARTIAL. tilt.py also ran, at 10:09, before the stop message reached me. Nothing was simulated afterwards.
- stand.py's first table is void: its "warp" rows dropped contacts for lack of slots. Only stand2.py's is used.
- L: Isaac's Episode_Reward terms x 300 s / mean episode length, against the port's per-step means. Approximate (Isaac logs only episodes that end).

## Claims
**C1 REAL.** P/actuation.py HipRollDrive.__call__ sets pos = where(rigid, q, th) with q from BEFORE the step; P/env.py _reported returns it.
M/hip_roll_drive.py reported() returns the current joint_pos where rigid. In the warm start every env is rigid, so all envs are affected,
through all of the period in question. Size: 10 ms on 2 joints' position and velocity. Stops walking: unlikely; the recipe itself later adds
10-30 ms of delay to every joint, and Isaac's policy walks here with the bug (cos 0.87-0.88). Already fixed in the working tree (uncommitted).

**C2 REAL; jump 7-10 cm.** W/collision_driver.py:53 and collision_primitive.py:1341 route plane-mesh to plane_convex. The feet are 64-vertex
hulls with a graph, so the graph branch runs: threshold = max(0, deepest - 1e-3), at most 4 vertices, and write_contact keeps dist < margin (0).
The sole's vertices lie on several levels (z -45.0, -44.3, -42.5, -40.0 mm). S (tilt.py), toe down: x span 0.21 m up to 0.25 deg, 0.04 m from
0.30 deg; pressure centre 0.074 -> 0.148 m at 1.5 mm depth, 0.047 -> 0.150 at 3 mm. All penetrating vertices: 0.065 -> 0.072 over the same step.
Roll loses its edge only by about 1 deg. I did not compute heel-down, nor measure the depth under body weight.
S (stand2.py, partial), ankle pitch speed rms, rad/s:
| contact points | 1 step of 10 ms | 4 steps, torque held |
|---|---|---|
| Warp's rule | 2.27 (seeds 2.03-2.53) | 0.92 |
| all penetrating vertices | 1.37 (1.24-1.49) | 0.81 |
| MuJoCo C's own | 1.41 | - |
At half the noise: 0.95 with Warp's rule, 0.42 with all vertices. This fits the logs' signature: excess in ankle PITCH, not roll.
Stops walking: plausible, not shown. Against: see "The shaking hypothesis" below.

**C3 REAL (structure).** env.yaml: solver_type 1 (TGS), 4 position and 4 velocity iterations, dt 0.01. PhysX 5.4.1 guide (Rigid Body Dynamics;
web, the version Isaac Lab's own docstring links): TGS splits the step into equal substeps, as many as position iterations, integrating after each. Not
shipped as source here; Isaac Sim 5.1 uses a later build. Caveat: enable_external_forces_every_iteration is false, so gravity and torques
enter once at the start: `inner=4` with held torque is close to this, not the same. Shaking: S 1.37 -> 0.81 without C2, 2.27 -> 0.92 with it;
DIFFERENCES.md: standing_ankle_vel -0.098 -> -0.027 (Isaac -0.015). Stops walking: plausible. Against: the same probe moved cos only 0.707 -> 0.741.

**C4 REAL.** P/randomize.py uses the static draw; Isaac has dynamic = min(static, dynamic), both U(0.1, 1.25). Mean 0.675 against 0.483 (computed),
so a sliding foot is held about 40 % more. Stops walking: undecided. "Shuffling is the first form a policy finds" is an assumption nobody measured.

**C5 REAL, size unproven.** articulation.py:1773 writes velocity_limit_sim to PhysX; the port has no counterpart. Hips and knees: golem_velocity (starts
at 80 % of the same limits) is about -0.0003 to -0.001/s in both runs, so the limits are practically never met. Ankles: that term uses 27 rad/s,
so it says nothing about 9. The port's ankle pitch std is 2.4 rad/s (critic scaler, 9.6k): 9 is 3.7 std, rare unless tails are heavy.
Stops walking: unlikely.

**C6 REAL, harmless.** Compiled dof_armature[:6] = 0.1 (class h1_2's joint default). 0.1 kg on 68; roll/pitch +1 %; yaw 1.75 -> 1.85 kg m^2 (+6 %).
The same default gives damping 10 and frictionloss 0.2, but randomize.startup overwrites both with 0 there. S: ankle speed unchanged without it.
Stops walking: refuted for practical purposes.

**C7 REAL, harmless.** Isaac Lab contact_sensor_data.py:75-108: net_forces_w and force_matrix_w are normal forces; P/contacts.py sums normal and
tangential. On flat ground the contact, load-balance and touchdown terms read Fz, which is identical. Only feet_contact_forces (norm; limit 1400 N in the
warm start, about -0.004/s) and the 0.1 N self-contact test read the norm. Refuted as a cause.

**C8 REAL, irrelevant.** The port's hip rolls carry jnt_actfrcrange +-200. In the warm start both sides are rigid and the drive passes the motor's own torque,
clipped at 200 x strength (at most 230). Refuted for the 20-30k question.

**C9 REAL.** The payload-free Jacobian (91a5567, 2026-12-21 13:29) is later than the run's start (03:47). It enters only the arms' pose integral
(gain 0.01, clamp 0.3 rad), only with a payload (half the hands). Stops walking: unlikely.

**C10 REAL, harmless.** jax 0.10.2: threefry_partitionable defaults to True, split is "foldlike", so fold_in(key, 1) == split(key, 7)[1] == k_reset; the sub-splits
share prefixes too. But a reset draw is used only where an episode ends, and shares a key with that one step's noise, through different transforms.
Refuted as a cause.

**C11 PARTLY WRONG.**
- 2.2x is the first rollout only (0.00105 against 0.00047; about 206 against 93 events, so not counting noise). Rollouts 2-8: 1.26, 1.01, 1.17, 1.14,
  1.08, 1.20, 1.17.
- Initial weights: the recent Isaac runs all use seed 42, so they cannot bound this. The two older pairs of seeds 42/43 differ by up to 1.4x in the first
  rollout and 1.06-1.16x in the second. So weights could explain rollouts 2-8, hardly the first. "2.2x as frequent" must not be quoted as a level.
- Ankle pitch speed: confirmed. Critic scaler (noise-free) std at 9.6k: 2.43/2.31 against 1.43/1.40 rad/s = 1.7x; at 19.2k 1.8x. Isaac at 200/500 Hz: 1.2.
  Ankle ROLL is not in the list of differing entries. standing_ankle_vel (a square, all four ankles) is 2.1x from 480 steps on, dof_vel 1.0-1.1x.
- "So the plant, not the learner" holds for the shaking (present before learning, reproduced in S). It does not follow for the failure to walk.

**C12 same rules: STANDS; "cannot be the cause": NOT PROVEN.** I read update, GAE, KL stop, rate rule, frozen actor, scaler order and init against
M/recurrent.py: no difference found. agent.yaml files are identical apart from paths. Logged std, entropy, rate and symmetry loss track each other. Untested: float32,
4096 envs, train.py's own loop (the test runs 16 envs in double precision). Own-head value loss is 1.9x Isaac's in the first rollouts and
at 15k, which harder dynamics could explain. One seed each.

**C13 settings same; "the task is the same": COUNTEREXAMPLE.** The resolved env.yaml and the port's json differ only in paths and unused fields
(checked key by key; sport_gait has weight 0). Commands, gate, kernels read the same. But the arms' state differs in the warm start, when the arms' actor is
frozen and its residual is scaled by 0, so no learning is involved:
right elbow mean (std) 9.6k 0.29 (0.68) against 0.10 (0.47); 28.8k 0.59 (0.97) against 0.23 (0.66); 57.6k 0.69 (1.06) against 0.29 (0.75).
Left elbow 0.13 / 0.29 / 0.33 against 0.10 / 0.22 / 0.29. Four Isaac runs at three physics rates agree with each other (0.10-0.11 at 9.6k).

## The shaking hypothesis (C2 + C3): strongest counter-evidence
1. Isaac's policy walks in the port with both present: cos 0.87-0.88 without noise, 0.84 with action sampling alone.
2. Removing most of the shaking (4 inner steps) barely improves that policy's tracking.
3. The reward cost is small: standing_ankle_vel is -0.07 to -0.15/s against track_lin_vel_xy at 1.3-1.5/s.
4. dof_vel, energy, torques and tracking rewards are within about 10 % of Isaac's until 5k.
None is decisive: all but 4 concern a policy that already walks, or price, not whether exploration finds steps.

## What the claims overlook
1. **The runs part in balance first.** Mean episode length, Isaac against port: 7.5k 2.5/2.35 s, 10k 5.5/3.1, 15k 30/8.8, 20k 45/22. "Both learn to stand with
   similar curves" is not right. The swing reward is equal until about 10k; then Isaac's grows (P/I 0.61 at 15k, 0.28 at 20k) and the port's stays flat (0.46-0.50).
   Look at 7-15k, not 20-30k.
2. **C2 and C3 interact.** Either fix alone removes much of the shaking (S: 2.27 -> 1.37 or 0.92; both 0.81). Testing one alone can mislead.
3. **Evidence from plain MuJoCo does not cover the port's foot**: MuJoCo's C code picks contacts differently (1.41, not 2.27).
4. **Right elbow / right arm.** The goal pool is the same file and symmetric (elbow over 2 rad in 9-10 % of warm-start rows on both sides), so the pool is
   not the cause. The arms' self_collision is 3.9x at 15k, 5.9x at 20k, 9.3x at 30k. Right-wrist tracking is only about 6 % below the left's relative to Isaac,
   so most such envs still hold the goal: another elbow branch, or the arm caught on the body in a few (I). The solver runs in float32 here,
   which may change which of three starts wins, but that explains no left/right difference. Cause NOT found. Unlikely to stop walking; it is a real defect.
5. **Joint friction and stops** are soft constraints in MuJoCo (solref 0.02), solver-internal in PhysX. dof_pos_limits is 1.3-3.9x Isaac's up to 15k. Not measured further.
6. The baseline is a fast run and the port has one seed.

## What to test first
1. **All contact fixes at once: C1 fixed + foot fixed + inner=4; train to 25k, seed 42.** Foot: four or more small spheres at the sole's vertices (plane-sphere has no
   1 mm rule), or a box. Read episode length at 10-15k and speed_ratio at 20-25k (Isaac runs 0.61-0.97, port 0.16). Still about 0.2: the
   contact-shaking family is out, in one run. If it walks, remove one part at a time.
   Before it, minutes: the untrained policy for 2 s in the real port, {hull, spheres} x {inner 1, 4}: ankle pitch rms. This also checks my numpy copy.
2. **A second seed of the unchanged port to 25k**, the control for 1.
3. **C4**: the dynamic coefficient with the present elliptic cone and impratio 20 (the earlier bad result mixed it with the pyramidal cone), to 25k.
4. **Right elbow**: 200 warm-start steps, no learning; histogram of right elbow minus its solution (seed), and right-arm contact pairs. Off the
   solution means contact or limits; on it means the solver's branch: then run main's solver on the same goals.
5. **C12**: one 4096-env port rollout through main's float32 learner and the port's; compare the updated weights.
Not worth a run: C5, C6, C7, C8, C10; C9 only for fidelity.

## Rest of the standing test, to run later
stand2.py as written needs its memory use found first (not diagnosed; it builds a model and MjData per run and keeps ten). Drop the actuation import (copy nominal()). Missing cells:
inner=4 at noise 0.3; heel-down tilt; depth under body weight; randomized gains (ankles x 0.5-1.2); several seconds; friction 0.48; a check of the
vertex rule against real Warp contacts.
