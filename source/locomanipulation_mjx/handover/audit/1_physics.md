# 1. Passive physics: Isaac baseline (8620115) against the MuJoCo port

Read in code unless marked [computed], [log] (read from the two runs' event files), [measured before] (DIFFERENCES.md) or
[inferred]. No simulation was run. Paths: I = source/locomanipulation_game/locomanipulation_game (at 8620115), T = I/tasks/locomanip_marl,
P = source/locomanipulation_mjx/locomanipulation_mjx, W = ~/.venvs/lmg-jax/lib/python3.11/site-packages/mujoco/mjx/third_party/mujoco_warp/_src,
RUN = params/env.yaml of the baseline run.

**Short answer.** No wrong mass, armature, limit, joint friction value or randomization range was found. The real differences are all at the
foot: how the contact is solved in a 10 ms step, which sole points make contact, and what holds a sliding foot. None is proven to stop
walking; the first three are "maybe".

## Log evidence used below
Isaac's Episode_Reward terms are divided by the episode's `alive` term x 0.15, to compare with the port's per-second rates. Isaac's
are over ended episodes only, the port's over all envs. Window means:

| steps | 160-420 | 1-2k | 4-6k | 9-11k | 14-16k | 18-22k | 28-32k |
|---|---|---|---|---|---|---|---|
| standing_ankle_vel, Isaac | -0.061 | -0.069 | -0.071 | -0.056 | -0.026 | -0.022 | -0.018 |
| standing_ankle_vel, port | -0.132 | -0.142 | -0.147 | -0.143 | -0.097 | -0.072 | -0.084 |
| sport speed_ratio, Isaac | - | - | 1.51 | 0.42 | 0.55 | 0.75 | 0.73 |
| sport speed_ratio, port | - | - | 1.57 | 0.76 | 0.19 | 0.17 | 0.17 |

- The ankle gap is there near the initial policy and is 3-5x by 14-32k. All-leg dof_vel is about equal at 500-2000 steps (-0.047 / -0.049):
  the excess is at the ankles.
- At 14-22k Isaac's robots already MOVE (speed ratio 0.55-0.75) before they move the right way (cos 0.12-0.16). The port's stand.

## Ranked differences

### 1. One contact solve per 10 ms, against TGS with 4 position iterations
- Isaac: RUN sim.physx.solver_type 1 (TGS), I/assets/h1_2.py `_SPAWN_CFG` 4 position + 4 velocity iterations, dt 0.01.
- Port: P/env.py `Env.__init__` (inner=1, iterations 20/30), P/model.py `training_spec` (implicitfast, dt 0.01, default solref 0.02 = the
  smallest MuJoCo allows at this dt). A contact exists only once the foot is below the floor (margin 0); PhysX has a contact offset, so it
  can stop a foot at the surface.
- Size [measured before], Isaac's trained policy in the port: standing_ankle_vel -0.098 with 1 step, -0.027 with 4, -0.014 at 500 Hz (Isaac's log
  -0.015); ang_vel_xy_standing -0.358 / -0.267 / -0.151 (Isaac -0.127); action_accel -1.62 / -1.09 / -1.03 (Isaac -0.97).
  Foot force p99 1056 N against 817 N.
- Take-off: maybe. The same exploration noise shakes the feet more, so stepping costs more and its credit is noisier.
- Real: high. That TGS's sub-stepping is the reason: medium [inferred]. Matters: medium. 4 steps lifted the trained policy's cos only from
  0.707 to 0.741.
- Test: train 30k steps with inner=4, same seed. First, cheaper: initial policy, inner 1 / 4, compare standing_ankle_vel with Isaac's -0.06 to -0.07.

### 2. The sole loses its far edge at about 0.3 deg of tilt (new; not in DIFFERENCES.md)
- Isaac: the foot is a convex hull on a triangle mesh; PhysX keeps contact points within the contact offset [inferred from PhysX's design, not read].
- Port: W/collision_primitive.py `plane_convex`, line 167: `threshold = max(0, max_support - 1e-3)`. Only vertices within 1 mm of the DEEPEST one
  count, even if others are also in the ground, and at most 4 are kept. The sole (0.21 m of flat, 0.075 m wide) sinks 1-2 mm under load,
  so a 0.27 deg pitch drops the far edge.
- Size [computed]: the function re-written in numpy on the compiled hull, static loads, MuJoCo's own R and k. One foot carrying 667 N, centre of
  pressure (x, mm):

| pitch | 0.20 | 0.25 | 0.30 | -0.20 | -0.30 deg |
|---|---|---|---|---|---|
| port | 5 | -7 | **-78** | 72 | **147** |
| same springs, four sole corners always | -15 | -26 | -37 | 72 | 93 |

  From 0.25 to 0.30 deg it jumps 71 mm, about 47 N m at the ankle (motor limit 60 N m; exploration noise 0.6 x 10 N m). At 333 N the
  jump is 35 mm. A force discontinuity right at flat standing should make the foot rock.
- Take-off: maybe, by the same route as 1. It fits an excess at the ankles alone. The finer-step result fits 1 and 2 alike.
- Real: high for the threshold, medium-high for the size (my re-implementation was not checked against Warp's output). Matters: medium, not measured.
- Test: replace each foot hull with a box, or four small spheres at the sole corners (`plane_box` has no 1 mm rule), then the same initial-policy
  check as 1. Do this before any training: it separates 1 from 2.

### 3. A sliding foot is held by the static coefficient
- Isaac: T/locomanip_marl_env_cfg.py:650, static and dynamic each U(0.1, 1.25), dynamic cut to the static, 64 buckets, one draw per env and collider;
  ground 1.0, "multiply".
- Port: P/randomize.py `startup` (coefficient="static"), elliptic cone, impratio 20, robot priority. Same draws, but the static value also
  while sliding.
- Size [computed]: mean while sliding 0.48 in Isaac, 0.67 here; below 0.3 for 32 % of feet in Isaac, 17 % here.
- Stiction question: lifting is as easy (contacts only push; no adhesion). Dragging or shuffling is harder. An untrained policy that
  shuffles gets velocity reward in Isaac sooner; the speed ratios above fit that, but do not prove it.
- Take-off: maybe. Real: high (known). Matters: low-medium. With the dynamic value the TRAINED policy fell to cos 0.67 (against 0.87), but that
  was also with the pyramidal cone; it says nothing about discovery.
- Test: 30k steps with friction="dynamic", cone elliptic, impratio 20 (a combination the notes do not report).

### 4. No joint velocity clamp
- Isaac: I/assets/h1_2.py `_pd` velocity_limit_sim: hips 23, knees 14, ankles 9, shoulder pitch/roll 9 rad/s, enforced by PhysX. Port: none (P/model.py).
- Size: not measured. golem_velocity is no higher in the port at 420-2000 steps (-0.0003 to -0.0004 against -0.0005), so high speeds are not more common.
  It could add to the early ankle gap during falls, not to the 14-32k gap while standing.
- Take-off: unlikely. Real: high. Matters: low. Test: histogram of |ankle dq| in the port; if under 0.1 % exceeds 9 rad/s, drop it.

### 5. Foot and pair forces include friction
- Isaac: net_forces_w and force_matrix_w are NORMAL forces only (isaaclab/sensors/contact_sensor/contact_sensor_data.py:75-108).
  Port: P/contacts.py `__call__` sums normal and tangential.
- Affects only `feet_contact_forces` (a norm, above 1400 N in the warm start; rate about 0.004 /s) and self-collision's 0.1 N threshold. The other foot terms use z,
  which is the same on a flat floor. Take-off: no. Real: high. Not in DIFFERENCES.md.

### 6. Small ones, take-off: no
- Grippers: 0.90 kg in the USD (18 bodies of 0.05), 1.01 kg in the MJCF; hinges locked. Total 67.92 kg (with 4 x 0.01) against 68.00.
- Hip-roll spring torque: the MJCF's joint force range clips it at 200 N m; Isaac's limit is 10000. Rarely reached [inferred].
- Self-contact friction: larger coefficient against the product. Pushing out of overlap: PhysX at most 1 m/s, MuJoCo no cap.
  self_collision's penalty is 2-5x higher in the port early on, but under 0.005 /s.
- Joint Coulomb friction is a soft constraint in MuJoCo: creep below about 0.02 rad/s at the ankles [computed]. PhysX holds statically.

## The coordinator's lead (gaps from step 100 on)
- Confirmed in the logs: ankle speed 2.1-2.3x; near_goal_torso 3.5-5x lower and arms dof_acc 2.2-2.4x lower in the port; contact 0.61 / 0.65-0.69.
- **Ankles, contact:** items 1 and 2 are the passive candidates.
- **Not joint friction, armature or limits:** values, units (N m, N m s/rad), scale U(0.5, 1.5) and per-env draws agree for all 27 joints. A weaker
  joint friction in one simulator would push ankles and arms the SAME way; the logs go opposite ways. [inferred]
- **Collider height:** the sole is at -0.045 m in the foot frame, from the same USD mesh (hull within 1.2 mm). PhysX's cooked hull was not seen.
- **Torso and arms:** no passive cause found. near_goal_* terms are gated on being near the goal, so they may differ through the gate.
  arms dof_acc is not gated and the arm policy is frozen then (std 0.1), so it points at arm targets, actuators or how acceleration is
  computed: outside this report, worth passing on.

## Compared and the same
- Mass, COM and inertia of the pelvis, legs, torso and arms (USD against the compiled model). Armatures. Joint stops (measured ones on both sides).
- Joint Coulomb and viscous friction. Gravity; linear/angular damping 0; restitution 0; no joint stiffness.
- Torso mass +U(-2, 4) kg, arm mass x U(0.8, 1.35), payload (half none, else U(0, 1) kg) with COM and inertia: once at startup, per env, same order.
- 26 colliders on the same links; only parent-child pairs left out. Friction drawn per foot, so left and right differ, in both.
- Ground: Isaac's row 0 comes out exactly flat (its bumps round to 0). Pelvis contact for falls excludes self-contact in both.
- Wrist rolls: implicit drive in both, gains not randomized.
- Contact buffers do not overflow: about 6 contacts per env on average of 32, at most 113 rows of 400.

## Not checked
- PhysX's real contact offset, contact points, cooked hulls, and joint friction inside TGS: closed code or needs a run. The USD authors no offsets.
- Whether Warp returns exactly the contacts I computed in item 2.
- Whether any of 1-3 changes learning: only training runs can tell.

## Notes on earlier checks
- The open-loop replay used the trained gait on the nominal plant, and pooled all leg joints: it would not show an ankle-only error while standing under noise.
- compare_contacts.py compares self-contacts only. gpu_contacts.py compares Warp with C MuJoCo, not PhysX. Neither tests the sole on the floor against PhysX.

Reproduce: scratchpad plane.py (item 2), cmp.py and cmp2.py (logs), usd.py and m.py (model numbers).
