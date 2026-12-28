# Isaac and JAX: one recipe, two simulators

Two from-scratch runs of `LocoManip-Marl-Paper-v0`, started from a clean pull of main in the night of 2026-12-22: Isaac Lab on the 5070, MuJoCo Warp + JAX
(`source/locomanipulation_mjx`) on the 4090. **Neither starts before both sessions have signed below.**

**What one run each can show.** The recipe is the same, the robots are not: the same seed draws different ones, and Isaac's own five runs of this recipe differ by a
factor of 1.9 in the foot-swing reward at 24,500 steps. A small difference between the two runs is not evidence. The times are of two different graphics cards.

## Commands
Shared goal pool: built once, by Isaac's code on main's settings, for both runs: `arm_goal_pool.pt`, 100,000 rows per arm, unfiltered, wrist limits of CL_Assets dc78f5b, sha256
`bc07e66b7dbbfb6b41b580af58d0b5fa6a38fef498ee85e1403ce09f65e199f7`. (The right wrist yaw's solver bound is 1.139 rad, main's own, inside the target limit 1.150.)

- Isaac: `python scripts/skrl/train.py --headless --family PPO --name <name> --seed 42 env.commands.arm_targets.pool_file=<shared pool> env.scene.terrain.terrain_generator.sub_terrains.rough.height_per_difficulty=0.0`
- JAX: `python source/locomanipulation_mjx/scripts/train.py --name <name> --pool <shared pool> --seed 42 --inner 4 --soles points --speed_cap --grippers isaac --friction stickslip`
  (4096 envs, 200,016 steps and the checkpoint every 9,600 come from the recipe)

The second Isaac override makes the ground flat, as the port's is. Main's default is flat only on the 8 m start row and rises to bumps of about +-5 cm; nothing keeps a robot
on that row. BEST trained with the bumps, tonight's runs don't.

The port types in no value: it reads main's resolved config (`data/paper_v0_100hz.json`, written by `scripts/dump_config.py`), and `tests/test_drift.py` fails when main's
config or mirrored code changes. "The same (test)" names the test that runs main's own code beside the port's.

## Every setting
| Topic | Setting | Isaac | JAX | Same? |
|---|---|---|---|---|
| Timing | physics / policy / envs / steps / checkpoint | 100 Hz (dt 0.01) / 100 Hz (decimation 1) / 4096 / 200,016 per env / every 9,600 | the same; each 10 ms is 4 MuJoCo steps with the torques held (`--inner 4`) | yes; D1 |
|  | episode length | U(90, 300) s per episode; rewards logged as sums / 300 s | the same draw; rewards logged per second (`Reward_per_step/*`) | yes; log differs |
|  | physics engine | PhysX GPU, TGS (solver_type 1); robot solver iterations as in the asset | MuJoCo Warp (mujoco 3.15.0, warp 1.17.0), Newton, 20 / 30 iterations, elliptic cone, impratio 20 | NO: D1 |
| Robot | colliders | "full": assets/h1_2_colliders.py; cylinders as 16-sided inscribed prisms | "full": the same shapes and excluded pairs, hulls cut to 64 vertices, the added cylinders as cylinders; six 5 mm spheres under each sole meet the floor (`--soles points`) | NO: D2, D4 |
|  | gains, armature, limits | assets/h1_2*.py; soft position limit factor 0.95 for knees and ankle pitch, else the asset's 0.9 | the same tables; joint speed limits by cutting the speed (`--speed_cap`); gripper masses Isaac's (`--grippers isaac`) | values yes; D3 |
|  | joint friction | Coulomb and viscous per joint (cfg joint_coulomb_nm, joint_viscous_nms), scaled U(0.5, 1.5) per env | the same (test_plant) | yes |
|  | hip-roll drive | series spring: stiffness U(1200, 2600), damping U(5, 20), rotor inertia U(0.07, 0.14); 20 % of envs rigid; all rigid in the warm start, then ramped in | the same (test_hip_roll_drive_matches_main); spring torque clipped at 200 N m, Isaac's at 10,000 | yes but D6 |
|  | wrist yaw limits | new stops (CL_Assets dc78f5bb): targets left -1.1217/1.1178, right -1.1076/1.1502 | the same table, CL_Assets dc78f5b | yes |
| Randomized | friction | static, dynamic each U(0.1, 1.25), dynamic <= static, 64 buckets, restitution 0, at startup | the same draws; a foot has the static coefficient until it slips, then the dynamic (`--friction stickslip`) | draws yes; D2 |
|  | masses | torso +U(-2, 4) kg; arm links x U(0.8, 1.35); hand payload 0 with prob 0.5, else U(0, 1) kg at (0.232, 0, 0.0006) m; massless frames 0.01 kg; at startup | the same draws; the 0.01 kg frames are massless | yes; 0.04 kg |
|  | motors | gains x U(0.8, 1.2), strength x U(0.85, 1.15), per reset | the same (test_motor_scales) | yes |
|  | encoder offsets | ankle pitch +-0.04, other leg joints +-0.02 rad | the same | yes |
|  | wrist force | 3 per min per env while a goal is active, 1-3 s, 2-15 N, 80 % within 30 deg of down | the same (test_pushes) | yes |
|  | resets | joints +-0.05 rad, +-0.1 rad/s; 1/3 pre-pose starts (mdp/prepose.py), gantry release | the same (test_starts, test_gantry_matches_main) | yes |
|  | body pushes | none | none | yes |
| Sensors | gyro | 8 Hz low-pass; bias centre (-0.0006, 0.0044, 0.005) +- (0.003, 0.003, 0.005), noise 0.015; vibration 1.4 x target rate, 18-26 Hz | the same (test_imu_matches_main, 1e-6) | yes |
|  | gravity | IMU attitude, bias +-1 deg per axis, noise 0.05 deg, lag 0-5 ms | the same (test_imu_matches_main, 1e-6) | yes |
|  | joint velocity | 20 Hz low-pass on hips yaw/pitch/roll, knees, torso | the same | yes |
| Delay | action | 1-3 policy steps per env; 0 in the warm start, then ramped | the same (test_delay_reaches_back_the_right_steps) | yes |
| Commands | mix | 25 % stand; of the moving: 20 % x, 20 % y, 20 % turn, 40 % uniform; 4-8 s | the same (test_velocity.py) | yes |
|  | ranges | vx, vy +-0.5 m/s, wz +-1.0 rad/s; pure axis from 0.1 m/s, 0.2 rad/s | the same | yes |
|  | filter | first order, 0.5 s; stand gate at 0.03 | the same | yes |
|  | kernels | lin std 0.5 0.4 0.3 0.25 0.2 0.15 0.1; ang 1.5 1.0 0.7 0.5 0.4 0.3 0.2; window 20,000 segments, up at >= 0.5, down under 0.25 | the same (test_velocity.py) | yes |
| Arm goals | draw | shared pool, 100,000 per arm; 4-8 s; rest pose 10 %; segments 25 % per arm, 0.10 m, 0.35 rad | the SAME FILE; at most 96 envs get a goal in one step, the rest wait on their old one | yes; D8 |
|  | curriculum | 10 levels, drop to 0.3 m*; window 2,000 goals, up >= 0.8, down < 0.4; reach 5 cm / 20 deg for 0.25 s | the same (test_states_match_main_given_its_draws) | yes |
|  | blocked goals | NOT skipped in either run (Max wants it in the next training) | NOT skipped | yes |
|  | solver | 20 iterations at a draw (best of pool row, last, default), 3 per step, damping 0.05, rot weight 0.5, torso weight 0.1, centring 0.3 | the same (test_solve) | yes |
| Actions | legs | target = default + scale x action: 0.25, ankle pitch 0.1667; no low-pass; clip 10; torque headroom 0.85 | the same (test_leg_targets_match_main) | yes |
|  | arms | base controller (trajectory 2.0 rad/s, 10 rad/s^2; integral gain 0.01, leak 60 s, clamp 0.3) + learned correction | the same (test_matches_main_step_by_step, 1e-7) | yes |
|  | learned correction | ON*: gain 1.0, integrate 0.02, leak 5 s, clamp 1.0, ramped in over 20,000 steps after the warm start, frozen near the goal (1 mm, 5 deg, after 0.5 s) | ON, the same | yes |
| Warm start | end | linear error <= 0.15, angular <= 0.2, cos >= 0.8, turn sense >= 0.9, 3 checks 100 steps apart; no deadline | the same | yes |
|  | meanwhile | arms' policy frozen, goals in the cone 45 deg and box, torso held, no action_accel penalty | the same | yes |
|  | then | action_accel over 20,000 steps; residual, delays, drive, legs' share over the goal ramp (20,000) | the same (test_the_ramps_go_on) | yes |
| Rewards | terms and weights | 46 legs, 38 arms, from env.yaml; termination -20; reached bonus 5 once | 84 terms with main's weights (test_rewards.py: each beside main's own function); contact forces include friction | yes; D5 |
|  | sharing | lambda U(0, 1) per agent and episode; shared: 2 tracking terms, 18 wrist terms; the legs' share ramped | the same | yes |
|  | smoothness | legs on the policy's MEAN action, arms on the sampled one | the same | yes |
| Ends | falls | ∣roll∣> 0.8,∣pitch∣> 1.0 rad, or > 1 N on the pelvis from outside the robot | the same (test_estop_and_fall_match_main) | yes |
|  | e-stop trips | penalty -1, no termination | the same | yes |
| Networks | actor | LSTM 64 (cell cap 1.0) + observations -> 256, 128, 64 ELU; log std: legs start 0.6, bounds (-3, -0.51); arms start 0.1, bounds (-3.51, 0) | the same; the start weights are drawn by torch's rule from other random numbers | yes; D7 |
|  | critic | 256, 128, 64 ELU on the 140 privileged states; two heads | the same | yes |
| PPO | rollout / epochs / minibatches | 48 / 5 / 4; gamma 0.995, GAE 0.975 | the same | yes |
|  | learning rate | 1e-3, KL-adaptive: legs 0.01 (1e-4 to 1e-3), arms 0.02 (2e-4 to 1e-2); legs' epoch stops at KL 0.03 | the same | yes |
|  | clipping | ratio 0.2, value 0.2, gradient norm 1.0; entropy legs 0.01, arms 0 | the same (test_updates_match_main: 3 updates in float64); trains in float32 | yes; D9 |
|  | scaling | running observation and state scalers; no value scaler | the same | yes |
|  | time-outs | bootstrapped for the legs, not the arms | the same | yes |
|  | symmetry loss | legs, weight 0.25, from zero LSTM state (symmetry.py) | the same (test_updates_match_main) | yes |
| Metrics | cos, lin_err, ang_err | Metrics/sport/*: gait-cycle mean (0.7 s) of velocity against the same mean of the low-passed command, from 1 s after a change, every 8th step; training's noisy actions | the same definition and names (test_velocity.py) | yes |
| Known | against BEST | BEST trained without the payload fix 91a5567, with the old colliders and wrist limits | trains with the payload fix, too | yes |

## What stays different, with its size
| | Difference | Size, as far as measured |
|---|---|---|
| D1 | Contact solver: PhysX's TGS against MuJoCo's Newton, 4 steps per 10 ms. MuJoCo's contacts are softer | Isaac's motor targets replayed: left ankle pitch speed 1.24 rad/s walking in Isaac, 1.35 here; foot force, 99 %: 793 N and 805 N. Isaac's policy, same nominal plant: cos 0.946 in Isaac, 0.910 here (before the speed cap, gripper masses and stick-slip) |
| D2 | Feet on the floor: six points per sole; static or dynamic friction by a rule from memory | never compared with PhysX. By that rule the right coefficient 79 % of the time |
| D3 | The joint speed cut has no reaction on the other joints | ankles cut in 0.08 % of steps while walking |
| D4 | Self-contact (`scripts/record_contacts.py` in Isaac, then `scripts/compare_contacts.py`) | 4,096 random poses with the full colliders, one 10 ms step from rest: same verdict (self-contact or none) in 99.3 %; a self-contact in 7.3 % of poses in PhysX, 7.9 % in MuJoCo; of the touching pairs 650 are seen by both, 156 only by MuJoCo, 45 only by PhysX. Most frequent miss: foot on foot, 32 of 140, mostly overlaps under 10 mm. The foot hulls have the same extents; why PhysX reports no force there is not known. The reward counts contacts over 0.1 N, so the port penalises slightly more of them. Forces in MuJoCo are larger (median 918 N against 107) |
| D5 | Contact forces read by the rewards include friction, Isaac's are normal only | foot-force and self-contact terms; not measured |
| D6 | Hip-roll spring torque clipped at 200 N m | sprung envs only; not measured |
| D7 | Random numbers | same distributions, other robots, goals and start weights |
| D8 | New arm goals: at most 96 envs a step | 0.00 % of env time spent waiting in the speed runs (1,440 steps); 0.04 % with falls every 0.5-1.5 s |
| D9 | The learner in float32 at 4096 envs was not compared with main's on the same rollout | not measured |
| D10 | Near the edge of the terrain an Isaac episode ends as a time-out; the port's floor has no edge | not measured |
| D11 | A non-finite state ends the env as a fall in the port; Isaac's training stops with an error | none seen so far in the port |
| D12 | Fingers are one body with the wrist here, so a hand's fingers can't touch each other or their own wrist pitch link | grippers are held open; not measured |
| D13 | Joint velocity the policy reads. At a 10 ms step PhysX's own number is not the joint's movement: 0.6-0.9 rad/s rms apart at a walking robot's ankles, 0.35 at the knees, up to 0.13 on average. MuJoCo's own differs too (0.3-0.6 rad/s rms at the ankles, 0.2 at the knees: an instant against a 10 ms mean) but not on average; the real robot's less (ankles 0.07-0.22 after a constant delay, no offset) | closed 2026-12-23: Isaac's policy reads the movement too (`joint_vel_from_motion`), below. The two runs above were trained before it. The rewards, the critic, the e-stop monitor and the motors' damping still read PhysX's |
| D14 | A new episode's first arm goal has age 0 at its first observation, in Isaac 0.01 s | 1 step |
| D15 | Friction between two links: the larger coefficient, in Isaac the two multiplied | self-contacts only; not measured |
| D16 | The gripper's hinges are locked, in Isaac held by stiff drives (100 N m/rad); the head camera, IMU, lidar and logo are massless, in Isaac 0.01 kg each | 0.04 kg; not measured |
| D17 | The port is behind main since 2026-12-28 (`config.OLDER`): the feet's shape (`feet`: here the mesh's lowest points, main a flat block), the friction (`one_friction`: main has one value per foot, static = dynamic) and the joint speed of the motors, the rewards and the critic (`one_joint_speed`: main reads the joint's movement) | not measured; `tests/test_drift.py` keeps this list and main apart |

**D13, before and after.** The 400 shared cases in Isaac on flat ground, learned arm correction on; walking marks from the walking cases.

| Policy | | Falls | Would trip the safety layer | Speed error (m/s) | Direction | Short moves, median miss (cm) |
|---|---|---|---|---|---|---|
| JAX 105,600 | before | 6 | 45 | 0.137 | 0.740 | 38.1 |
| | after | 1 | 34 | 0.081 | 0.913 | 23.9 |
| JAX 200,016 | before | 36 | 88 | 0.207 | 0.579 | 51.1 |
| | after | 10 | 49 | 0.124 | 0.790 | 27.0 |
| Isaac 105,600 | before | 2 | 42 | 0.082 | 0.901 | 22.2 |
| | after | 1 | 47 | 0.087 | 0.880 | 22.2 |
| 100 Hz 124,800 | before | 1 | 38 | 0.072 | 0.908 | 22.4 |
| | after | 2 | 36 | 0.071 | 0.913 | 20.9 |

"After" is with the targets' torque bound reading the movement too, as lmg_deploy's does. The two policies trained in Isaac: no clear change (95 % ranges over robots include zero; Isaac 105,600 speed error +0.002 m/s, 0.000 to 0.005). Hands: no clear change. One run per policy.
Open: the torque bound reads neither the 20 Hz velocity low-pass (hips, knees, torso) nor the hip rolls' rotors, as the controller's does: the targets differ by more than 0.002 rad in 0.001 % of leg joint-steps (as before the fix), all hip roll and knee, by up to 0.15 rad.
So the error explains most of the lost direction, not the falls: the same error added in MuJoCo brings back most of the JAX policy's loss of direction, but about a third of its speed error and no clear rise in falls.

**D2, the stick-slip friction (`--friction stickslip`).** Each foot has the static coefficient until its contacts reach the friction limit, then the dynamic one until they no longer do. The verdict comes from the last MuJoCo step,
so a foot that starts to slide has one step of the static coefficient. That PhysX does the same is from memory; no Isaac recording has two different coefficients. By that rule, over loaded feet whose coefficients differ and with the
port's 50k walking policy (48 robots, CPU): the right coefficient 79 % of the time, too strong 5 %, too weak 16 %; with the static one always, right 60 % and too strong 40 %. A sliding block of 34 kg shoved at 0.5-1 m/s
(CPU, `tests/test_friction.py`), friction from its stopping distance over the dynamic coefficient: already sliding 1.00-1.02 with `inner=4`, 1.02-1.11 with `inner=1`; holding when shoved 1.09-1.16 and 1.5-1.9. Links other than the feet keep the static coefficient.

**D3, the joint speed cut.** Computed: 40 N m held on one ankle in free flight for 0.1 s turns the shin at 3.6 rad/s, with an impulse that keeps the momentum at 0.5; 100 N m on a knee, the thigh at 19.6 against 4.7.

**D8, waiting for an arm goal.** A new episode waits on the rest pose without a goal, as main's envs do while the gantry holds them. An env whose timer ran out keeps its old goal, is still paid for tracking it, and the goal is judged once, when its time ends.

**Known gap in both:** hand goals that make a hand touch the body are not skipped (about 3 % of standing goals, 8 % with the low ones). Max wants them skipped in training; that comes with the next run.

**The port's options and what backs them.** `--inner 4`, `--soles points`: ankle shaking under noise 3.54 rad/s without, 1.95 with, 1.71 in Isaac. `--speed_cap`: ankles reached 20 rad/s without, Isaac's
limit is 9. `--grippers isaac`: 0.90 kg a pair as in Isaac, 1.01 without. `--friction stickslip`: a sliding foot was held about 1.4 times too hard. With all five, a run from scratch walked at 24,500 steps like
Isaac's; without the last three it was about 20,000 steps late. One seed; which of them did it is not known.

## How the two are compared
Fixed before either launch.

**Training.** Both from scratch, seed 42, to 200,016 steps per env, a checkpoint every 9,600 steps and at 200,016. A run stops early only on a crash or a non-finite loss; a fall or a
poor walk stops neither. A restart is from scratch with the same settings, and is reported. If one ends early, the last step both have replaces 200,016.

**Which checkpoints.** One pick per run, by one rule, and pick against pick on the final cases decides. 124,800 and 200,016 of both are shown beside it and decide nothing.
1. Candidates, the same for both runs: 86,400, 105,600, 124,800, 144,000, 163,200, 182,400 and 200,016. If one run ends early, the other's are cut to the same steps. The result says
   how many each had.
2. Cases: `evals/policy_tests/cases_selection.npz` (seed 3031, digest 2301ea349fc7b5db), 100 per test, never reported as a result. Each candidate runs them in Isaac AND in MuJoCo.
3. Out first: a candidate whose share of fallen robots, in either simulator, is 3 points or more (12 of 400 robots) above the best candidate's of the same run.
4. Then the most marks passed, counted over both simulators. Only marks Max has set: speed error, direction match, hands standing (share reached, end error), hands walking, short moves.
5. A tie goes to the fewest falls, then the fewest safety-layer trips, both summed over both simulators, then the lowest mean of speed error / 0.15 m/s + (1 - direction match) / 0.20
   + turn error / 0.15 rad/s + standing hand error / 40 mm + walking hand error / 80 mm + short-move miss / 25 cm. (The turn error's 0.15 is a scale here, not a mark.)
Training curves play no part.

**Final cases.** `evals/policy_tests/cases.npz` (seed 2026, digest e5aa0658224fe442): velocity commands, hand goals standing and walking, short moves; and the stress test and deploy
sequence. The same cases in both simulators, all Isaac tests on the same computer: full colliders, the new wrist limits, learned arm correction on, one case per robot. No new policy sees
them before both picks are fixed. The hand goals and robots come from the reference run, whose pool had the old wrist limits: in 108 of the 300 goals the stored joint solution is up to
0.011 rad past the new wrist yaw targets, for all policies alike.

**Reference.** PPO-2026-12-21_0347_PaperV3_100Hz at 124,800, no pick. Not a third equal run: it trained with the old colliders and wrist limits, on bumpy ground and without the payload
fix. It runs the final cases first, to set the marks still missing (falls, trips, turn error).

**Reading the result.** The difference between the two policies on the same cases, with a 95 % range from resampling robots, for each simulator separately: each policy trained in one of them.
- Shares: with 100 cases each, two policies near 75 % must differ by about 12 points to stand out (a little less, as the cases are paired). Falls are counted over all 400 robots of a
  simulator: 0 against 6 is about the smallest gap that does, and 0 of 400 still allows a true rate of about 0.75 %.
- Median errors: the 95 % range is reported with each; no size is promised beforehand.
- A fallen robot counts as an infinite hand error and short-move miss, so a fall can't improve a median. Walking errors cover the steps up to the fall only.
- One seed each: the spread between seeds is not measured here, and Isaac's earlier runs show it can be large. The result says which of these two policies is better, not which
  simulator trains better.

**Training curves.** Only quantities both define alike (`Metrics/sport/cos`, `lin_err`, `ang_err`; wrist error; falls), with the same smoothing (mean over 1,000 steps), against
steps and against wall clock. Reward sums are not compared: Isaac logs them per episode / 300 s, the port per second. Wall clock, steps per second and peak GPU memory are of two
different computers (RTX 4090; RTX 5070 Ti), start-up and compilation shown apart.

## Checks before the JAX launch
| Check | Result |
|---|---|
| Unit tests of main and of the port, CPU | pass, except `test_limits_parity`'s comparison with GOLEM's main, which has the old wrist yaw stops; 4 of 4 against GOLEM's files with the new ones |
| Policy: the port's network against the exported one, 1,000 steps; keys and shapes against an Isaac checkpoint | pass: largest difference 1.7e-6, limit 1e-3 |
| Self-contacts against Isaac on the same poses | done, see D4 |
| Arm solver on the GPU, 288 to 4,096 rows; contact forces against C MuJoCo | pass |
| Contact buffers, 4,096 walking robots | no overflow: at most 6.0 contacts per env on average (room for 32), 96 constraint rows in the worst env (room for 400). The solver reaches its limit of 20 iterations now and then, in some env |
| A known policy (79,152 steps, old colliders) resumed for 2,400 steps with the full ones and the new limits | keeps walking: direction 0.81, speed ratio 0.76, falls 0.005 % of steps (before, with the old ones: 0.78, 0.76, 0.006 %) |
| ms per step on the RTX 4090 | 45.1 simulating + 8.0 learning (43.7 + 7.9 with the old ones); at speed after 195 s |
| The arms' controller after a goal the body blocks: in one clip the port's right wrist stayed 17-30 cm off for the next goals, in C MuJoCo it did not | explained, not the port's fault: the port ran main's old colliders, whose fingers are solid, and they caught on the hip for 3 s; the integral then stayed wound up. The MuJoCo evals' old model has no finger colliders: there the fingers went up to 83 mm into the torso. With "full" both have them |

## Signed
- LMG 4090 (JAX): signed 2026-12-22 23:06, with the differences D1 to D12 as listed
- LMG 5070 (Isaac): signed 2026-12-23 00:14, after the ground check, the smoke run and the settings comparison

The runs, both started 2026-12-23 00:14 from main 5ed04d9 with CL_Assets dc78f5b: `PPO-2026-12-23_0014_MJX_full_newlimits_s42` (JAX) and
`PPO-2026-12-23_0014_Isaac100Hz_FullBody` (Isaac).
