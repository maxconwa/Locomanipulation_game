# Actuators and actions: one step from the sampled action to the solver

Isaac = commit 8620115; port = 83310b9 (worktree clean). Short paths: ISAAC `tasks/locomanip_marl/`, PORT `locomanipulation_mjx/`.
Method: code reading; a config diff; compiling the MuJoCo model (no stepping); reading both runs' TensorBoard files. No simulation was run.

**Verdict: one wiring bug (1), present in every env of the failed run, plus four small plant differences. None is a convincing
explanation for walking not taking off. The rest of the action path matches.**

## Differences, ranked

### 1. Rigid hip rolls are observed one policy step (10 ms) late. A wiring bug.
- ISAAC `hip_roll_drive.py` `SeriesElasticActuator.reported()`: a rigid env returns the live link state (after the physics step).
  Used by `mdp/observations.py` (`joint_vel_rel_reported`; the position term reads the same encoder state) and by
  `locomanip_marl_env.py:_sample_imu`.
- PORT `actuation.py:101` stores `pos = where(rigid, q, th)`, `vel = where(rigid, dq, thd)`, with q, dq from BEFORE the step.
  `env.py:_reported` (323-325) writes that over the fresh `d.qpos/d.qvel`, with no rigid case. `_observe` and `_sample` both use it.
- Who: rigid probability is 1 through the warm start (`env.py:164`). The port never left it, so all envs, all run. After the
  warm start, 20 % of envs.
- What is late: only both hip rolls' measured position and velocity in the actors' observations (velocity also through its
  20 Hz low-pass). NOT affected: the PD torque, the rewards, the critic (true joints), the non-rigid rotors (they are advanced to
  the step's end on both sides), the first observation after a reset.
- Size (computed): rms of dq x 10 ms = 0.0034-0.0042 rad for the hip rolls, from 100 Hz-trained policies walking in the
  MuJoCo evals (logs/notes/2026-12-21_rate_runs, agents 57600 and 124800). The position noise is uniform +-0.003 rad (rms 0.0017), the
  encoder offset up to 0.02 rad.
- Could it stop take-off: maybe, unlikely alone. Mechanism: 10 ms extra lag on the lateral-balance joints, while Isaac's warm
  start has no action delay. Against: Isaac's policy still gets cos 0.87-0.88 in the port with the drive off, i.e. with all envs
  carrying this bug. That policy trained with 1-3 steps of action delay, so it says little about learning from scratch.
- Confidence: real 99 % (read in code); matters for take-off about 5-10 %.
- Why the tests miss it: `tests/test_actuation.py` compares with `_integrate_rotors`, whose rigid output is also the pre-step
  state. Isaac never reads that output for rigid envs; `reported()` is not tested.
- Cheapest check: after one `_step` with rigid envs, compare `_reported(d, e["rotor"])` with `d.qpos/d.qvel` at the hip rolls.
  Fix: use the rotor only where `~rigid`. Whether it matters needs a training run to about 30k.

### 2. No joint velocity limits in the port. Not in DIFFERENCES.md.
- ISAAC `assets/h1_2.py` `_pd(velocity_limit_sim=...)`, written to PhysX by Isaac Lab `articulation.py:1773` -> `:803`: hips and torso 23,
  knees 14, ankles 9, shoulder pitch and roll 9, shoulder yaw and elbow 20, wrists 31.4 rad/s. PhysX's use of them is per Isaac Lab's docstring.
- PORT `actuation.nominal` reads no velocity limit; `model.training_spec` has none.
- Size (computed, same MuJoCo eval walks, which have no clamp): ankle pitch over 9 rad/s in 0.011 % of steps (one ankle, one
  policy), no other joint over 9. These are not exploring policies; the rate under sigma 0.6 noise is not measured. Leg e-stop starts per
  step are alike: 0.00044 port vs 0.00041 Isaac at 25k, so no extra penalty is visible.
- Could it stop take-off: unlikely; it bites only in fast slaps and falls. Real 95 %; matters about 3 %.
- Test: log the share of |dq| over the limit, per joint, in the port at 10-25k.

### 3. The pelvis carries a phantom armature of 0.1 on all six free-joint dofs. Not in DIFFERENCES.md.
- PORT: the free joint inherits the MJCF class default (`h1_2_magpie.xml:16`, armature 0.1); `model.training_spec` resets armature on hinges
  only. Compiled `dof_armature[:6]` = 0.1. ISAAC has none.
- The default's damping 10 is also on the base in the compiled model, but `randomize.startup` replaces `dof_damping` and
  `dof_frictionloss` with arrays that are 0 there, and so does not reach training. (`replay_isaac.py` does not reset it: it sets
  `dof_damping[6+i]` only, so that replay ran with 10 N s/m and 10 N m s/rad on the pelvis. See "Flaw in a check".)
- Size (computed at the stance): +0.1 kg on 68 kg; about 1 % of roll and pitch inertia; yaw 0.1 of 1.99 kg m^2 with the joints
  locked (5 %), about 0.1 of 0.38 with the joints free.
- Could it stop take-off: no, too small. Real 99 %; matters 2 %. Fix: set the free joint's armature and damping to 0.

### 4. The hip rolls' spring torque is clamped at 200 N m.
- ISAAC widens the sim's clamp to 1e4 N m for this group (`SPRING_EFFORT_LIMIT_SIM`). PORT: the MJCF's `actuatorfrcrange` +-200 stays active
  (compiled `jnt_actfrclimited` True).
- Applies only to non-rigid envs, which the failed run never had. In rigid envs it can cut only a motor drawn stronger than nominal
  (up to 230 N m). Cannot explain the failure. Real 99 %; matters for take-off 0-1 %; may matter after the warm start.
- The other joints also clamp at nominal here. Isaac sets PhysX's effort limit to nominal too; whether PhysX applies it to
  explicit torques I did not verify.

### 5. The wrist rolls' implicit drive.
- PhysX's drive is implicit in stiffness and damping; MuJoCo's implicitfast only in damping. kp dt^2 = 0.002 against an effective inertia
  of about 0.0065 kg m^2. Wrist rolls only; not measured. Take-off: no.

Known already, not re-examined: PhysX's TGS iterations against one MuJoCo step (DIFFERENCES.md, `inner`).

## Flaw in a check already made
`scripts/replay_isaac.py` left the pelvis damping at 10 on all six dofs (item 3). By reading: at 1 m/s that is a 10 N drag, about 0.15 m/s^2
on 68 kg, or about 0.07 m/s and 2 cm over 0.5 s if nothing opposed it. The feet and the PD do oppose it, and the measured pelvis gap was
only 0.88 cm. So the replay's "pelvis position" and "tilt" gaps include an error the training env does not have; true agreement may be better.

## Compared and found the same
- Config: every action, actuator, event, delay, drive and ramp value in the baseline's params/env.yaml equals data/paper_v0_100hz.json
  (only paths, seed, log_dir, viewer differ). At 100 Hz: decimation 1, delay (1, 3), warm-start delay (0, 0).
- The sample (not the mean) is sent and stored, unclipped, with its log-prob; the env clips at +-10. The mean goes only to the legs'
  smoothness terms, clipped. `action_beyond_clip` sees the unclipped action on both sides.
- Leg targets: default + scale x action, position bounds, then torque bounds from the link state with nominal gains and limits. No target low-pass.
  The policy observes the bounded, undelayed target.
- Delay: history pushed before use; `ceil((d - k) / decimation)` back; drawn only at a reset from the ramped range; filled after a reset with the
  measured pose, or the default pose at pre-pose starts. Encoder offset subtracted after the delay.
- PD torque: from the pre-step state, once per physics step, clipped at the drawn limit; gain and strength draws per env and joint
  at resets; wrist rolls keep nominal gains.
- Hip-roll drive: 50 rotor steps per 10 ms, J, k, c drawn once per env, rigid flag redrawn at resets, rotors placed on the links at a reset.
- Arms: residual, trajectory, gravity offset, integral, latch, bounds, resets. In the warm start the ramp is 0 on both sides: the base controller tracks
  the goals, the residual is integrated and observed but not applied, and the torso's integral is held at 0.
- Order: targets, delay, rope and push forces, torque, physics, counters, terminations, gate, rewards, resets, pushes, commands,
  observations. The ramps are read before the step for actions and after it for rewards, as in Isaac.
- E-stop: post-step state against the delayed, offset target; torque not judged on the first check after a reset.
- Joint order: the port indexes by name throughout. The compiled model's joint order equals its actuator order (checked, 27 of 27); armatures, kp, kd, limits match.
- Joint friction: Coulomb and viscous scaled apart per env, drawn once; hip-roll viscous 0.

## Could not check
- PhysX internals: its velocity clamp, its clamp on explicit torques, its joint-friction model against MuJoCo's soft `frictionloss`.
- Joint speeds of an exploring policy at 10-25k steps on either side.
- The arm goals' own logic (seed, waiting) beyond how the arm action reads it.
