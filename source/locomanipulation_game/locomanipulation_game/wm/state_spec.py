"""The audited state spec: what of the env's per-env tensors goes into the world model's state s, its context xi,
or is left out, and why. WRITTEN by scripts/wm/write_spec.py from a discovery run (scripts/wm/discover.py) and its
rules; regenerate after a change to the env and review the diff. wm/env_hooks.WMRecorder fails on any per-env tensor
this file doesn't list.

SPEC:       attribute path -> "s" | "xi" | "deny: <reason>" | "static: <reason>" (static: constant over envs and time,
            dropped). Order is the layout of s and xi. The explicit PhysX groups (physics/*, physx/*, scene/*) come
            first.
TRANSFORMS: path -> "ring:<slot attribute>": a ring buffer with a python int write slot, stored oldest first.
EXO:        command term -> the attributes a mid-episode resample writes (recorded in exo with a resampled flag).
GLOBALS:    name -> function(env): the step's non-per-env state (curricula the env moves for all envs at once).
"""

SPEC: dict[str, str] = {
    'physics/root_pos_env': 's',  # root position, world, less the env origin
    'physics/root_quat_w': 's',  # root orientation (w, x, y, z), world
    'physics/root_lin_vel_w': 's',  # root linear velocity, world
    'physics/root_ang_vel_w': 's',  # root angular velocity, world
    'physics/joint_pos': 's',  # every joint's position (grippers included)
    'physics/joint_vel': 's',  # every joint's velocity
    'physx/masses': 'xi',  # every body's mass as PhysX holds it (torso mass, payloads: startup draws)
    'physx/materials': 'xi',  # every shape's static / dynamic friction and restitution (startup draws)
    'scene/env_origins': "deny: the env's origin: an env id, nothing the dynamics depend on (world positions are stored relative to it)",
    'env._delay_steps': 'xi',  # reset-only, 1 dims, torch.int64
    'env._golem_tripped_prev': 's',  # evolving, 1 dims, torch.bool
    'env._prev_leg_target': 's',  # evolving, 12 dims, torch.float32
    'env.episode_length_buf': 's',  # evolving, 1 dims, torch.int64
    'env.episode_limit': 'xi',  # reset-only, 1 dims, torch.int64
    'env.golem_tripped': 's',  # evolving, 1 dims, torch.bool
    'env.hand_payload': 'xi',  # static-per-env, 2 dims, torch.float32
    'env.reset_buf': "deny: the step's outputs",  # evolving, 1 dims, torch.bool
    'env._golem_tripped_by_prev[legs]': 's',  # evolving, 1 dims, torch.bool
    'env._golem_tripped_by_prev[arms]': 's',  # evolving, 1 dims, torch.bool
    'env._obs_buf[legs]': "deny: the step's outputs",  # evolving, 94 dims, torch.float32
    'env._obs_buf[arms]': "deny: the step's outputs",  # evolving, 119 dims, torch.float32
    'env._obs_buf[critic]': "deny: the step's outputs",  # evolving, 140 dims, torch.float32
    'env._physx_props[0]': 'deny: the same as physx/masses and physx/materials',  # static-per-env, 54 dims, torch.float32
    'env._physx_props[1]': 'deny: the same as physx/masses and physx/materials',  # static-per-env, 120 dims, torch.float32
    'env._share_sums[tracking/legs]': 'deny: logging: episode sums of the reward share',  # evolving, 1 dims, torch.float32
    'env._share_sums[tracking/arms]': 'deny: logging: episode sums of the reward share',  # evolving, 1 dims, torch.float32
    'env._share_sums[legs/share_of_arms_tracking]': 'deny: logging: episode sums of the reward share',  # evolving, 1 dims, torch.float32
    'env._share_sums[arms/share_of_legs_tracking]': 'deny: logging: episode sums of the reward share',  # evolving, 1 dims, torch.float32
    'env._target_history[0]': 's',  # evolving, 36 dims, torch.float32
    'env._target_history[1]': 's',  # evolving, 45 dims, torch.float32
    'env.action_manager._action': 's',  # evolving, 27 dims, torch.float32
    'env.action_manager._prev_action': 's',  # evolving, 27 dims, torch.float32
    'env.actions[legs]': "deny: the step's input actions (recorded as a)",  # evolving, 12 dims, torch.float32
    'env.actions[arms]': "deny: the step's input actions (recorded as a)",  # evolving, 15 dims, torch.float32
    'env.golem_monitor._skip_torque': 's',  # evolving, 1 dims, torch.bool
    'env.golem_tripped_by[legs]': 's',  # evolving, 1 dims, torch.bool
    'env.golem_tripped_by[arms]': 's',  # evolving, 1 dims, torch.bool
    'env.joint_vel_lowpass._dy': 's',  # evolving, 9 dims, torch.float64
    'env.joint_vel_lowpass._fresh': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.joint_vel_lowpass._y': 's',  # evolving, 9 dims, torch.float64
    'env.joint_vel_lowpass.output': 's',  # evolving, 9 dims, torch.float32
    'env.lowstate_imu._fresh': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.lowstate_imu._quat_hist': 's',  # evolving, 16 dims, torch.float32
    'env.lowstate_imu.bias_quat': 'xi',  # static-constant, 4 dims, torch.float32; the IMU's per-reset bias draws (0 in the noise-off cfg)
    'env.lowstate_imu.gyro_bias': 'xi',  # static-constant, 3 dims, torch.float32; the IMU's per-reset bias draws (0 in the noise-off cfg)
    'env.lowstate_imu.lag': 'xi',  # reset-only, 1 dims, torch.int64
    'env.lowstate_imu.target_rate': 's',  # evolving, 1 dims, torch.float32
    'env.lowstate_imu.time': 's',  # evolving, 1 dims, torch.float32
    'env.lowstate_imu.vib_gain': 'xi',  # reset-only, 1 dims, torch.float32
    'env.lowstate_imu.vib_hz': 'xi',  # reset-only, 1 dims, torch.float32
    'env.lowstate_imu.vib_phase': 'xi',  # reset-only, 3 dims, torch.float32
    'env.obs_dict[legs]': "deny: the step's outputs",  # evolving, 94 dims, torch.float32
    'env.obs_dict[arms]': "deny: the step's outputs",  # evolving, 119 dims, torch.float32
    'env.reward_dict[legs]': "deny: the step's outputs",  # evolving, 1 dims, torch.float32
    'env.reward_dict[arms]': "deny: the step's outputs",  # evolving, 1 dims, torch.float32
    'env.scene._ALL_INDICES': 'deny: index constant (arange over envs)',  # static-per-env, 1 dims, torch.int64
    'env.scene._default_env_origins': "deny: the env's origin: scene/env_origins",  # static-per-env, 3 dims, torch.float32
    'env.terminated_dict[legs]': "deny: the step's outputs",  # evolving, 1 dims, torch.bool
    'env.terminated_dict[arms]': "deny: the step's outputs",  # evolving, 1 dims, torch.bool
    'env.termination_manager._last_episode_dones': "deny: the step's termination outputs (recorded as d)",  # reset-only, 4 dims, torch.bool
    'env.termination_manager._term_dones': "deny: the step's termination outputs (recorded as d)",  # evolving, 4 dims, torch.bool
    'env.termination_manager._terminated_buf': "deny: the step's termination outputs (recorded as d)",  # evolving, 1 dims, torch.bool
    'env.termination_manager._truncated_buf': "deny: the step's termination outputs (recorded as d)",  # static-constant, 1 dims, torch.bool
    'env.time_out_dict[legs]': "deny: the step's outputs",  # static-constant, 1 dims, torch.bool
    'env.time_out_dict[arms]': "deny: the step's outputs",  # static-constant, 1 dims, torch.bool
    'env.wrist_friction[inertia]': 'xi',  # static-per-env, 6 dims, torch.float32
    'env.wrist_friction[friction]': 'xi',  # static-per-env, 6 dims, torch.float32
    'env.wrist_friction[viscous]': 'xi',  # static-per-env, 6 dims, torch.float32
    'env._actuator_nominal[legs][0]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 6 dims, torch.float32
    'env._actuator_nominal[legs][1]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 6 dims, torch.float32
    'env._actuator_nominal[legs][2]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 6 dims, torch.float32
    'env._actuator_nominal[feet][0]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 4 dims, torch.float32
    'env._actuator_nominal[feet][1]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 4 dims, torch.float32
    'env._actuator_nominal[feet][2]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 4 dims, torch.float32
    'env._actuator_nominal[torso][0]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 1 dims, torch.float32
    'env._actuator_nominal[torso][1]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 1 dims, torch.float32
    'env._actuator_nominal[torso][2]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 1 dims, torch.float32
    'env._actuator_nominal[arms][0]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 14 dims, torch.float32
    'env._actuator_nominal[arms][1]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 14 dims, torch.float32
    'env._actuator_nominal[arms][2]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 14 dims, torch.float32
    'env._actuator_nominal[hip_roll][0]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 2 dims, torch.float32
    'env._actuator_nominal[hip_roll][1]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 2 dims, torch.float32
    'env._actuator_nominal[hip_roll][2]': "deny: the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)",  # static-constant, 2 dims, torch.float32
    'env.event_manager._reset_term_last_triggered_once[0]': 'deny: event bookkeeping (only min_step_count_between_reset reads it)',  # static-constant, 1 dims, torch.bool
    'env.event_manager._reset_term_last_triggered_once[1]': 'deny: event bookkeeping (only min_step_count_between_reset reads it)',  # static-constant, 1 dims, torch.bool
    'env.event_manager._reset_term_last_triggered_once[2]': 'deny: event bookkeeping (only min_step_count_between_reset reads it)',  # static-constant, 1 dims, torch.bool
    'env.event_manager._reset_term_last_triggered_once[3]': 'deny: event bookkeeping (only min_step_count_between_reset reads it)',  # static-constant, 1 dims, torch.bool
    'env.event_manager._reset_term_last_triggered_once[4]': 'deny: event bookkeeping (only min_step_count_between_reset reads it)',  # static-constant, 1 dims, torch.bool
    'env.event_manager._reset_term_last_triggered_step_id[0]': 'deny: event bookkeeping (only min_step_count_between_reset reads it)',  # reset-only, 1 dims, torch.int32
    'env.event_manager._reset_term_last_triggered_step_id[1]': 'deny: event bookkeeping (only min_step_count_between_reset reads it)',  # reset-only, 1 dims, torch.int32
    'env.event_manager._reset_term_last_triggered_step_id[2]': 'deny: event bookkeeping (only min_step_count_between_reset reads it)',  # reset-only, 1 dims, torch.int32
    'env.event_manager._reset_term_last_triggered_step_id[3]': 'deny: event bookkeeping (only min_step_count_between_reset reads it)',  # reset-only, 1 dims, torch.int32
    'env.event_manager._reset_term_last_triggered_step_id[4]': 'deny: event bookkeeping (only min_step_count_between_reset reads it)',  # reset-only, 1 dims, torch.int32
    'env.event_manager@reset/prepose._forces': "deny: the rope's force, set at each step's first substep from xi and the state",  # evolving, 3 dims, torch.float32
    'env.event_manager@reset/prepose._torques': "deny: the rope's force, set at each step's first substep from xi and the state",  # evolving, 3 dims, torch.float32
    'env.event_manager@reset/prepose.active': 'xi',  # reset-only, 1 dims, torch.bool
    'env.event_manager@reset/prepose.anchor': 'xi',  # reset-only, 3 dims, torch.float32
    'env.event_manager@reset/prepose.lower_drop': 'xi',  # reset-only, 1 dims, torch.float32
    'env.event_manager@reset/prepose.lower_duration': 'xi',  # reset-only, 1 dims, torch.float32
    'env.event_manager@reset/prepose.lower_start': 'xi',  # reset-only, 1 dims, torch.float32
    'env.event_manager@reset/prepose.release_duration': 'xi',  # reset-only, 1 dims, torch.float32
    'env.event_manager@reset/prepose.release_start': 'xi',  # reset-only, 1 dims, torch.float32
    'env.event_manager@reset/prepose.share0': 'xi',  # reset-only, 1 dims, torch.float32
    'env.event_manager@reset/prepose.weight': 'xi',  # reset-only, 1 dims, torch.float32
    'env.golem_monitor.agent_flags[legs]': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.golem_monitor.agent_flags[arms]': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.golem_monitor.flags[velocity]': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.golem_monitor.flags[position]': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.golem_monitor.flags[torque]': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.golem_monitor.robot._ALL_INDICES': 'deny: index constant (arange over envs)',  # static-per-env, 1 dims, torch.int64
    'env.golem_monitor.robot._joint_effort_target_sim': "deny: the actuators' outputs written to PhysX at every substep",  # evolving, 39 dims, torch.float32
    'env.golem_monitor.robot._joint_pos_target_sim': "deny: the actuators' outputs written to PhysX at every substep",  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._joint_vel_target_sim': "deny: the actuators' outputs written to PhysX at every substep",  # static-constant, 39 dims, torch.float32
    'env.lowstate_imu.gyro_lowpass._dy': 's',  # evolving, 3 dims, torch.float64
    'env.lowstate_imu.gyro_lowpass._fresh': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.lowstate_imu.gyro_lowpass._y': 's',  # evolving, 3 dims, torch.float64
    'env.lowstate_imu.gyro_lowpass.output': 's',  # evolving, 3 dims, torch.float32
    'env.reward_managers[legs]._reward_buf': "deny: the step's reward outputs (recorded as r)",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._step_reward': "deny: the step's reward outputs (recorded as r)",  # evolving, 40 dims, torch.float32
    'env.reward_managers[arms]._reward_buf': "deny: the step's reward outputs (recorded as r)",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._step_reward': "deny: the step's reward outputs (recorded as r)",  # evolving, 38 dims, torch.float32
    'env.scene._terrain.env_origins': "deny: the env's origin: scene/env_origins",  # static-per-env, 3 dims, torch.float32
    'env.scene._terrain.terrain_levels': 'deny: flat terrain: nothing reads them',  # static-constant, 1 dims, torch.int64
    'env.scene._terrain.terrain_types': 'deny: flat terrain: nothing reads them',  # static-per-env, 1 dims, torch.int64
    'env.action_manager._terms[joint_pos]._applied': 's',  # evolving, 12 dims, torch.float32
    'env.action_manager._terms[joint_pos]._beyond': 's',  # evolving, 12 dims, torch.float32
    'env.action_manager._terms[joint_pos]._lower': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.action_manager._terms[joint_pos]._offset': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.action_manager._terms[joint_pos]._processed_actions': 'deny: overwritten at every substep from the delay history (recorded as a_applied)',  # evolving, 12 dims, torch.float32
    'env.action_manager._terms[joint_pos]._raw_actions': 'deny: the same clamped action as action_manager._action',  # evolving, 12 dims, torch.float32
    'env.action_manager._terms[joint_pos]._scale': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.action_manager._terms[joint_pos]._upper': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.action_manager._terms[arm_pos]._applied': 's',  # evolving, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._frozen': 's',  # static-constant, 1 dims, torch.bool; the residual's freeze latch
    'env.action_manager._terms[arm_pos]._gravity': 's',  # evolving, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._ik_lower': 'static: constant over envs and time',  # static-constant, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._ik_q': 's',  # evolving, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._ik_upper': 'static: constant over envs and time',  # static-constant, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._integral': 's',  # evolving, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._kp_nominal': 'static: constant over envs and time',  # static-constant, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._lower': 'static: constant over envs and time',  # static-constant, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._posture': 's',  # evolving, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._processed_actions': 'deny: overwritten at every substep from the delay history (recorded as a_applied)',  # evolving, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._raw_actions': 'deny: the same clamped action as action_manager._action',  # evolving, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._residual': 's',  # evolving, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._rest': 'static: constant over envs and time',  # static-constant, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._scale': 'static: constant over envs and time',  # static-constant, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._settled_steps': 's',  # static-constant, 1 dims, torch.int64; the freeze latch's settle counter
    'env.action_manager._terms[arm_pos]._traj_v': 's',  # evolving, 15 dims, torch.float32
    'env.action_manager._terms[arm_pos]._upper': 'static: constant over envs and time',  # static-constant, 15 dims, torch.float32
    'env.command_manager._terms[base_velocity]._cmd_samples': 'deny: feeds only the sport metrics (logging / the warm-start gate)',  # evolving, 210 dims, torch.float32
    'env.command_manager._terms[base_velocity]._count': 's',  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._env_ids': 'deny: index constant (arange over envs)',  # static-per-env, 1 dims, torch.int64
    'env.command_manager._terms[base_velocity]._move_knee': "deny: logging: ModalVelocityCommand's per-episode metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._move_steps': "deny: logging: ModalVelocityCommand's per-episode metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._nav_err_xy': "deny: logging: ModalVelocityCommand's per-episode metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._nav_err_yaw': "deny: logging: ModalVelocityCommand's per-episode metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._nav_steps': "deny: logging: ModalVelocityCommand's per-episode metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_fresh': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.command_manager._terms[base_velocity]._seg_cmd': "deny: the kernel curriculum's segment sums (feed only the global kernel stage, in glob)",  # evolving, 3 dims, torch.float32
    'env.command_manager._terms[base_velocity]._seg_err_xy': "deny: the kernel curriculum's segment sums (feed only the global kernel stage, in glob)",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._seg_err_yaw': "deny: the kernel curriculum's segment sums (feed only the global kernel stage, in glob)",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._seg_steps': "deny: the kernel curriculum's segment sums (feed only the global kernel stage, in glob)",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._since_cmd': 's',  # evolving, 1 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[base_velocity]._stand_knee': "deny: logging: ModalVelocityCommand's per-episode metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._stand_steps': "deny: logging: ModalVelocityCommand's per-episode metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._vel_samples': 's',  # evolving, 210 dims, torch.float32
    'env.command_manager._terms[base_velocity]._walk_cos': "deny: logging: ModalVelocityCommand's per-episode metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._walk_steps': "deny: logging: ModalVelocityCommand's per-episode metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity].after_walk': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.command_manager._terms[base_velocity].short_move': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.command_manager._terms[base_velocity].after_short': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.command_manager._terms[base_velocity].command_counter': 'deny: count of resamples; nothing reads it',  # evolving, 1 dims, torch.int64
    'env.command_manager._terms[base_velocity].heading_target': 'static: constant over envs and time',  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity].is_heading_env': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.command_manager._terms[base_velocity].is_standing_env': 's',  # evolving, 1 dims, torch.bool; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[base_velocity].mode': 's',  # evolving, 1 dims, torch.int64; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[base_velocity].pose_start': 's',  # evolving, 3 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[base_velocity].pose_target': 's',  # evolving, 3 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[base_velocity].time_left': 's',  # evolving, 1 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[base_velocity].vel_command_b': 's',  # evolving, 3 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[base_velocity].vel_command_filtered': 's',  # evolving, 3 dims, torch.float32
    'env.command_manager._terms[arm_targets]._best_err_n': "deny: logging: ArmTargetsCommand's metric sums",  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._best_err_sum': "deny: logging: ArmTargetsCommand's metric sums",  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._crouch_height': "deny: logging: ArmTargetsCommand's metric sums",  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._crouch_n': "deny: logging: ArmTargetsCommand's metric sums",  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._crouch_target': "deny: logging: ArmTargetsCommand's metric sums",  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._goal_pos_err': "deny: logging: ArmTargetsCommand's metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._goal_rot_err': "deny: logging: ArmTargetsCommand's metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._goal_steps': "deny: logging: ArmTargetsCommand's metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._legs_height': "deny: logging: ArmTargetsCommand's metric sums",  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._legs_n': "deny: logging: ArmTargetsCommand's metric sums",  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._rest_pos_err': "deny: logging: ArmTargetsCommand's metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._rest_steps': "deny: logging: ArmTargetsCommand's metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._stand_height': "deny: logging: ArmTargetsCommand's metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._stand_n': "deny: logging: ArmTargetsCommand's metric sums",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets].arm_mode': 's',  # evolving, 1 dims, torch.bool; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].believed_b': 's',  # evolving, 14 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].command_counter': 'deny: count of resamples; nothing reads it',  # evolving, 1 dims, torch.int64
    'env.command_manager._terms[arm_targets].goal_age': 's',  # evolving, 1 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].goal_best_error': "deny: feeds only the goal curriculum's level (global, in glob) and its log",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets].goal_reached': 's',  # static-constant, 1 dims, torch.bool; the goal's reach flags (goal_reached pays once)
    'env.command_manager._terms[arm_targets].goal_v': 's',  # evolving, 14 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].held': 's',  # evolving, 1 dims, torch.bool; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].hold5': "deny: feeds only the goal curriculum's level (global, in glob) and its log",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets].hold_time': 's',  # evolving, 1 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].just_reached': 's',  # static-constant, 1 dims, torch.bool; the goal's reach flags (goal_reached pays once)
    'env.command_manager._terms[arm_targets].needs_legs': 's',  # static-constant, 1 dims, torch.bool; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].reached5': "deny: feeds only the goal curriculum's level (global, in glob) and its log",  # evolving, 1 dims, torch.bool
    'env.command_manager._terms[arm_targets].rest_goal': 's',  # evolving, 1 dims, torch.bool; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].seed_error': 's',  # evolving, 1 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].seed_q': 's',  # evolving, 15 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].segment_goal': 's',  # static-constant, 1 dims, torch.bool; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].segment_ok': 's',  # evolving, 1 dims, torch.bool; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].time_left': 's',  # evolving, 1 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[arm_targets].walked': "deny: feeds only the goal curriculum's level (global, in glob) and its log",  # evolving, 1 dims, torch.bool
    'env.command_manager._terms[arm_targets].z_offset': 's',  # static-constant, 1 dims, torch.float32; written by the command's resample (exo); held between resamples
    'env.command_manager._terms[reward_share].command_counter': 'deny: count of resamples; nothing reads it',  # static-constant, 1 dims, torch.int64
    'env.command_manager._terms[reward_share].lambdas': 'xi',  # reset-only, 2 dims, torch.float32
    'env.command_manager._terms[reward_share].time_left': 'static: constant over envs and time',  # static-constant, 1 dims, torch.float32
    'env.extras[reward_share][lambda_next][legs]': 'deny: learner/logging outputs of the step',  # reset-only, 1 dims, torch.float32
    'env.extras[reward_share][lambda_next][arms]': 'deny: learner/logging outputs of the step',  # reset-only, 1 dims, torch.float32
    'env.extras[reward_share][own][legs]': 'deny: learner/logging outputs of the step',  # evolving, 1 dims, torch.float32
    'env.extras[reward_share][own][arms]': 'deny: learner/logging outputs of the step',  # evolving, 1 dims, torch.float32
    'env.extras[reward_share][track][legs]': 'deny: learner/logging outputs of the step',  # evolving, 1 dims, torch.float32
    'env.extras[reward_share][track][arms]': 'deny: learner/logging outputs of the step',  # evolving, 1 dims, torch.float32
    'env.extras[reward_share][lambda][legs]': 'deny: learner/logging outputs of the step',  # evolving, 1 dims, torch.float32
    'env.extras[reward_share][lambda][arms]': 'deny: learner/logging outputs of the step',  # evolving, 1 dims, torch.float32
    'env.golem_monitor.robot._data.FORWARD_VEC_B': 'static: constant over envs and time',  # static-constant, 3 dims, torch.float32
    'env.golem_monitor.robot._data.GRAVITY_VEC_W': 'static: constant over envs and time',  # static-constant, 3 dims, torch.float32
    'env.golem_monitor.robot._data._previous_joint_vel': 'deny: PhysX cache or finite-difference buffer, recomputed from the root and joint state (physics/* groups) at every substep',  # evolving, 39 dims, torch.float32
    'env.golem_monitor.robot._data.applied_torque': "deny: the actuators' inputs / outputs, set at every substep from that substep's target",  # evolving, 39 dims, torch.float32
    'env.golem_monitor.robot._data.computed_torque': "deny: the actuators' inputs / outputs, set at every substep from that substep's target",  # evolving, 39 dims, torch.float32
    'env.golem_monitor.robot._data.default_inertia': 'static: constant over envs and time',  # static-constant, 486 dims, torch.float32
    'env.golem_monitor.robot._data.default_joint_armature': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.default_joint_damping': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.default_joint_dynamic_friction_coeff': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.default_joint_friction_coeff': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.default_joint_pos': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.default_joint_pos_limits': 'static: constant over envs and time',  # static-constant, 78 dims, torch.float32
    'env.golem_monitor.robot._data.default_joint_stiffness': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.default_joint_vel': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.default_joint_viscous_friction_coeff': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.default_mass': 'static: constant over envs and time',  # static-constant, 54 dims, torch.float32
    'env.golem_monitor.robot._data.default_root_state': 'static: constant over envs and time',  # static-constant, 13 dims, torch.float32
    'env.golem_monitor.robot._data.gear_ratio': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.joint_armature': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.joint_damping': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.joint_dynamic_friction_coeff': 'xi',  # static-per-env, 39 dims, torch.float32
    'env.golem_monitor.robot._data.joint_effort_limits': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.joint_effort_target': "deny: the actuators' inputs / outputs, set at every substep from that substep's target",  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.joint_friction_coeff': 'xi',  # static-per-env, 39 dims, torch.float32
    'env.golem_monitor.robot._data.joint_pos_limits': 'static: constant over envs and time',  # static-constant, 78 dims, torch.float32
    'env.golem_monitor.robot._data.joint_pos_target': "deny: the actuators' inputs / outputs, set at every substep from that substep's target",  # evolving, 39 dims, torch.float32
    'env.golem_monitor.robot._data.joint_stiffness': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.joint_vel_limits': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.joint_vel_target': "deny: the actuators' inputs / outputs, set at every substep from that substep's target",  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._data.joint_viscous_friction_coeff': 'xi',  # static-per-env, 39 dims, torch.float32
    'env.golem_monitor.robot._data.soft_joint_pos_limits': 'static: constant over envs and time',  # static-constant, 78 dims, torch.float32
    'env.golem_monitor.robot._data.soft_joint_vel_limits': 'static: constant over envs and time',  # static-constant, 39 dims, torch.float32
    'env.golem_monitor.robot._instantaneous_wrench_composer._ALL_ENV_INDICES_TORCH': 'deny: index constant (arange over envs)',  # static-per-env, 1 dims, torch.int32
    'env.golem_monitor.robot._instantaneous_wrench_composer._composed_force_b_torch': "deny: the external wrench: the prepose rope's, set at each step's first substep from xi and the state",  # static-constant, 162 dims, torch.float32
    'env.golem_monitor.robot._instantaneous_wrench_composer._composed_torque_b_torch': "deny: the external wrench: the prepose rope's, set at each step's first substep from xi and the state",  # static-constant, 162 dims, torch.float32
    'env.golem_monitor.robot._permanent_wrench_composer._ALL_ENV_INDICES_TORCH': 'deny: index constant (arange over envs)',  # static-per-env, 1 dims, torch.int32
    'env.golem_monitor.robot._permanent_wrench_composer._composed_force_b_torch': "deny: the external wrench: the prepose rope's, set at each step's first substep from xi and the state",  # evolving, 162 dims, torch.float32
    'env.golem_monitor.robot._permanent_wrench_composer._composed_torque_b_torch': "deny: the external wrench: the prepose rope's, set at each step's first substep from xi and the state",  # evolving, 162 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[track_lin_vel_xy]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[track_ang_vel_z]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[pose_target]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[pose_target_linear]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[heading_hold]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[feet_swing_height_tracking]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[contact]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[sport_gait]': "deny: logging: a reward manager's episode sums",  # static-constant, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[feet_pass]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[feet_distance]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[knee_distance]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[knee_standing]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[feet_stagger_standing]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[feet_load_balance_standing]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[orientation]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[lin_vel_z]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[ang_vel_xy]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[ang_vel_xy_standing]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[torques]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[ankle_torque]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[dof_vel]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[dof_acc]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[energy]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[action_rate]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[action_accel]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[ankle_action_rate]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[dof_pos_limits]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[target_near_bounds]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[action_beyond_clip]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[feet_contact_forces]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[self_collision]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[knee_valgus]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[golem_position]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[golem_position_standing]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[golem_velocity]': "deny: logging: a reward manager's episode sums",  # static-constant, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[golem_torque]': "deny: logging: a reward manager's episode sums",  # static-constant, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[ankle_roll_margin]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[stance_height]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[stance_symmetry]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]._episode_sums[stance_pitch]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]@track_lin_vel_xy._count': 's',  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]@track_lin_vel_xy._samples': 's',  # evolving, 140 dims, torch.float32
    'env.reward_managers[legs]@track_ang_vel_z._count': 's',  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]@track_ang_vel_z._samples': 's',  # evolving, 70 dims, torch.float32
    'env.reward_managers[legs]@sport_gait._count': 'static: constant over envs and time',  # static-constant, 1 dims, torch.float32
    'env.reward_managers[legs]@sport_gait._samples': 'static: constant over envs and time',  # static-constant, 840 dims, torch.float32
    'env.reward_managers[legs]@feet_pass._count': 's',  # evolving, 1 dims, torch.float32
    'env.reward_managers[legs]@feet_pass._samples': 's',  # evolving, 70 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[left_ee_pos]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[left_ee_pos_k100]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[left_ee_pos_k50]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[left_ee_pos_k20]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[left_ee_pos_k5]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[left_ee_pos_k2]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[left_ee_quat_k200]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[left_ee_quat_k50]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[left_ee_pos_linear]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[right_ee_pos]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[right_ee_pos_k100]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[right_ee_pos_k50]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[right_ee_pos_k20]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[right_ee_pos_k5]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[right_ee_pos_k2]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[right_ee_quat_k200]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[right_ee_quat_k50]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[right_ee_pos_linear]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[goal_reached]': "deny: logging: a reward manager's episode sums",  # static-constant, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[hold_still]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[effort]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[speed]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[dof_acc]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[action_rate]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[target_rate]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[alive]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[dof_pos_limits]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[self_collision]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[golem_position]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[golem_velocity]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[golem_torque]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[settle]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[settle_early]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[near_goal_velocity]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[near_goal_action_rate]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[near_goal_residual]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[near_goal_torso]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]._episode_sums[near_goal_residual_aged]': "deny: logging: a reward manager's episode sums",  # evolving, 1 dims, torch.float32
    'env.reward_managers[arms]@target_rate._fresh': 's',  # evolving, 1 dims, torch.bool
    'env.reward_managers[arms]@target_rate._prev': 's',  # evolving, 15 dims, torch.float32
    'env.scene._sensors[contact_forces]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[contact_forces]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[contact_forces]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[imu].GRAVITY_VEC_W': 'static: constant over envs and time',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[imu]._gravity_bias_w': 'static: constant over envs and time',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[imu]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # static-constant, 1 dims, torch.bool
    'env.scene._sensors[imu]._offset_pos_b': 'static: constant over envs and time',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[imu]._offset_quat_b': 'static: constant over envs and time',  # static-constant, 4 dims, torch.float32
    'env.scene._sensors[imu]._prev_ang_vel_w': 's',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[imu]._prev_lin_vel_w': 's',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[imu]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[imu]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_pelvis]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_pelvis]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_pelvis]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_pitch_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_left_hip_pitch_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_pitch_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_roll_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_left_hip_roll_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_roll_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_knee_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_left_knee_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_knee_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_ankle_roll_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_left_ankle_roll_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_ankle_roll_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_pitch_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_right_hip_pitch_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_pitch_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_roll_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_right_hip_roll_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_roll_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_knee_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_right_knee_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_knee_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_ankle_roll_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_right_ankle_roll_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_ankle_roll_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_torso_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_torso_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_torso_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_pitch_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_left_shoulder_pitch_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_pitch_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_roll_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_left_shoulder_roll_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_roll_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_yaw_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_left_shoulder_yaw_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_yaw_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_elbow_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_left_elbow_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_elbow_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_roll_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_left_wrist_roll_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_roll_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_pitch_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_left_wrist_pitch_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_pitch_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_yaw_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_left_wrist_yaw_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_yaw_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_pitch_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_right_shoulder_pitch_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_pitch_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_roll_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_right_shoulder_roll_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_roll_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_yaw_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_right_shoulder_yaw_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_yaw_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_elbow_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_right_elbow_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_elbow_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_roll_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_right_wrist_roll_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_roll_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_pitch_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_right_wrist_pitch_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_pitch_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_yaw_link]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_right_wrist_yaw_link]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_yaw_link]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_lg_left_finger]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_lg_left_finger]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_lg_left_finger]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_lg_right_finger]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_lg_right_finger]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_lg_right_finger]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_rg_left_finger]._is_outdated': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.bool
    'env.scene._sensors[self_contact_rg_left_finger]._timestamp': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.scene._sensors[self_contact_rg_left_finger]._timestamp_last_update': 'deny: sensor update bookkeeping (updated every substep / every step)',  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[stand_n]': 'deny: logging: pose-target metric sums',  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[stand_pos]': 'deny: logging: pose-target metric sums',  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[stand_yaw]': 'deny: logging: pose-target metric sums',  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[walkstop_n]': 'deny: logging: pose-target metric sums',  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[walkstop_travel]': 'deny: logging: pose-target metric sums',  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[shortstop_n]': 'deny: logging: pose-target metric sums',  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[shortstop_pos]': 'deny: logging: pose-target metric sums',  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[shortstop_yaw]': 'deny: logging: pose-target metric sums',  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[walkstop_pos]': 'deny: logging: pose-target metric sums',  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[walkstop_yaw]': 'deny: logging: pose-target metric sums',  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[heading_n]': 'deny: logging: pose-target metric sums',  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity]._pose_sums[heading_yaw]': 'deny: logging: pose-target metric sums',  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity].metrics[error_vel_xy]': "deny: logging: a command term's metrics (logged at reset)",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[base_velocity].metrics[error_vel_yaw]': "deny: logging: a command term's metrics (logged at reset)",  # evolving, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets]._errors_cache[0]': 'deny: cache: ArmTargetsCommand.errors(), recomputed every physics step',  # evolving, 2 dims, torch.float32
    'env.command_manager._terms[arm_targets]._errors_cache[1]': 'deny: cache: ArmTargetsCommand.errors(), recomputed every physics step',  # evolving, 2 dims, torch.float32
    'env.command_manager._terms[arm_targets].metrics[goals_reached]': "deny: logging: a command term's metrics (logged at reset)",  # static-constant, 1 dims, torch.float32
    'env.command_manager._terms[arm_targets].metrics[goals_missed]': "deny: logging: a command term's metrics (logged at reset)",  # static-constant, 1 dims, torch.float32
    'env.golem_monitor.robot._data._body_com_acc_w.data': 'deny: PhysX cache or finite-difference buffer, recomputed from the root and joint state (physics/* groups) at every substep',  # evolving, 324 dims, torch.float32
    'env.golem_monitor.robot._data._body_com_pose_b.data': 'xi',  # static-per-env, 378 dims, torch.float32; every body's centre of mass in its link frame (per env: the payloads')
    'env.golem_monitor.robot._data._body_com_pose_w.data': 'deny: PhysX cache or finite-difference buffer, recomputed from the root and joint state (physics/* groups) at every substep',  # evolving, 378 dims, torch.float32
    'env.golem_monitor.robot._data._body_com_vel_w.data': 'deny: PhysX cache or finite-difference buffer, recomputed from the root and joint state (physics/* groups) at every substep',  # evolving, 324 dims, torch.float32
    'env.golem_monitor.robot._data._body_link_pose_w.data': 'deny: PhysX cache or finite-difference buffer, recomputed from the root and joint state (physics/* groups) at every substep',  # evolving, 378 dims, torch.float32
    'env.golem_monitor.robot._data._body_link_vel_w.data': 'deny: PhysX cache or finite-difference buffer, recomputed from the root and joint state (physics/* groups) at every substep',  # evolving, 324 dims, torch.float32
    'env.golem_monitor.robot._data._joint_acc.data': 'deny: PhysX cache or finite-difference buffer, recomputed from the root and joint state (physics/* groups) at every substep',  # evolving, 39 dims, torch.float32
    'env.golem_monitor.robot._data._joint_pos.data': 'deny: PhysX cache or finite-difference buffer, recomputed from the root and joint state (physics/* groups) at every substep',  # evolving, 39 dims, torch.float32
    'env.golem_monitor.robot._data._joint_vel.data': 'deny: PhysX cache or finite-difference buffer, recomputed from the root and joint state (physics/* groups) at every substep',  # evolving, 39 dims, torch.float32
    'env.golem_monitor.robot._data._root_com_vel_w.data': 'deny: PhysX cache or finite-difference buffer, recomputed from the root and joint state (physics/* groups) at every substep',  # evolving, 6 dims, torch.float32
    'env.golem_monitor.robot._data._root_link_pose_w.data': 'deny: PhysX cache or finite-difference buffer, recomputed from the root and joint state (physics/* groups) at every substep',  # evolving, 7 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].applied_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].armature': 'static: constant over envs and time',  # static-constant, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].computed_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].damping': 'xi',  # reset-only, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].dynamic_friction': 'static: constant over envs and time',  # static-constant, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].effort_limit': 'xi',  # reset-only, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].effort_limit_sim': 'static: constant over envs and time',  # static-constant, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].friction': 'static: constant over envs and time',  # static-constant, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].stiffness': 'xi',  # reset-only, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].velocity_limit': 'static: constant over envs and time',  # static-constant, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].velocity_limit_sim': 'static: constant over envs and time',  # static-constant, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[legs].viscous_friction': 'static: constant over envs and time',  # static-constant, 6 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].applied_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].armature': 'static: constant over envs and time',  # static-constant, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].computed_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].damping': 'xi',  # reset-only, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].dynamic_friction': 'static: constant over envs and time',  # static-constant, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].effort_limit': 'xi',  # reset-only, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].effort_limit_sim': 'static: constant over envs and time',  # static-constant, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].friction': 'static: constant over envs and time',  # static-constant, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].stiffness': 'xi',  # reset-only, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].velocity_limit': 'static: constant over envs and time',  # static-constant, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].velocity_limit_sim': 'static: constant over envs and time',  # static-constant, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[feet].viscous_friction': 'static: constant over envs and time',  # static-constant, 4 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].applied_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].armature': 'static: constant over envs and time',  # static-constant, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].computed_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].damping': 'xi',  # reset-only, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].dynamic_friction': 'static: constant over envs and time',  # static-constant, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].effort_limit': 'xi',  # reset-only, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].effort_limit_sim': 'static: constant over envs and time',  # static-constant, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].friction': 'static: constant over envs and time',  # static-constant, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].stiffness': 'xi',  # reset-only, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].velocity_limit': 'static: constant over envs and time',  # static-constant, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].velocity_limit_sim': 'static: constant over envs and time',  # static-constant, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[torso].viscous_friction': 'static: constant over envs and time',  # static-constant, 1 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].applied_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].armature': 'static: constant over envs and time',  # static-constant, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].computed_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].damping': 'xi',  # reset-only, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].dynamic_friction': 'static: constant over envs and time',  # static-constant, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].effort_limit': 'xi',  # reset-only, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].effort_limit_sim': 'static: constant over envs and time',  # static-constant, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].friction': 'static: constant over envs and time',  # static-constant, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].stiffness': 'xi',  # reset-only, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].velocity_limit': 'static: constant over envs and time',  # static-constant, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].velocity_limit_sim': 'static: constant over envs and time',  # static-constant, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[arms].viscous_friction': 'static: constant over envs and time',  # static-constant, 14 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].applied_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].armature': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].computed_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].damping': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].dynamic_friction': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].effort_limit': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].effort_limit_sim': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].friction': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].stiffness': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].velocity_limit': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].velocity_limit_sim': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[grippers].viscous_friction': 'static: constant over envs and time',  # static-constant, 12 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].applied_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].armature': 'static: constant over envs and time',  # static-constant, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].computed_effort': "deny: the actuator's outputs, recomputed at every substep",  # evolving, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].damping': 'xi',  # reset-only, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].dynamic_friction': 'static: constant over envs and time',  # static-constant, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].effort_limit': 'xi',  # reset-only, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].effort_limit_sim': 'static: constant over envs and time',  # static-constant, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].friction': 'static: constant over envs and time',  # static-constant, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].nominal_effort_limit': 'static: constant over envs and time',  # static-constant, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].placed': 'static: constant over envs and time',  # static-constant, 1 dims, torch.bool
    'env.golem_monitor.robot.actuators[hip_roll].rigid': 'xi',  # static-per-env, 1 dims, torch.bool
    'env.golem_monitor.robot.actuators[hip_roll].rotor_pos': 's',  # evolving, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].rotor_vel': 's',  # evolving, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].spring_c': 'xi',  # static-per-env, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].spring_k': 'xi',  # static-per-env, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].stiffness': 'xi',  # reset-only, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].velocity_limit': 'static: constant over envs and time',  # static-constant, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].velocity_limit_sim': 'static: constant over envs and time',  # static-constant, 2 dims, torch.float32
    'env.golem_monitor.robot.actuators[hip_roll].viscous_friction': 'static: constant over envs and time',  # static-constant, 2 dims, torch.float32
    'env.reward_managers[legs]@action_accel._accel._prev': 's',  # evolving, 12 dims, torch.float32
    'env.reward_managers[legs]@action_accel._accel._prev2': 's',  # evolving, 12 dims, torch.float32
    'env.reward_managers[legs]@action_accel._accel._seen': 's',  # evolving, 1 dims, torch.int64
    'env.scene._sensors[contact_forces]._data.net_forces_w': 'deny: contact forces: history_length = decimation, rewritten at every substep of the step',  # evolving, 162 dims, torch.float32
    'env.scene._sensors[contact_forces]._data.net_forces_w_history': 'deny: contact forces: history_length = decimation, rewritten at every substep of the step',  # evolving, 810 dims, torch.float32
    'env.scene._sensors[imu]._data.ang_acc_b': "deny: the IMU's outputs, recomputed at every substep from the body state",  # evolving, 3 dims, torch.float32
    'env.scene._sensors[imu]._data.ang_vel_b': "deny: the IMU's outputs, recomputed at every substep from the body state",  # evolving, 3 dims, torch.float32
    'env.scene._sensors[imu]._data.lin_acc_b': "deny: the IMU's outputs, recomputed at every substep from the body state",  # evolving, 3 dims, torch.float32
    'env.scene._sensors[imu]._data.lin_vel_b': "deny: the IMU's outputs, recomputed at every substep from the body state",  # evolving, 3 dims, torch.float32
    'env.scene._sensors[imu]._data.pos_w': "deny: the IMU's outputs, recomputed at every substep from the body state",  # evolving, 3 dims, torch.float32
    'env.scene._sensors[imu]._data.projected_gravity_b': "deny: the IMU's outputs, recomputed at every substep from the body state",  # evolving, 3 dims, torch.float32
    'env.scene._sensors[imu]._data.quat_w': "deny: the IMU's outputs, recomputed at every substep from the body state",  # evolving, 4 dims, torch.float32
    'env.scene._sensors[self_contact_pelvis]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 81 dims, torch.float32
    'env.scene._sensors[self_contact_pelvis]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 81 dims, torch.float32
    'env.scene._sensors[self_contact_pelvis]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_pelvis]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_pitch_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 78 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_pitch_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 78 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_pitch_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_pitch_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_roll_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 75 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_roll_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 75 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_roll_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_hip_roll_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_knee_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 72 dims, torch.float32
    'env.scene._sensors[self_contact_left_knee_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 72 dims, torch.float32
    'env.scene._sensors[self_contact_left_knee_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_knee_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_ankle_roll_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 69 dims, torch.float32
    'env.scene._sensors[self_contact_left_ankle_roll_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 69 dims, torch.float32
    'env.scene._sensors[self_contact_left_ankle_roll_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_ankle_roll_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_pitch_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 66 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_pitch_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 66 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_pitch_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_pitch_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_roll_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 63 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_roll_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 63 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_roll_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_hip_roll_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_knee_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 60 dims, torch.float32
    'env.scene._sensors[self_contact_right_knee_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 60 dims, torch.float32
    'env.scene._sensors[self_contact_right_knee_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_knee_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_ankle_roll_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 57 dims, torch.float32
    'env.scene._sensors[self_contact_right_ankle_roll_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 57 dims, torch.float32
    'env.scene._sensors[self_contact_right_ankle_roll_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_ankle_roll_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_torso_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 54 dims, torch.float32
    'env.scene._sensors[self_contact_torso_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 54 dims, torch.float32
    'env.scene._sensors[self_contact_torso_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_torso_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_pitch_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 51 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_pitch_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 51 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_pitch_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_pitch_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_roll_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 48 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_roll_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 48 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_roll_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_roll_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_yaw_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 45 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_yaw_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 45 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_yaw_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_shoulder_yaw_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_elbow_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 42 dims, torch.float32
    'env.scene._sensors[self_contact_left_elbow_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 42 dims, torch.float32
    'env.scene._sensors[self_contact_left_elbow_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_elbow_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_roll_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 39 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_roll_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 39 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_roll_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_roll_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_pitch_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 36 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_pitch_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 36 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_pitch_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_pitch_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_yaw_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 33 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_yaw_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 33 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_yaw_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_left_wrist_yaw_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_pitch_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 30 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_pitch_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 30 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_pitch_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_pitch_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_roll_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 27 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_roll_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 27 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_roll_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_roll_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_yaw_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 24 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_yaw_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 24 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_yaw_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_shoulder_yaw_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_elbow_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 21 dims, torch.float32
    'env.scene._sensors[self_contact_right_elbow_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 21 dims, torch.float32
    'env.scene._sensors[self_contact_right_elbow_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_elbow_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_roll_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 18 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_roll_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 18 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_roll_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_roll_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_pitch_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 15 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_pitch_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 15 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_pitch_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_pitch_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_yaw_link]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 12 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_yaw_link]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 12 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_yaw_link]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_right_wrist_yaw_link]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_lg_left_finger]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 9 dims, torch.float32
    'env.scene._sensors[self_contact_lg_left_finger]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 9 dims, torch.float32
    'env.scene._sensors[self_contact_lg_left_finger]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_lg_left_finger]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_lg_right_finger]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 6 dims, torch.float32
    'env.scene._sensors[self_contact_lg_right_finger]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 6 dims, torch.float32
    'env.scene._sensors[self_contact_lg_right_finger]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_lg_right_finger]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_rg_left_finger]._data.force_matrix_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_rg_left_finger]._data.force_matrix_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # static-constant, 3 dims, torch.float32
    'env.scene._sensors[self_contact_rg_left_finger]._data.net_forces_w': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.scene._sensors[self_contact_rg_left_finger]._data.net_forces_w_history': 'deny: self-contact forces: updated once per policy step, history 1: rewritten every step',  # evolving, 3 dims, torch.float32
    'env.encoder_offset': 'xi',  # not discovered in this cfg; the encoders' per-reset offsets (None in the noise-off cfg)
    'env._encoder_offset_range': 'static: constant over envs and time',  # not discovered in this cfg; the offsets' ranges
    'env.mean_actions.action': 's',  # not discovered in this cfg; the policy's last mean action (zeros without smoothness_on_mean_action)
    'env.mean_actions.prev_action': 's',  # not discovered in this cfg; the one before (zeros without smoothness_on_mean_action)
    'env.event_manager@startup/physics_material.material_buckets': 'deny: not per env: the 64 friction buckets (seen as per-env only when num_envs = 64)',  # not discovered in this cfg; num_buckets
}

TRANSFORMS: dict[str, str] = {
    "env.encoder_offset": "zeros_like:physics/joint_pos",
    "env.mean_actions.action": "zeros_like:env.action_manager._action",
    "env.mean_actions.prev_action": "zeros_like:env.action_manager._action",
    "env.command_manager._terms[base_velocity].pose_target": "minus_origin:2",
    "env.command_manager._terms[base_velocity].pose_start": "minus_origin:2",
    "env.event_manager@reset/prepose.anchor": "minus_origin:3",
    "env.command_manager._terms[base_velocity]._vel_samples": "ring:_slot",
    "env.reward_managers[legs]@track_lin_vel_xy._samples": "ring:_slot",
    "env.reward_managers[legs]@track_ang_vel_z._samples": "ring:_slot",
    "env.reward_managers[legs]@feet_pass._samples": "ring:_slot"
}

EXO: dict[str, list[str]] = {
    "base_velocity": [
        "vel_command_b",
        "time_left",
        "is_standing_env",
        "mode",
        "_since_cmd",
        "pose_start",
        "pose_target"
    ],
    "arm_targets": [
        "arm_mode",
        "believed_b",
        "goal_v",
        "seed_q",
        "seed_error",
        "rest_goal",
        "needs_legs",
        "z_offset",
        "time_left",
        "held",
        "segment_goal",
        "segment_ok",
        "goal_age",
        "hold_time",
        "goal_reached"
    ]
}

GLOBALS = {
    "lin_kernel_stage": lambda env: env.command_manager.get_term("base_velocity").lin_kernel_stage,
    "ang_kernel_stage": lambda env: env.command_manager.get_term("base_velocity").ang_kernel_stage,
    "arm_goal_level": lambda env: env._arm_command.level,
    "arm_goals_enabled": lambda env: env._arm_command.goals_enabled,
    "goal_ramp": lambda env: env._arm_command.goal_ramp,
    "action_accel_scale": lambda env: env.action_accel_scale,
    "common_step_counter": lambda env: env.common_step_counter,
    "prepose_pushing": lambda env: env._prepose._pushing if env._prepose is not None else False,
    # the arm goals' draw set and the hip-roll drive's reset share: the draws' distributions (exo / xi), not the step's
    # dynamics; recorded so imagination can resample goals and envs as the env would (wm/schedule.py mirrors them)
    "torso_range_scale": lambda env: env._arm_command.torso_range_scale,
    "goal_select_scale": lambda env: getattr(env._arm_command, "goal_select_scale", env._arm_command.torso_range_scale),
    "goal_widen_scale": lambda env: (env._arm_command.widening.scale
                                     if getattr(env._arm_command, "widening", None) is not None
                                     and env._arm_command.cfg.goal_widen.enabled else -1.0),
    "hip_roll_rigid_prob": lambda env: ((env.hip_roll_rigid_prob if getattr(env, "_drive_ramped", False)
                                         else env.cfg.hip_roll_drive.rigid_prob)
                                        if env.hip_roll_drive is not None else 1.0),
}
