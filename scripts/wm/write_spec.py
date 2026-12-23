"""Write wm/state_spec.py from a discovery run (scripts/wm/discover.py's discovery.json) and the rules below. No Isaac.

    python scripts/wm/write_spec.py [--discovery /home/max/wm_data/discovery/discovery.json] [--out <state_spec.py>]

Every discovered path gets one decision, in this order:
1. DENY (regex -> reason): not state (logging accumulators, the step's outputs, caches recomputed every step from the
   physics state, sensor buffers fully rewritten within each step, ...): "deny: <reason>";
2. FORCE (regex -> decision): the classification overridden, with the reason in a comment of the written file;
3. the empirical class: evolving -> "s"; reset-only and static-per-env -> "xi"; static-constant -> "static: ..."
   (dropped). Tensors written by a command resample (EXO) are forced to "s".
The written file is the audited spec: regenerate it after a change to the env, and review the diff.
"""

import argparse
import json
import re

_ROBOT = r"(golem_monitor\.robot|_articulations\[robot\])"  # the articulation: BFS reaches it first through golem_monitor
DENY = [
    # --- logging, metrics, learner outputs
    (r"\.metrics\[", "logging: a command term's metrics (logged at reset)"),
    (r"\.extras\[", "learner/logging outputs of the step"),
    (r"^env\.(obs_dict|reward_dict|terminated_dict|time_out_dict|_obs_buf|reset_buf|reset_terminated|reset_time_outs)",
     "the step's outputs"),
    (r"^env\.actions\[", "the step's input actions (recorded as a)"),
    (r"^env\._share_sums", "logging: episode sums of the reward share"),
    (r"^env\.golem_log", "logging"),
    (r"^env\._physx_props", "the same as physx/masses and physx/materials"),
    (r"^env\._actuator_nominal", "the actuators' nominal gains (constant; the draws are the actuators' stiffness ...)"),
    (r"_episode_sums\[", "logging: a reward manager's episode sums"),
    (r"_reward_buf$|_step_reward$", "the step's reward outputs (recorded as r)"),
    (r"termination_manager\.(_term_dones|_last_episode_dones|_truncated_buf|_terminated_buf)",
     "the step's termination outputs (recorded as d)"),
    (r"\.command_counter$", "count of resamples; nothing reads it"),
    (r"\._(nav_steps|nav_err_xy|nav_err_yaw|walk_steps|walk_cos|stand_steps|stand_knee|move_steps|move_knee)$",
     "logging: ModalVelocityCommand's per-episode metric sums"),
    (r"\._pose_sums\[", "logging: pose-target metric sums"),
    (r"\._(seg_steps|seg_err_xy|seg_err_yaw|seg_cmd)$",
     "the kernel curriculum's segment sums (feed only the global kernel stage, in glob)"),
    (r"\._cmd_samples$", "feeds only the sport metrics (logging / the warm-start gate)"),
    (r"\._(goal_steps|goal_pos_err|goal_rot_err|rest_steps|rest_pos_err|legs_n|legs_height|best_err_sum|best_err_n|"
     r"crouch_n|crouch_height|crouch_target|stand_n|stand_height)$", "logging: ArmTargetsCommand's metric sums"),
    (r"\[arm_targets\]\.(goal_best_error|hold5|reached5|walked)$",
     "feeds only the goal curriculum's level (global, in glob) and its log"),
    (r"_errors_cache", "cache: ArmTargetsCommand.errors(), recomputed every physics step"),
    (r"golem_monitor\.joint_hits", "logging"),
    (r"\.(_ALL_INDICES|_ALL_ENV_INDICES_TORCH|_env_ids)$", "index constant (arange over envs)"),
    (r"event_manager\._reset_term_last_triggered", "event bookkeeping (only min_step_count_between_reset reads it)"),
    (r"material_buckets$", "not per env: the friction buckets (num_buckets = 64 can equal num_envs)"),
    (r"(_default_env_origins|_terrain\.env_origins)$", "the env's origin: scene/env_origins"),
    (r"_terrain\.(terrain_types|terrain_levels)$", "flat terrain: nothing reads them"),
    # --- sensors: buffers rewritten within every step (an output of the step's physics, not state)
    (r"_sensors\[contact_forces\]\._data\.(net_forces_w|net_forces_w_history|force_matrix_w|force_matrix_w_history|"
     r"pos_w|quat_w|contact_pos_w|friction_forces_w)$",
     "contact forces: history_length = decimation, rewritten at every substep of the step"),
    (r"_sensors\[self_contact_[^\]]*\]\._data\.(net_forces_w|net_forces_w_history|force_matrix_w|"
     r"force_matrix_w_history|pos_w|quat_w|contact_pos_w|friction_forces_w)$",
     "self-contact forces: updated once per policy step, history 1: rewritten every step"),
    (r"_sensors\[[^\]]*\]\.(_timestamp|_timestamp_last_update|_is_outdated)$",
     "sensor update bookkeeping (updated every substep / every step)"),
    (r"^env\._encoder_last_pos$", "physics/joint_pos after every sample (NaN between a reset and its first)"),
    (r"_sensors\[imu\]\._data\.", "the IMU's outputs, recomputed at every substep from the body state"),
    # --- the articulation: PhysX caches recomputed from the state (physics/* holds it), the actuators' outputs
    (_ROBOT + r"\._data\._(?!body_com_pose_b\.)", "PhysX cache or finite-difference buffer, recomputed from the root and joint state "
                             "(physics/* groups) at every substep"),
    (_ROBOT + r"\._data\.(joint_effort_target|computed_torque|applied_torque|joint_vel_target|joint_pos_target)$",
     "the actuators' inputs / outputs, set at every substep from that substep's target"),
    (_ROBOT + r"\._(joint_\w+_sim)$", "the actuators' outputs written to PhysX at every substep"),
    (_ROBOT + r"\._(instantaneous|permanent)_wrench_composer\._composed",
     "the external wrench: the prepose rope's, set at each step's first substep from xi and the state"),
    (r"actuators\[[^\]]*\]\.(computed_effort|applied_effort|_joint_vel_target|_joint_pos_target|_joint_effort_target)",
     "the actuator's outputs, recomputed at every substep"),
    (r"@reset/prepose\.(_forces|_torques)$", "the rope's force, set at each step's first substep from xi and the state"),
    # --- the action terms' per-substep targets and copies
    (r"_terms\[(joint_pos|arm_pos)\]\._processed_actions$",
     "overwritten at every substep from the delay history (recorded as a_applied)"),
    (r"_terms\[(joint_pos|arm_pos)\]\._raw_actions$", "the same clamped action as action_manager._action"),
]

FORCE = [
    # (regex, decision, reason): state the random rollout never moved, but a policy does
    (r"\[arm_targets\]\.(goal_reached|just_reached)$", "s", "the goal's reach flags (goal_reached pays once)"),
    (r"_terms\[arm_pos\]\._frozen$", "s", "the residual's freeze latch"),
    (r"_terms\[arm_pos\]\._settled_steps$", "s", "the freeze latch's settle counter"),
    (r"^env\.mean_actions\.(action|prev_action)$", "s",
     "the policy's last two mean actions (the legs' smoothness terms charge them: smoothness_on_mean_action)"),
    (r"_data\._body_com_pose_b\.data$", "xi", "every body's centre of mass in its link frame (per env: the payloads')"),
    (r"lowstate_imu\.(gyro_bias|bias_quat)$", "xi", "the IMU's per-reset bias draws (0 in the noise-off cfg)"),
]

# Paths the noise-off discovery cannot see (they exist only with noise on): listed so the spec covers both
EXPLICIT_ENV = [
    ("env.encoder_offset", "xi", "the encoders' per-reset offsets (None in the noise-off cfg)"),
    ("env._encoder_offset_range", "static: constant over envs and time", "the offsets' ranges"),
    # the policies' mean actions exist only with smoothness_on_mean_action (PaperV2d trains without): zeros then, so
    # the layout of s is the same for both cfgs
    ("env.mean_actions.action", "s", "the policy's last mean action (zeros without smoothness_on_mean_action)"),
    ("env.mean_actions.prev_action", "s", "the one before (zeros without smoothness_on_mean_action)"),
    ("env.event_manager@startup/physics_material.material_buckets",
     "deny: not per env: the 64 friction buckets (seen as per-env only when num_envs = 64)", "num_buckets"),
]

EXO = {
    # every s field a draw writes (ModalVelocityCommand._resample_command, then _update_command re-anchoring the pose
    # target at the pelvis); recorded after the term's compute, so the values are s_{t+1}'s
    "base_velocity": ["vel_command_b", "time_left", "is_standing_env", "mode", "_since_cmd", "pose_start",
                      "pose_target"],
    # ArmTargetsCommand._resample_command (pool rows, random IK starts, the segment-or-fresh coin, the time draw) and
    # the goal's flags and timers it resets; believed_b / seed_q / seed_error as _update_command leaves them
    "arm_targets": ["arm_mode", "believed_b", "goal_v", "seed_q", "seed_error", "rest_goal", "needs_legs", "z_offset",
                    "time_left", "held", "segment_goal", "segment_ok", "goal_age", "hold_time", "goal_reached"],
}

TRANSFORMS_EXTRA = {
    "env.encoder_offset": "zeros_like:physics/joint_pos",
    "env.mean_actions.action": "zeros_like:env.action_manager._action",
    "env.mean_actions.prev_action": "zeros_like:env.action_manager._action",
    # world positions, relative to the env's origin
    "env.command_manager._terms[base_velocity].pose_target": "minus_origin:2",
    "env.command_manager._terms[base_velocity].pose_start": "minus_origin:2",
    "env.event_manager@reset/prepose.anchor": "minus_origin:3",
}

HEADER = '''"""The audited state spec: what of the env's per-env tensors goes into the world model's state s, its context xi,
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
'''

GLOBALS_SRC = '''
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
'''

EXPLICIT = [
    ("physics/root_pos_env", "s", "root position, world, less the env origin"),
    ("physics/root_quat_w", "s", "root orientation (w, x, y, z), world"),
    ("physics/root_lin_vel_w", "s", "root linear velocity, world"),
    ("physics/root_ang_vel_w", "s", "root angular velocity, world"),
    ("physics/joint_pos", "s", "every joint's position (grippers included)"),
    ("physics/joint_vel", "s", "every joint's velocity"),
    ("physx/masses", "xi", "every body's mass as PhysX holds it (torso mass, payloads: startup draws)"),
    ("physx/materials", "xi", "every shape's static / dynamic friction and restitution (startup draws)"),
    ("scene/env_origins", "deny: the env's origin: an env id, nothing the dynamics depend on (world positions are "
     "stored relative to it)", ""),
]


def decide(row):
    p = row["path"]
    for rx, reason in DENY:
        if re.search(rx, p):
            return f"deny: {reason}", None
    for rx, decision, reason in FORCE:
        if re.search(rx, p):
            return decision, reason
    for term, attrs in EXO.items():
        for a in attrs:
            if p.endswith(f"[{term}].{a}"):
                return "s", "written by the command's resample (exo); held between resamples"
    cls = row["class"]
    if cls == "evolving":
        return "s", None
    if cls in ("reset-only", "static-per-env"):
        return "xi", None
    if cls == "static-constant":
        return "static: constant over envs and time", None
    return f"deny: {cls}", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--discovery", default="/home/max/wm_data/discovery/discovery.json")
    ap.add_argument("--out", default="source/locomanipulation_game/locomanipulation_game/wm/state_spec.py")
    a = ap.parse_args()
    rows = json.load(open(a.discovery))
    lines = [HEADER, "SPEC: dict[str, str] = {"]
    for p, d, why in EXPLICIT:
        lines.append(f"    {p!r}: {d!r},  # {why}" if why else f"    {p!r}: {d!r},")
    transforms = dict(TRANSFORMS_EXTRA)
    counts = {}
    for row in rows:
        p = row["path"]
        if not p.startswith("env"):
            continue
        d, why = decide(row)
        key = d.split(":")[0]
        counts[key] = counts.get(key, 0) + 1
        dims = 1
        for s in (row["shape"] or [0])[1:]:
            dims *= s
        note = f"{row['class']}, {dims} dims, {row['dtype']}" + (f"; {why}" if why else "")
        lines.append(f"    {p!r}: {d!r},  # {note}")
        if row.get("transform") and d == "s":
            transforms[p] = row["transform"]
    keep = {r["path"] for r in rows} | {p for p, _, _ in EXPLICIT_ENV}
    transforms = {p: t for p, t in transforms.items() if p in keep}
    seen = {row["path"] for row in rows}
    for p, d, why in EXPLICIT_ENV:
        if p not in seen:
            lines.append(f"    {p!r}: {d!r},  # not discovered in this cfg; {why}")
    lines.append("}")
    lines.append("")
    lines.append("TRANSFORMS: dict[str, str] = " + json.dumps(transforms, indent=4))
    lines.append("")
    lines.append("EXO: dict[str, list[str]] = " + json.dumps(EXO, indent=4))
    lines.append(GLOBALS_SRC)
    open(a.out, "w").write("\n".join(lines))
    print(f"wrote {a.out}: {counts}")


if __name__ == "__main__":
    main()
