"""A training run's settings for its export, read from its params/env.yaml (the IMU, the target clip, and what GOLEM's
controller takes over the deploy template), and the assets' path. Imports only the
standard library (yaml lazily), so the Isaac tools can import it before AppLauncher.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# CL_Assets: CL_ASSETS_DIR, else the checkout's third_party/CL_Assets submodule
DEFAULT_ASSETS = Path(os.environ.get("CL_ASSETS_DIR", str(REPO / "third_party" / "CL_Assets")))
# the sole's height in each foot's ankle_roll_link frame (the collision mesh's lowest point)
SOLE_Z = -0.045


def _yaml_load_any(text: str):
    """yaml.safe_load that turns the python/* tags Isaac Lab's dump_yaml writes into plain values."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def any_tag(loader, suffix, node):
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        return loader.construct_scalar(node)

    Loader.add_multi_constructor("tag:yaml.org,2002:python/", any_tag)
    Loader.add_multi_constructor("!", any_tag)
    return yaml.load(text, Loader=Loader)


def gravity_lead_s(imu: dict) -> float:
    """How far ahead (s) the deploy turns the policy's projected gravity: an export's imu.gravity_lead_s, which goes with
    imu.orientation calibrated_lead and only with it (GOLEM sensors/imu.py resolve_calibration); 0: not at all."""
    lead = float(imu.get("gravity_lead_s", 0.0))
    if (imu["orientation"] == "calibrated_lead") != (lead > 0.0):
        raise ValueError(f"imu.orientation {imu['orientation']!r} with gravity_lead_s {lead:g}: calibrated_lead needs one, any other none")
    return lead


def lead_gravity(g, gyro, lead_s: float):
    """Gravity's direction g (..., 3) lead_s seconds on, turned by the unfiltered gyro (rad/s, g's frame): GOLEM's
    sensors/imu.py lead_gravity (evals/deploy/test_gravity_lead.py holds the two together)."""
    import numpy as np
    ahead = g - lead_s * np.cross(gyro, g)
    return ahead / np.linalg.norm(ahead, axis=-1, keepdims=True)


def read_imu(run_dir: Path) -> dict:
    """The torso IMU a run trained with, as /lowstate reports it (env cfg lowstate_imu, lowstate_imu.py): {"source":
    "lowstate", "frame": the robot frame it sits on, "offset": [x, y, z] in it (m), "orientation", its trained bias
    ranges (roll / pitch / yaw: [lo, hi] deg), "gyro_lowpass_hz", "acc": "dropped" (no actor reads the
    accelerometer)}. "orientation": "calibrated": lmg_deploy applies the robot's IMU calibration before the policy
    reads the quaternion, and "residual_deg" is the calibration error trained; "raw": the deploy reads the quaternion
    as reported, and "quat_bias_deg" is the offset trained."""
    env = _yaml_load_any((Path(run_dir) / "params" / "env.yaml").read_text())
    imu = env["scene"]["imu"]
    lowstate = env["lowstate_imu"]
    orientation = lowstate["orientation"]
    ranges = {k: [float(v) for v in lowstate["quat_bias_deg"][k]] for k in ("roll", "pitch", "yaw")}
    return {"source": "lowstate", "frame": str(imu["prim_path"]).rsplit("/", 1)[-1],
            "offset": [round(float(v), 6) for v in imu["offset"]["pos"]], "orientation": orientation,
            ("residual_deg" if orientation == "calibrated" else "quat_bias_deg"): ranges,
            "gyro_lowpass_hz": float(env["gyro_lowpass_hz"]), "acc": "dropped"}


def read_prepose_ranges(run_dir: Path) -> dict[str, list[float]]:
    """joint name -> [low, high] rad from the default pose: the starts the run trained from (events.prepose joint_ranges). GOLEM engages a
    policy only from inside them (its h12.yaml prepose_ranges)."""
    import re

    env = _yaml_load_any((Path(run_dir) / "params" / "env.yaml").read_text())
    patterns = env["events"]["prepose"]["params"]["joint_ranges"]
    out = {}
    for joint in env["observations"]["legs"]["joint_pos"]["params"]["asset_cfg"]["joint_names"]:
        hits = [v for e, v in patterns.items() if re.fullmatch(e, joint)]
        if len(hits) != 1:
            raise ValueError(f"{joint}: {len(hits)} entries in events.prepose joint_ranges")
        out[joint] = [float(v) for v in hits[0]]
    return out


def read_target_limits(run_dir: Path) -> dict[str, tuple[float, float]]:
    """joint name -> (low, high) a run's action terms clipped every target into (at least 1 deg inside GOLEM's position e-stop,
    actions.*.joint_limits in params/env.yaml)."""
    actions = _yaml_load_any((Path(run_dir) / "params" / "env.yaml").read_text())["actions"]
    limits = {}
    for term in ("joint_pos", "arm_pos"):
        for name, bounds in actions[term]["joint_limits"].items():
            limits[name] = (float(bounds[0]), float(bounds[1]))
    return limits


WAYPOINT_KEYS = {"cap": "waypoint_cap", **{k: k for k in (
    "speed_gain", "turn_gain", "max_speed", "max_turn_rate", "arrive_pos", "arrive_yaw", "restart_pos", "restart_yaw")}}
"""export.yaml's waypoint block: its keys, and mdp.WaypointCommandCfg's names for them. GOLEM reads these names."""
WAYPOINT_TERMS = {"legs": "waypoint", "arms": "waypoint_velocity"}
"""A pose policy's names for each actor's velocity_commands, at the same place and as long: a controller that knows only velocity policies
refuses a term it doesn't know, where it would run the policy wrongly without a word."""


def read_deploy_settings(run_dir: Path) -> dict:
    """What a run trained with, from its params/env.yaml, for GOLEM's lmg_deploy and the MuJoCo evals (export.yaml):
      control_dt, kp, kd          decimation x sim dt; the actuators' stiffness and damping per joint, the policies'
                                  joint order
      default_joint_pos           the default pose (the legs' action offset)
      leg_action_scales           rad per action unit, per leg joint
      arm_residual_scales         the same per arm joint, the arms' residual_gain folded in
      clip_actions, target_margin, torque_headroom   the action clamp and the joint targets' bounds
      joint_vel_lowpass           the motor drivers' low-pass on the reported joint velocities (the robot does it
                                  itself: the MuJoCo evals apply it, lmg_deploy reads nothing of it)
      arm_ik                      mdp.IKPostureArmAction's settings and mdp.ArmTargetsCommand's joint solve (the solve's
                                  joint limits are export_marl.py's, from the goal pool)
      gait_period, zero_cmd_eps, command_ranges, command_filter_tau   the gait clock and the velocity command
      command_sampler             mdp.ModalVelocityCommand's draw
      waypoint                    only for a pose policy (LocoManip-Marl-Waypoint-v0), WAYPOINT_KEYS: the legs'
                                  velocity_commands hold the way left to a pose (x, y in m, turn left in rad), the arms'
                                  the reference velocity these settings make of it, and the two terms are called
                                  WAYPOINT_TERMS. No such block: a velocity policy
      arm_goals                   whether the run trained arm goals at all (arm_goal_prob > 0)
      arm_goal_sampler            mdp.ArmTargetsCommand's draw: pair_retries, pair_torso_tol, the curriculum's levels
                                  and height offsets, and the wrist's up cone (the pool file is export_marl.py's)
      reward_share                per agent, the [low, high] its lambda was drawn from
      legs_obs_terms, arms_obs_terms   each actor's observation terms in order (whole_obs_terms for the whole-body
                                  agent's run)"""
    import re

    env = _yaml_load_any((Path(run_dir) / "params" / "env.yaml").read_text())
    # the actors' groups: legs and arms, or the whole-body agent's whole (LocoManip-WholeBody-v0)
    actors = [g for g in ("legs", "arms", "whole") if isinstance(env["observations"].get(g), dict)]
    names = env["observations"][actors[0]]["joint_pos"]["params"]["asset_cfg"]["joint_names"]
    robot, actions, commands = env["scene"]["robot"], env["actions"], env["commands"]

    def matching(table, joint):
        """The value of the one pattern of table the joint's name matches."""
        hits = [v for e, v in table.items() if re.fullmatch(e, joint)]
        if len(hits) != 1:
            raise ValueError(f"{joint}: {len(hits)} entries in {list(table)}")
        return float(hits[0])

    def per_joint(value, joints):
        return [matching(value, j) if isinstance(value, dict) else float(value) for j in joints]

    gains = {"kp": [], "kd": []}
    for joint in names:
        group = [a for a in robot["actuators"].values() if any(re.fullmatch(e, joint) for e in a["joint_names_expr"])]
        if len(group) != 1:
            raise ValueError(f"{joint}: in {len(group)} actuator groups")
        for key, field in (("kp", "stiffness"), ("kd", "damping")):
            gains[key] += per_joint(group[0][field], [joint])
    legs, arms = actions["joint_pos"], actions["arm_pos"]
    velocity, arm_cmd, share = commands["base_velocity"], commands["arm_targets"], commands["reward_share"]
    arm_ik = {
        "limit_margin": float(arms["limit_margin"]),
        "trajectory_max_vel": float(arms["trajectory_max_vel"]),
        "trajectory_max_acc": float(arms["trajectory_max_acc"]),
        "arrived_tol": float(arms["arrived_tol"]),
        "arrived_reach_tol": float(arms["arrived_reach_tol"]),
        "integral": {"gain": float(arms["integral_gain"]), "leak_s": float(arms["integral_leak_s"]),
                     "clamp": float(arms["integral_clamp"]), "damping": float(arms["integral_damping"]),
                     "rot_weight": float(arms["rot_weight"]),
                     "torso_weight": float(arms.get("torso_integral_weight", 0.1))},
        "residual_integrate": {"gain": float(arms["residual_integrate_gain"]),
                               "leak_s": float(arms["residual_leak_s"]), "clamp": float(arms["residual_clamp"])},
        "freeze": {key: float(arms[f"freeze_{key}"]) for key in ("pos_tol", "rot_tol", "settle_s")},
        "solve": {"draw_iters": int(arm_cmd["draw_solve_iters"]), "step_iters": int(arm_cmd["step_solve_iters"]),
                  "damping": float(arm_cmd["solve_damping"]), "rot_weight": float(arm_cmd["solve_rot_weight"]),
                  "joint_range_margin": float(arm_cmd["joint_range_margin"]),
                  "random_starts": int(arm_cmd["reach_random_starts"]),
                  "use_torso": bool(arm_cmd.get("use_torso", False)),
                  "draw_from_last": bool(arm_cmd.get("draw_from_last", False)),
                  # absent: a run from before they were cfg fields (ArmKinematics.solve's defaults)
                  "torso_weight": float(arm_cmd.get("solve_torso_weight", 0.1)),
                  "torso_center_gain": float(arm_cmd.get("solve_torso_center_gain", 0.3))},
    }
    sampler_keys = ("rel_standing_envs", "pure_longitudinal_prob", "pure_longitudinal_speed", "pure_lateral_prob",
                    "pure_lateral_speed", "pure_turn_prob", "pure_turn_speed", "resampling_time_range",
                    "stop_after_walk_prob", "stop_after_walk_speed", "stop_time_range")

    def ranges():
        return {axis: [float(v) for v in velocity["ranges"][axis]] for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z")}

    plain = lambda v: [float(x) for x in v] if isinstance(v, (list, tuple)) else float(v)  # noqa: E731
    return {
        "control_dt": round(float(env["decimation"]) * float(env["sim"]["dt"]), 6),
        **gains,
        "default_joint_pos": per_joint(robot["init_state"]["joint_pos"], names),
        "leg_action_scales": per_joint(legs["scale"], legs["joint_names"]),
        **({"leg_action_lowpass_hz": float(legs["target_lowpass_hz"])}
           if float(legs.get("target_lowpass_hz") or 0.0) > 0.0 else {}),
        "arm_residual_scales": [float(arms["residual_gain"]) * s for s in per_joint(arms["scale"], arms["joint_names"])],
        "clip_actions": float(env["clip_actions"]),
        "target_margin": float(legs["target_margin"]),
        "torque_headroom": float(legs["torque_headroom"]),
        **({"joint_vel_lowpass": {"cutoff_hz": float(env["joint_vel_lowpass_hz"]),
                                  "joints": list(env["joint_vel_lowpass_joints"])}}
           if env["joint_vel_lowpass_hz"] else {}),
        "arm_ik": arm_ik,
        "gait_period": float(env["gait_period"]),
        "zero_cmd_eps": float(env["zero_cmd_eps"]),
        "command_ranges": ranges(),
        "command_filter_tau": float(velocity["command_filter_tau"]),
        "command_sampler": {"ranges": ranges(), **{key: plain(velocity[key]) for key in sampler_keys if key in velocity}},
        **({"waypoint": {key: float(velocity[name]) for key, name in WAYPOINT_KEYS.items()}} if "waypoint_cap" in velocity else {}),
        "arm_goals": float(arm_cmd["arm_goal_prob"]) > 0.0,
        "arm_goal_sampler": {
            "curriculum_levels": int(arm_cmd["curriculum_levels"]),
            "curriculum_drop": float(arm_cmd["curriculum_drop"]),
            "goal_box_z_low": float(arm_cmd["unified_pinch_z"][0] if "unified_pinch_z" in arm_cmd
                                    else arm_cmd["goal_box"][2][0]),
            "z_on_pinch": "unified_pinch_z" in arm_cmd,
            "stance_height": float(arm_cmd["stance_height"]),
            **({"pair_retries": int(arm_cmd["pair_retries"])} if "pair_retries" in arm_cmd else {}),
            **({"pair_torso_tol": float(arm_cmd["pair_torso_tol"])} if "pair_torso_tol" in arm_cmd else {}),
            "wrist_up_cone_deg": float(arm_cmd["wrist_up_cone_deg"] if "wrist_up_cone_deg" in arm_cmd
                                       else arm_cmd.get("unified_roll_deg", 180.0)),
        },
        "reward_share": {agent: [float(v) for v in share[f"lambda_{agent}_range"]] for agent in share["agents"]},
        # the legs' distance to their target (evals/common/target_odometry.py): what it was trained with
        **({"target_odometry": {k: env["short_moves"][k] for k in ("odometry", "distance")}}
           if (env.get("short_moves") or {}).get("odometry") else {}),
        # legs whose gait clock runs on after the command until they are at the target: only their own training's rule does that
        **({"clock_rule": True} if any((env.get("short_moves") or {}).get(k) for k in ("correct", "whole")) else {}),
        **({"target": env["target"]} if env.get("target") else {}),  # legs that walk to targets (evals/common/target_walk.py)
        **{f"{agent}_obs_terms": [WAYPOINT_TERMS[agent] if name == "velocity_commands" and "waypoint_cap" in velocity else name
                                  for name, term in env["observations"][agent].items()
                                  if isinstance(term, dict) and "func" in term] for agent in actors},
    }


def load_deploy_cfg(export_dir: str, config: str | None = None) -> dict:
    """An export folder's deploy cfg, as lmg_deploy reads it: `config`, else the folder's yaml that isn't export.yaml
    (the copy of the deploy template that export_marl.py leaves there), with export.yaml's keys over it; the goal
    pool's path made absolute."""
    import glob

    import yaml

    yamls = sorted(p for p in glob.glob(os.path.join(export_dir, "*.yaml")) if os.path.basename(p) != "export.yaml")
    path = config or (yamls[0] if yamls else None)
    if path is None:
        raise FileNotFoundError(f"{export_dir}: no deploy yaml beside export.yaml")
    cfg = yaml.safe_load(open(path))
    cfg.update(yaml.safe_load(open(os.path.join(export_dir, "export.yaml"))))
    sampler = cfg["arm_goal_sampler"]
    if sampler.get("pool"):
        sampler["pool"] = os.path.join(export_dir, sampler["pool"])
    return cfg
