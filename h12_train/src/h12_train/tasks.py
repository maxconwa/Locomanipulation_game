"""Register the H1-2's tracking and SuperMimic tasks with mjlab's task registry.

``Mjlab-Tracking-Flat-H12`` is mjlab's G1 flat tracking task with the H1-2's entity,
tracked bodies, feet and action scale, its position targets clipped to golem_safety's
range. ``SuperMimic-GenCoord-H12`` applies to it the edits supermimic's
``gencoord_env_cfg`` applies to the G1's task, built from supermimic's own observation
terms, with the actor's IMU terms read from the torso IMU (``h12_sensor_actor_group``). mjlab imports this module through the
``mjlab.tasks`` entry point (``pyproject.toml``), so upstream scripts run from this
project's environment see both tasks.
"""

from __future__ import annotations

# mjlab's tasks must be registered (mjlab.tasks) before supermimic.tasks, which reads the
# G1 tracking task's rl cfg when imported; the import order below keeps them so.
import mjlab.envs.mdp as envs_mdp
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from supermimic.tasks import env_cfgs as sm

from h12_train.robot.h12_constants import (
  FOOT_GEOMS,
  GOLEM_TARGET_LIMITS,
  H12_ACTION_SCALE,
  get_h12_robot_cfg,
)

TRACKING_TASK_ID = "Mjlab-Tracking-Flat-H12"
GENCOORD_TASK_ID = "SuperMimic-GenCoord-H12"

# The G1's tracked bodies by their H1-2 names: pelvis, hips, knees, feet, torso,
# shoulders, elbows and wrist ends.
TRACKED_BODIES = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)
END_EFFECTORS = (
  "left_ankle_roll_link",
  "right_ankle_roll_link",
  "left_wrist_yaw_link",
  "right_wrist_yaw_link",
)


def h12_flat_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Return the H1-2 flat-terrain tracking env cfg (mjlab's G1 cfg, H1-2 names)."""
  cfg = make_tracking_env_cfg()
  cfg.scene.entities = {"robot": get_h12_robot_cfg()}
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )

  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = H12_ACTION_SCALE
  # SAFETY: position targets stay inside the range golem_safety clips them to.
  action.clip = dict(GOLEM_TARGET_LIMITS)

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = "torso_link"
  motion_cmd.body_names = TRACKED_BODIES

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.terminations["ee_body_pos"].params["body_names"] = END_EFFECTORS
  cfg.viewer.body_name = "torso_link"

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"
  return cfg


def h12_tracking_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Return the PPO runner cfg of the H1-2 tracking task (the G1's, renamed)."""
  cfg = unitree_g1_tracking_ppo_runner_cfg()
  cfg.experiment_name = "h12_tracking"
  return cfg


def h12_sensor_actor_group() -> ObservationGroupCfg:
  """Return supermimic's sensor-only actor group with the IMU terms on the torso IMU.

  Same terms, order and noise as ``supermimic.tasks.env_cfgs._sensor_actor_group``;
  projected gravity and angular velocity come from the ``imu_in_torso`` site, where the
  real H1-2's ``rt/lowstate`` IMU is, instead of the pelvis.
  """
  terms: dict[str, ObservationTermCfg] = {}
  sm._add_term(
    terms,
    "projected_gravity",
    envs_mdp.projected_gravity_from_sensor,
    sensor_name="robot/imu_torso_upvector",
  )
  sm._add_term(
    terms,
    "base_ang_vel",
    envs_mdp.builtin_sensor,
    sensor_name="robot/imu_torso_ang_vel",
  )
  sm._add_term(terms, "joint_pos", envs_mdp.joint_pos_rel, biased=True)
  sm._add_term(terms, "joint_vel", envs_mdp.joint_vel_rel)
  sm._add_term(terms, "actions", envs_mdp.last_action)
  return ObservationGroupCfg(
    terms=terms, concatenate_terms=True, enable_corruption=False
  )


def apply_gencoord(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Apply supermimic's GenCoord edits (``gencoord_env_cfg``) to a tracking cfg in place."""
  cfg.commands["motion"].anchor_body_name = "pelvis"
  cfg.observations["actor"] = h12_sensor_actor_group()
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=sm.root_pos),
      "root_ori": ObservationTermCfg(func=sm.root_ori),
      "joint_pos": ObservationTermCfg(func=sm.joint_pos),
      "root_lin_vel": ObservationTermCfg(func=sm.root_lin_vel),
      "root_ang_vel": ObservationTermCfg(func=sm.root_ang_vel),
      "joint_vel": ObservationTermCfg(func=sm.joint_vel),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.observations["goal"] = sm._goal_obs_group()
  cfg.events = {
    name: term
    for name, term in cfg.events.items()
    if name in {"foot_friction", "base_com", "encoder_bias"}
  }
  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0
  cfg.terminations.pop("ee_body_pos", None)
  return cfg


def h12_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Return the SuperMimic GenCoord env cfg of the H1-2."""
  return apply_gencoord(h12_flat_tracking_env_cfg(play=play))


def _register(task_id: str, **kwargs) -> None:
  """Register a task, ignoring a second registration of the same id."""
  try:
    register_mjlab_task(task_id=task_id, **kwargs)
  except ValueError:
    pass


_register(
  TRACKING_TASK_ID,
  env_cfg=h12_flat_tracking_env_cfg(),
  play_env_cfg=h12_flat_tracking_env_cfg(play=True),
  rl_cfg=h12_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
_register(
  GENCOORD_TASK_ID,
  env_cfg=h12_gencoord_env_cfg(),
  play_env_cfg=h12_gencoord_env_cfg(play=True),
  rl_cfg=load_rl_cfg(TRACKING_TASK_ID),
)
