"""The H1-2 with Magpie grippers: joint and link names, its stance, its PD actuators and the action scales that go
with them.

Gains, stance and command behaviour copy Unitree's sport mode (h1_ai_sport 1.2.0.0), read from its /lowcmd and
/lowstate in recordings of the robot walking under it.
"""

import os
from collections.abc import Callable
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

from locomanipulation_game.lab import motors
from locomanipulation_game.lab.usd import marks_on_meshes, mass_on_frames, soles

from .h1_2_colliders import COLLIDER_SETS, add_colliders
from .h1_2_dynamics import load_armatures

# repo_root/source/locomanipulation_game/locomanipulation_game/assets/h1_2.py
REPO_ROOT = Path(__file__).resolve().parents[4]
CL_ASSETS_DIR = Path(os.environ.get("CL_ASSETS_DIR", REPO_ROOT / "third_party" / "CL_Assets"))
H1_2_MAGPIE_USD = CL_ASSETS_DIR / "isaac_assets/robots/h1_2_magpie/h1_2_magpie.usd"

FOOT_LINK_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]
ANKLE_JOINT_NAMES = ["left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_ankle_roll_joint", "right_ankle_roll_joint"]
KNEE_LINK_NAMES = ["left_knee_link", "right_knee_link"]

# Unitree LowCmd motor order (H1_2_JointIndex in unitree_sdk2_python's h1_2 example).
# Actions and observations use preserve_order=True on these lists: do not reorder.
LOWER_JOINT_NAMES = [
    "left_hip_yaw_joint", "left_hip_pitch_joint", "left_hip_roll_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_yaw_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]
LOWER_LINK_NAMES = [
    "left_hip_yaw_link", "left_hip_pitch_link", "left_hip_roll_link",
    "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
    "right_hip_yaw_link", "right_hip_pitch_link", "right_hip_roll_link",
    "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
]
ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
ARM_LINK_NAMES = [
    "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
    "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
    "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
    "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
]
TORSO_JOINT_NAME = "torso_joint"
TORSO_LINK_NAME = "torso_link"
UPPER_JOINT_NAMES = [TORSO_JOINT_NAME] + ARM_JOINT_NAMES
PELVIS_LINK_NAME = "pelvis"
FINGER_LINK_NAMES = ["lg_left_finger", "lg_right_finger", "rg_left_finger", "rg_right_finger"]

ALL_JOINTS_NAMES = LOWER_JOINT_NAMES + [TORSO_JOINT_NAME] + ARM_JOINT_NAMES
ALL_LINKS_NAMES = [PELVIS_LINK_NAME] + LOWER_LINK_NAMES + [TORSO_LINK_NAME] + ARM_LINK_NAMES + FINGER_LINK_NAMES
# The links that collide, with the colliders "full" (h1_2_colliders.py). With "old" the hip yaw, ankle pitch and wrist yaw
# links have no shape, and their self-contact sensors read 0.
COLLISION_LINK_NAMES = list(ALL_LINKS_NAMES)
# Must stay a pattern: the hinge count depends on the Magpie USD.
GRIPPER_JOINTS = ["[lr]g_.*_hinge_.*"]

# Sport mode's stance: hip pitch and knee are the measured angles' medians over its 4 min of standing in the bags,
# both legs averaged (L/R hip pitch -0.381/-0.369, knee 0.694/0.700; hip yaw and roll about 0). The ankle pitch puts
# the foot flat under a level pelvis (hip + knee + ankle = 0): sport mode stands level (0.2 deg), and its measured
# ankles (-0.364/-0.432) would tilt the foot 4 deg, an offset of the real ankle reading. Walking, its gait-cycle mean
# is close: knee 0.74, hip pitch -0.39. The pelvis then stands STANCE_PELVIS_HEIGHT above the ground (forward
# kinematics on CL_Assets' h1_2 MJCF).
STANCE_PELVIS_HEIGHT = 0.9798
# The knee links' horizontal distance in the stance (the same forward kinematics); the feet are as far apart.
STANCE_KNEE_DISTANCE = 0.326
SOLES = ("mesh", "points")


@sim_utils.clone
def spawn_h1_2(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Isaac Lab's spawn_from_usd, with h1_2_colliders' added shapes and excluded pairs if cfg.colliders is "full"."""
    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    if cfg.colliders not in COLLIDER_SETS:
        raise ValueError(f"colliders {cfg.colliders!r}: one of {COLLIDER_SETS}")
    if cfg.colliders == "full":
        add_colliders(prim)
    if motors.NEW:  # Isaac Lab 3.x: Newton needs the marks on the meshes; 2.3's PhysX keeps the USD as it is
        marks_on_meshes(prim)
        mass_on_frames(prim)
    if cfg.soles not in SOLES:
        raise ValueError(f"soles {cfg.soles!r}: one of {SOLES}")
    if cfg.soles == "points":
        from locomanipulation_game.lab.newton import soles_meet_ground

        soles(prim)
        soles_meet_ground()
    return prim


@configclass
class H12UsdFileCfg(sim_utils.UsdFileCfg):
    func: Callable = spawn_h1_2
    # set by the env cfg's colliders (LocoManipMarlEnvCfg.sync_derived)
    colliders: str = "full"
    # "points" (MJWarp and Steel; lab/newton.py's settings): six small spheres under each foot meet the ground in place of its mesh
    soles: str = "mesh"


_SPAWN_CFG = H12UsdFileCfg(
    usd_path=str(H1_2_MAGPIE_USD),
    activate_contact_sensors=True,
    visual_material=sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.1, 0.1, 0.1),  # matches the URDF's "dark"
        metallic=0.3,
        roughness=0.5,
    ),
    rigid_props=sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        retain_accelerations=False,
        linear_damping=0.0,
        angular_damping=0.0,
        max_linear_velocity=1000.0,
        max_angular_velocity=1000.0,
        max_depenetration_velocity=1.0,
    ),
    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=True,
        solver_position_iteration_count=4,
        solver_velocity_iteration_count=4,
    ),
)

_INIT_STATE = ArticulationCfg.InitialStateCfg(
    pos=(0.0, 0.0, STANCE_PELVIS_HEIGHT),
    joint_pos={
        ".*_hip_yaw_joint": 0.0,
        ".*_hip_roll_joint": 0.0,
        ".*_hip_pitch_joint": -0.375,
        ".*_knee_joint": 0.697,
        ".*_ankle_pitch_joint": -0.322,
        ".*_ankle_roll_joint": 0.0,
        "torso_joint": 0.0,
        ".*_shoulder_pitch_joint": 0.0,
        ".*_shoulder_roll_joint": 0.0,
        ".*_shoulder_yaw_joint": 0.0,
        ".*_elbow_joint": 0.0,
        ".*_wrist_.*_joint": 0.0,
        "[lr]g_.*_hinge_.*": 0.0,   # jaws open; passive links at rest
    },
    joint_vel={".*": 0.0},
)


_MEASURED_ARMATURES = load_armatures()


def _pd(joint_names_expr, effort, velocity, stiffness, damping, armature=None) -> IdealPDActuatorCfg:
    """Explicit PD: the torque kp (target - q) - kd qd computed at every physics step and clipped at the effort limit
    (the robot's motor PD, not PhysX's implicit drive). Uses measured per-joint armatures from h1_2_joint_dynamics.yaml
    by default (ankles ~0.06, knees ~0.05, hips/torso ~0.03-0.04, elbows ~0.02, wrists 0.003-0.0075)."""
    if armature is None:
        armature = {j: _MEASURED_ARMATURES.get(j, 0.01) for j in joint_names_expr}
    return motors.make(IdealPDActuatorCfg, joint_names_expr=joint_names_expr, effort_limit=effort, effort_limit_sim=effort,
                       velocity_limit=velocity, velocity_limit_sim=velocity, stiffness=stiffness, damping=damping,
                       armature=armature)


# Torque-matched RL PD gains (stiffness Nm/rad, damping Nm s/rad), tuned from Unitree sport mode's /lowcmd via the
# 50k-step sequential sweep (sweep3_refined) and re-damped for the 2026-12-16 SysID measured armatures
# (assets/h1_2_joint_dynamics.yaml):
#   - ankle roll kd 0.4 -> 1.5 (zeta 0.13 -> 0.48 at measured linkage I=0.060 kg m^2; stops 20-cycle ankle ringing);
#   - ankle pitch kd 1.8 -> 2.6 (zeta 0.47 -> 0.67 at I=0.063 kg m^2);
#   - hip kd 5.5 -> 7.0, knee kd 7.5 -> 8.5 (restores swing/stance damping under measured armatures);
#   - torso softened 500/6 -> 300/10 (zeta 0.27 -> 0.49; ARMS_RESIDUAL_SCALE scaled 0.04 -> 1/15 to keep 20 Nm);
#   - all gains remain strictly inside golem_safety's kp_max=500, kd_max=30 (evals/common/test_pd_damping.py).
_ACTUATORS = {
    "legs": _pd(LOWER_JOINT_NAMES[:4] + LOWER_JOINT_NAMES[6:10],
                {".*_hip_.*_joint": 200.0, ".*_knee_joint": 300.0}, {".*_hip_.*_joint": 23.0, ".*_knee_joint": 14.0},
                {".*_hip_.*_joint": 200.0, ".*_knee_joint": 300.0}, {".*_hip_.*_joint": 7.0, ".*_knee_joint": 8.5}),
    "feet": _pd(ANKLE_JOINT_NAMES, {".*_ankle_pitch_joint": 60.0, ".*_ankle_roll_joint": 40.0}, 9.0,
                {".*_ankle_pitch_joint": 60.0, ".*_ankle_roll_joint": 40.0},
                {".*_ankle_pitch_joint": 2.6, ".*_ankle_roll_joint": 1.5}),
    "torso": _pd([TORSO_JOINT_NAME], 200.0, 23.0, {"torso_joint": 300.0}, {"torso_joint": 10.0}),
    "arms": _pd(ARM_JOINT_NAMES,
                {".*_shoulder_pitch_joint": 40.0, ".*_shoulder_roll_joint": 40.0, ".*_shoulder_yaw_joint": 18.0,
                 ".*_elbow_joint": 18.0, ".*_wrist_.*_joint": 19.0},
                {".*_shoulder_pitch_joint": 9.0, ".*_shoulder_roll_joint": 9.0, ".*_shoulder_yaw_joint": 20.0,
                 ".*_elbow_joint": 20.0, ".*_wrist_.*_joint": 31.4},
                {".*_shoulder_pitch_joint": 160.0, ".*_shoulder_roll_joint": 160.0, ".*_shoulder_yaw_joint": 80.0,
                 ".*_elbow_joint": 80.0, ".*_wrist_.*_joint": 20.0},
                {".*_shoulder_pitch_joint": 4.5, ".*_shoulder_roll_joint": 4.5, ".*_shoulder_yaw_joint": 2.0,
                 ".*_elbow_joint": 2.0, ".*_wrist_.*_joint": 1.0}),  # wrist kd 1.0: zeta 0.86-1.76 under measured I
    # Locked open by stiff implicit drives, which hold each hinge at default in place of the missing linkage
    # constraint (an explicit PD at 2 ms would not hold them stably).
    "grippers": motors.make(
        ImplicitActuatorCfg, joint_names_expr=GRIPPER_JOINTS,
        effort_limit_sim=10.0,   # from the URDF
        velocity_limit_sim=3.14,
        stiffness=100.0,
        damping=5.0,
        armature=0.01,
    ),
}

# Action scales (rad of joint target per action unit), proportionally matched to _ACTUATORS so kp * scale preserves
# exact torque authority (hip 50 Nm, knee 75 Nm, ankle pitch/roll 10 Nm; torso 20 Nm, shoulders 12 Nm, elbow 8 Nm,
# wrists 4 Nm).
LEGS_ACTION_SCALE = {".*_hip_.*_joint": 0.25, ".*_knee_joint": 0.25, ".*_ankle_pitch_joint": 1.0 / 6.0,
                     ".*_ankle_roll_joint": 0.25}
# the upper body's (torso + arms) residual on its base controller's target
ARMS_RESIDUAL_SCALE = {"torso_joint": 1.0 / 15.0, ".*_shoulder_pitch_joint": 0.075, ".*_shoulder_roll_joint": 0.075,
                       ".*_shoulder_yaw_joint": 0.15, ".*_elbow_joint": 0.1, ".*_wrist_.*_joint": 0.2}

H1_2_MAGPIE_CFG = ArticulationCfg(
    spawn=_SPAWN_CFG,
    init_state=_INIT_STATE,
    soft_joint_pos_limit_factor=0.9,
    actuators=_ACTUATORS,
)
if motors.NEW:  # Isaac Lab 3.x: 2.3's order of joints and links in every engine
    H1_2_MAGPIE_CFG.joint_ordering = "physx"
    H1_2_MAGPIE_CFG.body_ordering = [  # 3.x's "physx" has three of the torso's links in another order
        "pelvis", "left_hip_yaw_link", "right_hip_yaw_link", "torso_link", "left_hip_pitch_link",
        "right_hip_pitch_link", "head_camera_link", "imu_link", "left_shoulder_pitch_link", "livox_link", "logo_link",
        "right_shoulder_pitch_link", "left_hip_roll_link", "right_hip_roll_link", "left_shoulder_roll_link",
        "right_shoulder_roll_link", "left_knee_link", "right_knee_link", "left_shoulder_yaw_link",
        "right_shoulder_yaw_link", "left_ankle_pitch_link", "right_ankle_pitch_link", "left_elbow_link",
        "right_elbow_link", "left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_roll_link",
        "right_wrist_roll_link", "left_wrist_pitch_link", "right_wrist_pitch_link", "left_wrist_yaw_link",
        "right_wrist_yaw_link", "left_grasp_frame", "left_graspgenx_frame", "lg_mount", "rg_mount", "right_grasp_frame",
        "right_graspgenx_frame", "lg_base_bot", "rg_base_bot", "lg_base_top", "rg_base_top", "lg_left_crank",
        "lg_right_crank", "rg_left_crank", "rg_right_crank", "lg_left_finger", "lg_right_finger", "rg_left_finger",
        "rg_right_finger", "lg_left_rocker", "lg_right_rocker", "rg_left_rocker", "rg_right_rocker"]
