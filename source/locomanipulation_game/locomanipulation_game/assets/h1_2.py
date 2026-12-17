"""The H1-2 with Magpie grippers: joint and link names, its stance, its PD actuators and the action scales that go
with them.

Gains, stance and command behaviour copy Unitree's sport mode (h1_ai_sport 1.2.0.0), read from its /lowcmd and
/lowstate in recordings of the robot walking under it.
"""

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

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
# Real bodies (they move and have mass) with no collision geometry in the USD.
NO_COLLIDER_LINK_NAMES = [
    "left_hip_yaw_link", "right_hip_yaw_link",
    "left_ankle_pitch_link", "right_ankle_pitch_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
]
COLLISION_LINK_NAMES = [n for n in ALL_LINKS_NAMES if n not in NO_COLLIDER_LINK_NAMES]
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
_SPAWN_CFG = sim_utils.UsdFileCfg(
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
    return IdealPDActuatorCfg(joint_names_expr=joint_names_expr, effort_limit=effort, effort_limit_sim=effort,
                              velocity_limit=velocity, velocity_limit_sim=velocity, stiffness=stiffness,
                              damping=damping, armature=armature)


# Torque-matched RL PD gains (stiffness Nm/rad, damping Nm s/rad), tuned from Unitree sport mode's /lowcmd via a
# 50k-step (seed=42) sequential sweep (sweep0_baseline vs sweep1_soft_arms vs sweep2_soft_arms_and_legs vs
# sweep3_refined):
#   - legs/feet softened ~20-25% with slightly higher damping (hip 200/5.5, knee 300/7.5, ankle pitch 60/1.8) to cut
#     stepping torso roll sd by ~29% (1.93 vs 2.71 deg), improve yaw turn ratio (0.930 vs 0.714) and walking arm
#     tracking, and reduce training fall rate by ~30% without sweep2's (150/200/50) knee sag or standing wobble;
#   - 40 Nm shoulders softened from 250/400 to 160/4.5 to cut arm torque e-stop trips by ~45% (5.92 vs 10.67/step)
#     without sweep1's (100/2.5) gravity-sag and walking-sway regression.
_ACTUATORS = {
    "legs": _pd(LOWER_JOINT_NAMES[:4] + LOWER_JOINT_NAMES[6:10],
                {".*_hip_.*_joint": 200.0, ".*_knee_joint": 300.0}, {".*_hip_.*_joint": 23.0, ".*_knee_joint": 14.0},
                {".*_hip_.*_joint": 200.0, ".*_knee_joint": 300.0}, {".*_hip_.*_joint": 5.5, ".*_knee_joint": 7.5}),
    "feet": _pd(ANKLE_JOINT_NAMES, {".*_ankle_pitch_joint": 60.0, ".*_ankle_roll_joint": 40.0}, 9.0,
                {".*_ankle_pitch_joint": 60.0, ".*_ankle_roll_joint": 40.0},
                {".*_ankle_pitch_joint": 1.8, ".*_ankle_roll_joint": 0.4}),
    # torso kp 500, not sport mode's 600: golem_safety's kp_max is 500, so the robot runs it at 500 anyway
    "torso": _pd([TORSO_JOINT_NAME], 200.0, 23.0, {"torso_joint": 500.0}, {"torso_joint": 6.0}),
    "arms": _pd(ARM_JOINT_NAMES,
                {".*_shoulder_pitch_joint": 40.0, ".*_shoulder_roll_joint": 40.0, ".*_shoulder_yaw_joint": 18.0,
                 ".*_elbow_joint": 18.0, ".*_wrist_.*_joint": 19.0},
                {".*_shoulder_pitch_joint": 9.0, ".*_shoulder_roll_joint": 9.0, ".*_shoulder_yaw_joint": 20.0,
                 ".*_elbow_joint": 20.0, ".*_wrist_.*_joint": 31.4},
                {".*_shoulder_pitch_joint": 160.0, ".*_shoulder_roll_joint": 160.0, ".*_shoulder_yaw_joint": 80.0,
                 ".*_elbow_joint": 80.0, ".*_wrist_.*_joint": 20.0},
                {".*_shoulder_pitch_joint": 4.5, ".*_shoulder_roll_joint": 4.5, ".*_shoulder_yaw_joint": 2.0,
                 ".*_elbow_joint": 2.0, ".*_wrist_.*_joint": 1.0}),  # wrist kd 1.0, not 0.5: suspected of the arms' pre-pose shake
    # Locked open by stiff implicit drives, which hold each hinge at default in place of the missing linkage
    # constraint (an explicit PD at 2 ms would not hold them stably).
    "grippers": ImplicitActuatorCfg(
        joint_names_expr=GRIPPER_JOINTS,
        effort_limit_sim=10.0,   # from the URDF
        velocity_limit_sim=3.14,
        stiffness=100.0,
        damping=5.0,
        armature=0.01,
    ),
}

# Action scales (rad of joint target per action unit), proportionally matched to _ACTUATORS so kp * scale preserves
# exact torque authority (hip 50 Nm, knee 75 Nm, ankle pitch/roll 10 Nm; shoulders 12 Nm, elbow 8 Nm, wrists 4 Nm).
LEGS_ACTION_SCALE = {".*_hip_.*_joint": 0.25, ".*_knee_joint": 0.25, ".*_ankle_pitch_joint": 1.0 / 6.0,
                     ".*_ankle_roll_joint": 0.25}
# the upper body's (torso + arms) residual on its base controller's target
ARMS_RESIDUAL_SCALE = {"torso_joint": 0.04, ".*_shoulder_pitch_joint": 0.075, ".*_shoulder_roll_joint": 0.075,
                       ".*_shoulder_yaw_joint": 0.15, ".*_elbow_joint": 0.1, ".*_wrist_.*_joint": 0.2}

H1_2_MAGPIE_CFG = ArticulationCfg(
    spawn=_SPAWN_CFG,
    init_state=_INIT_STATE,
    soft_joint_pos_limit_factor=0.9,
    actuators=_ACTUATORS,
)
