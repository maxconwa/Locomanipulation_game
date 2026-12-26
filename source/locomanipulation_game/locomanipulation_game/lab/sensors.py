"""The torso IMU's sensor config in both versions."""


def imu_cfg(prim_path: str):
    """2.3's Imu. 3.x: robot.imu_reading takes orientation and angular velocity from the robot's link, so its sensor only keeps the frame's
    name for the exported config (evals/mujoco/common.py): Pva without accelerations, which Steel doesn't offer."""
    try:
        from isaaclab.sensors import PvaCfg
    except ImportError:
        from isaaclab.sensors import ImuCfg

        return ImuCfg(prim_path=prim_path, debug_vis=True)
    return PvaCfg(prim_path=prim_path, data_types=["pose", "velocity"])
