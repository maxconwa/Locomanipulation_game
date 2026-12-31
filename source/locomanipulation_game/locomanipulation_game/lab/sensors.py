"""The torso IMU's sensor config in Isaac Lab 3.1+."""


def imu_cfg(prim_path: str):
    """robot.imu_reading takes orientation and angular velocity from imu_link directly, so the sensor only keeps the
    frame's name for the exported config (evals/deploy/export_cfg.py): Pva without accelerations."""
    from isaaclab.sensors import PvaCfg

    return PvaCfg(prim_path=prim_path, data_types=["pose", "velocity"])
