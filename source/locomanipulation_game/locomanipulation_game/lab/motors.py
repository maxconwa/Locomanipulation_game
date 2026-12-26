"""The motors' limits by 2.3's names. 3.x tells the motor model's limits from the joint's in the simulator by other names; the
meaning is the same: effort_limit clips the motor's torque, effort_limit_sim is the simulator's own bound on the joint."""
from isaaclab.actuators import IdealPDActuatorCfg

RENAMED = {"effort_limit": "actuator_effort_limit", "velocity_limit": "actuator_velocity_limit",
           "effort_limit_sim": "joint_effort_limit", "velocity_limit_sim": "joint_velocity_limit"}
NEW = "actuator_effort_limit" in getattr(IdealPDActuatorCfg, "__dataclass_fields__", ())


def name(x: str) -> str:
    return RENAMED.get(x, x) if NEW else x


def make(cls, **kw):
    """cls(**kw), kw with 2.3's names."""
    return cls(**{name(k): v for k, v in kw.items()})


def limit(x, which: str = "effort_limit"):
    """A motor's or its cfg's limit by 2.3's name. A motor's is the tensor itself: writing to it changes the motor."""
    return getattr(x, name(which))
