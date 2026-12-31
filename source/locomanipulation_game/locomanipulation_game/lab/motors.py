"""Isaac Lab 3.1+ actuator limit field helpers (maps effort_limit / effort_limit_sim to actuator_* / joint_*)."""

RENAMED = {"effort_limit": "actuator_effort_limit", "velocity_limit": "actuator_velocity_limit",
           "effort_limit_sim": "joint_effort_limit", "velocity_limit_sim": "joint_velocity_limit"}


def name(x: str) -> str:
    return RENAMED.get(x, x)


def make(cls, **kw):
    """Instantiate cls(**kw), translating short limit names to Isaac Lab 3.1+ actuator/joint limit fields."""
    return cls(**{name(k): v for k, v in kw.items()})


def limit(x, which: str = "effort_limit"):
    """Read a motor's or its cfg's limit tensor/value. A motor's is the tensor itself: writing to it changes the motor."""
    return getattr(x, name(which))
