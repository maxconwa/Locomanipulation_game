"""An asset's or a sensor's state as Isaac Lab 2.3 gives it: torch tensors, quaternions w, x, y, z.

    d = data(env.scene["robot"])      # 2.3: the asset's own data; 3.x: a view of it
    d.root_quat_w, d.net_forces_w     # the same meaning under both

Written back through `pose_to_sim`: a pose holds a quaternion, 3.x's own functions want it x, y, z, w."""

# The same name with another meaning: 2.3's contact forces are the normal forces alone, 3.x's include friction.
RENAMED = {"net_forces_w": "net_normal_forces_w", "net_forces_w_history": "net_normal_forces_w_history",
           "force_matrix_w": "normal_force_matrix_w", "force_matrix_w_history": "normal_force_matrix_w_history"}
WXYZ, XYZW = [3, 0, 1, 2], [1, 2, 3, 0]


def quat_from_lab(x):
    """x, y, z, w -> w, x, y, z."""
    return x.roll(1, -1)  # 8 us; x[..., WXYZ] 28 us (4,096 robots, 5070 Ti)


def quat_to_lab(x):
    """w, x, y, z -> x, y, z, w."""
    return x.roll(-1, -1)


def _pose_columns(n, order):
    return [0, 1, 2, *(3 + i for i in order), *range(7, n)]


# 2.3 stores these when the asset is made; 3.x copies the simulator's values of the moment somebody first asks, which the startup events
# may have changed by then
COPIED_LATE = {"default_mass", "default_inertia", "default_joint_friction_coeff", "default_joint_viscous_friction_coeff",
               "default_joint_pos_limits"}


def nominal_gains(asset):
    """{"stiffness", "damping"}: (N, joints), the motors' configured gains, before any randomization: 2.3's default_joint_stiffness and
    default_joint_damping. 3.x's own hold the SIMULATOR's drive gains, 0 for every motor model that computes its torque itself."""
    if not hasattr(asset, "_nominal_gains"):
        from isaaclab.actuators import resolve_joint_parameter

        now = {k: getattr(asset.data, "joint_" + k).torch for k in ("stiffness", "damping")}
        gains = {k: v.clone() for k, v in now.items()}
        for motor in asset.actuators.values():
            for k, v in gains.items():
                ids = motor.joint_indices
                v[:, ids] = resolve_joint_parameter(getattr(motor.cfg, k), now[k][:, ids], motor.joint_names, len(v), v.device)
        asset._nominal_gains = gains
    return asset._nominal_gains


class View:
    """Read-only. A name of 2.3's that 3.x hasn't, or has with another meaning, raises AttributeError: nothing is guessed."""

    def __init__(self, source, asset=None):
        object.__setattr__(self, "_source", source)
        object.__setattr__(self, "_asset", asset)

    def __setattr__(self, name, value):
        raise AttributeError(f"{name}: a view is read-only; write through the asset's functions")

    def __getattr__(self, name):
        if name in COPIED_LATE:
            raise AttributeError(f"{name}: 3.x copies it at the first read, after the startup events; keep a copy of your own")
        if name.startswith(("root_link_vel", "root_link_lin_vel", "root_link_state")):
            raise AttributeError(f"{name}: PhysX 3.1 gives the centre of mass's velocity here; take the root's own from body_link_lin_vel_w")
        if name in ("default_joint_stiffness", "default_joint_damping"):
            if self._asset is None:
                raise AttributeError(f"{name}: ask through data(asset)")
            return nominal_gains(self._asset)[name.removeprefix("default_joint_")]
        x = getattr(self._source, RENAMED.get(name, name))
        if x is None:
            return None
        x = x.torch if hasattr(x, "torch") else x
        if "quat" in name:
            if x.shape[-1] != 4:
                raise ValueError(f"{name}: {tuple(x.shape)} is no quaternion")
            return quat_from_lab(x)
        if "pose" in name or name.endswith(("state", "state_w")):
            if x.shape[-1] not in (7, 13):
                raise ValueError(f"{name}: {tuple(x.shape)} is neither a pose nor a state")
            return x[..., _pose_columns(x.shape[-1], WXYZ)]
        return x


def is_new(source) -> bool:
    """3.x's data holds its arrays in a wrapper with .torch; 2.3's are torch tensors. Asked of the class that holds them."""
    return any(c.__module__.startswith(("isaaclab.assets", "isaaclab.sensors")) and "Base" in c.__name__ for c in type(source).__mro__)


def data(asset):
    """asset.data (2.3) or a View of it (3.x)."""
    d = asset.data
    return View(d, asset) if is_new(d) else d


def pose_to_sim(asset, pose, env_ids=None):
    """asset.write_root_pose_to_sim with pose[:, 3:7] w, x, y, z."""
    if is_new(asset.data):
        pose = pose[..., _pose_columns(7, XYZW)]
    asset.write_root_pose_to_sim(pose, env_ids=env_ids)
