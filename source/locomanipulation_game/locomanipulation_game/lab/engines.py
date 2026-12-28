"""Everything that differs between the physics engines: one block of settings each, and the two functions that apply a block.

launch.py calls physics(), the env ready(); nothing else in the task asks which engine runs. The robot, its feet, the friction, the
motors and the joint speed are the same in all three (locomanip_marl_env_cfg.py: feet, one_friction, one_joint_speed)."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Engine:
    preset: str  # Isaac's settings for walking on rough ground, by their name in RoughPhysicsCfg
    solver: str  # the config's class this must give
    options: dict = field(default_factory=dict)  # changes to the preset
    hold: float | None = None  # Newton: a shape holds this many times its friction and the ground none, so that a contact has the shape's
    firm_joints: bool = False  # MuJoCo's own joint stops, and speeds cut to their limits after each step (newton.firm_joints)


ENGINES = {
    "physx": Engine("ovphysx", "OvPhysxCfg", {
        "enable_external_forces_every_iteration": False, "bounce_threshold_velocity": 0.5}),  # 2.3's; Isaac 3.1 has True and PhysX's default
    "mjwarp": Engine("newton_mjwarp", "MJWarpSolverCfg", {
        "num_substeps": 1}, hold=1.0, firm_joints=True),  # a contact has the larger of two frictions
    "steel": Engine("newton_steel", "SteelSolverCfg", {
        "num_substeps": 1,
        "solver_cfg.articulation_constraint_max": 320,  # Isaac's 192 were too few once in 100 steps of 4,096 robots (201)
        "solver_cfg.enable_joint_velocity_limits": True,  # off in Isaac's preset
        "default_shape_cfg.margin": 0.0}, hold=2.0),  # Isaac's 0.01 m thickens every shape; a contact has the mean of two frictions
}


def physics(engine: str):
    """The engine's physics config: its preset with the block's changes."""
    from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

    block, presets = ENGINES[engine], RoughPhysicsCfg()
    cfg = getattr(presets, block.preset, None) or presets.default
    for path, value in block.options.items():
        *parents, name = path.split(".")
        at = cfg
        for parent in parents:
            at = getattr(at, parent)
        if not hasattr(at, name):
            raise AttributeError(f"{engine}: Isaac's settings have no {path}")
        setattr(at, name, value)
    made = type(getattr(cfg, "solver_cfg", None) or cfg).__name__
    if made != block.solver:
        raise RuntimeError(f"--engine {engine} gave {made}")
    return cfg


def ready(env):
    """Once, after the startup draws and the joints' limits: what a block asks of the running simulation."""
    block = ENGINES[env.cfg.engine]
    if block.hold is not None:
        from .newton import hold_friction

        hold_friction(env.sim.backend_manager, block.hold)
    if block.firm_joints:
        from .newton import firm_joints

        firm_joints(env.sim.backend_manager)
    print(f"[INFO] engine {env.cfg.engine}: {block}", flush=True)
