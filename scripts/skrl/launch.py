"""Starting a script in both versions. 2.3: Isaac Sim's app and Hydra as ever. 3.x: no app; --engine picks PhysX, MJWarp or Steel."""
import importlib.metadata
import sys

ENGINES = {"physx": "ovphysx", "mjwarp": "newton_mjwarp", "steel": "newton_steel"}


def is_3x() -> bool:
    try:  # 3.x's configs know physics presets
        import isaaclab_newton  # noqa: F401
        return True
    except ImportError:
        return False


def engine_of(argv) -> str | None:
    """--engine's value in a command line, before the parser knows the argument (None: not given, 2.3)."""
    for i, a in enumerate(argv):
        if a == "--engine" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--engine="):
            return a.split("=", 1)[1]
    return None


def start(parser):
    """The arguments, what is left for Hydra, and the app (None under 3.x)."""
    if not is_3x():
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(parser)
        args, rest = parser.parse_known_args()
        sys.argv = [sys.argv[0]] + rest
        return args, rest, AppLauncher(args).app
    parser.add_argument("--engine", choices=list(ENGINES), required=True, help="The physics engine (Isaac Lab 3.x).")
    parser.add_argument("--headless", action="store_true", help="Always, under 3.x.")
    parser.add_argument("--device", default="cuda:0")
    args, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return args, rest, None


def physics(engine: str):
    """Isaac's settings for walking on rough ground, one MuJoCo or Steel step per physics step (sim.dt)."""
    from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

    presets = RoughPhysicsCfg()
    cfg = getattr(presets, ENGINES[engine], None) or presets.default
    if hasattr(cfg, "num_substeps"):
        cfg.num_substeps = 1
    if engine == "physx":  # 2.3's settings; Isaac 3.1 has True and PhysX's default
        cfg.enable_external_forces_every_iteration, cfg.bounce_threshold_velocity = False, 0.5
    if engine == "steel":  # Isaac's 192 were too few for our robot once in the first 100 steps of 4,096 robots (201 asked for)
        cfg.solver_cfg.articulation_constraint_max = 320
        cfg.solver_cfg.enable_joint_velocity_limits = True  # off in Isaac's preset; PhysX has our joints' limits always
        cfg.default_shape_cfg.margin = 0.0  # Isaac's 0.01 m makes every shape thicker; the soles stand on spheres of 5 mm
    name = type(getattr(cfg, "solver_cfg", None) or cfg).__name__
    if name != {"physx": "OvPhysxCfg", "mjwarp": "MJWarpSolverCfg", "steel": "SteelSolverCfg"}[engine]:
        raise RuntimeError(f"--engine {engine} gave {name}")
    return cfg


def task_config(task: str, agent_entry: str, args):
    """Decorator: main(env_cfg, agent_cfg) with the Hydra overrides applied."""
    if not is_3x():
        from isaaclab_tasks.utils.hydra import hydra_task_config

        return hydra_task_config(task, agent_entry)
    from isaaclab_tasks.utils.hydra import resolve_task_config

    def wrap(main):
        def run():
            env_cfg, agent_cfg = resolve_task_config(task, agent_entry)
            env_cfg.sim.physics = physics(args.engine)
            if args.engine != "physx":
                from locomanipulation_game.lab import newton

                newton.settings(env_cfg)
            print(f"[INFO] Isaac Lab {importlib.metadata.version('isaaclab')}, engine {args.engine}")
            return main(env_cfg, agent_cfg)
        return run
    return wrap
