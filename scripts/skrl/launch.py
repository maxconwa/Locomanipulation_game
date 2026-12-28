"""Starting a script in both versions. 2.3: Isaac Sim's app and Hydra as ever. 3.x: no app; --engine picks PhysX, MJWarp or Steel."""
import importlib.metadata
import sys

ENGINES = ("physx", "mjwarp", "steel")  # lab/engines.py has their settings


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
    parser.add_argument("--engine", choices=ENGINES, required=True, help="The physics engine (Isaac Lab 3.x).")
    parser.add_argument("--headless", action="store_true", help="Always, under 3.x.")
    parser.add_argument("--device", default="cuda:0")
    args, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return args, rest, None


def use(env_cfg, engine: str):
    """3.x: this engine, with its block of settings (lab/engines.py)."""
    from locomanipulation_game.lab.engines import physics

    env_cfg.engine, env_cfg.sim.physics = engine, physics(engine)


def task_config(task: str, agent_entry: str, args):
    """Decorator: main(env_cfg, agent_cfg) with the Hydra overrides applied."""
    if not is_3x():
        from isaaclab_tasks.utils.hydra import hydra_task_config

        return hydra_task_config(task, agent_entry)
    from isaaclab_tasks.utils.hydra import resolve_task_config

    def wrap(main):
        def run():
            env_cfg, agent_cfg = resolve_task_config(task, agent_entry)
            use(env_cfg, args.engine)
            print(f"[INFO] Isaac Lab {importlib.metadata.version('isaaclab')}, engine {args.engine}")
            return main(env_cfg, agent_cfg)
        return run
    return wrap
