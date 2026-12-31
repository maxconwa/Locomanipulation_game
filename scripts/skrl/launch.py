"""Starting an Isaac Lab 3.1+ script: --engine picks PhysX, MJWarp, or Steel."""
import importlib.metadata
import sys

ENGINES = ("physx", "mjwarp", "steel")  # lab/engines.py has their settings


def engine_of(argv) -> str | None:
    """--engine's value in a command line, before the parser knows the argument."""
    for i, a in enumerate(argv):
        if a == "--engine" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--engine="):
            return a.split("=", 1)[1]
    return None


def start(parser, default_engine: str | None = None):
    """Parse CLI args for Isaac Lab 3.1+, leaving Hydra overrides in sys.argv. Returns (args, rest)."""
    parser.add_argument(
        "--engine", choices=ENGINES, required=default_engine is None, default=default_engine,
        help="The physics engine (Isaac Lab 3.1+).",
    )
    parser.add_argument("--headless", action="store_true", help="Headless mode.")
    parser.add_argument("--device", default="cuda:0")
    args, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return args, rest


def use(env_cfg, engine: str):
    """Apply this engine's block of settings (lab/engines.py)."""
    from locomanipulation_game.lab.engines import physics

    env_cfg.engine, env_cfg.sim.physics = engine, physics(engine)


def task_config(task: str, agent_entry: str, args):
    """Decorator: main(env_cfg, agent_cfg) with Hydra overrides and --engine applied."""
    from isaaclab_tasks.utils.hydra import resolve_task_config

    def wrap(main):
        def run():
            env_cfg, agent_cfg = resolve_task_config(task, agent_entry)
            use(env_cfg, args.engine)
            print(f"[INFO] Isaac Lab {importlib.metadata.version('isaaclab')}, engine {args.engine}")
            return main(env_cfg, agent_cfg)
        return run
    return wrap
