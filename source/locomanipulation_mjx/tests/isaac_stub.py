"""Main's task modules, importable without Isaac Lab: isaaclab's classes become empty ones, its pure-torch files
(utils/math.py, envs/mdp/rewards.py) are the real ones, from an Isaac Lab checkout (ISAACLAB_PATH, else ~/IsaacLab)."""
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

from locomanipulation_mjx.shared import GAME

ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", Path.home() / "IsaacLab")) / "source/isaaclab/isaaclab"
REAL = {"isaaclab.utils.math": ISAACLAB / "utils/math.py", "isaaclab_real_rewards": ISAACLAB / "envs/mdp/rewards.py",
        "isaaclab_real_observations": ISAACLAB / "envs/mdp/observations.py"}
STUBBED = ("isaaclab", "isaaclab_tasks", "isaacsim", "omni", "pxr", "carb", "warp", "trimesh")


class ManagerTermBase:
    def __init__(self, cfg, env):
        self.cfg, self._env, self.num_envs, self.device = cfg, env, env.num_envs, env.device


class SceneEntityCfg:  # the default argument SceneEntityCfg("robot"): every joint and body
    def __init__(self, name, **kw):
        self.name, self.joint_ids, self.body_ids = name, slice(None), slice(None)
        self.__dict__.update(kw)


class _Marker:  # FRAME_MARKER_CFG: drawing only
    def replace(self, **kw):
        return self

    copy = replace
    markers = {"frame": MagicMock()}


class _Meta(type):
    def __getattr__(cls, name):  # nested config classes (ArticulationCfg.InitialStateCfg) and markers' cfgs
        if name.startswith("__"):
            raise AttributeError(name)
        made = _class(name)
        setattr(cls, name, made)
        return made


def _class(name):
    return _Meta(name, (), {"__init__": lambda self, *a, **k: self.__dict__.update(k),
                            "replace": lambda self, **k: type(self)(**{**self.__dict__, **k})})


class _Stub(types.ModuleType):
    __path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        real = {"ManagerTermBase": ManagerTermBase, "SceneEntityCfg": SceneEntityCfg}
        if name in real:
            made = real[name]
        elif name.isupper():
            made = _Marker()
        elif name[0].islower():  # a decorator (configclass, generic_io_descriptor), with or without arguments
            made = lambda f=None, **k: f if f else (lambda x: x)  # noqa: E731
        else:
            made = _class(name)
        setattr(self, name, made)
        return made


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name in REAL:
            return importlib.util.spec_from_file_location(name, REAL[name])
        if name.split(".")[0] in STUBBED:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        if name in PACKAGES:  # main's packages, without their __init__ (which register the tasks)
            spec = importlib.machinery.ModuleSpec(name, self, is_package=True)
            spec.submodule_search_locations = [str(PACKAGES[name])]
            return spec
        return None

    def create_module(self, spec):
        return types.ModuleType(spec.name) if spec.name in PACKAGES else _Stub(spec.name)

    def exec_module(self, module):
        pass


ROOT = "locomanipulation_game"
TASK = f"{ROOT}.tasks.locomanip_marl"
PACKAGES = {ROOT: GAME, f"{ROOT}.assets": GAME / "assets", f"{ROOT}.tasks": GAME / "tasks",
            TASK: GAME / "tasks/locomanip_marl", f"{TASK}.mdp": GAME / "tasks/locomanip_marl/mdp"}


def available():
    return all(p.is_file() for p in REAL.values())


def load(name):
    """A module of the task ("mdp.rewards"), or "isaaclab_real_rewards"."""
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    return importlib.import_module(name if name in REAL else f"{TASK}.{name}")
