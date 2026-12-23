"""The random streams of the MuJoCo evals that score many robots (the scorecards and the crouch test).

    "independent"  each stream (STREAMS) of each robot has its own generator, from (seed, stream, robot): two seeds share no
                   commands, robot starts or goals
    "offset"       the results from before 2026-12-23: robot e from seed + e and its goals from seed + 10,000 + e, so of N
                   robots, seeds s and s + 1 share N - 1. Their spread is not that of independent robots; seeds N or more
                   apart share none (but keep them under 10,000 apart)

--seeding sets the process's scheme (and its workers' and subprocesses', through the environment). "independent" is in the
conditions and the file name (_ind); "offset" adds nothing, so the earlier results keep their hash and file."""

from __future__ import annotations

import argparse
import os

import numpy as np

ENV = "LMG_EVAL_SEEDING"
SCHEMES = ("independent", "offset")
STREAMS = {"commands": 0, "robot": 1, "goals": 2}
_OFFSET = {"commands": 0, "robot": 0, "goals": 10_000}


def selected() -> str:
    """The process's scheme: --seeding's, "independent" without one."""
    scheme = os.environ.get(ENV, "independent")
    if scheme not in SCHEMES:
        raise ValueError(f"seeding {scheme!r}: one of {SCHEMES}")
    return scheme


def rng(seed: int, stream: str, robot: int = 0) -> np.random.Generator:
    """The generator of a stream (STREAMS) of a robot; the commands are one stream for all robots (robot 0)."""
    if selected() == "offset":
        return np.random.default_rng(seed + _OFFSET[stream] + robot)
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(STREAMS[stream], robot)))


def condition() -> dict:
    """The conditions entry: {"seeding": "independent"}, nothing with "offset"."""
    return {} if selected() == "offset" else {"seeding": selected()}


def suffix() -> str:
    """The file-name suffix, the last one: _ind, nothing with "offset"."""
    return "" if selected() == "offset" else "_ind"


class _Select(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        os.environ[ENV] = values
        setattr(namespace, self.dest, values)


def add_argument(p):
    p.add_argument("--seeding", action=_Select, choices=SCHEMES, default=selected(),
                   help="independent: no two seeds share commands, robots or goals; offset: as before 2026-12-23, where"
                        " neighbouring seeds share all but one robot (to reproduce earlier results).")
