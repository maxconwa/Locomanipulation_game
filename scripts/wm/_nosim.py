"""Make `locomanipulation_game.wm` importable without Isaac: the package's __init__ registers the Isaac tasks (and so
needs the simulator), so the model-side scripts and tests register a bare package object for it instead and import
only the wm modules. Import this module before any `locomanipulation_game.wm` import."""

import os
import sys
import types

_PKG = os.path.join(os.path.dirname(__file__), "..", "..", "source", "locomanipulation_game", "locomanipulation_game")
if "locomanipulation_game" not in sys.modules:
    _mod = types.ModuleType("locomanipulation_game")
    _mod.__path__ = [os.path.abspath(_PKG)]
    sys.modules["locomanipulation_game"] = _mod
