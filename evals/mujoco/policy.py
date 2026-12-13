"""Exported policies in MuJoCo: the actors (TorchScript, LSTM state carried), an export per checkpoint (cached), and
the settings of two exports run together (the legs of one, the arms of another).

An export (scripts/skrl/export_marl.py) always holds both legs.pt and arms.pt; which actors run is the caller's
choice. Two exports together: the legs' settings from the legs export, the arms' from the arms export (ARMS_KEYS;
kp, kd, target limits and the reward share's range from the export that owns the joint or the agent); the settings
both bodies live by (SHARED_KEYS) must be equal, or the combination is refused with the difference.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from . import common as C

ARMS_KEYS = ("arms", "arm_goals", "arm_goal_sampler", "arm_ik", "arm_residual_scales", "arms_obs_terms", "rest_pose")
SHARED_KEYS = ("control_dt", "imu", "gait_period", "default_joint_pos", "command_filter_tau", "zero_cmd_eps",
               "clip_actions", "target_margin", "torque_headroom")
ARM_JOINTS = range(13, 27)
UPPER_JOINTS = range(12, 27)  # torso_joint and the arms: the arms agent's joints in a run with the torso unlocked


class Recurrent:
    """An exported actor (an LSTM, export_marl.py) called as actor(obs[None]) -> action[None], carrying its state."""

    def __init__(self, net):
        self.net = net
        self.h = torch.zeros(net.num_layers, 1, net.hidden_size)
        self.c = torch.zeros_like(self.h)

    def __call__(self, x):
        a, self.h, self.c = self.net(x, self.h, self.c)
        return a

    def reset_state(self):
        self.h.zero_()
        self.c.zero_()

    def state_norm(self) -> float:
        return float(self.c.abs().mean())


def actor(export_dir: str | Path, agent: str) -> Recurrent:
    return Recurrent(torch.jit.load(os.path.join(str(export_dir), f"{agent}.pt"), map_location="cpu").eval())


def export_for(checkpoint: str | Path, cache_root: Path) -> Path:
    """The checkpoint's export, made once (scripts/skrl/export_marl.py, no simulator) into
    <cache_root>/export_<step>."""
    from evals.common import runs
    out = cache_root / f"export_{runs.step_of(checkpoint)}"
    if not (out / "export.yaml").is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(C.REPO / "scripts" / "skrl" / "export_marl.py"), "--checkpoint", str(checkpoint),
               "--out", str(out)]
        print(f"[evals] exporting: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    return out


def combined_settings(legs_export: str | Path | None, arms_export: str | Path | None) -> dict:
    """One settings dict for the sim: one export's, or the legs' and the arms' merged (module docstring)."""
    if legs_export is None or arms_export is None or Path(legs_export).resolve() == Path(arms_export).resolve():
        return C.load_deploy_cfg(str(legs_export or arms_export))
    legs, arms = C.load_deploy_cfg(str(legs_export)), C.load_deploy_cfg(str(arms_export))
    diff = [f"{k}: {legs.get(k)!r} vs {arms.get(k)!r}" for k in SHARED_KEYS if legs.get(k) != arms.get(k)]
    if diff:
        raise SystemExit(f"[evals] the legs export {legs_export} and the arms export {arms_export} disagree on settings"
                         " both bodies live by:\n  " + "\n  ".join(diff))
    out = dict(legs, **{k: arms[k] for k in ARMS_KEYS})
    out["reward_share"] = {"legs": legs["reward_share"]["legs"], "arms": arms["reward_share"]["arms"]}
    torso = bool(arms["arm_ik"]["solve"].get("use_torso", False))  # the arms agent drives torso_joint too
    for k in ("kp", "kd"):
        v = np.array(legs[k], float)
        joints = list(UPPER_JOINTS if torso else ARM_JOINTS)
        v[joints] = np.array(arms[k], float)[joints]
        out[k] = v.tolist()
    owned = ("shoulder", "elbow", "wrist") + (("torso",) if torso else ())
    out["target_limits"] = dict(legs["target_limits"], **{name: rng for name, rng in arms["target_limits"].items()
                                                          if any(s in name for s in owned)})
    return out
