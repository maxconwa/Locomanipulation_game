"""Export a checkpoint of the two-agent task for GOLEM's golem_control package and the MuJoCo evals.

Writes into --out (golem_control's policies/lmg_<robot> directory, which holds one policy; one with settings
made by hand there is not overwritten; or a candidate folder under logs/):
  legs.pt, arms.pt     TorchScript actors: skrl's observation scaler (RunningStandardScaler, eps 1e-8, clip +-5), the
                       LSTM (its cell state capped as in training, c <- s tanh(c / s)) and the MLP's mean, and the
                       env's +-clip_actions clamp, as forward(obs, h, c) -> (action, h, c) with hidden_size and
                       num_layers attributes; the deploy node carries h, c and zeroes them at engage.
  <name>.yaml          (<name> = the folder's name without lmg_: h12.yaml in policies/lmg_h12) the deploy template
                       (evals/deploy/hw_deploy_template.yaml): what no run changes, with each actor's sizes.
  export.yaml          what the run trained with, which the node loads over the template: rest_pose (each wrist's
                       pose at the default joint angles, pelvis frame, x y z qw qx qy qz), target_limits (joint ->
                       [low, high], the run's clip of every joint target into GOLEM's position e-stop range), imu,
                       everything evals.deploy.export_cfg.read_deploy_settings reads from params/env.yaml, arm_ik.solve's
                       joint limits (low, high: 14 values, the arms' joint order) and the source files.
  arm_goal_pool.npz    the run's arm goals (mdp.ArmTargetsCommand's pool): per arm the wrist poses (poses_<arm>,
                       stance frame, x y z qw qx qy qz), a joint solution of each (joints_<arm>), the pelvis
                       drops each is reached at (masks_<arm>, bit i: drops[i]) and drops (m).
Needs only torch, numpy and pyyaml; no simulator.

    python scripts/skrl/export_marl.py --checkpoint logs/skrl/locomanip_marl/<run>/checkpoints/agent_<step>.pt \
        --out ~/GOLEM/core_ws/src/golem_control/policies/lmg_h12
"""

import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from evals.deploy.export_cfg import (  # noqa: E402  (standard library and yaml only)
    _yaml_load_any,
    read_deploy_settings,
    read_imu,
    read_target_limits,
)

TEMPLATE = REPO / "evals" / "deploy" / "hw_deploy_template.yaml"


def _limits_module():
    """assets/h1_2_limits.py, loaded by path (GolemSysID's measured stops and the e-stop / clip rule on them)."""
    import importlib.util
    path = REPO / "source/locomanipulation_game/locomanipulation_game/assets/h1_2_limits.py"
    spec = importlib.util.spec_from_file_location("h1_2_limits", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HL = _limits_module()

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--task", default=None, help="Recorded in export.yaml; default: the run's params/task.txt.")
args = parser.parse_args()


class RecurrentActor(nn.Module):
    hidden_size: int
    num_layers: int
    cell_cap: float

    def __init__(self, mean, var, lstm: nn.LSTM, layers: nn.Sequential, skip_observations: bool, epsilon: float,
                 clip_obs: float, clip_actions: float, cell_cap: float = 0.0):
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", torch.sqrt(var.float()))
        self.lstm, self.net = lstm, layers
        self.hidden_size, self.num_layers = lstm.hidden_size, lstm.num_layers
        self.skip_observations = skip_observations
        self.cell_cap = float(cell_cap)
        self.epsilon, self.clip_obs, self.clip_actions = epsilon, clip_obs, clip_actions

    def forward(self, obs: torch.Tensor, h: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = torch.clamp((obs - self.mean) / (self.std + self.epsilon), -self.clip_obs, self.clip_obs)
        out, (h, c) = self.lstm(z.unsqueeze(1), (h, c))
        if self.cell_cap > 0.0:
            c = self.cell_cap * torch.tanh(c / self.cell_cap)
        features = out.squeeze(1)
        if self.skip_observations:
            features = torch.cat([features, z], dim=-1)
        return torch.clamp(self.net(features), -self.clip_actions, self.clip_actions), h, c


def mlp(state: dict, prefix: str) -> nn.Sequential:
    """Linear layers prefix.0, .2, ... with ELU between them."""
    idx = sorted({int(k[len(prefix) + 1:].split(".")[0]) for k in state if k.startswith(prefix + ".")})
    layers = []
    for i, j in enumerate(idx):
        w, b = state[f"{prefix}.{j}.weight"], state[f"{prefix}.{j}.bias"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(b)
        layers.append(lin)
        if i < len(idx) - 1:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def set_by_hand(out: Path, name: str) -> list[str]:
    """What the policy already in out has that no export writes: keys of its <name>.yaml that the template lacks, and an
    arms' residual switched off."""
    found = []
    if (out / f"{name}.yaml").is_file():
        found += sorted(set(yaml.safe_load((out / f"{name}.yaml").read_text())) - set(yaml.safe_load(TEMPLATE.read_text())))
    if (out / "export.yaml").is_file():
        scales = yaml.safe_load((out / "export.yaml").read_text()).get("arm_residual_scales")
        if scales is not None and not np.any(scales):
            found.append("arm_residual_scales 0")
    return found


if os.path.basename(os.path.normpath(args.out)) == "export":
    raise SystemExit("--out: policies/lmg_<robot> or a folder named after the policy, not 'export': <name>.yaml is the deploy "
                     "yaml")
name = os.path.basename(os.path.normpath(args.out)).removeprefix("lmg_")  # golem_control reads <robot>.yaml in lmg_<robot>
by_hand = set_by_hand(Path(args.out), name)
if by_hand:
    raise SystemExit(f"{args.out} holds settings made by hand, which an export would drop: {', '.join(by_hand)}. Export into an "
                     "empty folder and carry them over.")
ckpt_path = os.path.abspath(args.checkpoint)
run_dir = os.path.dirname(os.path.dirname(ckpt_path))
task_file = Path(run_dir, "params", "task.txt")
task = args.task or (task_file.read_text().strip() if task_file.is_file() else None)
if task is None:
    raise SystemExit(f"{run_dir} does not record its task ({task_file}): pass --task")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
os.makedirs(args.out, exist_ok=True)
env_cfg = _yaml_load_any(Path(run_dir, "params", "env.yaml").read_text())
clip_actions = float(env_cfg["clip_actions"])
sizes = {}  # agent -> (inputs, actions), for the deploy yaml
# legs.pt and arms.pt; a whole-body run (LocoManip-WholeBody-v0) has one actor, whole.pt (legs then arms actions), for
# the MuJoCo evals only: the deploy runs the two agents
agents = [a for a in ("legs", "arms", "whole") if a in ckpt]
for agent in agents:
    pre, policy = ckpt[agent]["observation_preprocessor"], ckpt[agent]["policy"]
    if "lstm.weight_ih_l0" not in policy:
        raise ValueError(f"{agent}: not an LSTM actor (recurrent.LSTMGaussianPolicy)")
    n = pre["running_mean"].shape[0]
    layers = sum(1 for k in policy if k.startswith("lstm.weight_ih_l"))
    hidden = policy["lstm.weight_hh_l0"].shape[1]
    lstm = nn.LSTM(policy["lstm.weight_ih_l0"].shape[1], hidden, num_layers=layers, batch_first=True)
    lstm.load_state_dict({k[len("lstm."):]: v for k, v in policy.items() if k.startswith("lstm.")})
    net = mlp(policy, "net")
    actor = RecurrentActor(pre["running_mean"], pre["running_variance"], lstm, net, net[0].in_features == hidden + n,
                           1e-8, 5.0, clip_actions,
                           cell_cap=float(policy["cell_cap_value"][0]) if "cell_cap_value" in policy else 0.0).eval()
    torch.jit.script(actor).save(os.path.join(args.out, f"{agent}.pt"))
    sizes[agent] = (n, net[-1].out_features)
    print(f"{agent}: {n} obs -> LSTM {layers}x{hidden}{' + skip' if actor.skip_observations else ''}"
          f"{f' (c capped at {actor.cell_cap:g})' if actor.cell_cap > 0 else ''} -> {net[-1].out_features} actions")

# Legacy runs saved an arm_goal_pool.pt; online-IK runs have no pose table and derive rest_pose & solve limits directly
POOL_NPZ = "arm_goal_pool.npz"
arm_cmd = env_cfg["commands"]["arm_targets"]
pool_file = arm_cmd.get("pool_file")
# the copy in the run's folder first (run_files.goal_pool_path): a run may name its pool by a path of another computer
pool_path = next((p for p in (os.path.join(run_dir, os.path.basename(pool_file)), os.path.join(run_dir, pool_file))
                  if os.path.isfile(p)), None) if pool_file else None
deploy_settings = read_deploy_settings(Path(run_dir))
if pool_path and os.path.isfile(pool_path):
    pool = torch.load(pool_path, map_location="cpu", weights_only=False)
    np.savez_compressed(os.path.join(args.out, POOL_NPZ),
                        **{f"poses_{i}": p.numpy() for i, p in enumerate(pool["poses"])},
                        **{f"joints_{i}": q.numpy() for i, q in enumerate(pool["joints"])},
                        **{f"masks_{i}": m.numpy() for i, m in enumerate(pool["masks"])},
                        drops=np.asarray(pool["drops"], dtype=float))
    rest_pose = [[round(float(v), 6) for v in pose] for pose in pool["rest_pose"]]
    solve_low, solve_high = pool["settings"]["low"], pool["settings"]["high"]
    source_extra = {"goal_pool": pool_path}
    pool_out = POOL_NPZ
else:
    import importlib.util

    ak_path = REPO / "source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/mdp/arm_kinematics.py"
    spec = importlib.util.spec_from_file_location("arm_kinematics", ak_path)
    ak = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ak)
    default_q = deploy_settings["default_joint_pos"]
    use_torso = bool(arm_cmd.get("use_torso", False))  # absent: a run from before the torso was unlocked
    kin = ak.ArmKinematics(arm_cmd["kinematics_urdf"], arm_cmd["kinematics_spheres"],
                           device="cpu", torso_q=float(default_q[12]))
    q_rest = torch.tensor(default_q[12:] if use_torso else default_q[13:], dtype=kin.dtype)
    if not use_torso:
        q_rest = q_rest.view(2, 7)
    rest_pose = [[round(float(v), 6) for v in pose] for pose in kin.rest_pose(q_rest)]
    soft_factor = float(env_cfg["scene"]["robot"].get("soft_joint_pos_limit_factor", 0.9))
    margin = float(arm_cmd["joint_range_margin"])
    upper_names = ([arm_cmd.get("torso_joint_name", "torso_joint")] if use_torso else []) + [
        name for names in arm_cmd["joint_names"] for name in names]
    lim = kin.urdf_limits if use_torso else kin.urdf_limits[1:]
    if env_cfg.get("measured_joint_limits", False):  # the run trained on the measured stops (LocoManipMarlEnv)
        stops = HL.load_stops()
        lim = torch.tensor([stops[n] for n in upper_names], dtype=lim.dtype)
    mid = 0.5 * (lim[:, 0] + lim[:, 1])
    half = 0.5 * (lim[:, 1] - lim[:, 0]) * soft_factor
    solve_low = [round(float(v), 6) for v in (mid - half + margin).tolist()]
    solve_high = [round(float(v), 6) for v in (mid + half - margin).tolist()]
    # ArmTargetsCommandCfg.solve_limit_overrides: per-joint bounds in place of the margin's (absent: none), then never
    # past solve_clip (the target clip; absent: none)
    for name, (low, high) in (arm_cmd.get("solve_limit_overrides") or {}).items():
        i = upper_names.index(name)
        solve_low[i], solve_high[i] = round(float(low), 6), round(float(high), 6)
    for i, name in enumerate(upper_names):
        if name in (arm_cmd.get("solve_clip") or {}):
            low, high = arm_cmd["solve_clip"][name]
            solve_low[i], solve_high[i] = max(solve_low[i], round(float(low), 6)), min(solve_high[i], round(float(high), 6))
    source_extra = {}
    pool_out = None

# the deploy's target clip: the measured-limits rule on GolemSysID's stops (h1_2_limits.target_envelope), as training
# clips since the measured limits; a run that trained on other limits is told how far its own clip differs
target_limits = {name: [round(low, 6), round(high, 6)] for name, (low, high) in
                 HL.target_envelope(HL.load_stops()).items()}
trained = read_target_limits(Path(run_dir))
diff = {n: max(abs(trained[n][0] - v[0]), abs(trained[n][1] - v[1])) for n, v in target_limits.items() if n in trained}
if diff and max(diff.values()) > 1e-5:
    worst = sorted(diff.items(), key=lambda kv: -kv[1])[:5]
    print(f"[WARNING] export.yaml target_limits are the measured-limits rule's ({HL.table_path().name}); this run trained"
          f" with a clip up to {max(diff.values()):.3f} rad away from it: " + ", ".join(f"{n} {d:.3f}" for n, d in worst))

export = {
    "rest_pose": rest_pose,
    "target_limits": target_limits,
    "joint_limits": {"stops": {n: [round(lo, 6), round(hi, 6)] for n, (lo, hi) in HL.load_stops().items()},
                     "table": HL.table_path().name, "estop_inset": {n: round(HL.estop_inset(n), 6) for n in target_limits},
                     "target_inset": {n: round(HL.target_inset(n), 6) for n in target_limits}},
    "imu": read_imu(Path(run_dir)),
    **deploy_settings,
    "source": {"checkpoint": ckpt_path, **source_extra, "task": task,
               "exported": datetime.now().isoformat(timespec="seconds")},
}
export["arm_ik"]["solve"].update(low=solve_low, high=solve_high)
if pool_out is not None:
    export["arm_goal_sampler"]["pool"] = pool_out
with open(os.path.join(args.out, "export.yaml"), "w") as f:
    yaml.safe_dump(export, f, sort_keys=False)
# the deploy template with each actor's sizes set to its network's
text = open(TEMPLATE).read()
for agent, (n_obs, n_act) in sizes.items():
    if agent == "whole":
        continue
    block = re.search(rf"^{agent}:\n(?:[ #].*\n)*", text, re.M)
    if block is None:
        raise SystemExit(f"{TEMPLATE}: no {agent}: block")
    part = re.sub(r"^(  num_obs: )\d+.*$", rf"\g<1>{n_obs}", block.group(0), count=1, flags=re.M)
    part = re.sub(r"^(  num_actions: )\d+.*$", rf"\g<1>{n_act}", part, count=1, flags=re.M)
    text = text[:block.start()] + part + text[block.end():]
with open(os.path.join(args.out, f"{name}.yaml"), "w") as f:
    f.write(text)
extras_str = f" {pool_out}" if pool_out else ""
print(f"wrote {args.out}: {' '.join(f'{a}.pt' for a in agents)} {name}.yaml export.yaml{extras_str}")
