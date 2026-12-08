"""Widen a two-agent checkpoint for appended observation and state terms, so a run continues from it on a task whose
legs (or arms) observe more, without starting over.

    python scripts/skrl/widen_checkpoint.py --checkpoint <run>/checkpoints/agent_<N>.pt --out <new dir> \
        [--legs_obs 3] [--arms_obs 0] [--state 3] [--obs_std 0.08,0.08,0.12] [--state_std 0.08,0.08,0.12]

New observation terms must be appended to the agent's observation group, and new state terms to the critic group
(LocoManip-Marl-TabletopPose-v0 appends the pose target to both, 3 values each). Per agent:
  policy        the LSTM's input weights (lstm.weight_ih_l0) and, with skip_observations, the first MLP layer's
                observation columns (net.0.weight, after the LSTM's hidden_size columns) get zero columns for the new
                inputs: the policy's actions are unchanged until training moves them
  value         the critic's first layer (net.0.weight) gets zero columns for the new state values: its values are
                unchanged
  scalers       observation_preprocessor and state_preprocessor (skrl's RunningStandardScaler) get mean 0 and the
                variance obs_std^2 / state_std^2 for the new entries: their running count is large, so a prior near
                the new inputs' spread stands in for the statistics they will barely move
  optimizer     Adam's moments of the widened weights get zero columns too, so the step sizes carry on
Writes <out>/checkpoints/agent_<N>.pt and copies the curriculum state saved with the checkpoint (run_files.
state_checkpoint_for) to <out>/curriculum/state_<N>.pt, so `train.py --checkpoint <out>/checkpoints/agent_<N>.pt`
resumes the warm start's end, the kernels and the goal curriculum. Torch only; no simulator.
"""

import argparse
import os
import re
import shutil
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "locomanipulation_game",
                                "locomanipulation_game", "tasks", "locomanip_marl"))
from run_files import state_checkpoint_for  # noqa: E402


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",")] if text else []


def widen_columns(weight: torch.Tensor, extra: int, at: int | None = None) -> torch.Tensor:
    """weight (rows, cols) with extra zero columns inserted at column `at` (default: appended)."""
    at = weight.shape[1] if at is None else at
    zeros = weight.new_zeros(weight.shape[0], extra)
    return torch.cat([weight[:, :at], zeros, weight[:, at:]], dim=1)


def widen_scaler(scaler: dict, extra: int, std: list[float]) -> dict:
    """A RunningStandardScaler's state with extra entries of mean 0 and variance std^2."""
    if extra == 0:
        return scaler
    std = (std + [1.0] * extra)[:extra]
    out = dict(scaler)
    out["running_mean"] = torch.cat([scaler["running_mean"], scaler["running_mean"].new_zeros(extra)])
    out["running_variance"] = torch.cat([scaler["running_variance"],
                                         scaler["running_variance"].new_tensor(std).square()])
    return out


def widen_agent(data: dict, obs_extra: int, state_extra: int, obs_std: list[float], state_std: list[float]) -> dict:
    """One agent's checkpoint entry widened (module doc)."""
    data = dict(data)
    old_shapes, new_tensors = {}, {}
    policy = dict(data["policy"])
    if obs_extra:
        ih = policy["lstm.weight_ih_l0"]
        hidden, n_obs = policy["lstm.weight_hh_l0"].shape[1], ih.shape[1]
        policy["lstm.weight_ih_l0"] = widen_columns(ih, obs_extra)
        old_shapes[tuple(ih.shape)] = ("ih", None)
        first = policy["net.0.weight"]
        if first.shape[1] == hidden + n_obs:  # skip_observations: [LSTM output, observations]
            policy["net.0.weight"] = widen_columns(first, obs_extra)
            old_shapes[tuple(first.shape)] = ("net0", None)
    data["policy"] = policy
    value = dict(data["value"])
    if state_extra:
        first = value["net.0.weight"]
        value["net.0.weight"] = widen_columns(first, state_extra)
        old_shapes[tuple(first.shape)] = ("value0", None)
    data["value"] = value
    if obs_extra:
        data["observation_preprocessor"] = widen_scaler(data["observation_preprocessor"], obs_extra, obs_std)
    if state_extra:
        data["state_preprocessor"] = widen_scaler(data["state_preprocessor"], state_extra, state_std)
    # Adam's moments: the widened weights are the only tensors of their shape among the agent's parameters
    if "optimizer" in data and old_shapes:
        opt = {"state": {}, "param_groups": data["optimizer"]["param_groups"]}
        for key, state in data["optimizer"]["state"].items():
            state = dict(state)
            for name in ("exp_avg", "exp_avg_sq"):
                t = state.get(name)
                if t is not None and t.dim() == 2 and tuple(t.shape) in old_shapes:
                    kind = old_shapes[tuple(t.shape)][0]
                    state[name] = widen_columns(t, state_extra if kind == "value0" else obs_extra)
            opt["state"][key] = state
        data["optimizer"] = opt
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True, help="The new run-like folder (checkpoints/, curriculum/).")
    parser.add_argument("--legs_obs", type=int, default=3, help="Observation values appended to the legs' group.")
    parser.add_argument("--arms_obs", type=int, default=0, help="Observation values appended to the arms' group.")
    parser.add_argument("--state", type=int, default=3, help="State values appended to the critic group.")
    parser.add_argument("--obs_std", default="0.08,0.08,0.12", help="Prior std of the new observation values.")
    parser.add_argument("--state_std", default="0.08,0.08,0.12", help="Prior std of the new state values.")
    args = parser.parse_args()
    modules = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    obs = {"legs": args.legs_obs, "arms": args.arms_obs}
    out = {uid: widen_agent(data, obs.get(uid, 0), args.state, _floats(args.obs_std), _floats(args.state_std))
           for uid, data in modules.items()}
    step = re.search(r"_(\d+)\.pt$", os.path.basename(args.checkpoint))
    name = os.path.basename(args.checkpoint)
    os.makedirs(os.path.join(args.out, "checkpoints"), exist_ok=True)
    path = os.path.join(args.out, "checkpoints", name)
    torch.save(out, path)
    state = state_checkpoint_for(args.checkpoint)
    if state:
        os.makedirs(os.path.join(args.out, "curriculum"), exist_ok=True)
        shutil.copy(state, os.path.join(args.out, "curriculum", f"state_{step.group(1) if step else 'latest'}.pt"))
    for uid, data in out.items():
        print(f"{uid}: lstm in {tuple(data['policy']['lstm.weight_ih_l0'].shape)}, net.0 "
              f"{tuple(data['policy']['net.0.weight'].shape)}, value net.0 {tuple(data['value']['net.0.weight'].shape)}")
    print(f"wrote {path}" + (f" and the curriculum state from {state}" if state else " (no curriculum state found)"))


if __name__ == "__main__":
    main()
