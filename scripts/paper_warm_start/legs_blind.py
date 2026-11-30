"""Build the warm-start checkpoint for PaperBlindLegs: LocoManip-Marl-PaperBlindLegs-v0 (the legs' actor sees no arm input)
with the legs agent from PaperLegsOnly, the arms fresh.

    python scripts/paper_warm_start/legs_blind.py <legs-only agent_N.pt> <Paperv3 agent_N.pt> <out dir>

Writes <out>/checkpoints/agent_0.pt (the "legs" agent only: skrl's load skips the missing "arms", which keeps its fresh
init) and <out>/curriculum/state_0.pt (the legs-only run's velocity kernel stages and action_accel ramp; the arm goals
off until the task turns them on (the paper task: at step 1, warm_start_deadline_steps 1), the arm goal curriculum at its start), for
train.py --checkpoint <out>/checkpoints/agent_0.pt.

The legs' actor: the legs-only one with the columns of the inputs this task drops removed (ee_targets 9-22, the arm
joints' angles 36-49 and speeds 63-76 of the legs-only 94; their scaler entries too). In the legs-only run those inputs
were constant (the arms at rest), so the sliced actor is the legs-only actor as it ran. The critic keeps the whole state
and is patched as follows.

The critic is the legs-only one except on the inputs the arms drive. With the arms held at rest, those inputs
(ee_targets, the arm joints' angles and velocities, the reward-share lambda; the critic's equivalents) barely moved in
the legs-only run: their running variance is ~1e-9..1e-5, so a moving arm would hit the scaler's +-5 clip. For those
inputs the scaler's mean and variance are taken from Paperv3's legs agent (trained on the paper's arm motion) and the
first-layer weights reading them are zeroed, so the warm policy and critic start as the legs-only ones with the arms at
rest and learn to use the arm inputs from there. The optimizer is not carried over.
"""
import os
import sys

import torch

src, ref, out = sys.argv[1:4]
L = torch.load(src, map_location="cpu", weights_only=False)["legs"]
V = torch.load(ref, map_location="cpu", weights_only=False)["legs"]

# the legs-only actor obs (94): base_ang_vel 0-2, gravity 3-5, cmd 6-8, ee_targets 9-22, joint_pos 23-49 (arms 36-49),
# joint_vel 50-76 (arms 63-76), gait 77-80, actions 81-92, reward_share 93
# critic state (139): the same blocks 3 later (12-25, 39-52, 66-79), plus every input whose variance differs from
# Paperv3's by more than 4x either way (the arms' own critic inputs, the lambdas)
a, b = L["state_preprocessor"]["running_variance"], V["state_preprocessor"]["running_variance"]
ratio = b / a.clamp_min(1e-12)
CRITIC = sorted(set(range(12, 26)) | set(range(39, 53)) | set(range(66, 80))
                | set(((ratio > 4) | (ratio < 0.25)).nonzero().flatten().tolist()))


def patch_scaler(name, dims):
    s = {k: v.clone() for k, v in L[name].items()}
    for k in ("running_mean", "running_variance"):
        s[k][dims] = V[name][k][dims]
    return s


# PaperBlindLegs' 52 legs inputs, as indices into the legs-only 94: base_ang_vel, gravity, cmd 0-8, the legs' and torso's
# 13 angles 23-35 and speeds 50-62, gait 77-80, actions 81-92, reward_share 93
KEEP = list(range(0, 9)) + list(range(23, 36)) + list(range(50, 63)) + list(range(77, 94))
policy = {k: v.clone() for k, v in L["policy"].items()}
policy["lstm.weight_ih_l0"] = policy["lstm.weight_ih_l0"][:, KEEP].clone()
hidden = policy["lstm.weight_hh_l0"].shape[1]  # the MLP reads [lstm features, obs] (recurrent.py)
policy["net.0.weight"] = policy["net.0.weight"][:, list(range(hidden)) + [hidden + d for d in KEEP]].clone()
obs_scaler = {k: v.clone() for k, v in L["observation_preprocessor"].items()}
for k in ("running_mean", "running_variance"):
    obs_scaler[k] = obs_scaler[k][KEEP].clone()
# the lambda slot (93 -> 51) was constant in the legs-only run (lambda 0): Paperv3's stats, its weights zeroed
LAMBDA = KEEP.index(93)
for k in ("running_mean", "running_variance"):
    obs_scaler[k][LAMBDA] = V["observation_preprocessor"][k][93]
policy["lstm.weight_ih_l0"][:, LAMBDA] = 0.0
policy["net.0.weight"][:, hidden + LAMBDA] = 0.0
value = {k: v.clone() for k, v in L["value"].items()}
value["net.0.weight"][:, CRITIC] = 0.0

legs = {"policy": policy, "value": value,
        "observation_preprocessor": obs_scaler,
        "state_preprocessor": patch_scaler("state_preprocessor", CRITIC)}
os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
torch.save({"legs": legs}, os.path.join(out, "checkpoints", "agent_0.pt"))

run = os.path.dirname(os.path.dirname(os.path.abspath(src)))
step = os.path.basename(src).split("_")[-1].split(".")[0]
st = torch.load(os.path.join(run, "curriculum", f"state_{step}.pt"), map_location="cpu", weights_only=False)["env_state"]
state = {"base_velocity": st["base_velocity"], "arm_goals_enabled": False,
         "action_accel_started": st["action_accel_started"], "arm_targets": {}}
os.makedirs(os.path.join(out, "curriculum"), exist_ok=True)
torch.save({"env_state": state}, os.path.join(out, "curriculum", "state_0.pt"))
print(f"legs from {src}; actor inputs kept {len(KEEP)} of 94 (lambda slot {LAMBDA} patched), critic patched {CRITIC}")
print(f"curriculum: lin {st['base_velocity']['lin_kernel_stage']} ang {st['base_velocity']['ang_kernel_stage']},"
      f" action_accel_started {st['action_accel_started']}, arm goals off, arm level fresh -> {out}")
