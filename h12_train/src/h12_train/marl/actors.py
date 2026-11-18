"""The agents' actors: SuperMimic's encoder -> tanh latent -> decoder, per stage.

Stage 1 (imitation): one ``MultiEncoderAE`` per agent with a single task, ``motion``,
whose goal is the agent's half of the reference (``goals.legs_goal``/``arms_goal``).
Stage 2 (commands): ``CommandActor`` keeps the stage-1 actor frozen (its decoder and
proprio normaliser act, its encoder is the prior) and trains a new command encoder into
the same latent.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from supermimic.models import MultiEncoderAE, _CudaGraphNormalization, build_mlp
from supermimic.tasks.task_spec import TaskSpec
from tensordict import TensorDict


def _unused_extract(*_args) -> torch.Tensor:
  """Raise: the runners build the goals (``goals.py``), not the task spec."""
  raise RuntimeError("goals are built by h12_train.marl.goals")


def build_imitation_actor(
  obs_dim: int,
  action_dim: int,
  goal_dim: int,
  latent_dim: int,
  hidden_dims: tuple[int, ...],
  history_length: int,
) -> MultiEncoderAE:
  """Return a stage-1 actor reading ``history`` (B, H, obs_dim) and ``goal_motion``."""
  spec = TaskSpec(
    name="motion", goal_dim=goal_dim, extract_training_goal=_unused_extract
  )
  return MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=action_dim,
    task_specs=[spec],
    slot_mix={"motion": 1.0},
    latent_dim=latent_dim,
    hidden_dims=hidden_dims,
    latent_bc_weight=0.0,
    history_length=history_length,
  )


class CommandActor(nn.Module):
  """A command encoder feeding a frozen stage-1 decoder, with a latent prior.

  Reads ``history`` (B, H, obs_dim) and ``goal_command`` (B, command_dim); in training
  also ``goal_motion`` (the stage-1 goal) and ``prior_mask`` (B,): on masked rows, where
  the command is the clip's own, ``auxiliary_loss`` is ``prior_weight`` times the squared
  distance between the command latent and the frozen stage-1 encoder's latent.
  """

  def __init__(
    self,
    imitation: MultiEncoderAE,
    command_dim: int,
    hidden_dims: tuple[int, ...],
    prior_weight: float,
  ):
    """Freeze ``imitation`` and add a command encoder into its latent."""
    super().__init__()
    self.imitation = imitation
    self.imitation.requires_grad_(False)
    self.imitation.eval()
    self.prior_weight = prior_weight
    self.command_normalizer = _CudaGraphNormalization(command_dim)
    self.command_encoder = build_mlp(
      command_dim, hidden_dims, output_dim=imitation.latent_dim
    )
    self._aux_loss = torch.zeros(0)

  def train(self, mode: bool = True) -> CommandActor:
    """Set train mode on the command encoder only; the stage-1 actor stays in eval."""
    super().train(mode)
    self.imitation.eval()
    return self

  def latent(self, command: torch.Tensor) -> torch.Tensor:
    """Return the bounded latent of ``command``."""
    return torch.tanh(self.command_encoder(self.command_normalizer(command)))

  def decode(self, z: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    """Return the frozen decoder's action for latent ``z`` and the proprio ``history``."""
    hist = self.imitation.obs_normalizer(history).flatten(start_dim=1)
    return self.imitation.decoder(torch.cat([z, hist], dim=-1))

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    """Return the action for the command and proprio history."""
    z = self.latent(obs_td["goal_command"])
    if self.training and self.prior_weight > 0.0 and "prior_mask" in obs_td.keys():
      with torch.no_grad():
        goal = self.imitation.goal_normalizers["motion"](obs_td["goal_motion"])
        z_prior = torch.tanh(self.imitation.encoders["motion"](goal))
      sq = ((z - z_prior) ** 2).mean(-1)
      self._aux_loss = self.prior_weight * obs_td["prior_mask"] * sq
    else:
      self._aux_loss = torch.zeros(z.shape[0], device=z.device)
    return self.decode(z, obs_td["history"])

  def auxiliary_loss(self) -> torch.Tensor:
    """Return the per-env prior loss of the last forward."""
    return self._aux_loss

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    """Return the mean prior loss of the last forward."""
    return {"prior_loss": self._aux_loss.mean().detach()}

  @torch.jit.unused
  def update_normalization(self, obs_td: TensorDict) -> None:
    """Update the command normaliser; the frozen stage-1 normalisers stay as trained."""
    self.command_normalizer.update(obs_td["goal_command"])
