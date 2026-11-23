"""The agents' actors: SuperMimic's encoder -> tanh latent -> decoder, per stage.

Stage 1 (imitation): one ``MultiEncoderAE`` per agent with a single task, ``motion``,
whose goal is the agent's half of the reference (``goals.legs_goal``/``arms_goal``).
Stage 2 (commands): ``CommandActor`` keeps the stage-1 actor frozen (its decoder and
proprio normaliser act, its encoder is the prior) and trains a new command encoder into
the same latent. With ``proprio`` the command encoder also reads the proprio history, as
PULSE's task policy does, so the latent can change within a held command (a gait needs
it: the stage-1 latent carries the reference's phase, a command alone has none). With a
``latent_prior`` (PULSE's learned prior: a frozen network from the proprio history to the
stage-1 latent's pre-tanh mean, fitted by ``scripts/fit_prior.py`` on the stage-1 policy
tracking the clips) the encoder's output is a residual on the prior's, and
``residual_weight`` times its mean square is added to the loss on every row, so the
latent stays near what the stage-1 policy does in that state unless the command pays
for leaving it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from supermimic.models import MultiEncoderAE, _CudaGraphNormalization, build_mlp
from supermimic.tasks.task_spec import TaskSpec
from tensordict import TensorDict


class LatentPrior(nn.Module):
  """A latent prior: normalised proprio history (flattened) -> the latent's pre-tanh mean.

  ``mask`` (a buffer, saved with the weights) multiplies the input; ``hide_last_action``
  zeroes each frame's last ``action_dim`` columns, the last action, so the prior reads
  the robot's state only and cannot copy the latent out of the action it produced.
  """

  def __init__(
    self,
    obs_dim: int,
    history_length: int,
    hidden_dims: tuple[int, ...],
    latent_dim: int,
    action_dim: int = 0,
    hide_last_action: bool = False,
  ):
    """Build the MLP and the input mask."""
    super().__init__()
    mask = torch.ones(history_length, obs_dim)
    if hide_last_action:
      mask[:, obs_dim - action_dim :] = 0.0
    self.register_buffer("mask", mask.flatten())
    self.net = build_mlp(history_length * obs_dim, hidden_dims, output_dim=latent_dim)

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    """Return the pre-tanh latent mean for the flattened normalised history."""
    return self.net(history * self.mask)


def build_latent_prior(
  obs_dim: int, history_length: int, hidden_dims: tuple[int, ...], latent_dim: int
) -> LatentPrior:
  """Return a latent prior of the given shape (its mask comes with its weights)."""
  return LatentPrior(obs_dim, history_length, hidden_dims, latent_dim)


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
    proprio: bool = False,
    latent_prior: nn.Module | None = None,
    residual_weight: float = 0.0,
    history_length: int | None = None,
  ):
    """Freeze ``imitation`` and add a command encoder into its latent.

    ``history_length``: frames of the ``history`` the actor is given (default the
    stage-1 actor's). The command encoder reads all of them; the frozen decoder and the
    latent prior read the newest ``imitation.history_length``, as they were trained.

    ``proprio``: the encoder reads ``[command, normalised proprio history]``, not the
    command alone. ``latent_prior`` (frozen here): the encoder's output is added to its
    output before the tanh, starting at zero, and penalised with ``residual_weight``.
    """
    super().__init__()
    self.imitation = imitation
    self.imitation.requires_grad_(False)
    self.imitation.eval()
    self.prior_weight = prior_weight
    self.command_normalizer = _CudaGraphNormalization(command_dim)
    self.proprio = proprio
    self.history_length = history_length or imitation.history_length
    if self.history_length < imitation.history_length:
      raise ValueError("the command history is shorter than the stage-1 actor's")
    # Columns of the flattened history the decoder reads: its newest frames, at the end.
    self._decoder_cols = imitation.history_length * imitation.obs_dim
    proprio_dim = self.history_length * imitation.obs_dim if proprio else 0
    self.command_encoder = build_mlp(
      command_dim + proprio_dim, hidden_dims, output_dim=imitation.latent_dim
    )
    self.latent_prior = latent_prior
    self.residual_weight = residual_weight
    if latent_prior is not None:
      latent_prior.requires_grad_(False)
      nn.init.zeros_(self.command_encoder[-1].weight)
      nn.init.zeros_(self.command_encoder[-1].bias)
    self._residual = torch.zeros(0)
    self._aux_loss = torch.zeros(0)

  def train(self, mode: bool = True) -> CommandActor:
    """Set train mode on the command encoder only; the stage-1 actor stays in eval."""
    super().train(mode)
    self.imitation.eval()
    return self

  def latent(self, command: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    """Return the bounded latent of ``command`` (and of the proprio ``history`` with ``proprio``)."""
    x = self.command_normalizer(command)
    hist = self.imitation.obs_normalizer(history).flatten(start_dim=1)
    if self.proprio:
      x = torch.cat([x, hist], dim=-1)
    u = self.command_encoder(x)
    self._residual = u
    if self.latent_prior is not None:
      u = u + self.latent_prior(hist[:, -self._decoder_cols :])
    return torch.tanh(u)

  def decode(self, z: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    """Return the frozen decoder's action for latent ``z`` and the proprio ``history``'s newest frames."""
    hist = self.imitation.obs_normalizer(history).flatten(start_dim=1)
    return self.imitation.decoder(
      torch.cat([z, hist[:, -self._decoder_cols :]], dim=-1)
    )

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    """Return the action for the command and proprio history."""
    z = self.latent(obs_td["goal_command"], obs_td["history"])
    if self.training and self.prior_weight > 0.0 and "prior_mask" in obs_td.keys():
      with torch.no_grad():
        goal = self.imitation.goal_normalizers["motion"](obs_td["goal_motion"])
        z_prior = torch.tanh(self.imitation.encoders["motion"](goal))
      sq = ((z - z_prior) ** 2).mean(-1)
      self._aux_loss = self.prior_weight * obs_td["prior_mask"] * sq
    else:
      self._aux_loss = torch.zeros(z.shape[0], device=z.device)
    if self.training and self.latent_prior is not None and self.residual_weight > 0.0:
      self._aux_loss = self._aux_loss + self.residual_weight * (self._residual**2).mean(
        -1
      )
    return self.decode(z, obs_td["history"])

  def auxiliary_loss(self) -> torch.Tensor:
    """Return the per-env prior loss of the last forward."""
    return self._aux_loss

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    """Return the mean prior loss of the last forward."""
    stats = {"prior_loss": self._aux_loss.mean().detach()}
    if self.latent_prior is not None:
      stats["residual_sq"] = (self._residual**2).mean().detach()
    return stats

  @torch.jit.unused
  def update_normalization(self, obs_td: TensorDict) -> None:
    """Update the command normaliser; the frozen stage-1 normalisers stay as trained."""
    self.command_normalizer.update(obs_td["goal_command"])
