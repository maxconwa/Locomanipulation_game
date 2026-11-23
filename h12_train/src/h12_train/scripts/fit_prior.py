"""Fit PULSE's latent prior on a stage-1 run: proprio history -> the stage-1 latent.

Usage (from the h12_train project)::

  uv run python -m h12_train.scripts.fit_prior ../data/runs/<stage-1 run> \\
    --out ../data/runs/<name>/prior.pt [--iterations 6000] [--randomisation.* ...]

Runs the frozen stage-1 actors on the clips in the sim (the stage-1 env, frames drawn
uniformly, with ``--randomisation``'s delay and gain and inertia ranges if given) and
fits, per agent, an MLP from the normalised proprio history to the pre-tanh mean of the
latent the stage-1 encoder gives the clip's goal there: one Adam step per sim step on
``mean((tanh(prior(history)) - z)^2)`` over all envs. Writes ``{agent: state dict}`` to
``--out`` and a ``.json`` beside it with the settings and, per agent, the last 500
steps' mean squared error and the share of the latent's variance the prior explains.
Stage 2 reads the file through ``--runner.command-prior``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mjlab  # noqa: F401  (before supermimic, see eval_commands.py)
import torch
import tyro

from h12_train.marl.actors import LatentPrior
from h12_train.marl.config import AGENTS, RandomisationCfg
from h12_train.marl.env_cfgs import apply_randomisation, imitation_env_cfg
from h12_train.marl.runner import ImitationRunner, TwoAgentRunnerCfg
from h12_train.marl.runs import atomic_save, config_from_dict, from_repo_path


@dataclass
class Args:
  stage1: tyro.conf.Positional[Path]
  out: Path
  num_envs: int = 4096
  iterations: int = 6000
  hidden_dims: tuple[int, ...] = (512, 256)
  lr: float = 1.0e-3
  seed: int = 0
  hide_last_action: bool = False
  """Zero the last action in the prior's input (``actors.LatentPrior``)."""
  device: str | None = None
  randomisation: RandomisationCfg = field(default_factory=RandomisationCfg)


def main() -> None:
  """Collect with the stage-1 actors and fit both priors."""
  args = tyro.cli(Args, config=(tyro.conf.FlagConversionOff,))
  from supermimic.scripts.train_utils import create_env, setup_device

  device = setup_device(args.device)
  torch.manual_seed(args.seed)
  meta = json.loads((args.stage1 / "run.json").read_text())
  cfg = config_from_dict(TwoAgentRunnerCfg, meta["runner"])
  cfg.sampling_mode, cfg.buffer_size = "uniform", 8
  env_cfg = apply_randomisation(imitation_env_cfg(), args.randomisation)
  files = [str(from_repo_path(f)) for f in meta["motion_files"]]
  env_cfg.seed = args.seed
  env_cfg.commands["motion"].motion_file = files if len(files) > 1 else files[0]
  env_cfg.commands["motion"].sampling_mode = "uniform"
  env = create_env(env_cfg, args.num_envs, device)
  runner = ImitationRunner(env, cfg, task_id="imitation", device=device)
  state = torch.load(args.stage1 / "actors.pt", map_location=device)
  for a in AGENTS:
    runner.actors[a].load_state_dict(state[a])
    runner.actors[a].eval()
  priors = {
    a: LatentPrior(
      runner.obs_dim,
      cfg.history_length,
      args.hidden_dims,
      cfg.latent_dim,
      env.num_actions,
      args.hide_last_action,
    ).to(device)
    for a in AGENTS
  }
  opt = torch.optim.Adam([p for m in priors.values() for p in m.parameters()], args.lr)
  rep, inner = runner._representation, env.unwrapped
  runner.env.reset()
  runner._seed_sim_history()
  mse = {a: [] for a in AGENTS}
  var = {a: [] for a in AGENTS}
  for it in range(args.iterations):
    with torch.inference_mode():
      obs = runner.env.get_observations()
      full = obs["full_state"].to(device)
      rep_state, aux = rep.represent(full), rep.extract_aux_state(full)
      sensor = rep.compute_actor_sensor(
        rep_state,
        runner._sim_context.read(inner),
        aux_state=aux,
        sim_actor_obs=obs["actor"].to(device),
        noisy=True,
      )
      history = runner._collection_history(sensor)
      goals = runner._goals(runner.motion_cmd.time_steps.to(device).clone(), aux)
      actions, _ = runner.act(history, goals)
      inputs, targets = {}, {}
      for a in AGENTS:
        actor = runner.actors[a]
        inputs[a] = actor.obs_normalizer(history).flatten(1)
        goal = actor.goal_normalizers["motion"](goals[a]["goal_motion"])
        targets[a] = torch.tanh(actor.encoders["motion"](goal))
      next_obs, _, dones, _ = runner.env.step(actions)
      runner._advance_sim_history(next_obs["actor"].to(device), dones)
    loss = 0.0
    for a in AGENTS:
      x, z = inputs[a].clone(), targets[a].clone()
      err = ((torch.tanh(priors[a](x)) - z) ** 2).mean()
      loss = loss + err
      mse[a].append(float(err))
      var[a].append(float(z.var(0).mean()))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if it % 250 == 0 or it == args.iterations - 1:
      print(
        f"[fit_prior] {it}: "
        + ", ".join(
          f"{a} mse {sum(mse[a][-250:]) / len(mse[a][-250:]):.4f} "
          f"(latent variance {sum(var[a][-250:]) / len(var[a][-250:]):.4f})"
          for a in AGENTS
        ),
        flush=True,
      )
  args.out.parent.mkdir(parents=True, exist_ok=True)
  atomic_save({a: priors[a].state_dict() for a in AGENTS}, args.out)
  report = {
    "stage1": str(args.stage1),
    "iterations": args.iterations,
    "num_envs": args.num_envs,
    "hidden_dims": list(args.hidden_dims),
    "hide_last_action": args.hide_last_action,
    "randomisation": asdict(args.randomisation),
  }
  for a in AGENTS:
    m, v = sum(mse[a][-500:]) / 500, sum(var[a][-500:]) / 500
    report[a] = {"mse": m, "latent_variance": v, "explained": 1 - m / v}
  args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
  print(f"[fit_prior] {args.out}: {json.dumps({a: report[a] for a in AGENTS})}")


if __name__ == "__main__":
  main()
