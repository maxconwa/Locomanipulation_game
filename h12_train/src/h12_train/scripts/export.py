"""Export a stage-2 run's legs and arms actors as TorchScript, with export.yaml and parity checks.

Usage (from the h12_train project)::

  uv run python -m h12_train.scripts.export <stage-2 run dir> [--out DIR]

Writes ``legs.pt``, ``arms.pt``, ``export.yaml`` (``marl.export``) and
``deploy_parity.npz`` to ``--out`` (default ``export/`` in the run directory). Two checks
run before anything is moved into place: each exported actor against the torch actor on
random inputs (around the normalisers' means, at 1x and 3x their std) and on the inputs
of a short noise-free sim rollout of both actors; and ``deploy_reference.DeployPolicy``,
which reads only the export directory, replaying that rollout's raw readings (torso IMU
quaternion and gyro, encoders, commands, resets) against the training-side actions. The
files are written to a temporary directory and replace ``--out`` only when every
difference is within ``--tolerance``; the differences are recorded in export.yaml.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import mjlab.envs.mdp as envs_mdp
import numpy as np
import torch
import tyro
import yaml
from tensordict import TensorDict

from h12_train.marl.config import AGENTS, CommandSamplingCfg
from h12_train.marl.export import export_yaml, max_abs_diff, script_actor
from h12_train.marl.runner import load_command_runner
from h12_train.marl.runs import config_from_dict
from h12_train.scripts.deploy_reference import replay


@dataclass
class ExportConfig:
  """Command-line options of export."""

  run: tyro.conf.Positional[str]
  out: str | None = None
  num_envs: int = 16
  rollout_steps: int = 200
  num_random: int = 4096
  tolerance: float = 1.0e-4
  device: str | None = None


def random_inputs(actor, n: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
  """Return ``n`` histories and commands around the actor's normaliser means, ``scale`` stds wide."""
  obs_n, cmd_n = actor.imitation.obs_normalizer, actor.command_normalizer
  h = actor.imitation.history_length
  obs = obs_n._mean.cpu() + scale * obs_n._std.cpu() * torch.randn(
    n, h, obs_n._mean.shape[-1]
  )
  cmd = cmd_n._mean.cpu() + scale * cmd_n._std.cpu() * torch.randn(
    n, cmd_n._mean.shape[-1]
  )
  return obs, cmd


def rollout_inputs(
  runner, steps: int
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, np.ndarray]]:
  """Run both actors in the sim; return each agent's (history, command) inputs and the raw readings.

  The readings (time-major, (steps, envs, ...)) are what a robot provides: ``imu_quat``
  (wxyz, world from the torso IMU site), ``gyro`` (its gyro), ``q`` (the encoders: joint
  position plus the sim's encoder bias), ``dq``, the commands, ``reset`` (the env started
  an episode at this step) and the training-side ``actions``.
  """
  seen: dict[str, list[TensorDict]] = {a: [] for a in AGENTS}
  rec: dict[str, list[np.ndarray]] = {
    k: []
    for k in ("imu_quat", "gyro", "q", "dq", "vel_cmd", "ee_cmd", "reset", "actions")
  }
  rep, inner = runner._representation, runner.env.unwrapped
  robot = inner.scene["robot"]
  site = robot.find_sites(("imu_in_torso",))[0][0]
  with torch.inference_mode():
    runner.env.reset()
    runner._seed_sim_history()
    runner._on_sim_reset()
    reset = torch.ones(runner.env.num_envs, dtype=torch.bool, device=runner.device)
    for _ in range(steps):
      obs = runner.env.get_observations()
      state = obs["full_state"].to(runner.device)
      rep_state, aux = rep.represent(state), rep.extract_aux_state(state)
      sensor = rep.compute_actor_sensor(
        rep_state,
        runner._sim_context.read(inner),
        aux_state=aux,
        sim_actor_obs=obs["actor"].to(runner.device),
        noisy=True,
      )
      actions, td = runner.act(
        runner._collection_history(sensor), runner._goals(None, aux)
      )
      for a in AGENTS:
        seen[a].append(td[a].cpu())
      rec["imu_quat"].append(robot.data.site_quat_w[:, site].cpu().numpy())
      rec["gyro"].append(
        envs_mdp.builtin_sensor(inner, sensor_name="robot/imu_torso_ang_vel")
        .cpu()
        .numpy()
      )
      rec["q"].append((robot.data.joint_pos + robot.data.encoder_bias).cpu().numpy())
      rec["dq"].append(robot.data.joint_vel.cpu().numpy())
      rec["vel_cmd"].append(runner.commands.vel.cpu().numpy())
      rec["ee_cmd"].append(runner.commands.ee.cpu().numpy())
      rec["reset"].append(reset.cpu().numpy())
      rec["actions"].append(actions.cpu().numpy())
      next_obs, _, dones, _ = runner.env.step(actions)
      runner._advance_sim_history(next_obs["actor"].to(runner.device), dones)
      runner._after_step(
        next_obs["full_state"].to(runner.device), dones, None, None, None
      )
      reset = dones.bool()
  out = {}
  for a in AGENTS:
    td = torch.cat(seen[a])
    out[a] = (td["history"].clone(), td["goal_command"].clone())
  return out, {
    k: np.stack(v).astype(np.float64 if k != "reset" else bool) for k, v in rec.items()
  }


def export_run(
  run_dir: Path,
  out: Path,
  num_envs: int = 16,
  rollout_steps: int = 200,
  num_random: int = 4096,
  tolerance: float = 1.0e-4,
  device: str | None = None,
) -> dict:
  """Export a stage-2 run to ``out`` (module docstring); return the parity differences.

  Raises SystemExit, leaving ``out`` untouched, when a difference exceeds ``tolerance``.
  """
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  runner = load_command_runner(run_dir, num_envs, device, noise=False)
  meta = json.loads((run_dir / "run.json").read_text())
  tmp = out.with_name(f".{out.name}.tmp")
  shutil.rmtree(tmp, ignore_errors=True)
  tmp.mkdir(parents=True)
  for a in AGENTS:
    script_actor(runner.actors[a]).save(str(tmp / f"{a}.pt"))
  robot = runner.env.unwrapped.scene["robot"]
  spec = export_yaml(
    list(robot.joint_names),
    robot.data.default_joint_pos[0].cpu().tolist(),
    float(runner.env.unwrapped.step_dt),
    runner.cfg.history_length,
    config_from_dict(CommandSamplingCfg, meta.get("sampling", {})),
    {
      "run": run_dir.name,
      "stage1": Path(meta["stage1"]).name,
      "motion_files": [Path(f).name for f in meta["motion_files"]],
    },
  )
  rollout, recording = rollout_inputs(runner, rollout_steps)
  np.savez(tmp / "deploy_parity.npz", **recording)
  parity: dict[str, dict] = {}
  for a in AGENTS:
    loaded = torch.jit.load(str(tmp / f"{a}.pt"))
    actor = runner.actors[a]
    parity[a] = {
      "random_1std": max_abs_diff(
        actor, loaded, *random_inputs(actor, num_random, 1.0)
      ),
      "random_3std": max_abs_diff(
        actor, loaded, *random_inputs(actor, num_random, 3.0)
      ),
      "rollout": max_abs_diff(actor, loaded, *rollout[a]),
      "rollout_samples": int(rollout[a][0].shape[0]),
    }
  (tmp / "export.yaml").write_text(yaml.safe_dump(spec, sort_keys=False, width=100))
  parity["deploy_reference"] = {
    "rollout": replay(tmp, recording),
    "rollout_steps": rollout_steps,
  }
  spec["parity"] = {"tolerance": tolerance, **parity}
  (tmp / "export.yaml").write_text(yaml.safe_dump(spec, sort_keys=False, width=100))
  runner.env.close()
  worst = max(
    v
    for p in parity.values()
    for k, v in p.items()
    if not k.endswith(("samples", "steps"))
  )
  if worst > tolerance:
    raise SystemExit(
      f"parity check failed: max |diff| {worst:.3g} > {tolerance:g}; {out} left as it was"
    )
  shutil.rmtree(out, ignore_errors=True)
  tmp.rename(out)
  return parity


def main() -> None:
  """Export both actors, check them and move the export into place."""
  args = tyro.cli(ExportConfig)
  run_dir = Path(args.run)
  out = Path(args.out) if args.out else run_dir / "export"
  parity = export_run(
    run_dir,
    out,
    args.num_envs,
    args.rollout_steps,
    args.num_random,
    args.tolerance,
    args.device,
  )
  print(yaml.safe_dump({"out": str(out), "parity": parity}, sort_keys=False))
  print(f"[INFO] parity ok; exported to {out}")


if __name__ == "__main__":
  main()
