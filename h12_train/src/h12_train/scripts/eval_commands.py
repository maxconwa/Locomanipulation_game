"""Evaluate a stage-2 run on fixed commands: velocity sweeps, end-effector goals, falls, a video.

Usage (from the h12_train project)::

  MUJOCO_GL=egl uv run python -m h12_train.scripts.eval_commands <stage-2 run dir>

Every env starts from the first frame of the first clip (its pose and velocity: the
start state the policies were trained from; for the SOMA walk, mid-stride) and holds
one command for ``--seconds``. The legs get a constant ``[vx, vy, wz]`` (stand, forward 0.5 and 1.0,
backward, sidestep both ways, turn both ways); the arms the clips' mean tool-frame poses,
held, or moving on a 0.2 Hz, 8 cm circle in the pelvis x-z plane. The clip's frame is
held at 0 and no termination runs, so nothing resets the robots. Reported per command:
the mean pelvis-frame velocity over the last ``--measure-seconds`` and its error, the
tool frames' mean position (m) and orientation (rad) error, each averaged only over the
measured steps before the robot first fell (null when it fell before the window), and
separately whether and when it fell (pelvis under the stage's fall height or tilted
past its fall tilt). The actors' observations are noise-free unless ``--noise``
(SuperMimic's training proprio noise, in the history ring too). Env 0 runs the commands
one after another for the video. Writes ``eval/eval.yaml`` and ``eval/eval.mp4`` in the
run directory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

# mjlab before supermimic: importing mjlab loads h12_train.tasks (its entry point), which
# imports supermimic.tasks; a supermimic module imported first would be half-initialised then.
import mjlab  # noqa: F401
import torch
import tyro
import yaml
from supermimic.utils.gencoord_helpers import decompose_rep_state
from supermimic.utils.helpers import rot6d_to_matrix

from h12_train.marl.goals import ee_features
from h12_train.marl.rewards import command_errors
from h12_train.marl.runner import load_command_runner

COMMANDS: tuple[tuple[str, tuple[float, float, float], str], ...] = (
  ("stand", (0.0, 0.0, 0.0), "hold"),
  ("forward_0.5", (0.5, 0.0, 0.0), "hold"),
  ("forward_1.0", (1.0, 0.0, 0.0), "hold"),
  ("backward_0.3", (-0.3, 0.0, 0.0), "hold"),
  ("sidestep_left_0.3", (0.0, 0.3, 0.0), "hold"),
  ("sidestep_right_0.3", (0.0, -0.3, 0.0), "hold"),
  ("turn_left_0.5", (0.0, 0.0, 0.5), "hold"),
  ("turn_right_0.5", (0.0, 0.0, -0.5), "hold"),
  ("stand_moving_ee", (0.0, 0.0, 0.0), "move"),
  ("forward_0.5_moving_ee", (0.5, 0.0, 0.0), "move"),
)
CIRCLE_RADIUS = 0.08  # m
CIRCLE_HZ = 0.2


@dataclass
class EvalConfig:
  """Command-line options of eval_commands."""

  run: tyro.conf.Positional[str]
  seconds: float = 10.0
  measure_seconds: float = 6.0
  video_seconds_per_command: float = 3.0
  video: bool = True
  noise: bool = False
  """Add SuperMimic's training proprio noise to the actors' observations."""
  device: str | None = None


def ee_goal(mean_ee: torch.Tensor, mode: str, t: float) -> torch.Tensor:
  """Return the (18,) tool-frame command at time ``t`` (s): the mean pose, or circling."""
  goal = mean_ee.clone()
  if mode == "move":
    phase = 2 * math.pi * CIRCLE_HZ * t
    goal[:, 0] += CIRCLE_RADIUS * math.sin(phase)
    goal[:, 2] += CIRCLE_RADIUS * (1 - math.cos(phase))
  return goal.flatten()


def main() -> None:
  """Run the sweep and the video schedule; write eval.yaml and eval.mp4."""
  args = tyro.cli(EvalConfig)
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  run_dir = Path(args.run)
  n = len(COMMANDS) + 1
  runner = load_command_runner(
    run_dir, n, device, render=args.video, terminations=False, noise=args.noise
  )
  inner = runner.env.unwrapped
  inner.cfg.viewer.max_extra_envs = 0
  rep = runner._representation
  # The clips' mean tool-frame poses, re-orthonormalised through rot6d.
  ee = runner.tables.ee
  mean_p = ee[..., :3].mean(0)
  mean_r = rot6d_to_matrix(ee[..., 3:].mean(0))
  mean_ee = ee_features(mean_p, mean_r)  # (2, 9)
  fall_h, fall_tilt = runner.sampling.fall_height, runner.sampling.fall_tilt

  runner.env.reset()
  runner._seed_sim_history()
  runner.commands.clip.zero_()  # eval commands are set below, never the clip's
  dt = inner.step_dt
  steps = int(args.seconds / dt)
  measure_from = steps - int(args.measure_seconds / dt)
  per_cmd = int(args.video_seconds_per_command / dt)
  video_steps = per_cmd * len(COMMANDS) if args.video else 0
  total = max(steps, video_steps)
  sums = {
    k: torch.zeros(n, device=device)
    for k in ("vel_error", "yaw_rate_error", "ee_pos_error", "ee_ori_error")
  }
  vel_sum = torch.zeros(n, 3, device=device)
  measured = torch.zeros(n, device=device)
  fell = torch.zeros(n, dtype=torch.bool, device=device)
  fall_time = torch.full((n,), float("nan"), device=device)
  frames = []
  robot = inner.scene["robot"]
  for i in range(total):
    t = i * dt
    sched = COMMANDS[min(i // per_cmd, len(COMMANDS) - 1)] if per_cmd else COMMANDS[0]
    cmds = [sched, *COMMANDS]
    runner.commands.vel = torch.tensor([c[1] for c in cmds], device=device)
    runner.commands.ee = torch.stack([ee_goal(mean_ee, c[2], t) for c in cmds])
    runner.motion_cmd.time_steps[:] = 0
    with torch.inference_mode():
      obs = runner.env.get_observations()
      state = obs["full_state"].to(device)
      rep_state = rep.represent(state)
      aux = rep.extract_aux_state(state)
      sensor = rep.compute_actor_sensor(
        rep_state,
        runner._sim_context.read(inner),
        aux_state=aux,
        sim_actor_obs=obs["actor"].to(device),
        noisy=False,
      )
      actions, _ = runner.act(
        runner._collection_history(sensor), runner._goals(None, aux)
      )
      next_obs, _, dones, _ = runner.env.step(actions)
      runner._advance_sim_history(next_obs["actor"].to(device), dones)
    if i < steps:
      height = robot.data.root_link_pos_w[:, 2] - inner.scene.env_origins[:, 2]
      tilt = robot.data.projected_gravity_b[:, 2]
      down = (height < fall_h) | (tilt > -math.cos(fall_tilt))
      fall_time = torch.where(
        down & ~fell, torch.full_like(fall_time, t + dt), fall_time
      )
      fell |= down
    if measure_from <= i < steps:
      with torch.inference_mode():
        state = runner.env.get_observations()["full_state"].to(device)
        _, _, v_b, w_b, _, _ = decompose_rep_state(rep.represent(state))
        errs = command_errors(
          runner.motion_cmd, v_b, w_b, runner.commands.vel, runner.commands.ee
        )
      up = (~fell).float()
      for k, v in errs.items():
        sums[k] += v * up
      vel_sum += torch.cat([v_b[:, :2], w_b[:, 2:3]], dim=-1) * up[:, None]
      measured += up
    if i < video_steps:
      frames.append(inner.render())

  results = {}
  for k, (name, cmd, mode) in enumerate(COMMANDS, start=1):
    m = float(measured[k])

    def mean(x, digits, m=m):
      """Return ``x`` averaged over the env's measured steps before its fall, or None."""
      return round(float(x) / m, digits) if m > 0 else None

    results[name] = {
      "command": list(cmd),
      "ee_goal": mode,
      "mean_velocity": [mean(v, 3) for v in vel_sum[k]],
      "velocity_error_m_s": mean(sums["vel_error"][k], 3),
      "yaw_rate_error_rad_s": mean(sums["yaw_rate_error"][k], 3),
      "ee_pos_error_m": mean(sums["ee_pos_error"][k], 4),
      "ee_ori_error_rad": mean(sums["ee_ori_error"][k], 4),
      "measured_s": round(m * dt, 2),
      "fell": bool(fell[k]),
      "fall_time_s": None if not fell[k] else round(float(fall_time[k]), 2),
    }
  out = run_dir / "eval"
  out.mkdir(exist_ok=True)
  summary = {
    "run": run_dir.name,
    "seconds": args.seconds,
    "measured_over_last_seconds": args.measure_seconds,
    "metrics": "averaged over the measured steps before each robot's first fall",
    "observation_noise": args.noise,
    "falls": int(fell[1:].sum()),
    "results": results,
  }
  (out / "eval.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
  print(yaml.safe_dump(summary, sort_keys=False))
  if frames:
    import imageio

    imageio.mimsave(out / "eval.mp4", frames, fps=int(round(1 / dt)))
    print(
      f"[INFO] video {out / 'eval.mp4'}: {', '.join(c[0] for c in COMMANDS)}, {args.video_seconds_per_command:g} s each"
    )
  runner.env.close()


if __name__ == "__main__":
  main()
