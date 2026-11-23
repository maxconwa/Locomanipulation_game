"""CPU tests of run bookkeeping, the stage-2 command law and the clip velocity command."""

from __future__ import annotations

import csv
import dataclasses
import math
from types import SimpleNamespace

import pytest
import torch

from h12_train.marl import goals
from h12_train.marl.config import (
  CommandRewardCfg,
  CommandSamplingCfg,
  ImitationRewardCfg,
)
from h12_train.marl.runs import ProgressCsv, config_from_dict


def _rows(path):
  """Return the CSV's header and rows."""
  with open(path, newline="") as f:
    reader = csv.DictReader(f)
    return reader.fieldnames, list(reader)


def test_progress_csv_widens_its_header_when_keys_appear(tmp_path):
  """A key that first appears in a later row (a fall count) gets a column; earlier rows leave it empty."""
  p = ProgressCsv(tmp_path / "progress.csv")
  p.append({"iteration": 0, "loss": 1.0})
  p.append({"iteration": 1, "loss": 0.5, "Episode_Termination/fall_height": 3})
  p.append({"iteration": 2, "loss": 0.4})
  header, rows = _rows(tmp_path / "progress.csv")
  assert header == ["iteration", "loss", "Episode_Termination/fall_height"]
  assert [r["Episode_Termination/fall_height"] for r in rows] == ["", "3", ""]
  assert (tmp_path / "progress.csv").read_text().count("iteration") == 1


def test_progress_csv_resume_drops_rows_after_the_checkpoint(tmp_path):
  """Reopening for a resume keeps the rows up to the checkpoint's iteration and one header."""
  p = ProgressCsv(tmp_path / "progress.csv")
  for i in range(6):
    p.append({"iteration": i, "loss": float(i)})
  q = ProgressCsv(tmp_path / "progress.csv", keep_through_iteration=3)
  q.append({"iteration": 4, "loss": 40.0})
  header, rows = _rows(tmp_path / "progress.csv")
  assert header == ["iteration", "loss"]
  assert [int(r["iteration"]) for r in rows] == [0, 1, 2, 3, 4]
  assert rows[-1]["loss"] == "40.0"


@pytest.mark.parametrize(
  "cls", [ImitationRewardCfg, CommandRewardCfg, CommandSamplingCfg]
)
def test_reward_and_sampling_cfgs_round_trip_through_run_json(cls):
  """A cfg with changed nested values rebuilds equal from its asdict form (as stored in run.json)."""
  first = dataclasses.fields(cls)[0]
  default = getattr(cls(), first.name)
  changed = (
    dataclasses.replace(default, weight=3.0)
    if dataclasses.is_dataclass(default)
    else (-2.0, 2.0)
  )
  cfg = cls(**{first.name: changed})
  assert config_from_dict(cls, dataclasses.asdict(cfg)) == cfg


def test_runner_cfg_round_trips_through_run_json():
  """The runner cfg, with its nested learner cfgs and tuples, rebuilds equal from its asdict form."""
  from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg

  from h12_train.marl.runner import TwoAgentRunnerCfg

  cfg = TwoAgentRunnerCfg(
    actor_hidden_dims=(8, 4), seed=7, policy=ActorCriticPolicyLearnerCfg(batch_size=3)
  )
  assert config_from_dict(TwoAgentRunnerCfg, dataclasses.asdict(cfg)) == cfg


def _tables(frames: int = 100) -> SimpleNamespace:
  """Return a ClipTables stand-in: tool frames and clip velocities that encode their frame index."""
  t = torch.arange(frames, dtype=torch.float32)
  return SimpleNamespace(
    ee=t[:, None, None].expand(frames, 2, 9).clone(),
    velocity=torch.stack([t, -t, t / 2], dim=-1),
    ee_frames=torch.arange(frames),
  )


def test_command_law_clip_share_and_segment_length():
  """Segments follow the clip with probability 0.25 and last resample_s on average (geometric)."""
  torch.manual_seed(0)
  cfg = CommandSamplingCfg()
  n, dt, steps = 4096, 0.02, 600
  proc = goals.CommandProcess(_tables(), cfg, n, dt, "cpu")
  clip_share, ends = [], 0
  for _ in range(steps):
    before = proc.vel.clone()
    proc.tick()
    proc.refresh(torch.zeros(n, dtype=torch.long))
    clip_share.append(float(proc.clip.mean()))
    ends += int(((proc.vel != before).any(-1) & (proc.clip == 0)).sum())
  assert sum(clip_share) / steps == pytest.approx(cfg.clip_command_prob, abs=0.01)
  # Segment ends that changed a sampled row's command, per row-step, against the law's rate.
  rate = ends / (n * steps) / (1 - cfg.clip_command_prob)
  assert rate == pytest.approx(dt / cfg.resample_s, rel=0.1)


def test_command_law_clip_rows_read_the_clip_and_sampled_rows_stay_in_range():
  """Clip rows carry the table's commands at their motion frame; sampled rows are in the ranges or zero."""
  torch.manual_seed(1)
  cfg = CommandSamplingCfg()
  tables = _tables()
  proc = goals.CommandProcess(tables, cfg, 2000, 0.02, "cpu")
  times = torch.randint(0, 100, (2000,))
  proc.refresh(times)
  clip = proc.clip.bool()
  assert 0 < clip.sum() < 2000
  torch.testing.assert_close(proc.vel[clip], tables.velocity[times[clip]])
  torch.testing.assert_close(proc.ee[clip], tables.ee[times[clip]].flatten(1))
  lo, hi = goals.velocity_bounds(cfg, "cpu")
  v = proc.vel[~clip]
  assert torch.all((v >= lo) & (v <= hi))
  assert (v == 0).all(-1).float().mean() == pytest.approx(cfg.stand_prob, abs=0.03)


def _two_clip_motion(v: float = 0.8, frames: int = 40) -> SimpleNamespace:
  """Return a MotionLoader stand-in: two clips, the first walking +x at ``v`` m/s, the second -x."""
  lin = torch.zeros(2 * frames, 3)
  lin[:frames, 0], lin[frames:, 0] = v, -v
  ang = torch.zeros(2 * frames, 3)
  ang[:frames, 2], ang[frames:, 2] = 0.5, -0.5
  quat = torch.zeros(2 * frames, 4)
  quat[:, 0] = 1.0
  return SimpleNamespace(
    root_lin_vel_w=lin,
    root_ang_vel_w=ang,
    root_quat_w=quat,
    time_step_total=2 * frames,
    motion_ends=torch.tensor([frames, 2 * frames]),
  )


def test_clip_velocity_window_stays_inside_each_clip():
  """At every frame, even the last of one clip and the first of the next, the command is its own clip's velocity."""
  motion = _two_clip_motion()
  vel = goals.clip_velocity(motion)
  torch.testing.assert_close(vel[:40], torch.tensor([[0.8, 0.0, 0.5]]).expand(40, 3))
  torch.testing.assert_close(vel[40:], torch.tensor([[-0.8, 0.0, -0.5]]).expand(40, 3))


def test_clip_velocity_is_in_the_reference_pelvis_frame():
  """A pelvis yawed 90 deg walking along world +x commands body-frame -y."""
  motion = _two_clip_motion()
  half = math.sqrt(0.5)
  motion.root_quat_w[:] = torch.tensor([half, 0.0, 0.0, half])
  vel = goals.clip_velocity(motion)
  torch.testing.assert_close(vel[5], torch.tensor([0.0, -0.8, 0.5]), atol=1e-6, rtol=0)


def test_clip_bounds_of_frames():
  """Each frame maps to its own clip's first and last frame."""
  motion = _two_clip_motion(frames=10)
  lo, hi = goals.clip_bounds(motion, torch.tensor([0, 9, 10, 19]))
  assert lo.tolist() == [0, 0, 10, 10] and hi.tolist() == [9, 9, 19, 19]
