"""Tests of the two-agent split: joints, observations, goals, rewards, both stages, export."""

from __future__ import annotations

import dataclasses
import math
import os

import pytest
import torch
from conftest import requires_gpu
from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_matrix
from tensordict import TensorDict

from h12_train.marl import goals
from h12_train.marl.config import (
  ACTION_DIMS,
  AGENTS,
  JOINT_SLICES,
  PELVIS,
  CommandRewardCfg,
  CommandSamplingCfg,
  ImitationRewardCfg,
)
from h12_train.marl.representation import rotate_into_torso
from h12_train.marl.rewards import command_rewards, imitation_rewards, max_step_rewards
from h12_train.marl.wm_env import fall_probability
from h12_train.motion import robot_joint_names
from h12_train.tasks import TRACKED_BODIES

DT = 0.02


def test_every_joint_is_driven_by_exactly_one_agent():
  """Legs drive the 12 leg joints, arms the torso and 14 arm joints; no joint is held."""
  names = robot_joint_names("h12")
  owned = [n for a in AGENTS for n in names[JOINT_SLICES[a]]]
  assert sorted(owned) == sorted(names) and len(owned) == len(set(owned)) == 27
  legs, arms = names[JOINT_SLICES["legs"]], names[JOINT_SLICES["arms"]]
  assert all(("hip" in n or "knee" in n or "ankle" in n) for n in legs)
  assert arms[0] == "torso_joint" and all(
    ("shoulder" in n or "elbow" in n or "wrist" in n) for n in arms[1:]
  )
  assert ACTION_DIMS == {"legs": 12, "arms": 15}


def test_command_widths():
  """Each agent's stage-2 command has its documented width."""
  assert goals.COMMAND_DIMS == {"legs": 3, "arms": 18}


def test_torso_frame_rotation():
  """A pelvis-frame vector turned by the torso yaw reads as the inverse yaw in the torso."""
  v = torch.tensor([[1.0, 0.0, 0.5]])
  out = rotate_into_torso(v, torch.tensor([math.pi / 2]))
  torch.testing.assert_close(out, torch.tensor([[0.0, -1.0, 0.5]]), atol=1e-6, rtol=0)


def _bodies(n: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
  """Return random tracked-body positions (n, 14, 3) and rotations (n, 14, 3, 3)."""
  pos = torch.randn(n, len(TRACKED_BODIES), 3)
  quat = torch.nn.functional.normalize(torch.randn(n, len(TRACKED_BODIES), 4), dim=-1)
  return pos, matrix_from_quat(quat)


def test_command_rewards_are_maximal_on_the_command_and_follow_the_kernels():
  """On a state that meets both commands the rewards are the kernel weights; a 0.5 m/s
  velocity error costs exp(-1) of the legs' velocity kernel."""
  cfg = CommandRewardCfg()
  pos, rot = _bodies()
  ee_cmd = goals.ee_features(*goals.ee_in_pelvis(pos, rot)).flatten(1)
  v_b = torch.tensor([[0.8, -0.2, 0.0]]).repeat(4, 1)
  w_b = torch.tensor([[0.0, 0.0, 0.3]]).repeat(4, 1)
  vel_cmd = torch.tensor([[0.8, -0.2, 0.3]]).repeat(4, 1)
  q = torch.zeros(4, 27)
  limits = torch.tensor([[-1.0, 1.0]]).repeat(27, 1)
  act = torch.zeros(4, 27)
  r = command_rewards(cfg, v_b, w_b, pos, rot, q, act, act, vel_cmd, ee_cmd, limits, DT)
  torch.testing.assert_close(r[:, 0], torch.full((4,), DT * 2.0))
  torch.testing.assert_close(r[:, 1], torch.full((4,), DT * 2.0))
  assert torch.all(r[:, 2] == 0)
  r = command_rewards(
    cfg,
    v_b + torch.tensor([0.5, 0.0, 0.0]),
    w_b,
    pos,
    rot,
    q,
    act,
    act,
    vel_cmd,
    ee_cmd,
    limits,
    DT,
  )
  torch.testing.assert_close(r[:, 0], torch.full((4,), DT * (1.0 + math.exp(-1.0))))
  torch.testing.assert_close(
    max_step_rewards(None, cfg, DT), torch.tensor([DT * 2.0, DT * 2.0])
  )


def test_command_rewards_penalise_only_the_agents_own_joints():
  """An arm joint past its limit lowers the arms' reward and leaves the legs'."""
  cfg = CommandRewardCfg()
  pos, rot = _bodies(1)
  ee_cmd = goals.ee_features(*goals.ee_in_pelvis(pos, rot)).flatten(1)
  zero3 = torch.zeros(1, 3)
  limits = torch.tensor([[-1.0, 1.0]]).repeat(27, 1)
  q = torch.zeros(1, 27)
  q[0, 20] = 1.5
  act = torch.zeros(1, 27)
  r = command_rewards(
    cfg, zero3, zero3, pos, rot, q, act, act, zero3, ee_cmd, limits, DT
  )
  assert r[0, 0] == pytest.approx(DT * 2.0)
  assert r[0, 1] == pytest.approx(DT * (2.0 + cfg.joint_limit * 0.5), rel=1e-5)


def test_imitation_rewards_are_maximal_on_the_reference():
  """Predicted bodies equal to the reference earn every kernel's weight."""
  cfg = ImitationRewardCfg()
  pos, rot = _bodies()
  quat = quat_from_matrix(rot)
  vel = torch.randn_like(pos)
  ang = torch.randn_like(pos)
  aux = torch.cat([pos[:, PELVIS], quat[:, PELVIS]], dim=-1)
  joint = torch.zeros(4, 54)
  act = torch.zeros(4, 27)
  limits = torch.tensor([[-1.0, 1.0]]).repeat(27, 1)
  r = imitation_rewards(
    cfg, aux, pos, rot, vel, ang, joint, act, act, pos, quat, vel, ang, limits, DT
  )
  ceiling = max_step_rewards(cfg, None, DT)
  torch.testing.assert_close(r[:, 0] + r[:, 2], ceiling[0].expand(4), atol=1e-4, rtol=0)
  torch.testing.assert_close(r[:, 1] + r[:, 2], ceiling[1].expand(4), atol=1e-4, rtol=0)


def test_estop_penalties_hit_only_the_agent_whose_joint_crosses_the_margin():
  """A knee past 0.9 of its estop velocity costs only the legs; an elbow's torque demand past it costs only the arms."""
  from h12_train.marl.config import EstopPenaltyCfg
  from h12_train.marl.rewards import JointLimits, estop_penalties, estop_ratios
  from h12_train.robot.h12_constants import ESTOP_LIMITS

  names = robot_joint_names("h12")
  limits = JointLimits.for_joints(names, "cpu")
  cfg = EstopPenaltyCfg()
  q = torch.zeros(1, 27)
  dq_next = torch.zeros(1, 27)
  knee, elbow = names.index("left_knee_joint"), names.index("left_elbow_joint")
  dq_next[0, knee] = ESTOP_LIMITS["left_knee_joint"].dq
  target = torch.zeros(1, 27)
  target[0, elbow] = 0.9 * ESTOP_LIMITS["left_elbow_joint"].tau / limits.kp[elbow]
  vel, tau = estop_ratios(limits, q, torch.zeros(1, 27), dq_next, target)
  assert float(vel[0, knee]) == pytest.approx(1.0)
  assert float(tau[0, elbow]) == pytest.approx(0.9)
  pen = estop_penalties(cfg, vel, tau)
  assert float(pen[0, 0]) == pytest.approx(cfg.velocity * 0.1, rel=1e-5)
  assert float(pen[0, 1]) == pytest.approx(0.0, abs=1e-6)
  target[0, elbow] *= 1.2
  _, tau = estop_ratios(limits, q, torch.zeros(1, 27), dq_next, target)
  pen = estop_penalties(cfg, vel, tau)
  assert float(pen[0, 1]) == pytest.approx(cfg.torque * 0.18, rel=1e-4)


def test_fall_probability_is_half_at_the_thresholds():
  """The soft fall is 0.5 at the fall height or tilt, near 0 standing and near 1 down."""
  cfg = CommandSamplingCfg()
  up = torch.tensor([[0.0, 0.0, -1.0]])
  p = lambda h, g: float(fall_probability(torch.tensor([h]), g, cfg, 0.05))  # noqa: E731
  assert p(cfg.fall_height, up) == pytest.approx(0.5)
  assert p(1.0, up) < 1e-6 and p(0.3, up) > 0.999
  tilt = torch.tensor([[math.sin(cfg.fall_tilt), 0.0, -math.cos(cfg.fall_tilt)]])
  assert p(1.0, tilt) == pytest.approx(0.5, abs=1e-5)


##
# GPU: the sim, the world model and both stages.
##


def test_run_json_paths_are_repository_relative_and_resolve_back(tmp_path):
  """Paths inside the repository are stored relative to it and resolve back; others stay absolute."""
  from h12_train.marl.runs import REPO_ROOT, from_repo_path, to_repo_path

  inside = REPO_ROOT / "data" / "motions" / "h12" / "walk.npz"
  assert to_repo_path(inside) == "data/motions/h12/walk.npz"
  assert from_repo_path(to_repo_path(inside)) == inside
  assert to_repo_path(tmp_path) == str(tmp_path.resolve())
  assert from_repo_path(str(tmp_path)) == tmp_path


def _cfg(tmp, **kw):
  """Return a small runner cfg that updates every iteration."""
  from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
  from supermimic.learners.wm_learner import WorldModelLearnerCfg

  from h12_train.marl.runner import TwoAgentRunnerCfg

  return TwoAgentRunnerCfg(
    runs_dir=str(tmp),
    buffer_size=64,
    replay_ratio=64,
    log_interval=1,
    save_interval=1000,
    actor_hidden_dims=(64, 64),
    critic_hidden_dims=(32,),
    command_hidden_dims=(32,),
    dynamics_hidden_dims=(64, 64),
    wm=WorldModelLearnerCfg(num_batches=1, batch_size=16, horizon=4),
    policy=ActorCriticPolicyLearnerCfg(batch_size=16, horizon=4),
    **kw,
  )


@pytest.fixture(scope="module")
def stage1(walk_motion, tmp_path_factory):
  """Return a stage-1 runner after a few iterations, and its run directory."""
  if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU")
  os.environ["WANDB_MODE"] = "disabled"
  from supermimic.scripts.train_utils import create_env

  from h12_train.marl.env_cfgs import imitation_env_cfg
  from h12_train.marl.runner import ImitationRunner

  tmp = tmp_path_factory.mktemp("runs")
  cfg = imitation_env_cfg()
  cfg.commands["motion"].motion_file = str(walk_motion)
  cfg.commands["motion"].sampling_mode = "uniform"
  env = create_env(cfg, 16, "cuda:0")
  runner = ImitationRunner(
    env,
    _cfg(tmp, run_name="s1", sampling_mode="uniform", max_iterations=12),
    task_id="t",
    device="cuda:0",
  )
  log_dir = runner.run({"motion_files": [str(walk_motion)], "num_envs": 16})
  return runner, log_dir


@requires_gpu
def test_actors_read_the_torso_imu_and_the_world_model_synthesises_it(stage1):
  """The sim actor group's IMU is the torso's, and the representation reproduces it."""
  runner, _ = stage1
  env = runner.env.unwrapped
  from h12_train.marl.env_cfgs import imitation_env_cfg
  from h12_train.marl.runner import imitation_goal_dims

  # SuperMimic's window of 10 frames: legs 12 joints x [pos, vel] + rot6d; arms 15 x
  # [pos, vel] + 2 tool frames x 9.
  assert imitation_goal_dims(runner) == {"legs": 10 * 30, "arms": 10 * 48}
  assert runner.obs_dim == 3 + 3 + 27 + 27 + 27
  terms = imitation_env_cfg().observations["actor"].terms
  assert terms["base_ang_vel"].params["sensor_name"] == "robot/imu_torso_ang_vel"
  # The runner stepped the env under inference mode, so it is stepped the same way here.
  with torch.inference_mode():
    env.reset()
    zero = torch.zeros(runner.env.num_envs, 27, device="cuda:0")
    for _ in range(5):
      runner.env.step(zero + 0.3 * torch.randn_like(zero))
    obs = runner.env.get_observations()
    sim_ctx = runner._sim_context.read(env)
  state = obs["full_state"]
  rep = runner._representation
  rep_state = rep.represent(state)
  synth = rep.compute_wm_obs(
    rep_state, rep.extract_aux_state(state), rep.joint_state(rep_state), sim_ctx
  )
  bias = env.scene["robot"].data.encoder_bias
  assert (
    bias.abs().max() > 1e-3
  )  # the encoder_bias event is on, so the check below is not vacuous
  torch.testing.assert_close(synth[:, :6], obs["actor"][:, :6], atol=2e-3, rtol=0)
  # Joint positions (with the encoder bias) and velocities.
  torch.testing.assert_close(synth[:, 6:33], obs["actor"][:, 6:33], atol=1e-4, rtol=0)
  torch.testing.assert_close(synth[:, 33:60], obs["actor"][:, 33:60], atol=1e-4, rtol=0)


@requires_gpu
def test_tool_frame_goals_equal_the_sims_grasp_sites_on_the_reference(stage1):
  """The tabulated tool-frame poses equal the sim's grasp-frame sites with the robot on the reference."""
  runner, _ = stage1
  env = runner.env.unwrapped
  motion_cmd = runner.motion_cmd
  m = runner.motion
  n = runner.env.num_envs
  ids = torch.arange(n, device="cuda:0")
  frames = torch.linspace(0, m.time_step_total - 1, n, device="cuda:0").long()
  with torch.inference_mode():
    motion_cmd._write_reference_state_to_sim(
      ids,
      m.root_pos_w[frames] + env.scene.env_origins,
      m.root_quat_w[frames],
      m.root_lin_vel_w[frames],
      m.root_ang_vel_w[frames],
      m.joint_pos[frames],
      m.joint_vel[frames],
    )
    env.sim.forward()
  robot = env.scene["robot"]
  site_ids = robot.find_sites(
    ("left_grasp_frame", "right_grasp_frame"), preserve_order=True
  )[0]
  site_p = robot.data.site_pos_w[:, site_ids]
  site_r = matrix_from_quat(robot.data.site_quat_w[:, site_ids])
  rp = matrix_from_quat(robot.data.root_link_quat_w)
  rel_p = (
    (rp.transpose(-1, -2).unsqueeze(1))
    @ (site_p - robot.data.root_link_pos_w[:, None]).unsqueeze(-1)
  )[..., 0]
  rel_r = rp.transpose(-1, -2).unsqueeze(1) @ site_r
  table = runner.tables.ee[frames]
  torch.testing.assert_close(
    rel_p, table[..., :3], atol=2e-3, rtol=0
  )  # joint clipping to soft limits
  torch.testing.assert_close(
    goals.rot6d_from_matrix(rel_r), table[..., 3:], atol=1e-2, rtol=0
  )


@requires_gpu
def test_a_clip_replayed_in_the_world_model_frame_earns_the_maximum_stage1_rewards(
  stage1,
):
  """Bodies built from the reference state by the representation earn every kernel and do not fall."""
  runner, _ = stage1
  m = runner.motion
  frames = torch.arange(0, m.time_step_total - 1, 7, device="cuda:0")
  full = torch.cat(
    [
      m.root_pos_w[frames],
      m.root_quat_w[frames],
      m.joint_pos[frames],
      m.root_lin_vel_w[frames],
      m.root_ang_vel_w[frames],
      m.joint_vel[frames],
    ],
    dim=-1,
  )
  rep = runner._representation
  rep_state, aux = rep.represent(full), rep.extract_aux_state(full)
  pos, rot, lin, ang = rep.world_frame_bodies(aux, rep_state)
  tp, tq, tl, ta = m.body_state(frames)
  act = torch.zeros(len(frames), 27, device="cuda:0")
  limits = torch.tensor([[-10.0, 10.0]], device="cuda:0").repeat(27, 1)
  cfg = ImitationRewardCfg()
  r = imitation_rewards(
    cfg,
    aux,
    pos,
    rot,
    lin,
    ang,
    rep.joint_state(rep_state),
    act,
    act,
    tp,
    tq,
    tl,
    ta,
    limits,
    DT,
  )
  ceiling = max_step_rewards(cfg, None, DT).to("cuda:0")
  torch.testing.assert_close(
    r[:, 0] + r[:, 2], ceiling[0].expand(len(frames)), atol=1e-3, rtol=0
  )
  torch.testing.assert_close(
    r[:, 1] + r[:, 2], ceiling[1].expand(len(frames)), atol=1e-3, rtol=0
  )
  p = runner.wm_env._compute_term_prob(aux, tp, tq)
  assert p.max() < 1e-6
  # Negative controls: moving one agent's joint off the reference lowers that agent's own
  # terms and leaves the other's, so a wrong body index set fails.
  names = list(runner.env.unwrapped.scene["robot"].joint_names)
  for joint, hit, kept in (("left_elbow_joint", 1, 0), ("left_knee_joint", 0, 1)):
    off = full.clone()
    off[:, 7 + names.index(joint)] += 0.5
    rs, ax = rep.represent(off), rep.extract_aux_state(off)
    r_off = imitation_rewards(
      cfg,
      ax,
      *rep.world_frame_bodies(ax, rs),
      rep.joint_state(rs),
      act,
      act,
      tp,
      tq,
      tl,
      ta,
      limits,
      DT,
    )
    assert (r_off[:, hit] < r[:, hit] - 1e-3).all(), joint
    torch.testing.assert_close(r_off[:, kept], r[:, kept], atol=1e-5, rtol=0)


@requires_gpu
def test_stage1_updates_without_nans(stage1):
  """Stage 1 ran world-model and policy updates with finite losses and parameters."""
  runner, log_dir = stage1
  import csv

  rows = list(csv.DictReader(open(log_dir / "progress.csv")))
  assert any(r.get("Policy/return_legs") not in (None, "") for r in rows)
  for row in rows:
    for k, v in row.items():
      if k.startswith(("Policy/", "WM/", "Loss/")) and v not in ("", None):
        assert math.isfinite(float(v)), k
  for a in AGENTS:
    for p in runner.actors[a].parameters():
      assert torch.isfinite(p).all()
  assert (log_dir / "actors.pt").exists() and (log_dir / "world_model.pt").exists()


@pytest.fixture(scope="module")
def stage2(stage1, walk_motion, tmp_path_factory):
  """Return a stage-2 runner trained a few iterations from the stage-1 run, its directory and the stage-1 actors."""
  from supermimic.scripts.train_utils import create_env

  from h12_train.marl.env_cfgs import command_env_cfg
  from h12_train.marl.runner import CommandRunner

  runner1, log_dir1 = stage1
  sampling = CommandSamplingCfg()
  cfg = command_env_cfg(sampling)
  cfg.commands["motion"].motion_file = str(walk_motion)
  cfg.commands["motion"].sampling_mode = "uniform"
  env = create_env(cfg, 16, "cuda:0")
  runner = CommandRunner(
    env,
    _cfg(log_dir1.parent, run_name="s2", sampling_mode="uniform", max_iterations=12),
    task_id="t",
    device="cuda:0",
    stage1_dir=log_dir1,
    sampling=sampling,
  )
  before = {
    a: {k: v.clone() for k, v in runner.actors[a].imitation.state_dict().items()}
    for a in AGENTS
  }
  enc = {
    a: [p.detach().clone() for p in runner.actors[a].command_encoder.parameters()]
    for a in AGENTS
  }
  log_dir = runner.run(
    {
      "motion_files": [str(walk_motion)],
      "num_envs": 16,
      "stage1": str(log_dir1),
      "sampling": dataclasses.asdict(sampling),
    }
  )
  return runner, log_dir, before, enc


@requires_gpu
def test_stage2_keeps_the_stage1_actors_frozen_and_trains_the_command_encoders(stage2):
  """The decoders, stage-1 encoders and their normalisers are unchanged; the command encoders moved."""
  runner, _, before, enc = stage2
  for a in AGENTS:
    after = runner.actors[a].imitation.state_dict()
    for k, v in before[a].items():
      assert torch.equal(after[k], v), (a, k)
    moved = [
      not torch.equal(p, q)
      for p, q in zip(
        runner.actors[a].command_encoder.parameters(), enc[a], strict=True
      )
    ]
    assert any(moved), a
    for p in runner.actors[a].parameters():
      assert torch.isfinite(p).all()


@requires_gpu
def test_stage2_sim_ends_episodes_on_absolute_falls(stage2):
  """The stage-2 sim's terminations are the absolute pelvis height and tilt, not the reference's."""
  runner, _, _, _ = stage2
  names = runner.env.unwrapped.termination_manager.active_terms
  assert {"fall_height", "fall_tilt"} <= set(names)
  assert "anchor_pos" not in names and "anchor_ori" not in names


@requires_gpu
def test_export_reproduces_the_actors_and_deploy_reference_reproduces_the_rollout(
  stage2, tmp_path
):
  """The export's TorchScript actors match the torch actors, and DeployPolicy, built from
  the export directory alone, replays a recorded sim rollout's raw readings to the same
  actions; export.yaml carries per-joint action scales and the estop limits."""
  import numpy as np
  import yaml

  from h12_train.robot.h12_constants import ESTOP_LIMITS, H12_ACTION_SCALE
  from h12_train.scripts.deploy_reference import DeployPolicy, projected_gravity, replay
  from h12_train.scripts.export import export_run

  _, log_dir, _, _ = stage2
  out = tmp_path / "export"
  parity = export_run(log_dir, out, num_envs=4, rollout_steps=60, num_random=256)
  assert parity["deploy_reference"]["rollout"] < 1e-4
  for a in AGENTS:
    assert max(v for k, v in parity[a].items() if k != "rollout_samples") < 1e-4
  rec = dict(np.load(out / "deploy_parity.npz"))
  assert rec["actions"].shape == (60, 4, 27) and rec["reset"][0].all()
  assert replay(out, rec) < 1e-4
  spec = yaml.safe_load((out / "export.yaml").read_text())
  assert spec["action_scale"] == [
    round(H12_ACTION_SCALE[n], 6) for n in spec["joint_names"]
  ]
  assert spec["estop_limits"]["left_elbow_joint"]["tau"] == pytest.approx(
    ESTOP_LIMITS["left_elbow_joint"].tau
  )
  policy = DeployPolicy(out)
  assert policy.history_length == spec["history_length"]
  assert projected_gravity(np.array([1.0, 0, 0, 0])).tolist() == [0.0, 0.0, -1.0]
  # A pelvis pitched 90 deg nose-down (about +y) sees gravity along its +x axis.
  half = np.sqrt(0.5)
  np.testing.assert_allclose(
    projected_gravity(np.array([half, 0, half, 0])), [1.0, 0.0, 0.0], atol=1e-12
  )
  assert not (tmp_path / ".export.tmp").exists()


@requires_gpu
def test_tool_frame_forward_kinematics_of_export_yaml_match_the_tables(stage1):
  """deploy_reference's tool-frame FK (export.yaml's chain and offset) gives the training tables' poses."""
  import numpy as np

  from h12_train.marl.config import GRASP_OFFSET
  from h12_train.scripts.deploy_reference import tool_frames_in_pelvis

  runner, _ = stage1
  names = list(runner.env.unwrapped.scene["robot"].joint_names)
  for frame in (0, 50):
    q = runner.motion.joint_pos[frame].cpu().numpy().astype(np.float64)
    fk = tool_frames_in_pelvis(q, names, list(GRASP_OFFSET))
    np.testing.assert_allclose(
      fk, runner.tables.ee[frame].flatten().cpu().numpy(), atol=1e-4
    )


@requires_gpu
def test_world_model_clamps_targets_as_the_sim_does(stage1):
  """For actions far out of range, the world model's processed targets equal the sim action
  term's clipped ones, a saturated joint gets no gradient, and the dynamics' action
  normaliser only ever sees clamped targets."""
  runner, _ = stage1
  term = runner.env.unwrapped.action_manager.get_term("joint_pos")
  n = runner.env.num_envs
  action = 40.0 * torch.randn(n, 27, device="cuda:0")
  with torch.inference_mode():
    term.process_actions(action)
    sim_target = term._processed_actions.clone()
  a = action.clone().requires_grad_(True)
  wm_target = runner._dynamics.proc(a)
  torch.testing.assert_close(wm_target.detach(), sim_target, atol=1e-6, rtol=0)
  saturated = (sim_target <= term._clip[:, :, 0] + 1e-6) | (
    sim_target >= term._clip[:, :, 1] - 1e-6
  )
  assert saturated.any() and not saturated.all()
  (grad,) = torch.autograd.grad(wm_target.sum(), a)
  assert torch.all(grad[saturated] == 0) and torch.all(grad[~saturated] > 0)
  norm = runner._dynamics.action_normalizer
  saved = {k: v.clone() for k, v in norm.state_dict().items()}
  state = runner.env.get_observations()["full_state"].to("cuda:0")
  runner.world_model_learner.update_normalization(state, action)
  low, high = runner._dynamics.target_low, runner._dynamics.target_high
  assert torch.all(norm._mean >= low - 1e-5) and torch.all(norm._mean <= high + 1e-5)
  norm.load_state_dict(saved)


@requires_gpu
def test_goals_carry_each_agents_joints_and_tool_frames(stage1):
  """The legs' goal holds the 12 leg joints' targets by name, the arms' the torso's and arm
  joints' and both tool frames, over SuperMimic's window; frame 0's rel-ori is identity on the reference."""
  from supermimic.representations import goal_window_indices

  runner, _ = stage1
  m = runner.motion
  names = list(runner.env.unwrapped.scene["robot"].joint_names)
  legs = [
    names.index(n) for n in names if any(k in n for k in ("hip", "knee", "ankle"))
  ]
  arms = [names.index("torso_joint")] + [
    names.index(n) for n in names if any(k in n for k in ("shoulder", "elbow", "wrist"))
  ]
  t = torch.tensor([3, 40], device="cuda:0")
  idx = goal_window_indices(m, t)
  aux = goals.reference_aux_state(m, t)
  lg = goals.legs_goal(m, t, aux)
  ag = goals.arms_goal(runner.tables, t)
  w = idx.shape[1]
  lc = lg[:, : w * 24].unflatten(-1, (w, 24))
  torch.testing.assert_close(lc[..., :12], m.joint_pos[idx][..., legs])
  torch.testing.assert_close(lc[..., 12:], m.joint_vel[idx][..., legs])
  rel = lg[:, w * 24 :].unflatten(-1, (w, 6))
  torch.testing.assert_close(
    rel[:, 0],
    torch.tensor([1.0, 0, 0, 1, 0, 0], device="cuda:0").expand(2, 6),
    atol=1e-5,
    rtol=0,
  )
  ac = ag[:, : w * 30].unflatten(-1, (w, 30))
  torch.testing.assert_close(ac[..., :15], m.joint_pos[idx][..., arms])
  torch.testing.assert_close(ac[..., 15:], m.joint_vel[idx][..., arms])
  torch.testing.assert_close(ag[:, w * 30 :], runner.tables.ee[idx].flatten(1))


@requires_gpu
def test_policy_update_leaves_the_world_model_bit_identical_and_moves_both_actors(
  stage1,
):
  """A policy update changes neither the dynamics' parameters nor its normalisers, and moves both actors."""
  runner, _ = stage1
  dyn = {k: v.clone() for k, v in runner._dynamics.state_dict().items()}
  act = {a: [p.detach().clone() for p in runner.actors[a].parameters()] for a in AGENTS}
  runner.learner.update()
  torch.cuda.synchronize()
  for k, v in runner._dynamics.state_dict().items():
    assert torch.equal(v, dyn[k]), k
  for a in AGENTS:
    assert any(
      not torch.equal(p, q)
      for p, q in zip(runner.actors[a].parameters(), act[a], strict=True)
    ), a


def _rollout_grads(runner, horizon: int = 4):
  """Return each agent's gradient of its own imagined return w.r.t. its trainable parameters (None where unused)."""
  from h12_train.marl.learner import trainable

  wm = runner.wm_env
  for m in runner.actors.values():
    m.train()
  obs = wm.reset(wm.sample_initial_states())
  ret = {a: 0.0 for a in AGENTS}
  for _ in range(horizon):
    actions = torch.cat([runner.actors[a](obs[a]) for a in AGENTS], dim=-1)
    obs, r, _, _ = wm.step(actions)
    ret["legs"] = ret["legs"] + r[:, 0] + r[:, 2]
    ret["arms"] = ret["arms"] + r[:, 1] + r[:, 2]
  out = {}
  for i, a in enumerate(AGENTS):
    loss = -ret[a].mean() + runner.actors[a].auxiliary_loss().mean()
    out[a] = torch.autograd.grad(
      loss, trainable(runner.actors[a]), retain_graph=i == 0, allow_unused=True
    )
  return out


@requires_gpu
def test_every_stage1_actor_parameter_gets_a_gradient(stage1):
  """Every trainable parameter of both stage-1 actors is on its own return's graph."""
  runner, _ = stage1
  for a, grads in _rollout_grads(runner).items():
    assert all(g is not None for g in grads), a


@requires_gpu
def test_prior_is_zero_off_the_clip_rows_and_leaves_the_frozen_actor_untouched(stage2):
  """The latent prior is non-zero only on clip-segment rows and gives no gradient to the
  frozen stage-1 actor; every command-encoder parameter gets a gradient."""
  runner, _, _, _ = stage2
  for a in AGENTS:
    actor = runner.actors[a]
    actor.train()
    n = 32
    td = TensorDict(
      {
        "history": torch.randn(
          n, runner.cfg.history_length, runner.obs_dim, device="cuda:0"
        ),
        "goal_command": torch.randn(n, goals.COMMAND_DIMS[a], device="cuda:0"),
        "goal_motion": torch.randn(
          n, actor.imitation.goal_normalizers["motion"]._mean.shape[-1], device="cuda:0"
        ),
        "prior_mask": (torch.arange(n, device="cuda:0") % 2).float(),
      },
      batch_size=[n],
    )
    actor(td)
    aux = actor.auxiliary_loss()
    assert torch.all(aux[0::2] == 0) and torch.all(aux[1::2] > 0)
    aux.sum().backward()
    assert all(p.grad is None for p in actor.imitation.parameters())
    assert all(
      p.grad is not None and p.grad.abs().sum() > 0
      for p in actor.command_encoder.parameters()
    )
    actor.zero_grad(set_to_none=True)
  for a, grads in _rollout_grads(runner).items():
    assert all(g is not None and g.abs().sum() > 0 for g in grads), a


@requires_gpu
def test_stage2_prior_goals_are_stage1s_on_the_reference(stage2):
  """The world model's prior goals are stage 1's goals on the clip (the reference root pose), whatever the robot's pose."""
  runner, _, _, _ = stage2
  wm = runner.wm_env
  start = wm.sample_initial_states()
  start["state"][:, :2] += 1.0  # move the robots away from the reference
  obs = wm.reset(start)
  t = wm.motion_times
  ref_aux = goals.reference_aux_state(runner.motion, t)
  torch.testing.assert_close(
    obs["legs"]["goal_motion"], goals.legs_goal(runner.motion, t, ref_aux)
  )
  torch.testing.assert_close(
    obs["arms"]["goal_motion"], goals.arms_goal(runner.tables, t)
  )
  clip = obs["legs"]["prior_mask"].bool()
  torch.testing.assert_close(
    obs["legs"]["goal_command"][clip], runner.tables.velocity[t[clip]]
  )


@requires_gpu
def test_stage2_sim_and_world_model_share_the_command_law_and_terminations(stage2):
  """The sim and the world model run one CommandProcess law (clip segments included) and one fall rule."""
  runner, log_dir, _, _ = stage2
  assert type(runner.commands) is type(runner.wm_env.commands) is goals.CommandProcess
  assert runner.commands.cfg == runner.wm_env.commands.cfg == runner.sampling
  assert runner.commands.end_prob == runner.wm_env.commands.end_prob
  clip = runner.commands.clip.bool()
  torch.testing.assert_close(
    runner.commands.vel[clip],
    runner.tables.velocity[runner.motion_cmd.time_steps[clip]],
  )
  lo, hi = goals.velocity_bounds(runner.sampling, "cuda:0")
  assert torch.all((runner.tables.velocity >= lo) & (runner.tables.velocity <= hi))
  terms = runner.env.unwrapped.cfg.terminations
  assert terms["fall_height"].params["height"] == runner.wm_env.sampling.fall_height
  assert terms["fall_tilt"].params["angle"] == runner.wm_env.sampling.fall_tilt


@requires_gpu
def test_stage2_logs_commands_and_estop_margins_but_no_clip_tracking(stage2):
  """Stage 2's progress.csv has the command errors and estop crossings, and no clip tracking metrics or rewards."""
  import csv

  _, log_dir, _, _ = stage2
  header = csv.DictReader(open(log_dir / "progress.csv")).fieldnames
  assert "Command/vel_error" in header and "Safety/legs_dq_over_0.9" in header
  assert "Safety/arms_force_saturated" in header and "Policy/return_arms" in header
  assert not any(k.startswith(("Metrics/motion", "Episode_Reward")) for k in header)


@requires_gpu
def test_stage1_sim_terminations_equal_the_world_models(stage1):
  """The world model's soft termination thresholds are the sim's, and its probability is 0.5 exactly there."""
  runner, _ = stage1
  terms = runner.env.unwrapped.cfg.terminations
  assert runner.wm_env._anchor_pos_threshold == terms["anchor_pos"].params["threshold"]
  assert runner.wm_env._anchor_ori_threshold == terms["anchor_ori"].params["threshold"]
  m = runner.motion
  t = torch.tensor([5], device="cuda:0")
  tp, tq, _, _ = m.body_state(t)
  aux = goals.reference_aux_state(m, t)
  aux[:, 2] -= runner.wm_env._anchor_pos_threshold
  assert float(runner.wm_env._compute_term_prob(aux, tp, tq)) == pytest.approx(
    0.5, abs=1e-4
  )


@requires_gpu
def test_a_new_run_refuses_an_existing_run_directory(stage1, walk_motion):
  """Starting a run under an existing run name raises instead of overwriting it."""
  from supermimic.scripts.train_utils import create_env

  from h12_train.marl.env_cfgs import imitation_env_cfg
  from h12_train.marl.runner import ImitationRunner

  _, log_dir = stage1
  cfg = imitation_env_cfg()
  cfg.commands["motion"].motion_file = str(walk_motion)
  cfg.commands["motion"].sampling_mode = "uniform"
  runner = ImitationRunner(
    create_env(cfg, 4, "cuda:0"),
    _cfg(
      log_dir.parent, run_name=log_dir.name, sampling_mode="uniform", max_iterations=2
    ),
    task_id="t",
    device="cuda:0",
  )
  with pytest.raises(FileExistsError):
    runner.run({"motion_files": [str(walk_motion)], "num_envs": 4})
  runner.env.close()


@requires_gpu
def test_resume_restores_everything_and_continues_the_curves(stage1, walk_motion):
  """A resumed stage-1 run starts with the checkpoint's networks, normalisers and optimiser
  states, continues the iteration count and wall time, and progress.csv keeps one header
  and strictly increasing iterations."""
  import csv

  from supermimic.scripts.train_utils import create_env

  from h12_train.marl.env_cfgs import imitation_env_cfg
  from h12_train.marl.runner import ImitationRunner
  from h12_train.marl.runs import read_checkpoint_info

  _, log_dir = stage1
  info = read_checkpoint_info(log_dir)
  saved = torch.load(
    log_dir / "checkpoint.pt", map_location="cuda:0", weights_only=False
  )
  cfg = imitation_env_cfg()
  cfg.commands["motion"].motion_file = str(walk_motion)
  cfg.commands["motion"].sampling_mode = "uniform"
  runner = ImitationRunner(
    create_env(cfg, 16, "cuda:0"),
    _cfg(
      log_dir.parent,
      run_name=log_dir.name,
      sampling_mode="uniform",
      max_iterations=info["iteration"] + 9,
      resume_warmup=2,
    ),
    task_id="t",
    device="cuda:0",
  )
  runner.load_checkpoint(log_dir / "checkpoint.pt")
  assert (
    runner.start_iteration == info["iteration"] + 1
    and runner._wall_offset == info["wall_s"]
  )
  for a in AGENTS:
    for k, v in runner.actors[a].state_dict().items():
      assert torch.equal(v, saved["actors"][a][k]), (a, k)
  for k, v in runner._dynamics.state_dict().items():
    assert torch.equal(v, saved["world_model"]["dynamics"][k]), k
  for name, opts in runner._optimizers().items():
    for opt, sd in zip(opts, saved["optimizers"][name], strict=True):
      assert len(opt.state) == len(sd["state"]) > 0, name
      for group in opt.param_groups:
        if torch.is_tensor(group["lr"]):
          assert group["lr"].is_cuda, name
  runner.run({}, resume=True)
  lines = (log_dir / "progress.csv").read_text().splitlines()
  assert sum(line.startswith("iteration,") for line in lines) == 1
  rows = list(csv.DictReader(open(log_dir / "progress.csv")))
  its = [int(r["iteration"]) for r in rows]
  assert its == sorted(set(its)) and its[-1] == info["iteration"] + 8
  walls = [float(r["wall_s"]) for r in rows]
  assert walls == sorted(walls)
  assert any(
    r.get("Policy/return_legs")
    for r in rows
    if int(r["iteration"]) > info["iteration"] + 2
  )
  assert read_checkpoint_info(log_dir)["iteration"] == info["iteration"] + 8
  assert "resumed" in __import__("json").loads((log_dir / "run.json").read_text())


@requires_gpu
def test_a_world_model_of_another_action_space_is_refused(stage1):
  """Loading a world model saved with another action scale (an old run) raises instead of
  silently overwriting the per-joint scale."""
  runner, _ = stage1
  bundle = runner._wm.bundle()
  bundle["dynamics"] = dict(bundle["dynamics"])
  bundle["dynamics"]["action_scale"] = torch.full_like(
    bundle["dynamics"]["action_scale"], 0.25
  )
  with pytest.raises(ValueError, match="another action space"):
    runner._load_world_model(bundle)


def test_estop_position_penalty_starts_in_the_band_before_the_limit():
  """A hip yaw at its estop position limit costs the legs ``position``; half way into the band costs half; outside costs nothing."""
  from h12_train.marl.config import EstopPenaltyCfg
  from h12_train.marl.rewards import JointLimits, estop_penalties, estop_position_depth
  from h12_train.robot.h12_constants import ESTOP_LIMITS

  names = robot_joint_names("h12")
  limits = JointLimits.for_joints(names, "cpu")
  cfg = EstopPenaltyCfg(position=-5.0, position_margin=0.05)
  hip = names.index("left_hip_yaw_joint")
  zero = torch.zeros(1, 27)
  for room, cost in ((0.0, -5.0), (0.025, -2.5), (0.06, 0.0)):
    q = torch.zeros(1, 27)
    q[0, hip] = ESTOP_LIMITS["left_hip_yaw_joint"].q_high - room
    pen = estop_penalties(
      cfg, zero, zero, estop_position_depth(limits, q, cfg.position_margin)
    )
    assert float(pen[0, 0]) == pytest.approx(cost, abs=1e-4)
    assert float(pen[0, 1]) == pytest.approx(0.0, abs=1e-6)
  off = estop_penalties(EstopPenaltyCfg(), zero, zero, estop_position_depth(limits, q, 0.05))
  assert float(off.abs().sum()) == 0.0
