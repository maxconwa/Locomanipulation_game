"""The policy tests in Isaac: every case of the case file (cases.py) on a checkpoint, all robots in one rollout.

    PYTHONPATH=source/locomanipulation_game python -m evals.policy_tests.isaac --cases cases.npz \
        --checkpoint <run>/checkpoints/agent_<N>.pt --out <file.npz> [--correction on|off] [--colliders full]

The run's own env with the case's robots written over training's draws: masses, payloads, friction, joint friction, the
motors' gains and strength, encoder offsets, hip-roll drive, delays, IMU errors, the start. What was written is read back
and the test stops where PhysX holds something else. The recording is mujoco.py's, for score.py. An env that ends its
episode starts again as another robot, so its case ends there."""

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from evals.common import conditions as C  # noqa: E402
from evals.policy_tests import cases as K  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--cases", type=Path, required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--correction", choices=["on", "off"], default="on", help="off: the learned arm correction at 0.")
parser.add_argument("--colliders", choices=["full", "old"], default="full")
parser.add_argument("--legs_file", type=str, default=None, help="An exported legs.pt that acts instead of the checkpoint's legs (which still give the task, the inputs and the arms).")
parser.add_argument("--lead_ms", type=float, default=0.0, help="Gravity's direction turned on by the unfiltered gyro times this before the policies read it, "
                    "as GOLEM's gravity_lead_s; for a late orientation.")
import importlib.util
if importlib.util.find_spec("isaaclab_newton"):
    raise SystemExit("not ported to Isaac Lab 3.x yet: run it under 2.3 (env_isaaclab)")
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
args.headless = True
simulation_app = AppLauncher(args).app


import gymnasium as gym  # noqa: E402
import locomanipulation_game  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

if REPO not in Path(locomanipulation_game.__file__).resolve().parents:
    raise SystemExit(f"locomanipulation_game comes from {locomanipulation_game.__file__}, not this checkout: set PYTHONPATH"
                     f"={REPO}/source/locomanipulation_game")
from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner  # noqa: E402

from isaaclab.actuators import IdealPDActuator  # noqa: E402
from isaaclab.managers import EventTermCfg, ObservationTermCfg  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul  # noqa: E402
from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
import locomanipulation_game.tasks.locomanip_marl.locomanip_marl_env_cfg as CFG  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.hip_roll_drive import reported_joint_state  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.run_files import evaluation_cfgs, read_run_env, replay_run  # noqa: E402

from evals.common.target_odometry import TargetOdometry  # noqa: E402
from evals.isaac import env as E  # noqa: E402

CASES = K.load(args.cases)
NAMES = [str(n) for n in CASES["joints"]]
ARM_LINKS = [f"{side}_{part}_link" for side in ("left", "right") for part in
             ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
# every policy on the same robot, whatever it trained on: the one these tests' recordings were made with. A later argument (env.feet=block) wins
extra = [f"env.colliders={args.colliders}", "env.feet=mesh", "env.one_friction=false", "env.one_joint_speed=false"] + hydra_args
checkpoint, run_dir, task, _ = replay_run(args.checkpoint, None, extra)


def tensor(key: str, device, dtype=torch.float) -> torch.Tensor:
    return torch.tensor(CASES[key], dtype=dtype, device=device)


def start_state(env, env_ids):
    """Reset event, after training's own: the case's start and its motors' gains and strength."""
    robot, dev = env.scene["robot"], env.device
    ids = torch.arange(env.num_envs, device=dev) if env_ids is None else torch.as_tensor(env_ids, device=dev)
    joints = robot.find_joints(NAMES, preserve_order=True)[0]
    root = robot.data.default_root_state[ids].clone()
    root[:, :3] += env.scene.env_origins[ids]
    root[:, 2] += tensor("start_z", dev)[ids]
    rp, zero = tensor("start_rp", dev)[ids], torch.zeros(len(ids), device=dev)
    root[:, 3:7] = quat_mul(quat_from_euler_xyz(rp[:, 0], zero, zero), quat_from_euler_xyz(zero, rp[:, 1], zero))
    root[:, 7:] = tensor("start_vel", dev)[ids]
    robot.write_root_pose_to_sim(root[:, :7], env_ids=ids)
    robot.write_root_velocity_to_sim(root[:, 7:], env_ids=ids)
    q = robot.data.default_joint_pos[ids][:, joints] + tensor("start_q", dev)[ids]
    robot.write_joint_state_to_sim(q, tensor("start_qd", dev)[ids], joint_ids=joints, env_ids=ids)
    gain, strength = tensor("gain", dev)[ids], tensor("strength", dev)[ids]
    for name, act in robot.actuators.items():
        if not isinstance(act, IdealPDActuator):
            continue
        cols = [NAMES.index(j) for j in act.joint_names]
        kp, kd, limit = env._actuator_nominal[name]
        act.stiffness[ids] = kp[ids] * gain[:, cols] * strength[:, cols]
        act.damping[ids] = kd[ids] * gain[:, cols] * strength[:, cols]
        act.effort_limit[ids] = limit[ids] * strength[:, cols]


def write_robots(base) -> str:
    """The case's bodies, friction and drives into the built env, read back. Returns the active colliders."""
    robot, dev, n = base.scene["robot"], base.device, base.num_envs
    view, ids = robot.root_physx_view, torch.arange(n)
    names = robot.body_names
    at = lambda x: names.index(x)  # noqa: E731
    mass, nominal = view.get_masses().clone(), robot.data.default_mass.cpu()
    inertia, com = robot.data.default_inertia.cpu().clone(), view.get_coms().clone()
    com[..., :3] -= base.payload_com_shift_b.cpu()   # training's payloads out again
    want = mass.clone()
    want[:, at("torso_link")] = nominal[:, at("torso_link")] + tensor("torso_kg", "cpu")
    for k, link in enumerate(ARM_LINKS):
        want[:, at(link)] = nominal[:, at(link)] * tensor("arm_mass_scale", "cpu")[:, k]
    shift, offset = torch.zeros(n, len(names), 3), tensor("payload_offset", "cpu")
    for k, side in enumerate(("left", "right")):
        b, kg = at(f"{side}_wrist_yaw_link"), tensor("payload_kg", "cpu")[:, k]
        total = want[:, b] + kg
        shift[:, b] = (want[:, b, None] * com[:, b, :3] + kg[:, None] * offset) / total[:, None] - com[:, b, :3]
        shift[kg == 0, b] = 0.0
        want[:, b] = total
    com[..., :3] += shift
    inertia *= (want / nominal)[..., None]
    view.set_masses(want, ids)
    view.set_inertias(inertia, ids)
    robot.data._root_physx_view.set_coms(com, ids)
    base.payload_com_shift_b, base.hand_payload = shift.to(dev), tensor("payload_kg", dev)
    # friction: a foot's shapes, and the rest of the robot's
    counts = [robot._physics_sim_view.create_rigid_body_view(p).max_shapes for p in view.link_paths[0]]
    if sum(counts) != view.max_shapes:
        raise SystemExit(f"{sum(counts)} shapes on the links, {view.max_shapes} on the robot")
    material = view.get_material_properties().clone()
    first = np.cumsum([0, *counts])
    for b, link in enumerate(names):
        col = ("left_ankle_roll_link", "right_ankle_roll_link").index(link) if "ankle_roll" in link else 2
        s = slice(int(first[b]), int(first[b + 1]))
        material[:, s, 0] = tensor("friction_static", "cpu")[:, col, None]
        material[:, s, 1] = tensor("friction_dynamic", "cpu")[:, col, None]
        material[:, s, 2] = 0.0
    view.set_material_properties(material, ids)
    joints = torch.as_tensor(robot.find_joints(NAMES, preserve_order=True)[0], device=dev)
    coulomb = tensor("coulomb_nm", dev)
    robot.write_joint_friction_coefficient_to_sim(
        joint_friction_coeff=coulomb, joint_dynamic_friction_coeff=coulomb, joint_viscous_friction_coeff=tensor("viscous_nms", dev),
        joint_ids=joints, env_ids=torch.arange(n, device=dev))
    drive = base.hip_roll_drive
    if drive is None:
        raise SystemExit("the cases need a run with the hip-roll drive")
    order = [("left_hip_roll_joint", "right_hip_roll_joint").index(j) for j in drive.joint_names]
    drive.spring_k[:], drive.spring_c[:] = tensor("drive_k", dev)[:, order], tensor("drive_c", dev)[:, order]
    drive.rotor_inertia = tensor("drive_J", dev)[:, order]
    drive._inv_rotor_inertia = 1.0 / drive.rotor_inertia
    drive.rigid[:] = tensor("drive_rigid", dev, torch.bool)
    base._drive_ramped = False                       # no new draw of the rigid ones at a reset
    base._physx_props = None
    for what, got, asked in (("masses", view.get_masses(), want), ("centres of mass", view.get_coms()[..., :3], com[..., :3]),
                             ("inertias", view.get_inertias(), inertia), ("friction", view.get_material_properties(), material)):
        if not torch.allclose(got.cpu(), asked, rtol=1e-3, atol=1e-4):
            raise SystemExit(f"PhysX did not take the cases' {what}: off by {(got.cpu() - asked).abs().max():.3g}")
    shapes = {k: v for k, v in sorted(zip(names, counts)) if v}
    return f"{sum(counts)} shapes on {len(shapes)} links (with the USD's disabled ones: 14 on the grippers): " + ", ".join(f"{k} {v}" for k, v in shapes.items())


def write_sensors(base):
    """The case's encoder offsets and IMU errors, over the reset's own draws and before the controllers read the joints."""
    dev, imu = base.device, base.lowstate_imu
    joints = base.scene["robot"].find_joints(NAMES, preserve_order=True)[0]
    base.encoder_offset[:] = 0.0
    base.encoder_offset[:, joints] = tensor("encoder_rad", dev)
    bias = torch.deg2rad(tensor("imu_bias_deg", dev))
    imu.bias_quat[:] = quat_from_euler_xyz(bias[:, 0], bias[:, 1], bias[:, 2])
    imu.lag[:] = torch.round(tensor("imu_lag_s", dev) / imu.dt).long().clamp(0, imu.depth - 1)
    imu.gyro_bias[:], imu.vib_gain[:] = tensor("gyro_bias", dev), tensor("vib_gain", dev)
    imu.vib_hz[:], imu.vib_phase[:] = tensor("vib_hz", dev), tensor("vib_phase", dev)


class RawGyro:
    """The gyro's low-pass, which also keeps what went into it."""

    def __init__(self, lowpass):
        self.lowpass, self.raw = lowpass, None

    def __call__(self, gyro):
        self.raw = gyro.clone()
        return self.lowpass(gyro)

    def __getattr__(self, name):
        return getattr(self.lowpass, name)


def lead_gravity(imu, seconds: float):
    """The deploy's correction of a late orientation: g - lead * cross(gyro, g), normalised (GOLEM sensors/imu.py lead_gravity)."""
    keep, plain = RawGyro(imu.gyro_lowpass), imu.projected_gravity
    imu.gyro_lowpass = keep

    def corrected():
        g = plain()
        if keep.raw is None:
            return g
        g = g - seconds * torch.linalg.cross(keep.raw, g, dim=-1)
        return g / g.norm(dim=-1, keepdim=True)
    imu.projected_gravity = corrected


ODOMETRY = {"model": None, "step": 0, "out": None}


def target_odometry(env) -> torch.Tensor:
    """The legs' distance to where the move should end, as MuJoCo's test gives it (sim.py): one step of the model per policy step."""
    if ODOMETRY["model"] is None or not getattr(env, "common_step_counter", 0):
        return torch.zeros(env.num_envs, 3, device=env.device)
    if ODOMETRY["step"] != env.common_step_counter:
        vel, d = env.command_manager.get_term("base_velocity"), env.scene["robot"].data
        q = d.root_quat_w
        yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        out = ODOMETRY["model"].step(*(x.cpu().numpy() for x in (torch.cat([d.root_pos_w[:, :2], yaw[:, None]], 1), vel.command[:, :3], vel.vel_command_b)))
        ODOMETRY.update(step=env.common_step_counter, out=torch.tensor(out, dtype=torch.float, device=env.device))
    return ODOMETRY["out"]


def critic_blank(env) -> torch.Tensor:
    """The critic's five numbers of the JAX port's short moves: the critic plays no part in a test."""
    return torch.zeros(env.num_envs, 5, device=env.device)


def short_move_inputs(env_cfg):
    """The inputs that a run of the JAX port's short_moves.py has and main's task doesn't."""
    run = read_run_env(run_dir)
    if not run.get("short_moves"):
        return
    env_cfg.legs_symmetry_loss_scale = 0.0   # training's; its mirror doesn't know the new input
    if "target_distance" in run["observations"]["critic"]:
        env_cfg.observations.critic.target_distance = ObservationTermCfg(func=critic_blank)
    if "target_odometry" in run["observations"]["legs"]:
        env_cfg.observations.legs.target_odometry = ObservationTermCfg(func=target_odometry)
        ODOMETRY["model"] = TargetOdometry(run["short_moves"], np.arange(len(CASES["test"])), K.DT, int(CASES["seed"]),
                                           CASES["test"] == K.TESTS.index("moves"))


def check_order(base):
    """A run with short moves: each actor's inputs in the run's own order. A wrong order has the right size, so nothing else would complain."""
    run = read_run_env(run_dir)
    if not run.get("short_moves"):
        return
    for agent in base.possible_agents:
        want = [k for k, v in run["observations"][agent].items() if isinstance(v, dict) and "func" in v]
        got = list(base.observation_manager.active_terms[agent])
        if got != want:
            raise SystemExit(f"{agent}: the env's inputs are {got}, the run's {want}")


@hydra_task_config(task, "skrl_mappo_cfg_entry_point")
def main(env_cfg, agent_cfg: dict):
    n, end = len(CASES["test"]), CASES["end"]
    env_cfg.scene.num_envs, env_cfg.sim.device, env_cfg.seed = n, args.device, int(CASES["seed"])
    evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run_dir)
    if str(env_cfg.colliders) != args.colliders:
        raise SystemExit(f"the env has {env_cfg.colliders} colliders, not {args.colliders}")
    # each actor's reward share: 0.5, or the nearest its run trained with (evals/mujoco's default_reward_share)
    ranges = read_run_env(run_dir)["commands"]["reward_share"]
    E.pin_reward_share(env_cfg, {b: float(np.clip(0.5, *ranges[f"lambda_{b}_range"])) for b in ("legs", "arms")})
    # flat ground for every policy, as in MuJoCo: a run's own ground may have bumps past the first row
    rough = env_cfg.scene.terrain.terrain_generator.sub_terrains["rough"]
    rough.height_at_0 = rough.height_per_difficulty = 0.0
    env_cfg.events.prepose.params["prob"] = 0.0
    env_cfg.events.wrist_contact.params["rate_per_min"] = 0.0   # the case's own pushes instead
    env_cfg.events.zz_case_start = EventTermCfg(func=start_state, mode="reset")
    env_cfg.episode_length_s, env_cfg.episode_length_range_s = 1.0e4, None
    arm_cfg, vel_cfg = env_cfg.commands.arm_targets, env_cfg.commands.base_velocity
    arm_cfg.arm_goal_prob, arm_cfg.rest_goal_prob, arm_cfg.segment_prob = 0.0, 0.0, 0.0
    arm_cfg.resampling_time_range = arm_cfg.rest_time_range = (1.0e6, 1.0e6)
    vel_cfg.resampling_time_range, vel_cfg.rel_standing_envs = (1.0e6, 1.0e6), 1.0
    arm_cfg.debug_vis = vel_cfg.debug_vis = False

    # the IMU's history as long as the cases' latest reading: LowstateImu cuts a longer lag without a word
    imu_cfg, late = env_cfg.lowstate_imu, float(CASES["imu_lag_s"].max())
    imu_cfg.quat_lag_s = (imu_cfg.quat_lag_s[0], max(imu_cfg.quat_lag_s[1], late))
    # and the action history as long as their latest target: a longer delay reads past its end
    # (sync_physics_rate writes the range again from this constant when the env is made)
    low, high = CFG.ACTION_DELAY_RANGE_MS
    CFG.ACTION_DELAY_RANGE_MS = (low, max(high, 1e3 * float(CASES["delay_s"].max())))
    short_move_inputs(env_cfg)
    env = SkrlVecEnvWrapper(gym.make(task, cfg=env_cfg))
    base = env.unwrapped
    if abs(base.step_dt - K.DT) > 1e-9:
        raise SystemExit(f"the cases are for a policy step of {K.DT} s, this run's is {base.step_dt}")
    check_order(base)
    imu, depth = base.lowstate_imu, base._target_history[0].shape[0] if base._target_history else 0
    need = (int(torch.round(tensor("imu_lag_s", base.device) / imu.dt).max()) + 1, int(torch.round(tensor("delay_s", base.device) / base.physics_dt).max()))
    print(f"[policy tests] histories: IMU {imu.depth} (needs {need[0]}), targets {tuple(base._target_history[0].shape) if depth else 'none'} (latest target {need[1]} physics steps late)", flush=True)
    if imu.depth < need[0]:
        raise SystemExit("the IMU's history is shorter than the cases' lag")
    if args.lead_ms:
        lead_gravity(base.lowstate_imu, args.lead_ms / 1e3)
    runner = MarlRunner(env, agent_cfg)
    for agent in base.possible_agents:
        E.check_agent_fits(base, agent, run_dir, checkpoint)
    runner.agent.load(checkpoint)
    runner.agent.enable_training_mode(False, apply_to_models=True)
    robot, dev = base.scene["robot"], base.device
    legs = torch.jit.load(args.legs_file, map_location=dev).eval() if args.legs_file else None
    legs_state = [torch.zeros(legs.num_layers, n, legs.hidden_size, device=dev) for _ in range(2)] if legs else None
    arm, vel = base.command_manager.get_term("arm_targets"), base.command_manager.get_term("base_velocity")
    contact = base.event_manager.get_term_cfg("wrist_contact").func
    joints = robot.find_joints(NAMES, preserve_order=True)[0]
    shapes = write_robots(base)
    E.give_goals(arm, *(tensor(k, dev) for k in ("goal_pose", "goal_q", "goal_drop")))
    # _reset_idx resets the monitor right after its encoder and IMU draws and before the controllers read the joints
    monitor, reset_monitor = base.golem_monitor, base.golem_monitor.reset
    monitor.reset = lambda ids: (reset_monitor(ids), write_sensors(base))[0]

    low, high, dq_max, tau_max = (tensor(k, dev) for k in ("trip_low", "trip_high", "trip_dq", "trip_tau"))
    worst, worst_joint = torch.full((n, 3), -torch.inf, device=dev), torch.zeros(n, 3, device=dev)
    knees = [NAMES.index(f"{side}_knee_joint") for side in ("left", "right")]
    knee_q, knee_tau, looks = torch.zeros(n, 2, device=dev), torch.zeros(n, 2, device=dev), [0]

    def look():
        """The safety layer's look at one physics step: the reported joints and the motors' torques (mujoco.trip_shares)."""
        q, dq = reported_joint_state(base, robot.data.joint_pos, robot.data.joint_vel)
        q, dq = q + base.encoder_offset, dq.clone()
        if base.joint_vel_lowpass is not None:
            dq[:, base.joint_vel_lowpass_ids] = base.joint_vel_lowpass.output.to(dq.dtype)
        q, dq, tau = q[:, joints], dq[:, joints], robot.data.applied_torque[:, joints]
        knee_q[:] = q[:, knees]
        knee_tau.add_(tau[:, knees])
        looks[0] += 1
        for k, x in enumerate((torch.maximum(low - q, q - high), dq.abs() / dq_max, tau.abs() / tau_max)):
            value, joint = x.max(dim=1)
            more = value > worst[:, k]
            worst[more, k], worst_joint[more, k] = value[more], joint[more].float()
    # with several physics steps per policy step the env updates its monitor after each but the last
    update_monitor = monitor.update
    stepping = [False]

    def update():
        update_monitor()
        if stepping[0]:
            look()
    monitor.update = update

    T = int(end.max())
    rec = {k: np.full((n, T, *s), np.nan, np.float32) for k, s in
           (("pelvis", (7,)), ("vel", (3,)), ("seen", (3,)), ("wrist", (2, 7)), ("target", (2, 7)), ("trip", (3,)), ("trip_joint", (3,)),
            ("knee_q", (2,)), ("knee_tau", (2,)), ("feet", (2, 7)))}
    feet = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)[0]
    fell, alive = np.full(n, -1), np.ones(n, bool)
    command, on, off = tensor("command", dev), tensor("on", dev, torch.long), tensor("off", dev, torch.long)
    goal_at, push_from, push_to = (tensor(k, dev, torch.long) for k in ("goal_at", "push_from", "push_to"))
    push_arm, push_n = tensor("push_arm", dev, torch.long), tensor("push_n", dev)
    origin = base.scene.env_origins.clone()
    origin[:, 2] = 0.0
    with torch.inference_mode():
        obs, _ = base.reset()
        base._delay_steps[:] = torch.round(tensor("delay_s", dev) / base.physics_dt).long()
        base._refresh_delay_back()
        states = base.state()
        for k in range(T):
            vel.vel_command_b[:] = command * ((on <= k) & (k < off)).unsqueeze(1)
            vel.time_left[:] = 1.0e6
            vel.is_standing_env[:] = False
            new = torch.nonzero(goal_at == k).flatten()
            if len(new):
                obs = E.new_goals(base, arm, new)
                states = base.state()
            # a push set here acts from the next step's physics on (the event runs at the end of a step)
            pushed = (push_from <= k + 1) & (k + 1 < push_to)
            contact.active[:], contact.arm[:] = pushed, push_arm
            contact.force_w[:], contact.time_left[:] = push_n, 1.0e6
            outputs = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
            actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in base.possible_agents}
            if legs:
                actions["legs"], *legs_state = legs(obs["legs"], *legs_state)
            if args.correction == "off":
                actions["arms"] = torch.zeros_like(actions["arms"])
            worst.fill_(-torch.inf)
            knee_tau.zero_()
            looks[0] = 0
            stepping[0] = True
            obs, _, terminated, truncated, _ = base.step(actions)
            stepping[0] = False
            look()
            states = base.state()
            done = terminated["legs"] | truncated["legs"]
            runner.agent.reset_rnn(done)
            if legs:
                legs_state = [x * ~done.view(1, -1, 1) for x in legs_state]
            done = done.cpu().numpy()
            fell[alive & done & (k < end)] = k
            alive &= ~done
            row = np.flatnonzero(alive & (k < end))
            d = robot.data
            q = d.root_quat_w
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            c, s, v = torch.cos(yaw), torch.sin(yaw), d.root_link_lin_vel_w
            target = arm.targets_w().clone()
            target[..., :3] -= origin.unsqueeze(1)
            now = {"pelvis": torch.cat([d.root_pos_w - origin, q], 1), "seen": vel.command[:, :3],
                   "vel": torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], d.root_ang_vel_w[:, 2]], 1),
                   "wrist": torch.cat([d.body_pos_w[:, arm.body_ids] - origin.unsqueeze(1), d.body_quat_w[:, arm.body_ids]], -1),
                   "target": target, "trip": worst, "trip_joint": worst_joint,
                   "knee_q": knee_q, "knee_tau": knee_tau / looks[0],
                   "feet": torch.cat([d.body_pos_w[:, feet] - origin.unsqueeze(1), d.body_quat_w[:, feet]], -1)}
            for key, value in now.items():
                rec[key][row, k] = value[row].cpu().numpy()
            if k % 200 == 0:
                print(f"[policy tests] step {k}/{T}: {int((fell >= 0).sum())} ended early", flush=True)
    mass = robot.root_physx_view.get_masses().sum(1).cpu().numpy()
    print(f"[policy tests] colliders {args.colliders}: {shapes}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **rec, fell=fell, case=np.arange(n), mass=mass, cases=K.digest(CASES), simulator="isaac",
                        policy=args.legs_file or checkpoint, correction=args.correction, colliders=args.colliders, shapes=shapes,
                        commit=str(C.commit()), sees_distance=ODOMETRY["model"] is not None)
    print(f"[policy tests] {n} cases, {int((fell >= 0).sum())} ended early -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
