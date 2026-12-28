"""waypoints.py's cases in Isaac Lab (PhysX), on a checkpoint, all robots in one rollout.

    PYTHONPATH=source/locomanipulation_game python -m evals.policy_tests.waypoints_isaac --checkpoint <run>/checkpoints/agent_<N>.pt
        --out i.npz [--sets varied] [--groups turn hands] [--few 24]

The run's own env with the case's robots written over training's draws and read back, as isaac.py does it (start_state, write_robots
and write_sensors are its own). The legs walk to targets: after a step's physics the simulated odometry and the law step once, and the
law's speed is the velocity command. An env that ends its episode starts again as another robot, so its case ends there."""

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from evals.common import conditions as C  # noqa: E402
from evals.policy_tests import cases as K  # noqa: E402
from evals.policy_tests import waypoints as WP  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--colliders", choices=["full", "old"], default="full")
WP.add_arguments(parser)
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
from locomanipulation_game.tasks.locomanip_marl.hip_roll_drive import reported_joint_state  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.run_files import evaluation_cfgs, read_run_env, replay_run  # noqa: E402

from evals.isaac import env as E  # noqa: E402

FILE = WP.load(args.cases)
ROWS = WP.choose(FILE, args.sets, args.groups, args.few, args.gate)
CASES = WP.take(FILE, ROWS)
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


WAY = {"seen": None}


def target_way(env, size: int) -> torch.Tensor:
    """The legs' input "target" (target_law.inputs), as follow_targets left it; 0 before the first step."""
    return torch.zeros(env.num_envs, size, device=env.device) if WAY["seen"] is None else WAY["seen"]


def critic_blank(env, size: int) -> torch.Tensor:
    """The critic's own numbers on the target, blank: the critic plays no part in a test."""
    return torch.zeros(env.num_envs, size, device=env.device)


def target_inputs(env_cfg):
    """The inputs of a run whose legs walk to targets (the JAX port's target.py) and main's task doesn't have; velocity_commands, the law's
    speed, stays if the run has it. The critic plays no part. The run's own law and settings are taken here (WP.prepare)."""
    run = read_run_env(run_dir)
    legs, critic = (run["observations"][g] for g in ("legs", "critic"))
    terms = [k for k, v in legs.items() if isinstance(v, dict) and "func" in v]
    WP.prepare(args, WP.layout(terms, run.get("short_moves")), run.get("target"))
    WP.check_limits(CASES, np.arange(len(ROWS)))
    print(f"[waypoints] law {WP.sha(WP.FILES['law'])}, walk {WP.sha(WP.FILES['walk'])}, settings {WP.SETTINGS['walk']}; the legs read {WP.follows(terms)}", flush=True)
    for name in {"target", "velocity_commands"} & set(terms):
        changed = {k: legs[name][k] for k in ("scale", "clip", "noise", "modifiers", "history_length") if legs[name].get(k)}
        if changed:
            raise SystemExit(f"the run's {name} is changed on its way to the legs, which this test doesn't do: {changed}")
    if "target" not in terms:
        return False
    env_cfg.legs_symmetry_loss_scale = 0.0   # training's; its mirror doesn't know the new input
    if "velocity_commands" not in terms:
        env_cfg.observations.legs.velocity_commands = None
    env_cfg.observations.legs.target = ObservationTermCfg(func=target_way, params={"size": WP.W.L.INPUTS})
    if "target_distance" in critic:
        env_cfg.observations.critic.target_distance = ObservationTermCfg(func=critic_blank, params={"size": 12})
    return True


def pose_of(base) -> np.ndarray:
    """(n, 3) the pelvis's true x, y, heading on its own piece of floor."""
    d = base.scene["robot"].data
    q = d.root_quat_w
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    return torch.cat([d.root_pos_w[:, :2] - base.scene.env_origins[:, :2], yaw[:, None]], 1).cpu().numpy().astype(float)


def follow_targets(base, walks):
    """As sim.py: after a step's physics and before its observations one step of the odometry and the law, whose speed is then the
    velocity command, past the run's own low-pass: the gait clock, the arms and a velocity policy's legs read it there."""
    compute, vel, last = base.command_manager.compute, base.command_manager.get_term("base_velocity"), [0]
    if vel.cfg.command_filter_tau <= 0:
        raise SystemExit("the law's speed is written past the run's command low-pass, and this run has none")

    def step(dt):
        compute(dt=dt)
        if base.common_step_counter and last[0] != base.common_step_counter:
            last[0] = base.common_step_counter
            walks.walk.step(pose_of(base))
        vel.vel_command_filtered[:] = vel.vel_command_b[:] = torch.as_tensor(walks.walk.command, dtype=torch.float, device=base.device)
        WAY["seen"] = torch.as_tensor(walks.walk.seen(), dtype=torch.float, device=base.device)
    base.command_manager.compute = step


def check_seen(base, obs, walks, k: int):
    """The legs read this step's target and command, whichever they have: the columns of their input against the law's own numbers."""
    names, dims = list(base.observation_manager.active_terms["legs"]), base.observation_manager.group_obs_term_dim["legs"]
    for name, want in (("target", walks.walk.seen()), ("velocity_commands", walks.walk.command)):
        if name not in names:
            continue
        first = sum(int(d[0]) for d in dims[:names.index(name)])
        got = obs["legs"][:, first:first + want.shape[1]].double().cpu().numpy()
        if np.abs(got - want).max() > 1e-4:
            raise SystemExit(f"step {k}: the legs' {name} is off this step's by {np.abs(got - want).max():.3g}")


def check_order(base):
    """Each actor's inputs in the run's own order. A wrong order has the right size, so nothing else would complain."""
    run = read_run_env(run_dir)
    for agent in base.possible_agents:
        want = [k for k, v in run["observations"][agent].items() if isinstance(v, dict) and "func" in v]
        got = list(base.observation_manager.active_terms[agent])
        if got != want:
            raise SystemExit(f"{agent}: the env's inputs are {got}, the run's {want}")


@hydra_task_config(task, "skrl_mappo_cfg_entry_point")
def main(env_cfg, agent_cfg: dict):
    n, end = len(ROWS), CASES["end"]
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
    env_cfg.events.wrist_contact.params["rate_per_min"] = 0.0
    env_cfg.events.zz_case_start = EventTermCfg(func=start_state, mode="reset")
    env_cfg.episode_length_s, env_cfg.episode_length_range_s = 1.0e4, None
    arm_cfg, vel_cfg = env_cfg.commands.arm_targets, env_cfg.commands.base_velocity
    arm_cfg.arm_goal_prob, arm_cfg.rest_goal_prob, arm_cfg.segment_prob = 0.0, 0.0, 0.0
    arm_cfg.resampling_time_range = arm_cfg.rest_time_range = (1.0e6, 1.0e6)
    vel_cfg.resampling_time_range, vel_cfg.rel_standing_envs = (1.0e6, 1.0e6), 1.0
    arm_cfg.debug_vis = vel_cfg.debug_vis = False

    sees_target = target_inputs(env_cfg)
    env = SkrlVecEnvWrapper(gym.make(task, cfg=env_cfg))
    base = env.unwrapped
    if abs(base.step_dt - K.DT) > 1e-9:
        raise SystemExit(f"the cases are for a policy step of {K.DT} s, this run's is {base.step_dt}")
    check_order(base)
    walks = WP.Walks(CASES, np.arange(n))
    follow_targets(base, walks)
    runner = MarlRunner(env, agent_cfg)
    for agent in base.possible_agents:
        E.check_agent_fits(base, agent, run_dir, checkpoint)
    runner.agent.load(checkpoint)
    runner.agent.enable_training_mode(False, apply_to_models=True)
    robot, dev = base.scene["robot"], base.device
    arm, vel = base.command_manager.get_term("arm_targets"), base.command_manager.get_term("base_velocity")
    contact = base.event_manager.get_term_cfg("wrist_contact").func
    joints = robot.find_joints(NAMES, preserve_order=True)[0]
    shapes = write_robots(base)
    given = {k: tensor(f"goal_{k}", dev) for k in ("pose", "q", "drop")}
    second = {k: tensor(f"hands_{k}", dev) for k in given}
    E.give_goals(arm, *given.values())   # read at each draw: changed in place below
    feet = base.scene.sensors["contact_forces"].find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)[0]
    # _reset_idx resets the monitor right after its encoder and IMU draws and before the controllers read the joints
    monitor, reset_monitor = base.golem_monitor, base.golem_monitor.reset
    monitor.reset = lambda ids: (reset_monitor(ids), write_sensors(base))[0]

    low, high, dq_max, tau_max = (tensor(k, dev) for k in ("trip_low", "trip_high", "trip_dq", "trip_tau"))
    trip = torch.zeros(n, dtype=torch.bool, device=dev)

    def look():
        """The safety layer's look at one physics step: the reported joints and the motors' torques (mujoco.trip_shares)."""
        q, dq = reported_joint_state(base, robot.data.joint_pos, robot.data.joint_vel)
        q, dq = q + base.encoder_offset, dq.clone()
        if base.joint_vel_lowpass is not None:
            dq[:, base.joint_vel_lowpass_ids] = base.joint_vel_lowpass.output.to(dq.dtype)
        q, dq, tau = q[:, joints], dq[:, joints], robot.data.applied_torque[:, joints]
        trip.logical_or_(((q < low) | (q > high) | (dq.abs() > dq_max) | (tau.abs() > tau_max)).any(1))
    # with several physics steps per policy step the env updates its monitor after each but the last
    update_monitor = monitor.update
    stepping = [False]

    def update():
        update_monitor()
        if stepping[0]:
            look()
    monitor.update = update

    rec = WP.tape((n, int(end.max())))
    fell, alive = np.full(n, -1), np.ones(n, bool)
    origin = base.scene.env_origins.clone()
    origin[:, 2] = 0.0
    with torch.inference_mode():
        obs, _ = base.reset()
        base._delay_steps[:] = torch.round(tensor("delay_s", dev) / base.physics_dt).long()
        base._refresh_delay_back()
        walks.begin(pose_of(base))
        states = base.state()
        for k in range(int(end.max())):
            walks.before(k, pose_of(base))
            vel.time_left[:] = 1.0e6
            vel.is_standing_env[:] = False
            working = torch.as_tensor(CASES["hands_at"] == k, device=dev)
            for key, x in given.items():
                x[working] = second[key][working]
            new = torch.nonzero(working | torch.as_tensor(CASES["goal_at"] == k, device=dev)).flatten()
            if len(new):
                obs = E.new_goals(base, arm, new)
                states = base.state()
            contact.active[:] = False
            outputs = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
            actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in base.possible_agents}
            if args.correction == "off":
                actions["arms"] = torch.zeros_like(actions["arms"])
            trip.zero_()
            stepping[0] = True
            obs, _, terminated, truncated, _ = base.step(actions)
            stepping[0] = False
            look()
            if k % 500 == 1:
                check_seen(base, obs, walks, k)
            states = base.state()
            done = terminated["legs"] | truncated["legs"]
            runner.agent.reset_rnn(done)
            done = done.cpu().numpy()
            fell[alive & done & (k < end)] = k
            alive &= ~done
            row = np.flatnonzero(alive & (k < end))
            d = robot.data
            now = {"pelvis": WP.pelvis_row((d.root_pos_w - origin).cpu().numpy(), d.root_quat_w.cpu().numpy()), "trip": trip.cpu().numpy(), "hands": (d.body_pos_w[:, arm.body_ids] - arm.targets_w()[..., :3]).norm(dim=-1).cpu().numpy(),
                   "feet": base.scene.sensors["contact_forces"].data.net_forces_w[:, feet].norm(dim=-1).min(dim=1).values.cpu().numpy(), **walks.now()}
            for key, value in now.items():
                rec[key][row, k] = value[row]
            if k % 200 == 0:
                print(f"[waypoints] step {k}/{int(end.max())}", flush=True)   # no result here: a policy's stay unopened until its training is over
    WP.save(args.out, CASES, ROWS, {k: list(v) for k, v in rec.items()}, np.where(fell >= 0, fell, end), fell, walks.floor, simulator="isaac", policy=str(checkpoint),
            sees_target=sees_target, follows=WP.follows(base.observation_manager.active_terms["legs"]), shapes=shapes, commit=str(C.commit()), **WP.said(args))
    print(f"[waypoints] {n} robots -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
