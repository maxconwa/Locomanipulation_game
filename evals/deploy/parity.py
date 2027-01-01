"""Does GOLEM's whole-body controller compute what the training env computes? Step by step, in Isaac.

--controller golem_control (default; WholeBodyController) or lmg_deploy (MarlController; a GOLEM that still has it, 46a8ce6d): parity_controllers.py has both, and what
its comparison leaves out ("not_checked" in the result). "The controller" below is the one chosen.

Runs the run's env (its replayed overrides; sensor noise, action delay and pushes off) with the checkpoint's
deterministic actions, and every step compares, on env 0:
  net/*              the exported legs.pt / arms.pt on the env's observation vs skrl's mean action (clamped)
  imu/gyro_lowpass   the controller's gyro low-pass on the env's IMU samples vs the env's
  kin/rest_pose      the controller's kinematics' wrist poses at the default joint angles vs the env's rest pose
  kin/arm_solve      (lmg_deploy only) its kinematics' damped-least-squares solve vs the arm command's own solve
                     (ArmTargetsCommand._solve) run in float64: the export's step_iters iterations from the env's last
                     solution toward its command, on the steps without a new goal. The env solves in float32, which
                     near a joint bound can flip the solve's free-joint mask (|q - bound| < 1e-3) and move a step by up
                     to max_step; lmg_deploy solves in float64, so the check is against the env's solve in float64. Even
                     then two float64 implementations part at rare ill-conditioned poses (the arms' nullspace sub-solve,
                     the hard 1e-3 mask: single steps up to ~0.2 rad), so kin/arm_solve fails when more than
                     --solve_fail_share of the compared steps are over --tolerance (a port bug shows on most steps);
                     the worst single step (info.arm_solve_worst) and the env's own float32 solution's distance from the
                     float64 one (info.env_solve_float32) are reported, not judged
and, with the controller synced to the env's command and action state
(arm goal, joint solution and its error, velocity command and its low-pass, gait clock, last actions, the arms'
residual, trajectory, integral and latch, each agent's reward-share lambda):
  legs/*, arms/*     both agents' observations, term by term (the controller fed the joints as the encoders read
                     them, the hip rolls' rotors with the series drive, as the env's observations are)
  target/*           the controller's joint targets for the env's action vs the targets the env applied
  target/arms_integral_sum   the arms' integral's error per step, added up over the steps: each step starts from the env's, so an
                     integral that is a little wrong shows in target/* only as one step's worth
  rest_pose          the controller's rest pose vs the env's
  rule/velocity_limits   without the env: how far past the trained velocity commands the policies' command goes when more is asked for
Then --engages episodes start as the robot is engaged (training's own pre-pose resets, mdp/prepose.py: every joint a little off the
default pose, a zero velocity command first; no gantry, no arm goals), and the controller runs --engage_steps of each on its own:
reset at the measured state, then given only the measured state, the velocity command and the networks' actions
  engage/*           the same terms and targets, now with what the controller made of its own reset and memory: the first part
                     writes both, so it cannot see a fault in them. Without reward_share: training draws it per episode, the robot
                     has one. The legs' targets and last actions only where the torque bound is not in reach: training bounds
                     with the joint speeds unfiltered, /lowstate gives the hips' and knees' low-passed (info.engage_legs_bounded)
A controller that refuses the export (a format it does not run) is recorded with its reason ("controller_refused")
and its comparisons listed as not made ("not_compared"): parity fails.
For an export on the calibrated torso IMU (export.yaml imu.orientation: calibrated) the controller gets an IMU
calibration (--imu_calibration_deg) and the quaternion the robot would report with that offset, so the observations
also check the controller's calibration against the level quaternion the env reads. For one with a gravity lead
(calibrated_lead, gravity_lead_s) the env's projected gravity is turned on by its unfiltered gyro too, by export_cfg.lead_gravity: training has none, the deploy's controller adds it.
Writes the worst differences to <out>/parity.json. Exits 1 when any is over --tolerance or the controller refused.

    python -m evals.deploy.parity --checkpoint <run>/checkpoints/agent_<N>.pt --export <export dir> \
        --deploy_pkg ~/GOLEM/core_ws/src/golem_control [--steps 600] [--out <dir>]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "skrl")))
import launch  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--export", required=True, help="Folder with legs.pt, arms.pt, export.yaml and the deploy yaml.")
parser.add_argument("--config", default=None, help="Deploy yaml; default: the export folder's only *.yaml besides export.yaml.")
parser.add_argument("--controller", choices=("golem_control", "lmg_deploy"), default="golem_control")
parser.add_argument("--deploy_pkg", default=None, help="The controller's package; default: ~/GOLEM/core_ws/src/<controller>.")
parser.add_argument("--urdf", default=None, help="Default: the CL_Assets submodule's ros_assets/h1_2_magpie.urdf.")
parser.add_argument("--task", default=None, help="Default: the task the run was trained on (<run>/params/task.txt).")
parser.add_argument("--tolerance", type=float, default=2.0e-3, help="The largest difference that passes.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--engages", type=int, default=3, help="Episodes started as the robot is engaged.")
parser.add_argument("--engage_steps", type=int, default=150)
parser.add_argument("--solve_fail_share", type=float, default=0.01,
                    help="kin/arm_solve fails when more than this share of the compared steps are over --tolerance.")
parser.add_argument("--arm_goal_prob", type=float, default=None, help="Share of events that are arm goals; default: the task's.")
parser.add_argument("--imu_calibration_deg", default="0.3,-2.4,0.5",
                    help="roll,pitch,yaw: the offset a calibrated export's robot is given (its quaternion reads this level)")
parser.add_argument("--mirrored_legs", action="store_true",
                    help="The export's legs are the mean of the checkpoint's legs and their mirror image, each with a memory of its own: the"
                    " checkpoint's legs act that way here (symmetry.py), for net/legs and to move the robot.")
parser.add_argument("--out", default=None)
args, hydra_args = launch.start(parser, default_engine="physx")
args.headless = True
if args.engine != "physx":
    raise SystemExit(f"parity runs in PhysX, not {args.engine!r}")

import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner  # noqa: E402

from locomanipulation_game.lab.math import quat_from_euler_xyz, quat_mul  # noqa: E402
from locomanipulation_game.lab.robot import imu_reading  # noqa: E402
from locomanipulation_game.lab.view import data as lab_data  # noqa: E402
from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.assets.h1_2 import CL_ASSETS_DIR  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.hip_roll_drive import reported_joint_state  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.mdp.actions import torque_bounds  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.mdp.arm_kinematics import (  # noqa: E402
    ArmKinematics as EnvArmKinematics)
from locomanipulation_game.tasks.locomanip_marl.run_files import evaluation_cfgs, replay_run  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.symmetry import LegsMirrorSpec  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from evals.deploy.export_cfg import gravity_lead_s, lead_gravity, load_deploy_cfg  # noqa: E402

from evals.deploy.parity_controllers import CONTROLLERS, State, Sync, Waypoint, command_limit_error  # noqa: E402

args.checkpoint, RUN_DIR, args.task, _ = replay_run(args.checkpoint, args.task, hydra_args)
torch.set_grad_enabled(False)
# full fp32 on the GPU: TF32 (cuDNN's LSTM default) moves the arms' actions by up to ~0.03 against the deploy's CPU net
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


@launch.task_config(args.task, "skrl_mappo_cfg_entry_point", args)
def main(env_cfg, agent_cfg: dict):
    cfg = load_deploy_cfg(args.export, args.config)
    names = cfg["joint_names"]
    urdf = args.urdf or str(CL_ASSETS_DIR / "ros_assets" / "h1_2_magpie.urdf")
    # a calibrated export: the robot's quaternion carries an offset the controller's calibration takes back out
    calibrated = cfg["imu"]["orientation"].startswith("calibrated")
    lead = gravity_lead_s(cfg["imu"])
    roll, pitch, yaw = (float(v) for v in args.imu_calibration_deg.split(","))
    calibration = {"roll_deg": roll, "pitch_deg": pitch, "yaw_deg": yaw, "rotate_gyro": False} if calibrated else None
    if calibrated:
        offset_q = quat_from_euler_xyz(*(torch.tensor([math.radians(v)]) for v in (roll, pitch, yaw)))
        print(f"[INFO] calibrated IMU: the robot's quaternion reads roll {roll}, pitch {pitch}, yaw {yaw} deg level")
    pkg = args.deploy_pkg or os.path.expanduser(f"~/GOLEM/core_ws/src/{args.controller}")
    ctrl = CONTROLLERS[args.controller](pkg, cfg, args.export, urdf, calibration)
    refused, legs_net, arms_net = ctrl.refused, ctrl.legs_net, ctrl.arms_net
    if refused:
        print(f"[FAIL] {args.controller}'s controller refused the export: {refused}")
    n_legs = int(cfg["legs"]["num_actions"])
    upper = len(names) - int(cfg["arms"]["num_actions"])
    out_dir = args.out or os.path.join(args.export, "parity")
    os.makedirs(out_dir, exist_ok=True)

    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    evaluation_cfgs(env_cfg, agent_cfg, args.checkpoint, RUN_DIR)
    # the deploy reads the same, unperturbed sensor: the torso IMU model's bias, noise, lag and vibration off
    imu_model = env_cfg.lowstate_imu
    imu_model.quat_bias_deg = {"roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)}
    imu_model.quat_noise_deg, imu_model.quat_lag_s, imu_model.gyro_noise = 0.0, (0.0, 0.0), 0.0
    imu_model.gyro_bias, imu_model.vibration_per_target_rate = (0.0, 0.0, 0.0), 0.0
    imu_model.gyro_bias_center = (0.0, 0.0, 0.0)
    env_cfg.events.prepose.params.update(prob=0.0, hung_prob=0.0, partial_prob=0.0)  # the nominal resets; on for the engages below
    if args.arm_goal_prob is not None:
        env_cfg.commands.arm_targets.arm_goal_prob = args.arm_goal_prob
    for group in ("legs", "arms"):
        getattr(env_cfg.observations, group).enable_corruption = False
    # the targets the env applies are the step's own: no delay, and no stalls of the controller's computer
    env_cfg.action_delay_range, env_cfg.action_delay_redraw_s, env_cfg.controller_stall_per_min = None, None, 0.0
    velocity = env_cfg.commands.base_velocity
    if hasattr(velocity, "pose_lag_s"):  # a pose policy: its pose measured on time and exactly
        velocity.pose_lag_s, velocity.pose_noise = (0.0, 0.0), (0.0, 0.0)
    env_cfg.encoder_offset_rad = None  # the deploy reads the joints as they are
    env = SkrlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
    base = env.unwrapped
    robot = base.scene["robot"]
    arm, vel = base.command_manager.get_term("arm_targets"), base.command_manager.get_term("base_velocity")
    # the arm command's solve in float64 (the controller's precision): kin/arm_solve's reference
    env_kin64 = EnvArmKinematics(arm.cfg.kinematics_urdf, arm.cfg.kinematics_spheres, device=arm.device,
                                 torso_q=arm._kin._default_torso_q, dtype=torch.float64)
    env_solve_float32 = 0.0
    solve_steps, solve_over = 0, 0  # kin/arm_solve: the steps compared, and those over --tolerance
    legs_term, arms_term = base.action_manager.get_term("joint_pos"), base.action_manager.get_term("arm_pos")
    ids = robot.find_joints(names, preserve_order=True)[0]
    runner = MarlRunner(env, agent_cfg)
    runner.agent.load(args.checkpoint)
    runner.agent.enable_training_mode(False, apply_to_models=True)

    # observation terms, in order, with their sizes, as the env builds them
    manager = base.observation_manager
    LEGS, ARMS = ([(n, d[0]) for n, d in zip(manager.active_terms[g], manager.group_obs_term_dim[g])] for g in ("legs", "arms"))
    worst = {f"legs/{n}": 0.0 for n, _ in LEGS} | {f"arms/{n}": 0.0 for n, _ in ARMS}
    worst |= {"target/legs": 0.0, "target/arms": 0.0, "target/arms_integral_sum": 0.0, "rest_pose": 0.0}
    not_compared = list(worst) if refused else []  # the controller's comparisons, when it refused the export
    worst = {} if refused else worst
    worst |= {"net/legs": 0.0, "net/arms": 0.0, "imu/gyro_lowpass": 0.0, "kin/arm_solve": 0.0}
    solve = cfg["arm_ik"]["solve"]
    default_q = np.asarray(cfg["default_joint_pos"], dtype=np.float64)

    def apart(a, b) -> float:
        """The largest difference; infinite if any is not a number, which max() and > would let pass as none."""
        d = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
        return float(d.max()) if np.isfinite(d).all() else float("inf")

    class DeployGyro:
        """The env's gyro low-pass wrapped: env 0's raw IMU samples also go through the controller's
        GyroLowpass (as its node filters the IMU's gyro), whose output the controller gets as its state's gyro."""

        def __init__(self, env_filter):
            self.inner = env_filter
            self.deploy = ctrl.gyro_lowpass(env_cfg.gyro_lowpass_hz)
            self.value = None
            self.raw = [None] * base.num_envs   # each env's last unfiltered sample

        @property
        def output(self):
            return self.inner.output

        def reset(self, env_ids=None):
            self.inner.reset(env_ids)
            for i in range(base.num_envs) if env_ids is None else torch.as_tensor(env_ids).tolist():
                self.raw[i] = None
            if env_ids is None or 0 in torch.as_tensor(env_ids).tolist():
                self.deploy._x = None  # restarts at (u, 0) on the next sample, as after a dropout
                self.value = None

        def __call__(self, u):
            out = self.inner(u)
            self.raw = list(u.double().cpu().numpy())
            self.value = self.deploy(u[0].double().cpu().numpy(), base.physics_dt)
            worst["imu/gyro_lowpass"] = max(worst["imu/gyro_lowpass"],
                                            apart(self.value, out[0].double().cpu().numpy()))
            return out

    base.lowstate_imu.gyro_lowpass = deploy_gyro = DeployGyro(base.lowstate_imu.gyro_lowpass)

    def raw_gyro(i: int) -> np.ndarray:
        return deploy_gyro.raw[i] if deploy_gyro.raw[i] is not None else imu_reading(base)[1][i].double().cpu().numpy()

    if lead:
        plain = base.lowstate_imu.projected_gravity

        def led_gravity():
            g = plain()
            ahead = lead_gravity(g.double().cpu().numpy(), np.stack([raw_gyro(i) for i in range(base.num_envs)]), lead)
            return torch.as_tensor(ahead, dtype=g.dtype, device=g.device)
        base.lowstate_imu.projected_gravity = led_gravity
        print(f"[INFO] gravity lead: the env's projected gravity is turned {1000 * lead:g} ms on by its unfiltered gyro")

    def env_state(i: int = 0) -> State:
        d = lab_data(robot)
        gyro = deploy_gyro.value if deploy_gyro.value is not None else imu_reading(base)[1][i].double().cpu().numpy()
        # the joints as the encoders read them, as the env's observations do (with the hip-roll series drive, the
        # rotors in place of the links: the robot's encoders sit on the motors)
        q, dq = reported_joint_state(base, d.joint_pos, d.joint_vel)
        q, dq = q[i], dq[i].clone()
        # the velocities as /lowstate reports them: the drivers' low-pass where the env applies it (the robot does it)
        if base.joint_vel_lowpass is not None:
            dq[base.joint_vel_lowpass_ids] = base.joint_vel_lowpass.output[i].to(dq.dtype)
        return State(q=q[ids].double().cpu().numpy(), dq=dq[ids].double().cpu().numpy(),
                     quat=reported_quat(imu_reading(base)[0][i]), gyro=gyro, gyro_raw=raw_gyro(i) if lead else None)

    def reported_quat(quat_w: torch.Tensor) -> np.ndarray:
        """The quaternion /lowstate would give: the true one, times the calibration's offset for a calibrated export."""
        if calibrated:
            quat_w = quat_mul(quat_w.unsqueeze(0), offset_q.to(quat_w.device))[0]
        return quat_w.double().cpu().numpy()

    places = hasattr(vel, "goal")  # a pose policy (mdp.WaypointCommand)
    before = {}   # its command's memory before the update that gave this step's observations
    if places:
        update = vel._update_command

        def remembered_update():
            before.update(arrived=vel.arrived.clone(), reference=vel.vel_command_filtered.clone())
            update()
            before["pose"] = vel.pelvis_pose_unwrapped().clone()
        vel._update_command = remembered_update

    def waypoint(i: int = 0) -> Waypoint | None:
        host = lambda x: x.double().cpu().numpy().copy()  # noqa: E731
        return Waypoint(goal=host(vel.goal[i]), pose=host(before["pose"][i]), arrived=bool(before["arrived"][i]),
                        reference=host(before["reference"][i])) if places else None

    def sync(i: int = 0) -> Sync:
        """Env i's command and action state."""
        host = lambda x: x.double().cpu().numpy().copy()  # noqa: E731
        # the legs' target low-pass state (a low-passed export: leg_action_lowpass_hz): the env seeds it at the
        # measured q on its resets and at step 0, the controller at its engage, so it is synced as the arms' state is
        lowpass = getattr(legs_term, "_lowpass", None)
        return Sync(arm_mode=bool(arm.arm_mode[i]), believed=host(arm.believed_b[i]), seed_q=host(arm.seed_q[i]).reshape(-1),
                    seed_error=float(arm.seed_error[i]), cmd=host(vel.vel_command_b[i, :3]), cmd_filtered=host(vel.command[i, :3]),
                    steps=int(base.episode_length_buf[i]), waypoint=waypoint(i),
                    reward_share={agent: float(base.reward_share.lambda_of(agent)[i]) for agent in base.possible_agents},
                    legs_last=host(legs_term.applied_actions[i]), arms_last=host(arms_term.applied_actions[i]),
                    residual=host(arms_term._residual[i]), ik_q=host(arms_term._ik_q[i]), traj_v=host(arms_term._traj_v[i]),
                    integral=host(arms_term._integral[i]), frozen=bool(arms_term._frozen[i]),
                    settled_steps=int(arms_term._settled_steps[i]), legs_lowpass=None if lowpass is None else host(lowpass[i]))

    def compare(prefix, terms, deploy, trained):
        k = 0
        for name, size in terms:
            diff = apart(deploy[k:k + size], trained[k:k + size])
            worst[f"{prefix}/{name}"] = max(worst.get(f"{prefix}/{name}", 0.0), diff)
            k += size

    mirror = LegsMirrorSpec([n for n, _ in LEGS], base.device) if args.mirrored_legs else None
    twin = [torch.zeros_like(s) for s in runner.agent._rnn_states["legs"]] if mirror else None   # the mirrored legs' own memory

    def act(obs, states):
        nonlocal twin
        outputs = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
        actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in base.possible_agents}
        if mirror:
            seen = runner.agent._observation_preprocessor["legs"](mirror.mirror_obs(obs["legs"]))
            _, out = runner.agent.policies["legs"].act({"observations": seen, "rnn": twin}, role="policy")
            twin = out["rnn"]
            actions["legs"] = 0.5 * (actions["legs"] + mirror.mirror_act(out["mean_actions"]))
        return actions

    def reset_rnn(done):
        """The checkpoint's networks' memory, zeroed for the envs that are done."""
        nonlocal twin
        runner.agent.reset_rnn(done)
        if mirror:
            twin = [s * ~done.view(1, -1, 1) for s in twin]

    obs, _ = base.reset()
    states = base.state()
    rest = arm.rest_pose_b.double().cpu().numpy()
    if not refused:
        worst["kin/rest_pose"] = apart(ctrl.wrist_poses(default_q), rest)
        worst["rest_pose"] = apart(ctrl.rest_pose, rest)
        if not places:   # a pose policy's reference has its limits in the terms compared
            worst["rule/velocity_limits"] = command_limit_error(ctrl, cfg)
    legs_net.reset(), arms_net.reset()
    started = False   # the controller's episode has begun at the env's
    integral_drift = np.zeros(len(names) - upper)
    clip = env_cfg.clip_actions
    for _ in range(args.steps):
        state = env_state()
        actions = act(obs, states)
        a_legs = actions["legs"][0].double().clamp(-clip, clip).cpu().numpy()
        a_arms = actions["arms"][0].double().clamp(-clip, clip).cpu().numpy()
        worst["net/legs"] = max(worst["net/legs"], apart(legs_net(obs["legs"][0].cpu().numpy()), a_legs))
        worst["net/arms"] = max(worst["net/arms"], apart(arms_net(obs["arms"][0].cpu().numpy()), a_arms))
        if not refused:
            if not started:
                ctrl.reset(state)
                started = True
            # each agent's terms as the export lists them, and the controller's own action mappings for the env's actions
            deploy_obs, target_legs, target_arms, integral = ctrl.compute(state, sync(), a_legs, a_arms)
            compare("legs", LEGS, deploy_obs["legs"], obs["legs"][0].double().cpu().numpy())
            compare("arms", ARMS, deploy_obs["arms"], obs["arms"][0].double().cpu().numpy())

        last_seed, last_goal = arm.seed_q[0].double().cpu().numpy().reshape(-1), int(arm.command_counter[0])
        obs, _, terminated, truncated, _ = base.step(actions)
        states = base.state()
        done = bool(terminated["legs"][0] | truncated["legs"][0])
        if not refused:
            applied = lab_data(robot).joint_pos_target[0, ids].double().cpu().numpy()
            worst["target/legs"] = max(worst["target/legs"], apart(target_legs, applied[:n_legs]))
            worst["target/arms"] = max(worst["target/arms"], apart(target_arms, applied[upper:]))
            if not done:   # a reset has already zeroed the env's
                integral_drift += integral - arms_term._integral[0].double().cpu().numpy()
                worst["target/arms_integral_sum"] = max(worst["target/arms_integral_sum"], apart(integral_drift, 0.0))
        if ctrl.solve and not done and int(arm.command_counter[0]) == last_goal and bool(arm.arm_mode[0] & ~arm.rest_goal[0]):
            # the same goal a step on: the env's solution is step_iters iterations from its last one
            deploy_seed = ctrl.solve(arm.believed_b[0].double().cpu().numpy(), last_seed, int(solve["step_iters"]))
            env_seed = arm.seed_q[0].double().cpu().numpy().reshape(-1)
            low_b, high_b = (b.to(torch.float64) for b in arm._step_bounds())
            env64 = env_kin64.solve(
                arm.believed_b[:1].to(torch.float64),
                torch.as_tensor(last_seed, dtype=torch.float64, device=arm.device)[None],
                low_b, high_b, iters=int(arm.cfg.step_solve_iters), damping=arm.cfg.solve_damping,
                rot_weight=arm.cfg.solve_rot_weight, torso_weight=arm.cfg.solve_torso_weight,
                torso_center_gain=arm.cfg.solve_torso_center_gain)[0].cpu().numpy()
            step_diff = apart(deploy_seed, env64)
            solve_steps += 1
            solve_over += step_diff > args.tolerance
            worst["kin/arm_solve"] = max(worst["kin/arm_solve"], step_diff)
            env_solve_float32 = max(env_solve_float32, float(np.abs(env_seed - env64).max()))
        if done:
            legs_net.reset(), arms_net.reset()
            started = False
        reset_rnn(terminated["legs"] | truncated["legs"])  # every env's, as training zeroed them

    # the engages: the controller on its own from training's pre-pose resets
    base.event_manager.get_term_cfg("prepose").params["prob"] = 1.0
    arm.cfg.arm_goal_prob = 0.0
    engage_steps, start_off, bounded, leg_ids = 0, 0.0, 0, ids[:n_legs]

    def leg_bounds():
        """(low, high) (12,): the legs' targets the torque bound allows now, by the raw speeds and by the reported ones: the tighter."""
        dq = reported_joint_state(base, lab_data(robot).joint_pos, lab_data(robot).joint_vel)[1].clone()
        if base.joint_vel_lowpass is not None:
            dq[:, base.joint_vel_lowpass_ids] = base.joint_vel_lowpass.output.to(dq.dtype)
        both = [torque_bounds(robot, leg_ids, legs_term.cfg.torque_headroom, v) for v in (base.encoder_joint_vel, dq)]
        return (torch.maximum(both[0][0], both[1][0])[0].double().cpu().numpy(), torch.minimum(both[0][1], both[1][1])[0].double().cpu().numpy())
    for _ in range(0 if refused else args.engages):
        obs, _ = base.reset()
        states = base.state()
        reset_rnn(torch.ones(args.num_envs, dtype=torch.bool, device=base.device))
        state = env_state()
        start_off = max(start_off, float(np.abs(state.q - default_q)[upper:].max()))
        ctrl.engage(state, None)
        free = np.ones(n_legs, dtype=bool)   # the legs whose last target no torque bound touched
        for _ in range(args.engage_steps):
            if bool(arm.arm_mode[0]):
                raise RuntimeError("an arm goal in the engages: the controller on its own is not given one")
            actions = act(obs, states)
            a_legs, a_arms = (actions[a][0].double().clamp(-clip, clip).cpu().numpy() for a in ("legs", "arms"))
            deploy_obs, target_legs, target_arms = ctrl.free(env_state(), vel.vel_command_b[0, :3].double().cpu().numpy(), a_legs, a_arms,
                                                              *([waypoint()] if places else []))
            for agent, terms in (("legs", LEGS), ("arms", ARMS)):
                k = 0
                for name, size in terms:
                    a, b = deploy_obs[agent][k:k + size], obs[agent][0, k:k + size].double().cpu().numpy()
                    k += size
                    if name == "reward_share":
                        continue
                    if (agent, name) == ("legs", "actions"):
                        a, b = np.where(free, a, 0.0), np.where(free, b, 0.0)
                    compare(f"engage/{agent}", [(name, size)], a, b)
            low, high = leg_bounds()
            obs, _, terminated, truncated, _ = base.step(actions)
            states = base.state()
            if bool(terminated["legs"][0] | truncated["legs"][0]):
                break   # the robot fell: the targets now belong to the next episode
            applied = lab_data(robot).joint_pos_target[0, ids].double().cpu().numpy()
            free = (np.minimum(target_legs, applied[:n_legs]) > low + 1e-3) & (np.maximum(target_legs, applied[:n_legs]) < high - 1e-3)
            bounded += int((~free).sum())
            compare("engage/target", [("legs", n_legs), ("arms", len(names) - upper)],
                    np.concatenate([np.where(free, target_legs, 0.0), target_arms]), np.concatenate([np.where(free, applied[:n_legs], 0.0), applied[upper:]]))
            engage_steps += 1
            reset_rnn(terminated["legs"] | truncated["legs"])
    if not refused and args.engages and (engage_steps < args.engages * args.engage_steps // 2 or start_off < 0.02):
        raise RuntimeError(f"the engages show nothing: {engage_steps} steps, the arms at most {start_off:.3f} rad off the default pose at a start")

    result = {"controller": args.controller, "not_checked": ctrl.not_checked, "checkpoint": args.checkpoint, "export": args.export, "steps": args.steps,
              "physics": {"dt": env_cfg.sim.dt, "decimation": env_cfg.decimation}, "gravity_lead_s": lead, "mirrored_legs": args.mirrored_legs,
              "controller_refused": refused, "not_compared": not_compared,
              "worst_abs_diff": {k: float(f"{v:.3g}") for k, v in worst.items() if k != "kin/arm_solve"},
              "info": {"env_solve_float32": float(f"{env_solve_float32:.3g}"),
                       "arm_solve_worst": float(f"{worst['kin/arm_solve']:.3g}"), "arm_solve_steps": solve_steps,
                       "arm_solve_steps_over": int(solve_over),
                       "engage_steps": engage_steps, "engage_legs_bounded": float(f"{bounded / max(engage_steps * n_legs, 1):.3g}"), "engage_start_off_rad": float(f"{start_off:.3g}")}}
    # the verdict: every worst_abs_diff term within --tolerance, and kin/arm_solve's share of steps over it within
    # --solve_fail_share (gate.py reads it from here)
    over = {k: v for k, v in result["worst_abs_diff"].items() if not v <= args.tolerance}
    solve_share = solve_over / max(solve_steps, 1)
    if solve_share > args.solve_fail_share:
        over["kin/arm_solve (share of steps over)"] = float(f"{solve_share:.3g}")
    result["over"] = over
    print(json.dumps(result, indent=1))
    json.dump(result, open(os.path.join(out_dir, "parity.json"), "w"), indent=1)
    if over or refused:
        if over:
            print(f"[FAIL] parity: over the tolerance {args.tolerance:g}: {over}")
        if refused:
            print(f"[FAIL] parity: {args.controller}'s controller refused the export ({refused}); not compared: {not_compared}")
        sys.stdout.flush()
        os._exit(1)
    print(f"[PASS] parity ({args.controller}): every term within {args.tolerance:g} (kin/arm_solve: {solve_over} of {solve_steps} steps"
          f" over it, {args.solve_fail_share:.0%} allowed; worst {worst['kin/arm_solve']:.3g})"
          + (f"; NOT CHECKED: {', '.join(ctrl.not_checked)}" if ctrl.not_checked else ""))


if __name__ == "__main__":
    main()
    os._exit(0)
