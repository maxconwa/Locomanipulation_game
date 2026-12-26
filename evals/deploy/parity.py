"""Does GOLEM's lmg_deploy compute what the training env computes? Step by step, in Isaac.

Runs the run's env (its replayed overrides; sensor noise, action delay and pushes off) with the checkpoint's
deterministic actions, and every step compares, on env 0:
  net/*              the exported legs.pt / arms.pt on the env's observation vs skrl's mean action (clamped)
  imu/gyro_lowpass   lmg_deploy's gyro low-pass on the env's IMU samples vs the env's
  kin/rest_pose      lmg_deploy's kinematics' wrist poses at the default joint angles vs the env's rest pose
  kin/arm_solve      lmg_deploy's kinematics' damped-least-squares solve vs the arm command's own solve
                     (ArmTargetsCommand._solve) run in float64: the export's step_iters iterations from the env's last
                     solution toward its command, on the steps without a new goal. The env solves in float32, which
                     near a joint bound can flip the solve's free-joint mask (|q - bound| < 1e-3) and move a step by up
                     to max_step; lmg_deploy solves in float64, so the check is against the env's solve in float64. Even
                     then two float64 implementations part at rare ill-conditioned poses (the arms' nullspace sub-solve,
                     the hard 1e-3 mask: single steps up to ~0.2 rad), so kin/arm_solve fails when more than
                     --solve_fail_share of the compared steps are over --tolerance (a port bug shows on most steps);
                     the worst single step (info.arm_solve_worst) and the env's own float32 solution's distance from the
                     float64 one (info.env_solve_float32) are reported, not judged
and, with lmg_deploy's controller (MarlController, numpy + pinocchio) synced to the env's command and action state
(arm goal, joint solution and its error, velocity command and its low-pass, gait clock, last actions, the arms'
residual, trajectory, integral and latch, each agent's reward-share lambda):
  legs/*, arms/*     both agents' observations, term by term (the controller fed the joints as the encoders read
                     them, the hip rolls' rotors with the series drive, as the env's observations are)
  target/*           the controller's joint targets for the env's action vs the targets the env applied
  rest_pose          the controller's rest pose vs the env's
A controller that refuses the export (a format it does not run) is recorded with its reason ("controller_refused")
and its comparisons listed as not made ("not_compared"): parity fails.
For an export on the calibrated torso IMU (export.yaml imu.orientation: calibrated) the controller gets an IMU
calibration (--imu_calibration_deg) and the quaternion the robot would report with that offset, so the observations
also check lmg_deploy's calibration against the level quaternion the env reads.
Writes the worst differences to <out>/parity.json. Exits 1 when any is over --tolerance or the controller refused.

    python -m evals.deploy.parity --checkpoint <run>/checkpoints/agent_<N>.pt --export <export dir> \
        --deploy_pkg ~/GOLEM/core_ws/src/lmg_deploy [--steps 600] [--out <dir>]
"""

import argparse
import json
import os
import sys

import importlib.util
if importlib.util.find_spec("isaaclab_newton"):
    raise SystemExit("not ported to Isaac Lab 3.x yet: run it under 2.3 (env_isaaclab)")
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--export", required=True, help="Folder with legs.pt, arms.pt, export.yaml and the deploy yaml.")
parser.add_argument("--config", default=None, help="Deploy yaml; default: the export folder's only *.yaml besides export.yaml.")
parser.add_argument("--deploy_pkg", default=os.path.expanduser("~/GOLEM/core_ws/src/lmg_deploy"))
parser.add_argument("--urdf", default=None, help="Default: the CL_Assets submodule's ros_assets/h1_2_magpie.urdf.")
parser.add_argument("--task", default=None, help="Default: the task the run was trained on (<run>/params/task.txt).")
parser.add_argument("--tolerance", type=float, default=2.0e-3, help="The largest difference that passes.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--solve_fail_share", type=float, default=0.01,
                    help="kin/arm_solve fails when more than this share of the compared steps are over --tolerance.")
parser.add_argument("--arm_goal_prob", type=float, default=None, help="Share of events that are arm goals; default: the task's.")
parser.add_argument("--imu_calibration_deg", default="0.3,-2.4,0.5",
                    help="roll,pitch,yaw: the offset a calibrated export's robot is given (its quaternion reads this level)")
parser.add_argument("--out", default=None)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
args.headless = True
app = AppLauncher(args).app

import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner  # noqa: E402

from isaaclab.utils.math import quat_from_euler_xyz, quat_mul  # noqa: E402
from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.assets.h1_2 import CL_ASSETS_DIR  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.hip_roll_drive import reported_joint_state  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.mdp.arm_kinematics import (  # noqa: E402
    ArmKinematics as EnvArmKinematics)
from locomanipulation_game.tasks.locomanip_marl.run_files import evaluation_cfgs, replay_run  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from evals.mujoco.common import load_deploy_cfg  # noqa: E402

sys.path.insert(0, args.deploy_pkg)
from lmg_deploy.controller import ARM_START, NUM_LEGS, UPPER_START, MarlController, Mode, RobotState  # noqa: E402
from lmg_deploy.kinematics import ArmKinematics  # noqa: E402
from lmg_deploy.gyro_lowpass import GyroLowpass as DeployGyroLowpass  # noqa: E402
from lmg_deploy.imu_calibration import FEET  # noqa: E402
from lmg_deploy.networks import load_network  # noqa: E402

args.checkpoint, RUN_DIR, args.task, _ = replay_run(args.checkpoint, args.task, hydra_args)
torch.set_grad_enabled(False)
# full fp32 on the GPU: TF32 (cuDNN's LSTM default) moves the arms' actions by up to ~0.03 against the deploy's CPU net
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


@hydra_task_config(args.task, "skrl_mappo_cfg_entry_point")
def main(env_cfg, agent_cfg: dict):
    cfg = load_deploy_cfg(args.export, args.config)
    names = cfg["joint_names"]
    urdf = args.urdf or str(CL_ASSETS_DIR / "ros_assets" / "h1_2_magpie.urdf")
    # the IMU frame and the feet too, as marl_deploy_node: the arms' gravity offset reads the pelvis-frame gravity
    # through the IMU frame, and the controller reads the feet's heights
    imu_frame = cfg["imu"]["frame"]
    kin = ArmKinematics(urdf, names, cfg["arms"]["ee_frames"], [names[ARM_START:ARM_START + 7], names[ARM_START + 7:]],
                        extra_frames=list(dict.fromkeys([cfg["slam_frame"], imu_frame, *FEET])))
    legs_net = load_network(os.path.join(args.export, cfg["legs"]["policy"]), cfg["legs"]["num_obs"], cfg["legs"]["num_actions"])
    arms_net = load_network(os.path.join(args.export, cfg["arms"]["policy"]), cfg["arms"]["num_obs"], cfg["arms"]["num_actions"])
    # a calibrated export: the robot's quaternion carries an offset lmg_deploy's calibration takes back out
    calibrated = cfg["imu"]["orientation"] == "calibrated"
    roll, pitch, yaw = (float(v) for v in args.imu_calibration_deg.split(","))
    calibration = {"roll_deg": roll, "pitch_deg": pitch, "yaw_deg": yaw, "rotate_gyro": False} if calibrated else None
    if calibrated:
        offset_q = quat_from_euler_xyz(*(torch.tensor([math.radians(v)]) for v in (roll, pitch, yaw)))
        print(f"[INFO] calibrated IMU: the robot's quaternion reads roll {roll}, pitch {pitch}, yaw {yaw} deg level")
    ctrl, refused = None, None
    try:
        ctrl = MarlController(cfg, kin, legs_net, arms_net, imu_calibration=calibration)
    except (ValueError, KeyError) as error:  # an export format the controller does not run
        refused = f"{type(error).__name__}: {error}"
        print(f"[FAIL] lmg_deploy's MarlController refused the export: {refused}")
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
    env_cfg.events.prepose = None  # the nominal resets
    if args.arm_goal_prob is not None:
        env_cfg.commands.arm_targets.arm_goal_prob = args.arm_goal_prob
    for group in ("legs", "arms"):
        getattr(env_cfg.observations, group).enable_corruption = False
    env_cfg.action_delay_range = None  # the targets the env applies are the step's own
    env_cfg.encoder_offset_rad = None  # the deploy reads the joints as they are
    env = SkrlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
    base = env.unwrapped
    robot, imu = base.scene["robot"], base.scene["imu"]
    arm, vel = base.command_manager.get_term("arm_targets"), base.command_manager.get_term("base_velocity")
    # the arm command's solve in float64 (lmg_deploy's precision): kin/arm_solve's reference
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
    worst |= {"target/legs": 0.0, "target/arms": 0.0, "rest_pose": 0.0}
    not_compared = [] if ctrl is not None else list(worst)  # the controller's comparisons, when it refused the export
    worst = {} if ctrl is None else worst
    worst |= {"net/legs": 0.0, "net/arms": 0.0, "imu/gyro_lowpass": 0.0, "kin/rest_pose": 0.0, "kin/arm_solve": 0.0}
    # the arm command's joint solve (export.yaml arm_ik.solve) in lmg_deploy's kinematics: its limits per policy joint,
    # on the upper body (torso, both arms)
    solve = cfg["arm_ik"]["solve"]
    solve_low, solve_high = np.full(len(names), -np.inf), np.full(len(names), np.inf)
    solve_low[UPPER_START:], solve_high[UPPER_START:] = solve["low"], solve["high"]
    default_q = np.asarray(cfg["default_joint_pos"], dtype=np.float64)

    class DeployGyro:
        """The env's gyro low-pass wrapped: env 0's raw IMU samples also go through lmg_deploy's GyroLowpass (as
        marl_deploy_node filters its IMU's gyro), whose output the controller gets as RobotState.gyro."""

        def __init__(self, env_filter):
            self.inner = env_filter
            self.deploy = DeployGyroLowpass(env_cfg.gyro_lowpass_hz)
            self.value = None

        @property
        def output(self):
            return self.inner.output

        def reset(self, env_ids=None):
            self.inner.reset(env_ids)
            if env_ids is None or 0 in torch.as_tensor(env_ids).tolist():
                self.deploy._x = None  # restarts at (u, 0) on the next sample, as after a dropout

        def __call__(self, u):
            out = self.inner(u)
            self.value = self.deploy(u[0].double().cpu().numpy(), base.physics_dt)
            worst["imu/gyro_lowpass"] = max(worst["imu/gyro_lowpass"],
                                            float(np.abs(self.value - out[0].double().cpu().numpy()).max()))
            return out

    base.lowstate_imu.gyro_lowpass = deploy_gyro = DeployGyro(base.lowstate_imu.gyro_lowpass)

    def env_state(i: int = 0) -> RobotState:
        d = robot.data
        gyro = deploy_gyro.value if deploy_gyro.value is not None else imu.data.ang_vel_b[i].double().cpu().numpy()
        # the joints as the encoders read them, as the env's observations do (with the hip-roll series drive, the
        # rotors in place of the links: the robot's encoders sit on the motors)
        q, dq = reported_joint_state(base, d.joint_pos, d.joint_vel)
        q, dq = q[i], dq[i].clone()
        # the velocities as /lowstate reports them: the drivers' low-pass where the env applies it (the robot does it)
        if base.joint_vel_lowpass is not None:
            dq[base.joint_vel_lowpass_ids] = base.joint_vel_lowpass.output[i].to(dq.dtype)
        return RobotState(q=q[ids].double().cpu().numpy(), dq=dq[ids].double().cpu().numpy(),
                          quat=reported_quat(imu.data.quat_w[i]), gyro=gyro)

    def reported_quat(quat_w: torch.Tensor) -> np.ndarray:
        """The quaternion /lowstate would give: the true one, times the calibration's offset for a calibrated export."""
        if calibrated:
            quat_w = quat_mul(quat_w.unsqueeze(0), offset_q.to(quat_w.device))[0]
        return quat_w.double().cpu().numpy()

    def sync(i: int = 0):
        """The controller's command and action state set to env i's."""
        ctrl.mode = Mode.ARM if bool(arm.arm_mode[i]) else Mode.NAV
        ctrl.believed = arm.believed_b[i].double().cpu().numpy().copy()
        ctrl.seed_q = arm.seed_q[i].double().cpu().numpy().reshape(-1).copy()
        ctrl.seed_error = float(arm.seed_error[i])
        ctrl.cmd_vel = vel.vel_command_b[i, :3].double().cpu().numpy().copy()
        ctrl.cmd_filtered = vel.command[i, :3].double().cpu().numpy().copy()
        ctrl.steps = int(base.episode_length_buf[i])
        ctrl.gait_clock = float(ctrl.steps)  # the gait clock, apart from the steps since GOLEM #157; unused before it
        ctrl.reward_share = {agent: float(base.reward_share.lambda_of(agent)[i]) for agent in base.possible_agents}
        ctrl.legs_last = legs_term.applied_actions[i].double().cpu().numpy().copy()
        ctrl.arms_last = arms_term.applied_actions[i].double().cpu().numpy().copy()
        ctrl.residual = arms_term._residual[i].double().cpu().numpy().copy()
        ctrl.ik_q = arms_term._ik_q[i].double().cpu().numpy().copy()
        ctrl.traj_v = arms_term._traj_v[i].double().cpu().numpy().copy()
        ctrl.integral = arms_term._integral[i].double().cpu().numpy().copy()
        ctrl.frozen, ctrl.settled_steps = bool(arms_term._frozen[i]), int(arms_term._settled_steps[i])
        # the legs' target low-pass state (a low-passed export: leg_action_lowpass_hz): the env seeds it at the
        # measured q on its resets and at step 0, the controller at its engage, so it is synced as the arms' state is
        if hasattr(ctrl, "legs_lowpass") and getattr(legs_term, "_lowpass", None) is not None:
            ctrl.legs_lowpass = legs_term._lowpass[i].double().cpu().numpy().copy()

    def solved(believed: np.ndarray, start: np.ndarray, iters: int) -> np.ndarray:
        """(15,): lmg_deploy's kinematics' coupled solve for the wrist poses believed (2, 7), iters iterations from the
        upper-body angles start (15,: torso, both arms)."""
        q0 = default_q.copy()
        q0[UPPER_START:] = start
        return kin.solve_upper(believed, q0, solve_low, solve_high, iters=iters, damping=float(solve["damping"]),
                               rot_weight=float(solve["rot_weight"]))[UPPER_START:]

    def compare(prefix, terms, deploy, trained):
        k = 0
        for name, size in terms:
            diff = float(np.abs(deploy[k:k + size] - trained[k:k + size]).max())
            worst[f"{prefix}/{name}"] = max(worst[f"{prefix}/{name}"], diff)
            k += size

    def act(obs, states):
        outputs = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
        return {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in base.possible_agents}

    obs, _ = base.reset()
    states = base.state()
    rest = arm.rest_pose_b.double().cpu().numpy()
    kin.update(default_q)
    worst["kin/rest_pose"] = float(max(np.abs(np.concatenate(kin.wrist_pose(a)) - rest[a]).max() for a in range(2)))
    if ctrl is not None:
        worst["rest_pose"] = float(np.abs(ctrl.rest_pose - rest).max())
    clip = env_cfg.clip_actions
    for _ in range(args.steps):
        state = env_state()
        actions = act(obs, states)
        a_legs = actions["legs"][0].double().clamp(-clip, clip).cpu().numpy()
        a_arms = actions["arms"][0].double().clamp(-clip, clip).cpu().numpy()
        worst["net/legs"] = max(worst["net/legs"], float(np.abs(legs_net(obs["legs"][0].cpu().numpy()) - a_legs).max()))
        worst["net/arms"] = max(worst["net/arms"], float(np.abs(arms_net(obs["arms"][0].cpu().numpy()) - a_arms).max()))
        if ctrl is not None:
            sync()
            kin.update(state.q)
            deploy_obs = ctrl.observations(state)  # each agent's terms as the export lists them
            compare("legs", LEGS, deploy_obs["legs"], obs["legs"][0].double().cpu().numpy())
            compare("arms", ARMS, deploy_obs["arms"], obs["arms"][0].double().cpu().numpy())
            # the controller's own action mappings for the env's actions, from this state
            target_legs = ctrl.legs_targets(a_legs, state)
            target_arms = ctrl._posture_arms(state, a_arms)

        last_seed, last_goal = arm.seed_q[0].double().cpu().numpy().reshape(-1), int(arm.command_counter[0])
        obs, _, terminated, truncated, _ = base.step(actions)
        states = base.state()
        done = bool(terminated["legs"][0] | truncated["legs"][0])
        if ctrl is not None:
            applied = robot.data.joint_pos_target[0, ids].double().cpu().numpy()
            worst["target/legs"] = max(worst["target/legs"], float(np.abs(target_legs - applied[:NUM_LEGS]).max()))
            worst["target/arms"] = max(worst["target/arms"], float(np.abs(target_arms - applied[UPPER_START:]).max()))
        if not done and int(arm.command_counter[0]) == last_goal and bool(arm.arm_mode[0] & ~arm.rest_goal[0]):
            # the same goal a step on: the env's solution is step_iters iterations from its last one
            deploy_seed = solved(arm.believed_b[0].double().cpu().numpy(), last_seed, int(solve["step_iters"]))
            env_seed = arm.seed_q[0].double().cpu().numpy().reshape(-1)
            low_b, high_b = (b.to(torch.float64) for b in arm._step_bounds())
            env64 = env_kin64.solve(
                arm.believed_b[:1].to(torch.float64),
                torch.as_tensor(last_seed, dtype=torch.float64, device=arm.device)[None],
                low_b, high_b, iters=int(arm.cfg.step_solve_iters), damping=arm.cfg.solve_damping,
                rot_weight=arm.cfg.solve_rot_weight, torso_weight=arm.cfg.solve_torso_weight,
                torso_center_gain=arm.cfg.solve_torso_center_gain)[0].cpu().numpy()
            step_diff = float(np.abs(deploy_seed - env64).max())
            solve_steps += 1
            solve_over += step_diff > args.tolerance
            worst["kin/arm_solve"] = max(worst["kin/arm_solve"], step_diff)
            env_solve_float32 = max(env_solve_float32, float(np.abs(env_seed - env64).max()))
        if done:
            legs_net.reset(), arms_net.reset()
        runner.agent.reset_rnn(terminated["legs"] | truncated["legs"])  # every env's, as training zeroed them

    result = {"checkpoint": args.checkpoint, "export": args.export, "steps": args.steps,
              "physics": {"dt": env_cfg.sim.dt, "decimation": env_cfg.decimation},
              "controller_refused": refused, "not_compared": not_compared,
              "worst_abs_diff": {k: float(f"{v:.3g}") for k, v in worst.items() if k != "kin/arm_solve"},
              "info": {"env_solve_float32": float(f"{env_solve_float32:.3g}"),
                       "arm_solve_worst": float(f"{worst['kin/arm_solve']:.3g}"), "arm_solve_steps": solve_steps,
                       "arm_solve_steps_over": int(solve_over)}}
    # the verdict: every worst_abs_diff term within --tolerance, and kin/arm_solve's share of steps over it within
    # --solve_fail_share (gate.py reads it from here)
    over = {k: v for k, v in result["worst_abs_diff"].items() if v > args.tolerance}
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
            print(f"[FAIL] parity: lmg_deploy's controller refused the export ({refused}); not compared: {not_compared}")
        sys.stdout.flush()
        os._exit(1)
    print(f"[PASS] parity: every term within {args.tolerance:g} (kin/arm_solve: {solve_over} of {solve_steps} steps"
          f" over it, {args.solve_fail_share:.0%} allowed; worst {worst['kin/arm_solve']:.3g})")


if __name__ == "__main__":
    main()
    os._exit(0)
