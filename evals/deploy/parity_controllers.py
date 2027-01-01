"""The two GOLEM controllers parity can compare with training, behind one interface: lmg_deploy's MarlController and golem_control's
WholeBodyController (parity.py --controller). No Isaac here: test_control_parity.py compares the two with each other.

Each class gives
  reset(state)                        an episode starts at state (State)
  compute(state, sync, legs, arms)    one control step from the env's command and action state (Sync) with the env's actions in the
                                      place of the networks' own: ({"legs", "arms"} observations, 12 leg targets, 15 upper targets,
                                      the arms' integral after the step (15,) rad), joints in the export's order
  engage(state, held) and
  free(state, cmd, legs, arms, waypoint)   an engage at state with the joint targets held until then (None: no blend from them, as training
                                      starts an episode), and each step after it, with nothing written into the controller: its own
                                      start and its own memory. No arm goal
  settled_command(cmd)                the velocity command the policies see once cmd has been asked for long enough
  wrist_poses(q)                      both wrists' poses (2, 7) in the pelvis frame, wxyz
  rest_pose, legs_net, arms_net, gyro_lowpass(hz)
  not_checked                         what of the controller this comparison leaves out

golem_control's step() is called whole, as its node calls it. It keeps its own gait clock, command low-pass and joint-velocity
filter: only what the env decides (Sync) is written into it. Its arm solver is left out (_update_arm_command replaced: the env's
command and joint solution are given): it is another solver than training's by design. A name that is no longer there raises
ControllerChanged: the comparison must follow the controller, not go on comparing less."""
import dataclasses
import sys
import types
from pathlib import Path

import numpy as np

SETTLE_S = 6.0   # s: settled_command(); 12 times the exports' command_filter_tau


class ControllerChanged(RuntimeError):
    """The controller no longer has a name this comparison writes to."""


@dataclasses.dataclass
class State:
    """What /lowstate gives: joints in the export's order (rad, rad/s), the IMU's quaternion (wxyz) and low-passed gyro (rad/s);
    gyro_raw: the same sample unfiltered, only for an export with a gravity lead."""

    q: np.ndarray
    dq: np.ndarray
    quat: np.ndarray
    gyro: np.ndarray
    gyro_raw: np.ndarray | None = None


@dataclasses.dataclass
class Waypoint:
    """A pose policy's order at this step, and the command's memory from before it."""

    goal: np.ndarray      # (3,): x, y (m), unwrapped yaw (rad) in the world
    pose: np.ndarray      # (3,): the pelvis's, the same way
    arrived: bool
    reference: np.ndarray  # (3,): the low-passed reference velocity, which the gait clock goes by


@dataclasses.dataclass
class Sync:
    """The env's command and action state the step starts from."""

    arm_mode: bool
    believed: np.ndarray      # (2, 7): the wrists' command, pelvis frame, wxyz
    seed_q: np.ndarray        # (15,) rad: the arm command's joint solution
    seed_error: float         # m
    cmd: np.ndarray           # (3,): the velocity command asked for
    cmd_filtered: np.ndarray  # (3,): the one the policies see at this step
    steps: int                # since the episode's start
    reward_share: dict
    legs_last: np.ndarray     # (12,) the legs' last applied action
    arms_last: np.ndarray     # (15,)
    residual: np.ndarray
    ik_q: np.ndarray
    traj_v: np.ndarray
    integral: np.ndarray
    frozen: bool
    settled_steps: int
    waypoint: "Waypoint | None" = None   # a pose policy's order, in the place of cmd and cmd_filtered
    legs_lowpass: np.ndarray | None = None   # (12,) rad: the leg target low-pass's state, when the export has one


def _set(obj, **values):
    """Set attributes that must exist."""
    if missing := [k for k in values if not hasattr(obj, k)]:
        raise ControllerChanged(f"{getattr(obj, '__name__', type(obj).__name__)} has no {missing}: update evals/deploy/parity_controllers.py")
    for k, v in values.items():
        setattr(obj, k, v)


class LmgDeploy:
    """lmg_deploy's MarlController (numpy + pinocchio)."""

    name = "lmg_deploy"
    not_checked = []

    def __init__(self, pkg, cfg: dict, export, urdf, calibration):
        sys.path.insert(0, str(pkg))
        from lmg_deploy import controller as C
        from lmg_deploy.gyro_lowpass import GyroLowpass
        from lmg_deploy.imu_calibration import FEET
        from lmg_deploy.kinematics import ArmKinematics
        from lmg_deploy.networks import load_network
        self.C, self.cfg, self.gyro_lowpass = C, cfg, GyroLowpass
        names = cfg["joint_names"]
        # the IMU frame and the feet too, as marl_deploy_node: the arms' gravity offset reads the pelvis-frame gravity
        # through the IMU frame, and the controller reads the feet's heights
        self.kin = ArmKinematics(str(urdf), names, cfg["arms"]["ee_frames"], [names[C.ARM_START:C.ARM_START + 7], names[C.ARM_START + 7:]],
                                 extra_frames=list(dict.fromkeys([cfg["slam_frame"], cfg["imu"]["frame"], *FEET])))
        self.legs_net, self.arms_net = (load_network(str(Path(export, cfg[a]["policy"])), cfg[a]["num_obs"], cfg[a]["num_actions"])
                                        for a in ("legs", "arms"))
        self.ctrl, self.refused = None, None
        try:
            self.ctrl = C.MarlController(cfg, self.kin, self.legs_net, self.arms_net, imu_calibration=calibration)
        except (ValueError, KeyError) as error:   # an export format the controller does not run
            self.refused = f"{type(error).__name__}: {error}"

    @property
    def rest_pose(self):
        return self.ctrl.rest_pose

    def _state(self, s: State):
        return self.C.RobotState(q=s.q, dq=s.dq, quat=s.quat, gyro=s.gyro)

    def reset(self, state: State):
        pass   # compute() writes the whole state

    def wrist_poses(self, q):
        self.kin.update(np.asarray(q, dtype=np.float64))
        return np.stack([np.concatenate(self.kin.wrist_pose(a)) for a in range(2)])

    def compute(self, state: State, s: Sync, legs, arms):
        c = self.ctrl
        _set(c, mode=self.C.Mode.ARM if s.arm_mode else self.C.Mode.NAV, believed=s.believed.copy(), seed_q=s.seed_q.copy(),
             seed_error=s.seed_error, cmd_vel=s.cmd.copy(), cmd_filtered=s.cmd_filtered.copy(), steps=s.steps,
             reward_share=dict(s.reward_share), legs_last=s.legs_last.copy(), arms_last=s.arms_last.copy(),
             residual=s.residual.copy(), ik_q=s.ik_q.copy(), traj_v=s.traj_v.copy(), integral=s.integral.copy(),
             frozen=s.frozen, settled_steps=s.settled_steps)
        c.gait_clock = float(s.steps)   # the gait clock, apart from the steps since GOLEM #157; unused before it
        if s.legs_lowpass is not None and hasattr(c, "legs_lowpass"):
            c.legs_lowpass = s.legs_lowpass.copy()
        st = self._state(state)
        self.kin.update(st.q)
        obs, legs, arms = c.observations(st), c.legs_targets(legs, st), c._posture_arms(st, arms)
        return obs, legs, arms, c.integral.copy()

    def engage(self, state: State, held):
        n = {a: int(self.cfg[a]["num_actions"]) for a in ("legs", "arms")}
        self.played = {a: _Played(n[a]) for a in n}
        self.ctrl.legs, self.ctrl.arms = self.played["legs"], self.played["arms"]
        self.ctrl.reset(self._state(state), None if held is None else np.asarray(held, dtype=np.float64))

    def free(self, state: State, cmd, legs, arms):
        self.ctrl.set_velocity_command(np.asarray(cmd, dtype=np.float64))
        self.played["legs"].action, self.played["arms"].action = np.asarray(legs, dtype=np.float64), np.asarray(arms, dtype=np.float64)
        q = self.ctrl.step(self._state(state)).q
        return {a: p.obs for a, p in self.played.items()}, q[:self.C.NUM_LEGS], q[self.C.UPPER_START:]

    def solve(self, believed, start, iters: int):
        """(15,): the kinematics' coupled solve for the wrist poses believed (2, 7), iters iterations from the upper-body angles
        start (15,: torso, both arms)."""
        solve, up = self.cfg["arm_ik"]["solve"], self.C.UPPER_START
        q0 = np.asarray(self.cfg["default_joint_pos"], dtype=np.float64).copy()
        low, high = np.full(len(q0), -np.inf), np.full(len(q0), np.inf)
        low[up:], high[up:], q0[up:] = solve["low"], solve["high"], start
        return self.kin.solve_upper(believed, q0, low, high, iters=iters, damping=float(solve["damping"]),
                                    rot_weight=float(solve["rot_weight"]))[up:]

    def settled_command(self, cmd):
        self.ctrl.reset(None)
        self.ctrl.set_velocity_command(np.asarray(cmd, dtype=np.float64))
        for _ in range(int(SETTLE_S / self.ctrl.dt)):
            self.ctrl._filter_command()
        return self.ctrl.observed_command()


class _Played:
    """A network's place in the controller: keeps the observation, answers with the action given."""

    def __init__(self, n: int):
        self.obs, self.action = None, np.zeros(n)

    def reset(self):
        pass

    def __call__(self, obs):
        self.obs = np.asarray(obs, dtype=np.float64).copy()
        return self.action


class _NoSolver:
    """The arm solver's place in golem_control: what its constructor and reset() call, doing nothing. The real one needs a newer
    pink than env_isaaclab's, and its answer is given here anyway."""

    def __init__(self, *_, **__):
        pass

    def add_frame_task(self, *_, **__):
        pass

    def update_configurations(self, *_, **__):
        pass


def _packages_from(src: Path):
    """golem_control asks ament for packages' folders; without a ROS install those are the sources'."""
    try:
        import ament_index_python.packages  # noqa: F401
    except ImportError:
        top, packages = types.ModuleType("ament_index_python"), types.ModuleType("ament_index_python.packages")
        packages.get_package_share_directory = lambda name: str(src / name)
        packages.PackageNotFoundError = type("PackageNotFoundError", (KeyError,), {})
        top.packages = packages
        sys.modules.update({"ament_index_python": top, "ament_index_python.packages": packages})
    for name in ("golem_control", "golem_ros2_models", "golem_safety"):   # the arm guard is golem_safety's
        sys.path.insert(0, str(src / name))


class GolemControl:
    """golem_control's WholeBodyController (numpy + pinocchio + pink), its step() whole."""

    name = "golem_control"
    not_checked = ["the arm solver (golem_control's own, not training's)"]

    def __init__(self, pkg, cfg: dict, export, urdf, calibration):
        _packages_from(Path(pkg).resolve().parent)
        import pinocchio
        if not hasattr(pinocchio.Frame, "parentJoint"):   # its name since Pinocchio 3; env_isaaclab's is older, the ros image's is not
            pinocchio.Frame.parentJoint = property(lambda frame: frame.parent)
        from golem_control.controllers import whole_body as W
        from golem_control.model import profile as P
        from golem_control.sensors.imu import GyroLowpass
        _set(W, IKSolver=_NoSolver)
        self.W, self.cfg, self.gyro_lowpass = W, {**cfg, "policy_dir": str(export)}, GyroLowpass
        # the model the env's kinematics are compared on; no collision model: only the arm solver, left out here, reads it
        self.ctrl, self.refused = None, None
        if cfg.get("waypoint") and not hasattr(W.WholeBodyController, "set_waypoint"):
            self.refused = "the export is a pose policy (waypoint:), and this controller takes only velocities"
        profile = dataclasses.replace(P.load_profile("h12"), urdf_path=str(urdf), collision=None)
        names = list(cfg["joint_names"])
        if list(profile.body_joints) != names:
            raise ControllerChanged("golem_control's joints are not in the export's order")
        self.legs_net, self.arms_net = (W._load_actor(str(Path(export, cfg[a]["policy"])), int(cfg[a]["num_obs"]), int(cfg[a]["num_actions"]))
                                        for a in ("legs", "arms"))
        self.played = {a: _Played(int(cfg[a]["num_actions"])) for a in ("legs", "arms")}
        if self.refused:
            return
        if cfg.get("waypoint"):
            self.not_checked = [*self.not_checked, "how the controller makes a way left of the velocities it gets"]
        try:
            self.ctrl = W.WholeBodyController(self.cfg, profile=profile, imu_calibration=calibration,
                                              legs_runtime=self.played["legs"], arms_runtime=self.played["arms"])
        except (ValueError, KeyError) as error:
            self.refused = f"{type(error).__name__}: {error}"
            return
        self.blend_s = self.ctrl.engage_blend_s
        _set(self.ctrl, _update_arm_command=lambda state: None, engage_blend_s=0.0)   # training has no engage blend
        self.legs, self.upper = list(self.ctrl.leg_slots), list(self.ctrl.upper_slots)

    @property
    def rest_pose(self):
        return np.asarray(self.ctrl.rest_pose, dtype=np.float64)

    def _state(self, s: State):
        raw = {} if s.gyro_raw is None else {"gyro_raw": s.gyro_raw}
        return self.W.WholeBodyState(q=s.q, dq=s.dq, quat=s.quat, gyro=s.gyro, **raw)

    def reset(self, state: State):
        self.ctrl.reset(self._state(state))

    def wrist_poses(self, q):
        q = np.asarray(q, dtype=np.float64)
        return np.stack([np.concatenate(self.ctrl.robot_model.get_frame_pose_body(f, q)) for f in self.ctrl.ee_frames])

    def compute(self, state: State, s: Sync, legs, arms):
        c = self.ctrl
        # the low-pass's value before this step, from which the right filter lands on the env's; a wrong one does not
        tau = float(self.cfg.get("command_filter_tau") or 0.0)
        keep = np.exp(-float(self.cfg["control_dt"]) / tau) if tau > 0.0 else 1.0
        before = (s.cmd_filtered - (1.0 - keep) * s.cmd) / keep
        if s.waypoint is None:
            c.set_velocity_command(*(float(v) for v in s.cmd))
            _set(c, _cmd_filt=before)
        else:
            _set(c, arrived=bool(s.waypoint.arrived), gait_command=s.waypoint.reference.copy())
            c.set_waypoint(tuple(s.waypoint.goal), tuple(s.waypoint.pose))
        _set(c, mode=self.W.Mode.ARM if s.arm_mode else self.W.Mode.NAV, believed=s.believed.copy(), seed_q=s.seed_q.copy(),
             seed_error=s.seed_error, reward_share=dict(s.reward_share), _last_leg_action=s.legs_last.copy())
        _set(c.arm_pipeline, residual=s.residual.copy(), ik_q=s.ik_q.copy(), traj_v=s.traj_v.copy(), integral=s.integral.copy(),
             frozen=s.frozen, settled_steps=s.settled_steps)
        if s.legs_lowpass is not None and c._leg_lowpass is not None:
            c._leg_lowpass.reset(s.legs_lowpass)
        self.played["legs"].action, self.played["arms"].action = np.asarray(legs, dtype=np.float64), np.asarray(arms, dtype=np.float64)
        q = c.step(self._state(state)).q
        return {a: self.played[a].obs for a in ("legs", "arms")}, q[self.legs], q[self.upper], c.arm_pipeline.integral.copy()

    def engage(self, state: State, held):
        _set(self.ctrl, engage_blend_s=0.0 if held is None else self.blend_s)
        self.ctrl.reset(self._state(state), held_legs=None if held is None else np.asarray(held, dtype=np.float64)[self.legs])

    def free(self, state: State, cmd, legs, arms, waypoint: Waypoint | None = None):
        """waypoint: only its goal and pose are given to the controller, which has its own memory."""
        if waypoint is None:
            self.ctrl.set_velocity_command(*(float(v) for v in cmd))
        else:
            self.ctrl.set_waypoint(tuple(waypoint.goal), tuple(waypoint.pose))
        self.played["legs"].action, self.played["arms"].action = np.asarray(legs, dtype=np.float64), np.asarray(arms, dtype=np.float64)
        q = self.ctrl.step(self._state(state)).q
        return {a: p.obs for a, p in self.played.items()}, q[self.legs], q[self.upper]

    solve = None

    def settled_command(self, cmd):
        """Through step(), from the observation the legs' network gets."""
        still = State(np.asarray(self.cfg["default_joint_pos"], dtype=np.float64), np.zeros(len(self.cfg["joint_names"])),
                      np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.zeros(3) if (self.cfg.get("imu") or {}).get("gravity_lead_s") else None)
        self.reset(still)
        self.ctrl.set_velocity_command(*(float(v) for v in cmd))
        for p in self.played.values():
            p.action = np.zeros_like(p.action)
        for _ in range(int(SETTLE_S / self.ctrl.dt)):
            self.ctrl.step(self._state(still))
        sizes = term_sizes(self.cfg)
        terms = list(self.cfg["legs_obs_terms"])
        k = sum(sizes["legs"][t] for t in terms[:terms.index("velocity_commands")])
        return self.played["legs"].obs[k:k + 3]


CONTROLLERS = {c.name: c for c in (LmgDeploy, GolemControl)}


def term_sizes(cfg: dict) -> dict:
    """{agent: {observation term: its length}}, in the export's order."""
    n = len(cfg["joint_names"])
    size = {"base_ang_vel": 3, "projected_gravity": 3, "velocity_commands": 3, "waypoint": 3, "waypoint_velocity": 3, "ee_targets": 14, "joint_pos": n, "joint_vel": n,
            "gait_phase": 2, "gait_phase_cos": 2, "wrist_poses": 14, "wrist_errors": 12, "reward_share": 1}
    return {a: {t: int(cfg[a]["num_actions"]) if t == "actions" else size[t] for t in cfg[f"{a}_obs_terms"]} for a in ("legs", "arms")}


def command_limit_error(controller, cfg: dict) -> float:
    """How far the velocity command the policies see ends from the nearest one they were trained on, when more is asked for (the
    larger of both signs' errors; m/s, rad/s). Training never asks for more, so its env cannot show this."""
    r = cfg["command_ranges"]
    ranges = np.array([r["lin_vel_x"], r["lin_vel_y"], r["ang_vel_z"]], dtype=np.float64)
    return float(max(np.abs(controller.settled_command(sign * 4.0 * np.abs(ranges).max(1)) - ranges[:, end]).max()
                     for sign, end in ((-1.0, 0), (1.0, 1))))
