"""waypoints_isaac.py without Isaac: every module it takes from Isaac Lab, skrl and the task is a stand-in, and each robot is a point that
follows the speed asked, as in test_waypoints.py. It shows that the script runs from start to end, gives every robot its own target,
hand goals, start and values at the right step, notices a wrong input, and writes what MuJoCo's runner writes for the same points.
It can't show that Isaac Lab's own classes behave like the stand-ins: that takes a trial (--few 14) on the card."""
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from evals.common import target_walk as W  # noqa: E402
from evals.policy_tests import cases as K  # noqa: E402
from evals.policy_tests import score_waypoints as SW  # noqa: E402
from evals.policy_tests import waypoints as WP  # noqa: E402
from evals.policy_tests.test_waypoints import TARGET, run_code, this_checkouts_law  # noqa: E402, F401

torch.set_num_threads(1)
DT, FEW, FALLS = K.DT, 14, {}
FILE = WP.load()
JOINTS = [str(x) for x in FILE["joints"]]
SIDES = ("left", "right")
BODIES = ["pelvis", "torso_link", *(f"{s}_ankle_roll_link" for s in SIDES),
          *(f"{s}_{p}_link" for s in SIDES for p in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"))]
Bag = types.SimpleNamespace


class Loose(Bag):
    """A settings object: what is asked for and not there is another one."""

    def __getattr__(self, key):
        if key.startswith("__"):
            raise AttributeError(key)
        value = Loose()
        setattr(self, key, value)
        return value


class View:
    """PhysX's view of the bodies."""

    def __init__(self, n):
        self.link_paths, self.max_shapes, b = [BODIES], len(BODIES), len(BODIES)
        self.mass, self.com, self.inertia, self.material = torch.full((n, b), 2.0), torch.zeros(n, b, 7), torch.ones(n, b, 9), torch.ones(n, b, 3)

    get_masses, get_coms, get_inertias, get_material_properties = (lambda self, k=k: getattr(self, k) for k in ("mass", "com", "inertia", "material"))
    set_masses, set_coms, set_inertias, set_material_properties = (lambda self, x, ids, k=k: setattr(self, k, x.clone()) for k in ("mass", "com", "inertia", "material"))


class Robot:
    def __init__(self, n, origins):
        self.n, self.body_names, self.root_physx_view, self.actuators, self.wrote = n, BODIES, View(n), {}, {}
        self._physics_sim_view = Bag(create_rigid_body_view=lambda p: Bag(max_shapes=1))
        self.data = Bag(default_mass=self.root_physx_view.mass.clone(), default_inertia=self.root_physx_view.inertia.clone(), default_root_state=torch.zeros(n, 13), default_joint_pos=torch.zeros(n, 27),
                        joint_pos=torch.zeros(n, 27), joint_vel=torch.zeros(n, 27), applied_torque=torch.zeros(n, 27), root_pos_w=origins.clone(), root_quat_w=torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
                        _root_physx_view=self.root_physx_view)

    def find_joints(self, names, preserve_order):
        return [JOINTS.index(x) for x in names], names

    def __getattr__(self, key):
        if key.startswith("write_"):
            return lambda *a, **k: self.wrote.__setitem__(key, (a, k))
        raise AttributeError(key)


class Env:
    """The task's env as far as the script reaches into it, and skrl's wrapper around it."""
    wrong_input = False

    def __init__(self, cfg):
        self.cfg, self.num_envs, self.device, self.step_dt, self.physics_dt, self.possible_agents = cfg, cfg.scene.num_envs, "cpu", DT, DT, ["legs", "arms"]
        n = self.num_envs
        origins = torch.stack([3.0 * torch.arange(n), -2.0 * torch.arange(n), torch.zeros(n)], 1)
        self.robot = Robot(n, origins)
        force = torch.zeros(n, 2, 3)
        force[:, 0, 2], force[:, 1, 2] = 300.0, 310.0
        self.scene = type("Scene", (dict,), {})(robot=self.robot)
        self.scene.env_origins, self.scene.sensors = origins, {"contact_forces": Bag(find_bodies=lambda names, preserve_order: ([0, 1], names), data=Bag(net_forces_w=force))}
        self.unwrapped, self.common_step_counter, self.encoder_offset, self.joint_vel_lowpass = self, 0, torch.zeros(n, 27), None
        self.payload_com_shift_b, self.hand_payload, self._actuator_nominal, self._delay_steps = torch.zeros(n, len(BODIES), 3), None, {}, torch.zeros(n, dtype=torch.long)
        self.hip_roll_drive = Bag(joint_names=["left_hip_roll_joint", "right_hip_roll_joint"], spring_k=torch.zeros(n, 2), spring_c=torch.zeros(n, 2), rigid=torch.zeros(n, dtype=torch.bool))
        self.lowstate_imu = Bag(dt=DT, depth=3, bias_quat=torch.zeros(n, 4), lag=torch.zeros(n, dtype=torch.long), gyro_bias=torch.zeros(n, 3), vib_gain=torch.zeros(n), vib_hz=torch.zeros(n), vib_phase=torch.zeros(n, 3))
        self.golem_monitor = Bag(reset=lambda ids: None, update=lambda: None)
        self.vel = Bag(cfg=Bag(command_filter_tau=0.25), vel_command_filtered=torch.zeros(n, 3), vel_command_b=torch.zeros(n, 3), time_left=torch.zeros(n), is_standing_env=torch.ones(n, dtype=torch.bool))
        self.arm = Bag(body_ids=[0, 1], targets_w=lambda: torch.tensor([[[.003, 0, 0, 1, 0, 0, 0], [0, .005, 0, 1, 0, 0, 0]]]).repeat(n, 1, 1) + self.at)
        self.at = torch.cat([origins, torch.zeros(n, 4)], 1)[:, None]
        self.robot.data.body_pos_w = origins[:, None].repeat(1, len(BODIES), 1)
        self.command_manager = Bag(compute=lambda dt: self.vel.vel_command_b.mul_(0), get_term=lambda k: {"base_velocity": self.vel, "arm_targets": self.arm}[k])
        self.event_manager = Bag(get_term_cfg=lambda k: Bag(func=Bag(active=torch.zeros(n, dtype=torch.bool))))
        self.v, self.pose, self.k = np.zeros((n, 3)), np.zeros((n, 3)), 0
        terms = {a: {k: v for k, v in vars(getattr(cfg.observations, a)).items() if v is not None} for a in ("legs", "arms")}
        self.terms = terms
        self.observation_manager = Bag(active_terms={a: list(t) for a, t in terms.items()}, group_obs_term_dim={"legs": [(self.term(t).shape[1],) for t in terms["legs"].values()]})

    def term(self, t):
        return t.func(self, **t.params) if hasattr(t, "func") else torch.zeros(self.num_envs, t) if isinstance(t, int) else self.vel.vel_command_filtered.clone()

    def observe(self):
        x = torch.cat([self.term(t) for t in self.terms["legs"].values()], 1)
        return {"legs": x + 0.1 * self.wrong_input, "arms": torch.zeros(self.num_envs, 1)}

    def state(self):
        return torch.zeros(self.num_envs, 1)

    def _refresh_delay_back(self):
        self.refreshed = self._delay_steps.clone()

    def reset(self):
        for e in vars(self.cfg.events).values():
            if getattr(e, "mode", None) == "reset":
                e.func(self, None)
        self.golem_monitor.reset(None)
        self.command_manager.compute(dt=DT)
        return self.observe(), {}

    def step(self, actions):
        asked = self.vel.vel_command_filtered.numpy().astype(float)   # what the policy walks by
        self.v += DT / 0.3 * (asked - self.v)
        self.pose = W.L.place(self.pose, DT * self.v)
        d = self.robot.data
        d.root_pos_w = self.scene.env_origins + torch.tensor(np.c_[self.pose[:, :2], np.ones(self.num_envs)], dtype=torch.float)
        d.root_quat_w = torch.tensor(np.c_[np.cos(self.pose[:, 2] / 2), 0 * self.v[:, :2], np.sin(self.pose[:, 2] / 2)], dtype=torch.float)
        self.common_step_counter += 1
        self.command_manager.compute(dt=DT)
        done = torch.tensor([FALLS.get(i) == self.k for i in range(self.num_envs)])
        self.k += 1
        return self.observe(), None, {"legs": done}, {"legs": torch.zeros_like(done)}, {}


def policy(obs, states, timestep, timesteps):
    n = len(obs["legs"])
    actions = {a: torch.zeros(n, 1) for a in ("legs", "arms")}
    return actions, None, {a: {"mean_actions": x} for a, x in actions.items()}


@pytest.fixture
def isaac(monkeypatch, tmp_path):
    """run(run's observations, *arguments) -> the script's module, the env, the goals given."""
    repo, seen = Path(WP.__file__).resolve().parents[2], {}

    def run(legs, *arguments, short=None, scale=None, own=False):
        if "target" in legs and not own:
            arguments = (*arguments, f"--law-from={run_code(tmp_path / 'run')}")
        out = tmp_path / "i.npz"
        out.unlink(missing_ok=True)
        observations = {"legs": {k: {"func": "x"} for k in legs}, "arms": {"joint_pos": {"func": "x"}}, "critic": {"a": {"func": "x"}, **({"target_distance": {"func": "x"}} if "target" in legs else {})}}
        for k in {"target", "velocity_commands"} & set(legs):
            observations["legs"][k] = {"func": "x", "scale": scale, "clip": None, "noise": None, "modifiers": None, "history_length": 0}
        trained = {"observations": observations, **({"target": {**(TARGET if own else {"odometry": TARGET["odometry"]}), "shares": [1]}} if "target" in legs else {}), "commands": {"reward_share": {"lambda_legs_range": (0, 1), "lambda_arms_range": (0, 1)}}, **({"short_moves": short} if short else {})}
        cfg = Loose(colliders="full", observations=Bag(legs=Bag(joint_pos=5, velocity_commands="v"), arms=Bag(joint_pos=1), critic=Bag(a=1)), events=Loose(prepose=Bag(params={}), wrist_contact=Bag(params={})))
        cfg.scene.terrain.terrain_generator.sub_terrains = {"rough": Bag()}
        goals = []

        def new_goals(base, arm, ids):
            goals.append((base.k, ids.tolist(), {k: x[ids].clone().numpy() for k, x in zip(("pose", "q", "drop"), arm.given)}))
            return base.observe()

        def make(task, cfg):
            seen["env"] = Env(cfg)
            return seen["env"]
        quat = lambda r, p, y: torch.stack([torch.cos(y / 2), 0 * r, 0 * p, torch.sin(y / 2)], -1)  # noqa: E731
        launcher = type("AppLauncher", (), {"__init__": lambda self, a: setattr(self, "app", None), "add_app_launcher_args": staticmethod(lambda p: (p.add_argument("--device", default="cpu"), p.add_argument("--headless", action="store_true")))})
        agent = Bag(load=lambda c: None, enable_training_mode=lambda *a, **k: None, act=policy, reset_rnn=lambda done: None)
        T = "locomanipulation_game.tasks.locomanip_marl"
        stubs = {"isaaclab": {}, "isaaclab.app": {"AppLauncher": launcher}, "isaaclab.actuators": {"IdealPDActuator": type("IdealPDActuator", (), {})}, "isaaclab.utils": {},
                 "isaaclab.managers": {"EventTermCfg": lambda **k: Bag(**{"params": {}, **k}), "ObservationTermCfg": lambda **k: Bag(**{"params": {}, **k})}, "isaaclab.utils.math": {"quat_from_euler_xyz": quat, "quat_mul": lambda a, b: a},
                 "isaaclab_rl": {}, "isaaclab_rl.skrl": {"SkrlVecEnvWrapper": lambda env: env}, "isaaclab_tasks": {}, "isaaclab_tasks.utils": {}, "gymnasium": {"make": make},
                 "isaaclab_tasks.utils.hydra": {"hydra_task_config": lambda task, entry: lambda f: lambda: f(cfg, {})}, "locomanipulation_game": {"__file__": str(repo / "source/x.py")}, "locomanipulation_game.tasks": {}, T: {},
                 f"{T}.recurrent": {"MarlRunner": lambda env, c: Bag(agent=agent)}, f"{T}.hip_roll_drive": {"reported_joint_state": lambda base, q, dq: (q, dq)},
                 f"{T}.run_files": {"evaluation_cfgs": lambda *a: None, "read_run_env": lambda d: trained, "replay_run": lambda c, t, e: (c, str(tmp_path), "Task", None)},
                 "evals.isaac": {}, "evals.isaac.env": {"pin_reward_share": lambda *a: None, "check_agent_fits": lambda *a: None, "give_goals": lambda arm, *g: setattr(arm, "given", g), "new_goals": new_goals}}
        for name, what in stubs.items():
            m = types.ModuleType(name)
            m.__dict__.update({"__path__": [], **what})
            monkeypatch.setitem(sys.modules, name, m)
        for name in stubs:
            parent, _, leaf = name.rpartition(".")
            if parent:
                monkeypatch.setattr(sys.modules[parent] if parent in stubs else importlib.import_module(parent), leaf, sys.modules[name], raising=False)
        monkeypatch.setattr(sys, "argv", ["x", "--checkpoint", "agent_1.pt", "--out", str(out), "--few", str(FEW), *arguments])
        monkeypatch.delitem(sys.modules, "evals.policy_tests.waypoints_isaac", raising=False)
        M = importlib.import_module("evals.policy_tests.waypoints_isaac")
        M.main()
        return M, seen["env"], goals, out
    yield run
    FALLS.clear()
    Env.wrong_input = False
    sys.modules.pop("evals.policy_tests.waypoints_isaac", None)


def points(rows):
    """The same points by themselves, one after the other: what MuJoCo's runner does."""
    out = {}
    for i in rows:
        w, pose, v, track = WP.Walks(FILE, [i]), np.zeros((1, 3)), np.zeros((1, 3)), []
        w.begin(pose)
        for k in range(int(FILE["end"][i])):
            w.before(k, pose)
            v = v + DT / 0.3 * (w.walk.command - v)
            pose = W.L.place(pose, DT * v)
            w.walk.step(pose)
            track.append(np.r_[pose[0], w.now()["arrived"][0], w.now()["lost"][0]])
        out[int(i)] = np.array(track)
    return out


@pytest.mark.parametrize("own", [False, True])   # as in test_waypoints.py
@pytest.mark.parametrize("legs,drive", [(("joint_pos", "target"), ()), (("joint_pos", "velocity_commands", "target"), ()), (("joint_pos", "velocity_commands"), (1.5, 2.0, 0.0))])
def test_from_start_to_end_and_the_same_as_mujocos_runner(isaac, legs, drive, own):
    rows = WP.choose(FILE, few=FEW)
    M, env, goals, out = isaac(legs, *(f"--{k}={v}" for k, v in zip(("gain", "slowest", "lowpass"), drive)), own=own)
    with np.load(out) as f:
        assert str(f["simulator"]) == "isaac" and bool(f["sees_target"]) == ("target" in legs) and str(f["follows"]) == WP.follows(legs) and str(f["sha_law"]) == WP.sha(WP.FILES["law"]) and f["case"].tolist() == rows.tolist() and f["steps"].tolist() == FILE["end"][rows].tolist()
        alone = points(rows)
        for j, i in enumerate(rows):
            s = slice(f["first"][j], f["first"][j] + f["steps"][j])
            np.testing.assert_allclose(f["pelvis"][s][:, [0, 1, 3]], alone[i][:, :3], atol=2e-3)   # both laws have a gain of 1.5 here: float32 poses alone move the points by up to .8 mm, one step off by at least 11 mm
            assert np.mean(f["arrived"][s] != alone[i][:, 3]) < 0.01 and np.mean(f["lost"][s] != alone[i][:, 4]) < 0.01
        assert abs(f["feet"].min() - 300) < 1e-3 and np.abs(f["hands"] - [.003, .005]).max() < 1e-5 and np.isfinite(f["floor"]).all()
    # every robot its own values, start and hand goals, at their steps
    np.testing.assert_allclose(env.robot.root_physx_view.material[:, BODIES.index("left_ankle_roll_link"), 0].numpy(), FILE["friction_static"][rows, 0], rtol=1e-6)
    np.testing.assert_allclose(env.encoder_offset.numpy(), FILE["encoder_rad"][rows], atol=1e-7)
    np.testing.assert_array_equal(env.refreshed.numpy(), np.rint(FILE["delay_s"][rows] / DT))
    assert goals[0][:2] == (0, list(range(FEW))) and len(goals) == 1 + len({int(x) for x in FILE["hands_at"][rows] if x >= 0})
    np.testing.assert_allclose(goals[0][2]["pose"], FILE["goal_pose"][rows], rtol=1e-6)
    for at, ids, what in goals[1:]:
        assert (FILE["hands_at"][rows[ids]] == at).all()
        np.testing.assert_allclose(what["q"], FILE["hands_q"][rows[ids]], rtol=1e-6)
    assert "A TRIAL" in SW.report(SW.Scores(FILE, {"BEST": [out]}, trial=True), "BEST", True)[0]


def test_a_fall_ends_its_case_only(isaac):
    FALLS[2] = 300
    _, _, _, out = isaac(("joint_pos", "target"))
    with np.load(out) as f:
        assert f["fell"].tolist() == [300 if j == 2 else -1 for j in range(FEW)] and f["steps"][2] == 300


def test_wrong_inputs_are_noticed(isaac):
    with pytest.raises(SystemExit, match="as the last one"):
        isaac(("target", "joint_pos"))
    for legs in (("velocity_commands", "joint_pos", "target"), ("velocity_commands", "joint_pos"), ("joint_pos", "another", "target")):   # another order than the env's, an input it doesn't have
        with pytest.raises(SystemExit, match="the env's inputs are"):
            isaac(legs)
    for legs in (("joint_pos", "velocity_commands", "target"), ("joint_pos", "target")):
        with pytest.raises(SystemExit, match="changed on its way"):
            isaac(legs, scale=2.0)
    with pytest.raises(SystemExit, match="short moves"):
        isaac(("joint_pos", "velocity_commands"), short={"odometry": {}})
    with pytest.raises(SystemExit, match="sees its target"):
        isaac(("joint_pos", "target"), "--gain=1.5")
    Env.wrong_input = True
    for legs in (("joint_pos", "target"), ("joint_pos", "velocity_commands"), ("joint_pos", "velocity_commands", "target")):
        with pytest.raises(SystemExit, match="is off this step's"):
            isaac(legs)
