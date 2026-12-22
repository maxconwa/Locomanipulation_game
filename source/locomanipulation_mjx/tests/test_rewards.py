"""Every reward term against main's own function, on random states over several steps with resets."""
import types

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
torch = pytest.importorskip("torch")

import isaac_stub  # noqa: E402

from locomanipulation_mjx import config, rewards as R  # noqa: E402
from locomanipulation_mjx.shared import asset  # noqa: E402

pytestmark = pytest.mark.skipif(not isaac_stub.available(), reason="needs an Isaac Lab checkout (ISAACLAB_PATH)")
CFG = config.load(100)
N, STEPS = 256, 90  # longer than the 70-step gait cycle
T = lambda x: x.clone() if torch.is_tensor(x) else torch.as_tensor(np.array(x))  # noqa: E731
NS = types.SimpleNamespace


def main_function(path):
    module, name = path.split(":")
    if module.startswith("isaaclab"):
        return getattr(isaac_stub.load("isaaclab_real_rewards"), name)
    return getattr(isaac_stub.load(module.split("locomanip_marl.")[1]), name)


def layout(rng):
    act = {k: CFG["actions"][k]["joint_names"] for k in ("joint_pos", "arm_pos")}
    joints = list(rng.permutation(act["joint_pos"] + act["arm_pos"]))  # any order: the terms go by name
    links = CFG["rewards"]["legs"]["self_collision"]["params"]["filter_link_names"]
    bodies = list(rng.permutation(sorted({*links, "left_ankle_pitch_link", "right_ankle_pitch_link", *R.WRISTS})))
    # the two feet in the sensor's order, left first, as in the USD
    a, b = (bodies.index(f"{s}_ankle_roll_link") for s in ("left", "right"))
    bodies[min(a, b)], bodies[max(a, b)] = "left_ankle_roll_link", "right_ankle_roll_link"
    limits = {row[0]: row[1:] for row in isaac_stub.load("golem_safety").GOLEM_LIMITS}
    golem = {n: (lo + off, hi - off, v * vr, t * tr) for n, (lo, hi, v, t, _, off, vr, tr) in limits.items()}
    J = len(joints)
    stops = asset("h1_2_limits").load_stops()
    return R.Layout(
        joints=joints, bodies=bodies, actions=act, pairs=[(x, y) for i, x in enumerate(links) for y in links[i + 1:]],
        kp=rng.uniform(20, 300, J), kd=rng.uniform(1, 10, J), effort=rng.uniform(10, 300, J),
        default_q=rng.uniform(-.3, .3, J), soft_limits=np.array([stops[n] for n in joints]) * 0.9, golem=golem,
        target_limits=np.array([CFG["actions"]["joint_pos"]["joint_limits"][n] for n in act["joint_pos"]]),
        step_dt=0.01, gait_period=CFG["gait_period"], zero_cmd_eps=CFG["zero_cmd_eps"])


def random_state(rng, L, step, prev):
    J, B = len(L.joints), len(L.bodies)
    n = lambda scale, *shape: rng.normal(0, scale, (N, *shape))  # noqa: E731
    coin = lambda p, *shape: rng.random((N, *shape)) < p  # noqa: E731
    unit = lambda q: q / np.linalg.norm(q, axis=-1, keepdims=True)  # noqa: E731
    pos = n(0.3, B, 3) + [0, 0, 0.4]
    feet = L.b(["left_ankle_roll_link", "right_ankle_roll_link"])
    pos[:, feet, 2] = rng.uniform(0.03, 0.13, (N, 2))
    pos[:, feet, 1] = np.array([0.16, -0.16]) + n(0.05, 2)
    command = n(0.4, 3) * coin(0.6)[:, None]
    smooth = n(0.5, 27)
    target_limits = L.target_limits
    return R.State(
        q=n(0.8, J), dq=n(4.0, J), ddq=n(50.0, J), tau=n(40.0, J), q_target=n(0.8, J),
        root_pos=n(0.03, 3) + [0, 0, 0.98], root_quat=unit(n(0.1, 4) + [1, 0, 0, 0]), root_vel_w=n(0.3, 3),
        root_omega_w=n(0.3, 3), root_vel_b=n(0.3, 3), root_omega_b=n(0.3, 3), gravity_b=unit(n(0.1, 3) + [0, 0, -1]),
        body_pos=pos, body_quat=unit(n(0.15, B, 4) + [1, 0, 0, 0]), body_vel=n(0.3, B, 3), body_omega=n(0.5, B, 3),
        foot_force=(np.abs(n(500.0, 1, 2, 3)) * coin(0.6, 1, 2)[..., None]), pair_force=np.abs(n(1.0, len(L.pairs))) * coin(0.05, len(L.pairs)),
        ground=n(0.0), time=np.full(N, step * L.step_dt) + 0.01 * np.arange(N), command=command,
        lin_vel_std=0.25, ang_vel_std=0.4, pose_error=(np.abs(n(0.1)), np.abs(n(0.2)), coin(0.5)),
        heading_error=(n(0.1), coin(0.5)), pos_error=np.abs(n(0.02, 2)), rot_error=np.abs(n(0.1, 2)), arm_mode=coin(0.9),
        rest_goal=coin(0.1), needs_legs=coin(0.3), just_reached=coin(0.1), goal_age=rng.uniform(0, 8, N),
        world_fixed=np.zeros((N, 2), bool), action=n(5.0, 27), smooth_action=smooth,
        smooth_prev=np.zeros((N, 27)) if prev is None else prev.smooth_action, beyond_bounds=np.abs(n(0.1, 12)),
        legs_target=rng.uniform(target_limits[:, 0], target_limits[:, 1], (N, 12)), residual=n(0.5, 15),
        accel_scale=min(1.0, step / 60))


class FakeEnv:
    """What main's terms read of the env, filled from a State."""

    def __init__(self, L):
        self.L, self.num_envs, self.device, self.step_dt = L, N, "cpu", L.step_dt
        self.cfg = NS(gait_period=L.gait_period, zero_cmd_eps=L.zero_cmd_eps, agent_action_terms=CFG["agent_action_terms"])

    def fill(self, s, terminated):
        L = self.L
        ones = torch.ones(N, 1, dtype=torch.float64)
        data = NS(joint_pos=T(s.q), joint_vel=T(s.dq), joint_acc=T(s.ddq), applied_torque=T(s.tau),
                  joint_pos_target=T(s.q_target), default_joint_pos=ones * T(L.default_q),
                  default_joint_stiffness=ones * T(L.kp), default_joint_damping=ones * T(L.kd),
                  joint_effort_limits=ones * T(L.effort), soft_joint_pos_limits=T(L.soft_limits).expand(N, -1, -1),
                  root_pos_w=T(s.root_pos), root_quat_w=T(s.root_quat), root_lin_vel_w=T(s.root_vel_w),
                  root_ang_vel_w=T(s.root_omega_w), root_lin_vel_b=T(s.root_vel_b), root_ang_vel_b=T(s.root_omega_b),
                  projected_gravity_b=T(s.gravity_b), body_pos_w=T(s.body_pos), body_quat_w=T(s.body_quat),
                  body_lin_vel_w=T(s.body_vel), body_ang_vel_w=T(s.body_omega))
        robot = NS(data=data, joint_names=L.joints, num_joints=len(L.joints), actuators={},
                   find_joints=lambda names, preserve_order=False: (list(L.j(names)), names))
        forces = torch.zeros(N, s.foot_force.shape[1], len(L.bodies), 3, dtype=torch.float64)
        forces[:, :, L.b(["left_ankle_roll_link", "right_ankle_roll_link"])] = T(s.foot_force)
        p = CFG["rewards"]["legs"]["self_collision"]["params"]
        sensors, k = {"contact_forces": NS(data=NS(net_forces_w_history=forces), body_names=L.bodies)}, 0
        for i, name in enumerate(p["sensor_names"]):
            m = len(p["filter_link_names"]) - 1 - i
            f = torch.zeros(N, 1, 1, m, 3, dtype=torch.float64)
            f[:, 0, 0, :, 0] = T(s.pair_force)[:, k:k + m]
            sensors[name], k = NS(data=NS(force_matrix_w_history=f)), k + m
        if not hasattr(self, "scene"):
            self.scene = type("Scene", (dict,), {})(robot=robot)
            self.scene.sensors = sensors
        else:  # the terms keep the objects they found at construction: new data in the same ones
            self.scene["robot"].data = data
            for name, sensor in sensors.items():
                self.scene.sensors[name].data = sensor.data
        self._ground_map = NS(height=lambda xy: T(s.ground))
        self.episode_length_buf = T(s.time / L.step_dt)
        self.action_accel_scale = s.accel_scale
        wrists = list(L.b(R.WRISTS))
        arm = NS(errors=lambda: (T(s.pos_error), T(s.rot_error)), arm_mode=T(s.arm_mode), rest_goal=T(s.rest_goal),
                 needs_legs=T(s.needs_legs), just_reached=T(s.just_reached), goal_age=T(s.goal_age), body_ids=wrists,
                 world_fixed=T(s.world_fixed), cfg=NS(asset_name="robot", reach_pos_tol=0, reach_rot_tol=0))
        vel = NS(command=T(s.command), lin_vel_std=s.lin_vel_std, ang_vel_std=s.ang_vel_std,
                 pose_target_error=lambda: tuple(map(T, s.pose_error)), heading_hold_error=lambda: tuple(map(T, s.heading_error)))
        commands = {"base_velocity": vel, "arm_targets": arm}
        self.command_manager = NS(get_term=commands.get, get_command=lambda n: commands[n].command)
        limits = T(L.target_limits)
        old = getattr(self, "action_manager", None)
        legs = old.get_term("joint_pos") if old else NS(_joint_names=L.actions["joint_pos"], action_dim=12)
        legs.__dict__.update(_applied=T(s.legs_target), _lower=limits[:, 0], _upper=limits[:, 1], beyond_bounds=T(s.beyond_bounds))
        terms = {"joint_pos": legs, "arm_pos": NS(_residual=T(s.residual), action_dim=15)}
        self.action_manager = NS(get_term=terms.get, active_terms=list(L.actions), action_term_dim=[12, 15],
                                 action=T(s.smooth_action), prev_action=T(s.smooth_prev))
        self.actions = {"legs": T(s.action)[:, :12], "arms": T(s.action)[:, 12:]}
        self.termination_manager = NS(terminated=T(terminated))


def isaac_params(L, params):
    """The config's params as Isaac Lab resolves them: the entity cfgs with ids (sorted unless preserve_order)."""
    out = {}
    for k, v in params.items():
        if isinstance(v, dict) and "body_names" in v:
            v = dict(v)
            joint, body = (L.j(v["joint_names"]) if v.get("joint_names") else None,
                           L.b(v["body_names"]) if v.get("body_names") else None)
            order = (lambda x: x) if v.get("preserve_order") else sorted
            v["joint_ids"] = slice(None) if joint is None else [int(i) for i in order(joint)]
            v["body_ids"] = slice(None) if body is None else [int(i) for i in order(body)]
            v = NS(**v)
        out[k] = v
    return out


@pytest.mark.parametrize("body", ["legs", "arms"])
def test_terms_match_main(body):
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(0)
    L = layout(rng)
    env, port = FakeEnv(L), R.Rewards(CFG, body, L)
    memory, step_fn, theirs, prev = port.init(N), jax.jit(port), {}, None
    paid, worst = np.zeros(len(port.names)), np.zeros(len(port.names))
    for step in range(STEPS):
        s, terminated = random_state(rng, L, step, prev), rng.random(N) < 0.05
        env.fill(s, terminated)
        ours, memory = step_fn(s, memory, terminated)
        ours = np.asarray(ours)
        for i, name in enumerate(port.names):
            t = CFG["rewards"][body][name]
            params = isaac_params(L, t["params"])
            if name not in theirs:
                f = main_function(t["func"])
                theirs[name] = f(NS(params=params), env) if isinstance(f, type) else f
            want = (theirs[name](env, **params) * t["weight"]).numpy()
            worst[i] = max(worst[i], np.abs(ours[:, i] - want).max() / max(np.abs(want).max(), 1e-9))
            paid[i] += np.count_nonzero(want)
        prev, done = s, rng.random(N) < 0.02
        memory = port.reset(memory, done)
        for f in theirs.values():
            if hasattr(f, "reset"):
                f.reset(torch.as_tensor(np.flatnonzero(done)))
    report = {n: f"{w:.1e}" for n, w in zip(port.names, worst) if w > 1e-6}
    assert not report, f"relative differences from main: {report}"
    silent = [n for n, p in zip(port.names, paid) if p == 0]
    assert not silent, f"never nonzero, so not tested: {silent}"
    print(f"{body}: {len(port.names)} terms, worst relative difference {worst.max():.1e}")


def test_wrists_are_the_arm_commands():
    c = CFG["commands"]["arm_targets"]
    assert R.WRISTS == [v for k, v in c.items() if "body_name" in k and isinstance(v, str)] or R.WRISTS in c.values(), {
        k: v for k, v in c.items() if "body" in k}
