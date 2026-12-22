"""The velocity command beside main's ModalVelocityCommand over many steps: main draws, the port is given its draws."""
import jax
import jax.numpy as jp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
torch = pytest.importorskip("torch")

import isaac_stub  # noqa: E402
from test_rewards import CFG, NS, T  # noqa: E402

from locomanipulation_mjx import velocity  # noqa: E402

pytestmark = pytest.mark.skipif(not isaac_stub.available(), reason="needs an Isaac Lab checkout (ISAACLAB_PATH)")
N, STEPS = 200, 1500
SMALL = {"kernel_window_segments": 60, "sport_metric_samples": 900}  # so that both turn over within the test


def base_class(n=N):
    """Isaac Lab's CommandTerm and UniformVelocityCommand, as far as ModalVelocityCommand uses them (their code)."""
    class Base:
        def __init__(self, cfg, env):
            self.cfg, self._env, self.num_envs, self.device = cfg, env, env.num_envs, "cpu"
            self.robot = env.scene["robot"]
            self.time_left, self.vel_command_b = torch.zeros(n), torch.zeros(n, 3)
            self.is_standing_env = torch.zeros(n, dtype=torch.bool)

        def reset(self, env_ids):
            self._resample(env_ids)
            return {}

        def compute(self, dt):
            self._update_metrics()
            self.time_left -= dt
            ids = (self.time_left <= 0.0).nonzero().flatten()
            if len(ids):
                self._resample(ids)
            self._update_command()

        def _resample(self, ids):
            self.time_left[ids] = self.time_left[ids].uniform_(*self.cfg.resampling_time_range)
            self._resample_command(ids)

        def _resample_command(self, ids):
            r = torch.empty(len(ids))
            for k, axis in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z")):
                self.vel_command_b[ids, k] = r.uniform_(*self.cfg.ranges[axis])
            self.is_standing_env[ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

        def _update_metrics(self):
            pass

        def _update_command(self):
            self.vel_command_b[self.is_standing_env] = 0.0
    return Base


def make(cfg):
    torch.set_default_dtype(torch.float64)
    main = isaac_stub.load("mdp.commands").ModalVelocityCommand
    theirs_class = type("Modal", (base_class(),), {k: v for k, v in vars(main).items() if k not in ("__dict__", "__weakref__", "__init__")})
    # its zero-argument super() refers to main's class: give that class the working base for the test
    main.__bases__ = (base_class(),)
    env = NS(num_envs=N, device="cpu", step_dt=0.01, common_step_counter=0,
             cfg=NS(gait_period=CFG["gait_period"], zero_cmd_eps=CFG["zero_cmd_eps"]), termination_manager=NS(terminated=None))
    data = NS()
    env.scene = {"robot": NS(data=data, find_joints=lambda *a, **k: ([0, 1], None))}
    assert theirs_class
    return main(NS(**cfg["commands"]["base_velocity"]), env), env, data


def test_matches_main_step_by_step():
    cfg = {**CFG, "commands": {"base_velocity": {**CFG["commands"]["base_velocity"], **SMALL}}}
    theirs, env, data = make(cfg)
    port, rng = velocity.VelocityCommand(cfg, 0.01), np.random.default_rng(0)
    torch.manual_seed(0)
    s, step_fn, reset_fn = port.init(N), jax.jit(port.step), jax.jit(port.reset)
    pos, yaw, vel, stages, resampled = np.zeros((N, 2)), np.zeros(N), np.zeros((N, 3)), [], 0
    drawn = lambda: {"left": T(theirs.time_left).numpy(), "raw": T(theirs.vel_command_b).numpy(),  # noqa: E731
                     "stand": T(theirs.is_standing_env).numpy()}

    def fill():
        q = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)
        root = np.concatenate([pos, np.ones((N, 1))], 1)
        data.__dict__.update(root_pos_w=T(root), root_quat_w=T(q), root_lin_vel_b=T(np.c_[vel[:, :2], 0 * yaw]),
                             root_ang_vel_b=T(np.c_[0 * yaw, 0 * yaw, vel[:, 2]]), joint_pos=torch.zeros(N, 2))
        return root, q

    for step in range(STEPS):
        done = np.ones(N, bool) if step == 0 else rng.random(N) < 0.0008
        fell = done & (rng.random(N) < 0.5) & (step > 0)
        root, q = fill()
        if done.any():
            env.termination_manager.terminated = T(fell)
            theirs.reset(torch.as_tensor(np.flatnonzero(done)))
            draw = drawn()
            draw["raw"] = np.where(draw["stand"][:, None], 0.0, draw["raw"])
            s = reset_fn(s, done, fell, draw)
        # main compares time_left <= 0 with the same subtraction, so the port resamples the same envs
        env.common_step_counter = step
        before = theirs.time_left.clone()
        theirs.compute(0.01)
        resampled += int((theirs.time_left > before).sum())
        s = step_fn(s, root, q, vel, step, drawn())
        e = s["env"]
        for name, a, b in (("command", e["command"], theirs.command), ("raw", e["raw"], theirs.vel_command_b),
                           ("stand", e["stand"], theirs.mode == 1), ("target", e["target"], theirs.pose_target),
                           ("since", e["since"], theirs._since_cmd)):
            assert np.abs(np.asarray(a).astype(float) - b.double().numpy()).max() < 1e-9, (step, name)
        # the robot follows its command, better in some envs than others, so the kernels move both ways
        good = (np.arange(N) % 5 > 0) if step < 800 else np.zeros(N, bool)
        vel += 0.1 * (np.where(good[:, None], np.asarray(e["command"]), -5.0 * np.asarray(e["command"])) - vel) + rng.normal(0, 0.01, (N, 3))
        yaw += 0.01 * vel[:, 2]
        pos += 0.01 * np.stack([np.cos(yaw) * vel[:, 0] - np.sin(yaw) * vel[:, 1], np.sin(yaw) * vel[:, 0] + np.cos(yaw) * vel[:, 1]], 1)
        root, q = fill()
        for a, b in zip(port.pose_error(s, root, q) + port.heading_error(s, q), theirs.pose_target_error() + theirs.heading_hold_error()):
            assert np.abs(np.asarray(a).astype(float) - b.double().numpy()).max() < 1e-9, step
        stage = tuple(int(s["all"]["stage"][k]) for k in ("lin", "ang"))
        assert stage == (theirs.lin_kernel_stage, theirs.ang_kernel_stage), step
        assert float(port.std(s, "lin")) == pytest.approx(theirs.lin_vel_std)
        stages.append(stage)
        if step % 50 == 49:
            want, got = theirs.sport_metrics(100), port.metrics(s, 100)
            for k, v in got.items():
                assert float(v) == pytest.approx(want[k], abs=1e-9, nan_ok=True), (step, k)
    moves = np.diff(np.array(stages), axis=0)
    assert (moves.max(0) > 0).all() and (moves.min(0) < 0).all(), "each kernel narrowed and widened"
    assert resampled > 200, resampled
    assert int(s["all"]["ring"]["all"]["filled"]) == SMALL["sport_metric_samples"]  # the ring wrapped


def test_draws_have_mains_distribution():
    port, n = velocity.VelocityCommand(CFG, 0.01), 200000
    d = {k: np.asarray(v) for k, v in port.draw(jax.random.PRNGKey(0), n, jp.zeros(n, bool)).items()}
    c = CFG["commands"]["base_velocity"]
    walk = d["raw"][~d["stand"]]
    assert abs(d["stand"].mean() - c["rel_standing_envs"]) < 0.005 and (d["raw"][d["stand"]] == 0).all()
    assert d["left"].min() >= c["resampling_time_range"][0] and d["left"].max() <= c["resampling_time_range"][1]
    for axis, name in enumerate(("longitudinal", "lateral", "turn")):
        only = (np.delete(walk, axis, 1) == 0).all(1)
        assert abs(only.mean() - c[f"pure_{name}_prob"]) < 0.005
        x, (lo, hi) = walk[only, axis], c[f"pure_{name}_speed"]
        assert np.abs(x).min() >= lo and np.abs(x).max() <= hi and abs((x > 0).mean() - 0.5) < 0.01
        assert abs(np.abs(x).mean() - (lo + hi) / 2) < 0.01 * (hi - lo) + 0.003
    box = walk[(walk != 0).all(1)]
    want = np.array([c["ranges"][a] for a in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])
    assert np.allclose(box.min(0), want[:, 0], atol=0.01) and np.allclose(box.max(0), want[:, 1], atol=0.01)
