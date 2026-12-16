"""Collect world-model data: run the env with a policy, record each step with WMRecorder (wm/env_hooks.py) and write
it in the schema's on-disk format (wm/schema.py): <dir>/schema.json and <dir>/chunk_<i>.pt.

Used by scripts/wm/collect.py (which starts Isaac Sim); everything here runs after the app is up.
"""

from __future__ import annotations

import json
import math
import os
import time

import torch

from .env_hooks import WMRecorder

CHUNK_KEYS = ("s", "a", "xi", "exo", "r", "d", "o", "a_applied", "a_mean", "golem")


def apply_overrides(env_cfg, overrides: list[str] | None):
    """Hydra-style env overrides ("smoothness_on_mean_action=[]", "hip_roll_drive.enabled=false"; a leading "env."
    is dropped), values parsed as YAML, for the scripts that build the cfg without Hydra."""
    import yaml

    for item in overrides or []:
        key, value = item.split("=", 1)
        key = key[4:] if key.startswith("env.") else key
        node, *path = key.split(".")
        parent, attr = env_cfg, node
        for name in path:
            parent, attr = getattr(parent, attr), name
        setattr(parent, attr, yaml.safe_load(value))
        print(f"[WM] env override: {key} = {getattr(parent, attr)!r}")


def configure_cfg(env_cfg, *, num_envs: int, seed: int, noise_off: bool = False, training: bool = False,
                  cache_dir: str | None = None, device: str = "cuda:0"):
    """The task cfg as the world model collects it:
    - pushes and wrist-contact events off (the Paper task has no push term; events.wrist_contact is the only interval
      force), as wm_design.md drops them;
    - training False by default: no warm start, the arm goals on from the start, their ramp at 1 (the full task);
      training True gives the warm start's first phase (no goals, ramp 0);
    - noise_off: every noise off (obs corruption, the IMU's bias / noise / vibration and its quaternion bias, the
      encoder offsets), for the exactness tests and the noise-off dataset. The IMU's lag (a deterministic per-reset
      draw) and every other domain randomization stay;
    - the arm-goal pool cached in cache_dir (built once, ~1 min), no debug markers."""
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = device
    env_cfg.seed = seed
    env_cfg.training = training
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        env_cfg.log_dir = cache_dir
    if getattr(env_cfg.events, "wrist_contact", None) is not None:
        env_cfg.events.wrist_contact = None
    for name in ("push_robot", "push", "pushes"):
        if getattr(env_cfg.events, name, None) is not None:
            setattr(env_cfg.events, name, None)
    for term in ("base_velocity", "arm_targets"):
        cmd = getattr(env_cfg.commands, term, None)
        if cmd is not None:
            cmd.debug_vis = False
    # the nominal noise, before noise_off zeroes it: the schema's meta["obs_noise"] records it (wm/obs_noise.py)
    import copy

    env_cfg._wm_nominal_imu = copy.deepcopy(env_cfg.lowstate_imu)
    env_cfg._wm_nominal_encoder_offset_rad = copy.deepcopy(env_cfg.encoder_offset_rad)
    env_cfg._wm_nominal_corruption = {g: bool(getattr(getattr(env_cfg.observations, g), "enable_corruption", False))
                                      for g in ("legs", "arms", "critic") if hasattr(env_cfg.observations, g)}
    if noise_off:
        set_noise_off(env_cfg)
    env_cfg.sync_derived()
    return env_cfg


def hold_curriculum_state(env_cfg, path: str):
    """Restore a run's curriculum state (<run>/curriculum/state_<step>.pt: the velocity kernels' stages, the arm goal
    curriculum's level, whether the warm start had ended) the way a resumed run does: cfg.state_checkpoint_path, read in
    LocoManipMarlEnv.__init__ (_load_state), with training's warm start (training True: the arm goals' ramp, the
    torso hold and the warm-start goal subset follow goals_enabled). Held for the collection: the warm-start gate never
    passes (no deadline, an unreachable streak), so a state from before the gate stays in the warm start, and nothing
    is saved (no log_dir state saves)."""
    env_cfg.training = True
    env_cfg.state_checkpoint_path = path
    env_cfg.warm_start_sport_checks = 10 ** 9
    env_cfg.warm_start_deadline_steps = 0
    env_cfg.state_save_every = 10 ** 12


def curriculum_report(env, path: str) -> dict:
    """What the env runs with after hold_curriculum_state, against the file: printed and returned."""
    state = torch.load(path, map_location="cpu", weights_only=False)["env_state"]
    vel, arm = env.command_manager.get_term("base_velocity"), env.command_manager.get_term("arm_targets")
    masks = arm._warm_start_masks() if hasattr(arm, "_warm_start_masks") else None
    rows = [int(m.sum()) if m is not None else len(p) for m, p in zip(masks, arm._pool_poses)] if masks else None
    tol = arm._goal_torso_tol() if hasattr(arm, "_goal_torso_tol") else None
    held = [int((torch.abs(j[:, 0] - arm._default_arm_q[0]) <= tol).sum()) for j in arm._pool_joints] \
        if tol is not None else None
    out = {
        "file": path,
        "file_state": {"goal_widen_scale": ((state.get("arm_targets") or {}).get("goal_widen") or {}).get("scale"),
                       "lin_kernel_stage": int(state["base_velocity"]["lin_kernel_stage"]),
                       "ang_kernel_stage": int(state["base_velocity"]["ang_kernel_stage"]),
                       "arm_goals_enabled": bool(state["arm_goals_enabled"]),
                       "action_accel_started": bool(state.get("action_accel_started", False)),
                       "arm_level": int((state.get("arm_targets") or {}).get("curriculum_level", 1))},
        "env": {"lin_kernel_stage": vel.lin_kernel_stage, "ang_kernel_stage": vel.ang_kernel_stage,
                "arm_goals_enabled": arm.goals_enabled, "arm_level": arm.level, "goal_ramp": arm.goal_ramp,
                "torso_range_scale": arm.torso_range_scale, "action_accel_scale": env.action_accel_scale,
                "goal_select_scale": getattr(arm, "goal_select_scale", None),
                "goals_frozen": bool(getattr(arm.cfg, "warm_start_goals_frozen", False)),
                "goal_widen_enabled": bool(getattr(getattr(arm.cfg, "goal_widen", None), "enabled", False)),
                "goal_widen_scale": arm.widening.scale if getattr(arm, "widening", None) is not None else None,
                "hip_roll_rigid_prob": (env.hip_roll_rigid_prob if getattr(env, "_drive_ramped", False)
                                        else getattr(getattr(env.cfg, "hip_roll_drive", None), "rigid_prob", None)),
                "goal_pool_file": os.path.join(getattr(env.cfg, "log_dir", "") or "", arm.cfg.pool_file),
                "training": env.cfg.training, "goals_drawn": arm.goals_drawn,
                "pool_rows_per_arm": [len(p) for p in arm._pool_poses],
                "warm_start_cone_box_rows_per_arm": rows, "goal_torso_tol_rad": tol,
                "held_torso_rows_per_arm": held},
    }
    f, e = out["file_state"], out["env"]
    out["matches"] = (f["lin_kernel_stage"] == e["lin_kernel_stage"] and f["ang_kernel_stage"] == e["ang_kernel_stage"]
                      and f["arm_goals_enabled"] == e["arm_goals_enabled"] and f["arm_level"] == e["arm_level"]
                      and (f["goal_widen_scale"] is None or e["goal_widen_scale"] is None
                           or abs(f["goal_widen_scale"] - e["goal_widen_scale"]) < 1e-9))
    print("[WM] curriculum state:", json.dumps(out, indent=1, default=str), flush=True)
    return out


def make_env(task: str = "LocoManip-Marl-Paper-v0", overrides: list[str] | None = None, **kwargs):
    """gym.make(task) with configure_cfg(**kwargs) on the task's default cfg (no Hydra overrides); returns the
    unwrapped env, reset."""
    import gymnasium as gym

    import locomanipulation_game.tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    env_cfg = parse_env_cfg(task, device=kwargs.get("device", "cuda:0"), num_envs=kwargs["num_envs"])
    apply_overrides(env_cfg, overrides)
    configure_cfg(env_cfg, **kwargs)
    env = gym.make(task, cfg=env_cfg).unwrapped
    return env


def set_noise_off(env_cfg):
    """Every sensor noise of the task off (configure_cfg's noise_off)."""
    for group in ("legs", "arms"):
        g = getattr(env_cfg.observations, group, None)
        if g is not None:
            g.enable_corruption = False
    imu = env_cfg.lowstate_imu
    imu.quat_bias_deg = {k: (0.0, 0.0) for k in ("roll", "pitch", "yaw")}
    imu.quat_noise_deg = 0.0
    imu.gyro_bias_center = (0.0, 0.0, 0.0)
    imu.gyro_bias = (0.0, 0.0, 0.0)
    imu.gyro_noise = 0.0
    imu.vibration_per_target_rate = 0.0
    env_cfg.encoder_offset_rad = None


"""
Policies: policy(obs) -> actions dict; rnn_state() -> {"h_legs", "c_legs", "h_arms", "c_arms"} (N, H), the recurrent
state the last call acted from; on_done(done) after each step.
"""


class RandomPolicy:
    """Gaussian actions around zero, AR(1) in time, per env and agent: a std drawn log-uniform in [std_min, std_max]
    (per-env noise levels, wm_design's pitfall; calm_share of the envs from [std_min, calm_max] instead, so a share
    stays upright) and a correlation rho uniform in [rho, rho_max] (rho_max None: rho for all), redrawn at each reset.
    Its `means` (the conditional mean rho x the last action) go to the env as the policy's mean actions."""

    def __init__(self, env, std_min: float = 0.05, std_max: float = 0.5, rho: float = 0.0, hidden: int = 64,
                 generator: torch.Generator | None = None, rho_max: float | None = None, calm_share: float = 0.0,
                 calm_max: float = 0.1):
        self.env, self.hidden = env, hidden
        self.agents = list(env.cfg.possible_agents)
        self.dims = {a: int(env.cfg.action_spaces[a]) for a in self.agents}
        self.lo, self.hi = math.log(std_min), math.log(std_max)
        self.calm_hi, self.calm_share = math.log(max(calm_max, std_min)), calm_share
        self.rho_lo, self.rho_hi = rho, rho if rho_max is None else rho_max
        self.g = generator
        n, dev = env.num_envs, env.device
        self.std = {a: torch.zeros(n, 1, device=dev) for a in self.agents}
        self.rho = {a: torch.zeros(n, 1, device=dev) for a in self.agents}
        self.means = None
        self.prev = {a: torch.zeros(n, self.dims[a], device=dev) for a in self.agents}
        self._draw(torch.ones(n, dtype=torch.bool, device=dev))

    def _draw(self, mask):
        ids = mask.nonzero(as_tuple=True)[0]
        if len(ids) == 0:
            return
        dev = self.env.device
        calm = torch.rand(len(ids), 1, device=dev, generator=self.g) < self.calm_share
        for a in self.agents:
            u = torch.rand(len(ids), 1, device=dev, generator=self.g)
            hi = torch.where(calm, torch.full_like(u, self.calm_hi), torch.full_like(u, self.hi))
            self.std[a][ids] = torch.exp(self.lo + (hi - self.lo) * u)
            r = torch.rand(len(ids), 1, device=dev, generator=self.g)
            self.rho[a][ids] = self.rho_lo + (self.rho_hi - self.rho_lo) * r
            self.prev[a][ids] = 0.0

    def __call__(self, obs) -> dict[str, torch.Tensor]:
        out, self.means = {}, {}
        for a in self.agents:
            eps = torch.randn(self.env.num_envs, self.dims[a], device=self.env.device, generator=self.g)
            rho = self.rho[a]
            mean = rho * self.prev[a]
            x = mean + torch.sqrt(1.0 - rho ** 2) * eps
            self.prev[a] = x
            out[a] = x * self.std[a]
            self.means[a] = mean * self.std[a]  # the conditional mean: what a Gaussian policy's mean would be
        return out

    def rnn_state(self) -> dict[str, torch.Tensor]:
        n, dev = self.env.num_envs, self.env.device
        return {f"{k}_{a}": torch.zeros(n, self.hidden, device=dev) for a in self.agents for k in ("h", "c")}

    def on_done(self, done):
        self._draw(done)


class CheckpointPolicy:
    """A PPO checkpoint's two LSTM actors (recurrent.RecurrentMAPPO through MarlRunner, as play.py loads them), acting
    on their mean actions plus per-env Gaussian noise: det_share of the envs deterministic (XSoma's half), the others
    with a std drawn uniform in noise_range (action units) at each reset. deterministic=False and noise_range None:
    the policy's own samples. Steps the skrl-wrapped env's obs; rnn_state() is the LSTM state each actor used for the
    step (before act), first layer. The learner sends the means to the env itself (smoothness_on_mean_action)."""

    def __init__(self, runner, wrapped_env, deterministic: bool = False, det_share: float = 0.0,
                 noise_range: tuple[float, float] | None = None, generator: torch.Generator | None = None, env=None):
        self.runner, self.wrapped, self.deterministic = runner, wrapped_env, deterministic
        self.agent = runner.agent
        self.agents = list(wrapped_env.possible_agents)
        self.det_share, self.noise_range, self.g = det_share, noise_range, generator
        self._rnn_before = None
        env = env if env is not None else wrapped_env.unwrapped  # the Isaac Lab env
        self.n, self.device = env.num_envs, env.device
        self.std = torch.zeros(self.n, 1, device=self.device)
        if noise_range is not None:
            self.on_noise(torch.ones(self.n, dtype=torch.bool, device=self.device))

    def on_noise(self, mask):
        ids = mask.nonzero(as_tuple=True)[0]
        if self.noise_range is None or len(ids) == 0:
            return
        lo, hi = self.noise_range
        u = torch.rand(len(ids), 1, device=self.device, generator=self.g)
        det = torch.rand(len(ids), 1, device=self.device, generator=self.g) < self.det_share
        self.std[ids] = torch.where(det, torch.zeros_like(u), lo + (hi - lo) * u)

    def __call__(self, obs) -> dict[str, torch.Tensor]:
        self._rnn_before = {uid: [s.clone() for s in self.agent._rnn_states[uid]] for uid in self.agents}
        with torch.inference_mode():
            actions, outputs = self.agent.act(obs, self.wrapped.state(), timestep=0, timesteps=0)
        if self.deterministic or self.noise_range is not None:
            actions = {a: outputs[a].get("mean_actions", actions[a]) for a in self.agents}
        if self.noise_range is not None:
            actions = {a: v + self.std * torch.randn(v.shape, device=v.device, generator=self.g)
                       for a, v in actions.items()}
        return {a: v.clone() for a, v in actions.items()}

    def rnn_state(self) -> dict[str, torch.Tensor]:
        out = {}
        for uid in self.agents:
            h, c = self._rnn_before[uid][:2]
            out[f"h_{uid}"], out[f"c_{uid}"] = h[0].clone(), c[0].clone()
        return out

    def on_done(self, done):
        with torch.inference_mode():  # the LSTM states are inference tensors (act runs under inference_mode)
            self.agent.reset_rnn(done)
        self.on_noise(done)


"""
Writing.
"""


class ChunkWriter:
    """Buffers T steps on the GPU, writes each chunk to <out_dir>/chunk_<i>.pt as the schema's (T, N, D) tensors
    (CPU, float32; reset bool)."""

    def __init__(self, out_dir: str, chunk_steps: int, schema, extra: dict | None = None):
        self.out_dir, self.chunk_steps = out_dir, chunk_steps
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "schema.json"), "w") as f:
            f.write(schema.to_json())
        if extra:
            with open(os.path.join(out_dir, "collect.json"), "w") as f:
                json.dump(extra, f, indent=1)
        self.buf: dict[str, list] = {}
        self.index = 0
        self.bytes = 0

    def add(self, rec: dict[str, torch.Tensor]):
        for k, v in rec.items():
            self.buf.setdefault(k, []).append(v)
        if len(self.buf["s"]) >= self.chunk_steps:
            self.flush()

    def flush(self):
        if not self.buf or not self.buf.get("s"):
            return
        chunk = {k: torch.stack(v).cpu() for k, v in self.buf.items()}
        path = os.path.join(self.out_dir, f"chunk_{self.index:04d}.pt")
        torch.save(chunk, path)
        self.bytes += os.path.getsize(path)
        self.index += 1
        self.buf = {}


def collect(env, policy, recorder: WMRecorder, steps: int, writer: ChunkWriter | None, obs, log_every: int = 100,
            step_fn=None) -> dict:
    """Run `steps` env steps with `policy` and write each step's record. env is the unwrapped env (dict actions);
    obs: the observations after the env's reset. step_fn(actions) -> obs overrides the stepping (the skrl-wrapped env
    for a checkpoint policy). Returns timing."""
    t0 = time.time()
    resets = 0
    for t in range(steps):
        actions = policy(obs)
        rnn = policy.rnn_state()  # the recurrent state the actors acted from
        if getattr(policy, "means", None) is not None:  # the checkpoint's learner sends its own (RecurrentMAPPO.act)
            env.set_policy_mean_actions(policy.means)
        if step_fn is not None:
            obs = step_fn(actions)
        else:
            obs = env.step(actions)[0]
        rec = recorder.last
        done = rec["reset"]
        resets += int(done.sum())
        policy.on_done(done)
        if writer is not None:
            row = {k: rec[k] for k in CHUNK_KEYS}
            row["reset"] = done
            row["glob"] = rec["glob"]
            row["ramp"] = rec["ramp"]
            row.update(rnn)
            writer.add(row)
        if log_every and (t + 1) % log_every == 0:
            dt = time.time() - t0
            print(f"[WM] step {t + 1}/{steps}: {(t + 1) * env.num_envs / dt:.0f} env-steps/s, resets {resets}",
                  flush=True)
    if writer is not None:
        writer.flush()
    return {"seconds": time.time() - t0, "steps": steps, "num_envs": env.num_envs, "resets": resets}
