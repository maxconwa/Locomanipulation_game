"""What the Isaac scorecards share: one agent loaded from each of two checkpoints, the check that a checkpoint's agent
fits the env it is put in, the reward share's pin, and the curriculum state merged from two runs.

The other body's policy (a legs eval given --arms_checkpoint, an arms eval given --legs_checkpoint) runs in the main
run's own two-agent task (coupled_task: its params/task.txt, LocoManip-Marl-Paper-v0 for a run that trained one side
only): the legs and the arms side by side on a free pelvis. The env (its overrides, IMU model,
domain randomization) is the main policy's run's; the other checkpoint gives only its agent's weights and that
agent's curriculum entries. Before the weights load, each agent's observation terms in the env are compared with
the ones its run trained on (params/env.yaml): a different term list or width stops the eval with the difference.
Call after the app is up.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from locomanipulation_game.tasks.locomanip_marl.run_files import read_run_env

COUPLED_TASK = "LocoManip-Marl-Paper-v0"  # both agents on a free pelvis (a run that trained one side only)
PINNED_TASK = "LocoManip-ArmsOnly-v0"     # the pelvis pinned, the legs held
ONE_SIDED_TASKS = ("LocoManip-ArmsOnly-v0", "LocoManip-LegsOnly-v0")
# the curriculum entries (LocoManipMarlEnv.save_state) that belong to each agent
AGENT_STATE_KEYS = {"legs": ("base_velocity", "action_accel_started"), "arms": ("arm_goals_enabled", "arm_targets")}


def coupled_task(checkpoint: str | Path) -> str:
    """The task a coupled eval (both agents on a free pelvis) rebuilds for checkpoint's run: the one it trained on
    (<run>/params/task.txt, e.g. LocoManip-Marl-Skills-v0), or COUPLED_TASK for a run that trained one side only
    (or records none)."""
    f = Path(checkpoint).resolve().parents[1] / "params" / "task.txt"
    recorded = f.read_text().strip() if f.is_file() else None
    return recorded if recorded and recorded not in ONE_SIDED_TASKS else COUPLED_TASK


def read_env_yaml(run_dir: str | Path) -> dict:
    return read_run_env(str(run_dir)) or {}


def run_obs_terms(run_dir: str | Path, agent: str) -> list[str] | None:
    """The agent's observation terms, in order, as its run trained (None: the run did not record them)."""
    group = (read_env_yaml(run_dir).get("observations") or {}).get(agent)
    if not isinstance(group, dict):
        return None
    return [k for k, v in group.items() if isinstance(v, dict)]


def env_obs_terms(base, agent: str) -> list[str]:
    return list(base.observation_manager.active_terms[agent])


def check_agent_fits(base, agent: str, run_dir: str | Path, checkpoint: str | Path) -> None:
    """Stop (SystemExit) when the checkpoint's agent did not train on the env's observation terms for it, or its
    network's input width differs from the env's."""
    trained = run_obs_terms(run_dir, agent)
    here = env_obs_terms(base, agent)
    if trained is not None and trained != here:
        missing = [t for t in trained if t not in here]
        extra = [t for t in here if t not in trained]
        raise SystemExit(f"[evals] {agent} from {checkpoint}: its run trained on observation terms {trained}; this env"
                         f" has {here} (missing here: {missing}, new here: {extra})")
    width = base.observation_manager.group_obs_dim[agent][0]
    policy = torch.load(str(checkpoint), map_location="cpu", weights_only=False).get(agent, {}).get("policy", {})
    w_in = next((v.shape[1] for k, v in policy.items() if k.endswith("weight_ih_l0")), None)
    if w_in is not None and w_in != width:
        raise SystemExit(f"[evals] {agent} from {checkpoint}: its network reads {w_in} observation values, this env"
                         f" gives {width} ({here})")


def _imu(d: dict) -> dict:
    imu = d.get("lowstate_imu") or {}
    return {"orientation": imu.get("orientation") or "raw", "quat_bias_deg": imu.get("quat_bias_deg")}


SHARED_SETTINGS = {
    "torso IMU model (lowstate_imu)": _imu,
    "gyro low-pass (gyro_lowpass_hz)": lambda d: d.get("gyro_lowpass_hz"),
    "physics step (sim.dt)": lambda d: (d.get("sim") or {}).get("dt"),
    "decimation": lambda d: d.get("decimation"),
    "gait period": lambda d: d.get("gait_period"),
    "action delay (action_delay_range)": lambda d: d.get("action_delay_range"),
}


def check_runs_compatible(main_run: str | Path, other_run: str | Path) -> None:
    """Stop (SystemExit) when the two runs trained on different settings both agents depend on (the env is the main
    run's, so the other agent would see what it never trained on): the IMU model, rates, gait period, delay."""
    if Path(main_run).resolve() == Path(other_run).resolve():
        return
    a, b = read_env_yaml(main_run), read_env_yaml(other_run)
    diff = [f"{name}: {get(a)!r} vs {get(b)!r}" for name, get in SHARED_SETTINGS.items() if get(a) != get(b)]
    if diff:
        raise SystemExit(f"[evals] {Path(main_run).name} and {Path(other_run).name} trained on different settings"
                         f" the env would impose on both agents:\n  " + "\n  ".join(diff)
                         + "\nPick an other-body policy trained on the same ones.")


def load_agent(runner, checkpoint: str | Path, uid: str) -> None:
    """Load one agent (its policy and observation scaler; the critic too when its state size fits) from a
    checkpoint into a MarlRunner's agent; the other agent is left as it is."""
    agent = runner.agent
    modules = torch.load(str(checkpoint), map_location=agent.device, weights_only=False)
    if uid not in modules:
        raise SystemExit(f"[evals] {checkpoint} has no {uid!r} agent (it has {list(modules)})")
    data = dict(modules[uid])
    saved = data.get("state_preprocessor") or {}
    if "running_mean" in saved and saved["running_mean"].shape[0] != agent.state_spaces[uid].shape[0]:
        for name in ("value", "state_preprocessor", "optimizer"):
            data.pop(name, None)
    for name, state in data.items():
        module = agent.checkpoint_modules[uid].get(name)
        if module is not None:
            module.load_state_dict(state)
            if hasattr(module, "eval"):
                module.eval()


def pin_reward_share(env_cfg, value: dict | None) -> None:
    """Pin the reward-share lambdas (commands.reward_share) at value ({agent: lambda},
    evals.common.conditions.reward_share); None: leave the task's own (drawn per episode in the two-agent task, 0 in
    the one-agent tasks)."""
    if value is None:
        return
    share = env_cfg.commands.reward_share
    for agent in share.agents:
        setattr(share, f"lambda_{agent}_range", (float(value[agent]), float(value[agent])))
    print("[INFO] reward share pinned: " + ", ".join(f"lambda_{a} {value[a]:g}" for a in share.agents))


def reward_share_condition(value: dict | None) -> dict:
    """The conditions entry for a pinned reward share: none when unpinned; one number when both lambdas are equal,
    else {agent: lambda}."""
    if value is None:
        return {}
    if value["legs"] == value["arms"]:
        return {"reward_share": float(value["legs"])}
    return {"reward_share": {k: float(v) for k, v in value.items()}}


def merged_state(main_state: str | None, other_state: str | None, other_agent: str, out_dir: str | Path) -> str | None:
    """A curriculum state file: the main run's, with the other agent's entries from the other run's (the legs'
    velocity kernels, the arms' goal-curriculum level)."""
    if other_state is None:
        return main_state
    main = torch.load(main_state, map_location="cpu", weights_only=False)["env_state"] if main_state else {}
    other = torch.load(other_state, map_location="cpu", weights_only=False)["env_state"]
    merged = dict(main)
    for key in AGENT_STATE_KEYS[other_agent]:
        if key in other:
            merged[key] = other[key]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(str(out_dir), "curriculum_state_merged.pt")
    torch.save({"env_state": merged}, path)
    print(f"[INFO] curriculum state: {main_state} with the {other_agent} entries of {other_state}: {merged}")
    return path


def give_goals(arm, pose, start, drop_of):
    """arm._draw_arm_goals with these goals in place of the pool draw; its placing and its solve as they are. Per env
    (read at each draw, so they may be changed in place): pose (n, 2, 7) in the stance frame, start (n, 15) the solve's
    start, drop_of (n,) the pelvis drop (m) the goal needs."""
    from locomanipulation_game.lab.view import data as lab_data
    from locomanipulation_game.tasks.locomanip_marl.mdp.commands import _apply, _relative, yaw_quat
    dev = arm.device

    def draw(arm_ids, rest=None):
        cfg, data = arm.cfg, lab_data(arm.robot)
        goal, drop, start_q = pose[arm_ids], drop_of[arm_ids], start[arm_ids].to(arm.seed_q.dtype)
        root_pos, root_quat = data.root_pos_w[arm_ids], data.root_quat_w[arm_ids]
        world = _apply(arm._stance_frame(arm_ids), yaw_quat(root_quat), goal)
        believed = _relative(root_pos, root_quat, world)
        if cfg.draw_from_last:
            starts = torch.stack([start_q, arm.seed_q[arm_ids], arm._default_arm_q.expand_as(start_q)]).to(arm._kin.dtype)
            seed, _ = arm._kin.solve_best(believed.to(arm._kin.dtype), starts, *arm._step_bounds(), iters=cfg.draw_solve_iters,
                                          damping=cfg.solve_damping, rot_weight=cfg.solve_rot_weight)
            seed = seed.to(arm.seed_q.dtype)
        else:
            seed = arm._solve(believed, start_q, cfg.draw_solve_iters)
        return {"believed_b": believed, "goal_v": goal.clone(), "rest_goal": torch.zeros(len(arm_ids), dtype=torch.bool, device=dev),
                "needs_legs": drop > 1e-6, "z_offset": -drop, "seed_q": seed}
    arm._draw_arm_goals = draw


def new_goals(base, arm, ids):
    """Draw envs ids' arm goals now (give_goals) and return the observations with them: one update of their joint solution,
    as evals.mujoco.sim.set_arm_goal does. base._get_observations would also advance every env's command filter, IMU and
    arm solve by a step."""
    kept = {k: getattr(arm, k).clone() for k in ("believed_b", "seed_q", "seed_error")}
    arm.cfg.arm_goal_prob = 1.0
    arm._resample(ids)
    arm.cfg.arm_goal_prob = 0.0
    arm._update_command()
    others = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    others[ids] = False
    for k, v in kept.items():
        getattr(arm, k)[others] = v[others]
    for group in base._obs_buf:
        base._obs_buf[group] = base.observation_manager.compute_group(group)
    return {agent: base._obs_buf[agent] for agent in base.cfg.possible_agents}


def settings_asked(base, overrides: list[str]) -> dict:
    """For a report's head: the overrides of the command line, and the gain the arms' learned correction runs at (1: as
    trained; 0: off, the base controller alone, as GOLEM runs its policy)."""
    terms = base.action_manager.active_terms
    gain = base.action_manager.get_term("arm_pos").cfg.residual_gain if "arm_pos" in terms else None
    return {"overrides": list(overrides), "arms_correction": gain}


def arms_start(base) -> float | None:
    """For a report's head: rad/s^2 with which the arms' trajectory started (trajectory_gentle_acc, GOLEM's rule); None: no arms.
    Reports without it are from before 2027-01-01, when it started with up to 10: don't compare them with these."""
    terms = base.action_manager.active_terms
    return getattr(base.action_manager.get_term("arm_pos").cfg, "trajectory_gentle_acc", None) if "arm_pos" in terms else None


def configure_eval_env(
    env_cfg,
    *,
    golem_margin: float = 0.95,
    with_dr: bool = False,
    pool_size: int | None = None,
) -> None:
    """Apply standard PhysX evaluation overrides: GOLEM e-stop margin, optional nominal hardware, and fast pool size."""
    if hasattr(env_cfg, "golem_estop") and env_cfg.golem_estop is not None:
        env_cfg.golem_estop.velocity_margin = float(golem_margin)
        env_cfg.golem_estop.torque_margin = float(golem_margin)
    if not with_dr and hasattr(env_cfg, "events"):
        for term in ("hand_payload", "wrist_contact", "arm_link_mass", "actuator_scales", "add_torso_mass"):
            if hasattr(env_cfg.events, term):
                setattr(env_cfg.events, term, None)
    if hasattr(env_cfg, "controller_stall_per_min"):
        env_cfg.controller_stall_per_min = 0.0
    if getattr(env_cfg, "pelvis_pushes", False):  # the tests push themselves
        env_cfg.pelvis_pushes, env_cfg.events.pelvis_push, env_cfg.curriculum.push_force = False, None, None
    velocity = getattr(getattr(env_cfg, "commands", None), "base_velocity", None)
    for share in ("stop_after_walk_prob", "short_move_prob"):  # the tests draw walks and stands themselves
        if hasattr(velocity, share):
            setattr(velocity, share, 0.0)
    if pool_size is not None and hasattr(getattr(env_cfg, "commands", None), "arm_targets"):
        env_cfg.commands.arm_targets.pool_size = int(pool_size)


def refresh_obs(base) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Recompute agent observations and critic state after manually mutating commands."""
    for group in base._obs_buf:
        base._obs_buf[group] = base.observation_manager.compute_group(group)
    obs = {agent: base._obs_buf[agent] for agent in base.cfg.possible_agents}
    return obs, base.state()


def resample_arm_goals_collision_free(
    base,
    ids: torch.Tensor,
    *,
    max_tries: int = 32,
    path_step: float = 0.05,
) -> int:
    """Resample arm goals for `ids`, rejecting any draw whose straight-line joint path self-collides.

    Matches real-robot operation where `golem_ompl` / `arm_guard` prevent straight-line transitions through the body.
    Restores the pre-resample command state before each retry so `segment_prob` and `draw_from_last` never drift off
    a rejected colliding draw. Returns the number of envs still colliding after `max_tries` retries (normally 0).
    """
    from locomanipulation_game.lab.view import data as lab_data

    arm = base.command_manager.get_term("arm_targets")
    arm_action = base.action_manager.get_term("arm_pos")
    kin = arm._kin
    dt = kin.dtype
    cols = (
        arm_action._upper_cols
        if arm_action._torso_col is not None
        else [c for cs in arm_action._arm_cols for c in cs]
    )
    q_ik_all = arm_action._ik_q[:, cols].to(dt).clone()
    jids = [arm_action._joint_ids[c] for c in cols]
    q_phys_all = lab_data(base.scene["robot"]).joint_pos[:, jids].to(dt).clone()
    ik_lo = arm_action._ik_lower[:, cols].to(dt)
    ik_hi = arm_action._ik_upper[:, cols].to(dt)

    # Snapshot command fields read by `_resample_command` (segment moves & draw_from_last IK seeds)
    snap_names = ("goal_v", "seed_q", "believed_b", "arm_mode", "rest_goal", "segment_ok", "held", "needs_legs", "z_offset")
    snap = {name: getattr(arm, name).clone() for name in snap_names if hasattr(arm, name)}

    def _fmt(q_flat: torch.Tensor) -> torch.Tensor:
        return q_flat if arm_action._torso_col is not None else q_flat.view(-1, 2, 7)

    pending = ids
    for attempt in range(max_tries):
        if len(pending) == 0:
            return 0
        if attempt > 0:
            for name, buf in snap.items():
                getattr(arm, name)[pending] = buf[pending]
        arm._resample(pending)
        raw_to = arm.seed_q[pending].to(dt)
        if raw_to.ndim == 3:
            raw_to = raw_to.reshape(len(pending), -1)
        q_to = torch.maximum(torch.minimum(raw_to, ik_hi[pending]), ik_lo[pending])
        q_to_k = _fmt(q_to)
        bad = (
            kin.collides(q_to_k)
            | kin.path_collides(_fmt(q_ik_all[pending]), q_to_k, step=path_step)
            | kin.path_collides(_fmt(q_phys_all[pending]), q_to_k, step=path_step)
        )
        if hasattr(arm, "rest_goal"):
            bad = bad & ~arm.rest_goal[pending]
        pending = pending[bad]
    return int(len(pending))
