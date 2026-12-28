"""Train the two-agent task with skrl's MAPPO.

    python scripts/skrl/train.py --headless [--max_iterations 4167] [--name <run>] [--seed 42]
        [--checkpoint <run>/checkpoints/agent_<N>.pt] [env.<field>=... agent.<field>=...]

--checkpoint resumes the agents and the env's curriculum state saved beside them. Arguments after these are Hydra
overrides of the env and agent configs; they are saved to <run>/params/hydra_overrides.txt, one per line, and the
task's id to <run>/params/task.txt, for the evaluation and export scripts. An override of a field that the env cfg's
sync_derived writes would be lost without a word: the run is refused. When the run's last step is not a checkpoint step, a last checkpoint (and curriculum state) is
saved at the end.
"""

import argparse
import sys

from launch import start, task_config  # scripts/skrl/launch.py: no import of our package before the app

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="LocoManip-Marl-Paper-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--checkpoint", default=None, help="skrl checkpoint to resume from.")
parser.add_argument("--max_iterations", type=int, default=None, help="Policy updates (of agent.rollouts steps each).")
parser.add_argument("--name", default="mappo_torch", help="Run directory suffix: <FAMILY>-<YYYY-MM-DD>_<HHMM>_<name>.")
parser.add_argument("--family", default="PPO", choices=["PPO", "WM"],
                    help="The policy's family, the run directory's prefix (Max, 2026-12-19): PPO, or WM (world model).")
args_cli, hydra_args, simulation_app = start(parser)

import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

torch.set_float32_matmul_precision("high")
from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner, per_action_dims  # noqa: E402

from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.tasks.locomanip_marl.run_files import (  # noqa: E402
    cfg_value,
    env_override_keys,
    physics_rate_error,
    state_checkpoint_for,
    trained_colliders,
    trained_plant,
)


def bound_log_std(agent, bounds: dict):
    """Clamp each agent's log_std parameter into bounds[uid] ((low, high), floats or per-action tensors:
    MarlRunner.log_std_bounds), now and after every update. skrl clamps log_std only in the forward pass; a parameter
    pushed past the bound then gets no gradient and the std stays pinned."""
    print(f"[INFO] log_std bounds per agent: {bounds}")
    for uid, (low, high) in bounds.items():
        param = agent.policies[uid].log_std_parameter
        if torch.is_tensor(low):
            if low.numel() != param.numel():
                raise ValueError(f"{uid}: log_std bounds cover {low.numel()} actions, the policy has {param.numel()}")
            bounds[uid] = (low.to(param.device), high.to(param.device))

    def project(uid):
        low, high = bounds[uid]
        with torch.no_grad():
            agent.policies[uid].log_std_parameter.clamp_(low, high)

    for uid in agent.policies:
        project(uid)
    update = agent.update

    def update_and_project(*, timestep, timesteps, uid):
        update(timestep=timestep, timesteps=timesteps, uid=uid)
        project(uid)

    agent.update = update_and_project


def drop_value_preprocessors(agent, uids):
    """Train these agents' critics on raw returns. Before loading a checkpoint, so the module is neither saved nor
    restored."""
    for uid in uids:
        agent._value_preprocessor[uid] = agent._empty_preprocessor
        agent.checkpoint_modules[uid].pop("value_preprocessor", None)
        print(f"[INFO] {uid}: no value preprocessor, the critic learns raw returns")


def scale_policy_outputs(agent, scales: dict):
    """Scale each listed agent's fresh actor's last layer (env_cfg.policy_output_init_scale): weights times the scale,
    bias zeroed. A scale given per run of action dimensions ([[scale, count], ...]) scales each action's row, and
    zeroes the bias of the rows it scales (a scale of 1 leaves the row as skrl made it). Before loading a checkpoint,
    which replaces them."""
    for uid, scale in scales.items():
        last = agent.policies[uid].net[-1]
        with torch.no_grad():
            if isinstance(scale, (list, tuple)):
                rows = torch.tensor(per_action_dims(scale, last.out_features), device=last.weight.device)
                last.weight.mul_(rows.unsqueeze(1))
                last.bias[rows != 1.0] = 0.0
            else:
                last.weight.mul_(scale)
                last.bias.zero_()
        print(f"[INFO] {uid}: actor's last layer scaled by {scale} at initialisation, its bias zeroed")


def set_initial_std(agent, stds: dict):
    """Start each listed agent's fresh actor's action std at stds[uid] (env_cfg.policy_initial_std) instead of the
    yaml's initial_log_std. Before loading a checkpoint, which replaces it."""
    for uid, std in stds.items():
        param = agent.policies[uid].log_std_parameter
        with torch.no_grad():
            if isinstance(std, (list, tuple)):  # per run of action dimensions, [[std or None (the yaml's), count], ...]
                for i, value in enumerate(per_action_dims(std, param.numel())):
                    if value is not None:
                        param[i] = math.log(value)
            else:
                param.fill_(math.log(std))
        print(f"[INFO] {uid}: action std {std} at initialisation")


def restrict_entropy(agent, per_agent: dict):
    """Pay each listed agent's entropy bonus over only some of its action dimensions (the agent yaml's
    entropy_action_dims): per_agent[uid] is [[include, count], ...] per run of action dimensions in order (include 1
    or 0). skrl's GaussianMixin sums the entropy over all of them; the whole-body agent's bonus so covers the legs'
    dimensions alone, as the two-agent legs' (0.01) and arms' (0) bonuses did."""
    for uid, spec in per_agent.items():
        policy = agent.policies[uid]
        mask = torch.tensor([bool(v) for v in per_action_dims(spec, policy.log_std_parameter.numel())],
                            device=policy.device)

        def get_entropy(*, role: str = "", policy=policy, mask=mask) -> torch.Tensor:
            if policy._g_distribution is None:
                return torch.tensor(0.0, device=policy.device)
            return policy._g_distribution.entropy()[..., mask].sum(dim=-1).unsqueeze(-1)

        policy.get_entropy = get_entropy
        print(f"[INFO] {uid}: entropy bonus over {int(mask.sum())} of {len(mask)} action dimensions {spec}")


@task_config(args_cli.task, "skrl_mappo_cfg_entry_point", args_cli)
def main(env_cfg, agent_cfg: dict):
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    if args_cli.max_iterations:
        agent_cfg["trainer"]["timesteps"] = args_cli.max_iterations * agent_cfg["agent"]["rollouts"]
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    if args_cli.seed is not None:
        agent_cfg["seed"] = args_cli.seed
    env_cfg.seed = agent_cfg["seed"]

    log_root = os.path.abspath(os.path.join("logs", "skrl", agent_cfg["agent"]["experiment"]["directory"]))
    # <FAMILY>-<local start date>_<HHMM>_<name> (the policy naming rule, 2026-12-19; evals/common/runs.py parses it)
    run_name = f"{args_cli.family}-{datetime.now():%Y-%m-%d_%H%M}_{args_cli.name}"
    agent_cfg["agent"]["experiment"]["directory"] = log_root
    agent_cfg["agent"]["experiment"]["experiment_name"] = run_name
    log_dir = os.path.join(log_root, run_name)
    if os.path.exists(log_dir):  # the stamp has minutes only: never write into another run's folder
        raise SystemExit(f"[ERROR] {log_dir} exists (a run of this name started this minute); wait or rename")
    print(f"[INFO] Logging to {log_dir}")
    overridden = {key: cfg_value(env_cfg, key) for key in env_override_keys(hydra_args)}
    # the curriculum state saved at the checkpoints' steps: an evaluated checkpoint starts from its own step's
    env_cfg.state_save_every = agent_cfg["agent"]["experiment"]["checkpoint_interval"] or env_cfg.state_save_every
    env_cfg.sync_derived()  # after the overrides, so env.yaml records what the run uses
    lost = [key for key, value in overridden.items() if cfg_value(env_cfg, key) != value]
    if lost:
        print(f"[ERROR] These overrides are of fields that follow from others (the env cfg's sync_derived;"
              f" state_save_every from the agent's checkpoint_interval), which would replace them: {lost}."
              f" Set the fields they follow from instead.", flush=True)
        os._exit(2)  # (a SystemExit here left the process's exit code at 0: the app's shutdown)
    rate_error = physics_rate_error(env_cfg.sim.dt, env_cfg.decimation, hydra_args)
    if rate_error:
        print(f"[ERROR] {rate_error}.", flush=True)
        os._exit(2)
    print(f"[INFO] Physics {1.0 / env_cfg.sim.dt:g} Hz, policy {1.0 / (env_cfg.sim.dt * env_cfg.decimation):g} Hz")
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    with open(os.path.join(log_dir, "params", "hydra_overrides.txt"), "w") as f:
        f.writelines(f"{arg}\n" for arg in hydra_args)
    with open(os.path.join(log_dir, "params", "task.txt"), "w") as f:
        f.write(args_cli.task + "\n")
    env_cfg.log_dir = log_dir
    if args_cli.checkpoint:
        env_cfg.state_checkpoint_path = state_checkpoint_for(args_cli.checkpoint)
        source_run = os.path.dirname(os.path.dirname(os.path.abspath(args_cli.checkpoint)))
        if env_cfg.colliders != trained_colliders(source_run):
            print(f"[WARNING] colliders {env_cfg.colliders!r} here, but {source_run} trained with"
                  f" {trained_colliders(source_run)!r}: the contacts change at the resume (env.colliders=... sets it)")
        for key, value in trained_plant(source_run).items():
            if getattr(env_cfg, key) != value:
                print(f"[WARNING] {key} {getattr(env_cfg, key)} here, but {source_run} trained with {value}: it changes at the resume (env.{key}=... sets it)")

    env = SkrlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
    runner = MarlRunner(env, agent_cfg)
    drop_value_preprocessors(runner.agent, agent_cfg["no_value_preprocessor"])
    scale_policy_outputs(runner.agent, env_cfg.policy_output_init_scale)
    set_initial_std(runner.agent, env_cfg.policy_initial_std)
    if args_cli.checkpoint:
        print(f"[INFO] Loading model checkpoint from: {args_cli.checkpoint}")
        runner.agent.load(os.path.abspath(args_cli.checkpoint))
    bound_log_std(runner.agent, runner.log_std_bounds)
    restrict_entropy(runner.agent, agent_cfg.get("entropy_action_dims") or {})

    start_time = time.time()
    runner.run()
    print(f"Training time: {round(time.time() - start_time, 2)} seconds")
    timesteps, interval = agent_cfg["trainer"]["timesteps"], agent_cfg["agent"]["experiment"]["checkpoint_interval"]
    if interval > 0 and timesteps % interval:
        runner.agent.write_checkpoint(timestep=timesteps, timesteps=timesteps)
        env.unwrapped.save_state()
        print(f"[INFO] Saved the last checkpoint, agent_{timesteps}.pt")
    env.close()


if __name__ == "__main__":
    main()
    if simulation_app is not None:
        simulation_app.close()
