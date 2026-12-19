"""Stage-1b Online DAgger Distillation: True SuperMimic Tracker -> Deployed Clock-Free Student.

Distills a frozen reference-conditioned Stage-1a teacher (`LocoManip-Marl-Tracker-v0`,
141-D `legs` / 149-D `arms` LSTM actors) into an exact deployed-interface clock-free student
(94-D `legs` / 119-D `arms` LSTM actors with randomized `gait_phase` slots + L2 zeroing on the
4 gait-clock input columns) via online DAgger + truncated BPTT.

Outputs standard `skrl`-compatible checkpoints + `params/{env.yaml, agent.yaml, task.txt}`
so `scripts/skrl/export_marl.py`, `evals.mujoco.*`, `evals/deploy/parity.py`, and
`scripts/skrl/train.py --task LocoManip-Marl-Minimal-v0 --pretrained <ckpt>` all work directly.
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--teacher", required=True, help="Frozen Stage-1a Tracker checkpoint (agent_<N>.pt).")
parser.add_argument("--motion_file", default="logs/motion_cache/lafan1_amass_100hz.pt")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--updates", type=int, default=200, help="DAgger updates (each collects rollout_len steps).")
parser.add_argument("--rollout_len", type=int, default=48, help="Truncated BPTT sequence length (matches skrl).")
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--mini_batches", type=int, default=4)
parser.add_argument("--lr", type=float, default=1.0e-3)
parser.add_argument("--min_lr", type=float, default=1.0e-4)
parser.add_argument("--beta_start", type=float, default=0.5, help="Initial fraction of teacher-driven envs.")
parser.add_argument("--beta_end", type=float, default=0.0, help="Final fraction of teacher-driven envs.")
parser.add_argument("--beta_decay_frac", type=float, default=0.4, help="Fraction of updates over which beta anneals.")
parser.add_argument("--episode_length_s", type=float, default=4.0, help="Episode length for phase-aligned DAgger.")
parser.add_argument("--desync_rad", type=float, default=0.65, help="Reset student env if leg RMS error > desync_rad.")
parser.add_argument("--xy_dev", type=float, default=0.45, help="Reset env if root XY drifts past xy_dev (m).")
parser.add_argument("--clock_l2", type=float, default=1.0e-2, help="L2 penalty on the 4 gait_phase input columns.")
parser.add_argument("--goal_pool", default="", help="Optional arm_goal_pool.pt to link into the run dir for lmg_deploy export.")
parser.add_argument("--save_interval", type=int, default=50)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--name", default="Stage1bDistill_clockfree")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from skrl.resources.preprocessors.torch import RunningStandardScaler  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.tasks.locomanip_marl import mdp  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.minimal_env_cfg import MinimalEnvCfg  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.pretrain_env_cfg import TrackerEnvCfg  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.recurrent import LSTMGaussianPolicy  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
AGENT_YAML = REPO / "source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/agents/skrl_mappo_cfg.yaml"
GAIT_CLOCK_SLICE = slice(77, 81)  # indices of gait_phase (2) + gait_phase_cos (2) in 94-D legs obs


def _make_policy(obs_dim: int, act_dim: int, num_envs: int, seq_len: int, policy_cfg: dict, device: torch.device) -> LSTMGaussianPolicy:
    rnn_cfg = policy_cfg["rnn"]
    net_cfg = policy_cfg["network"][0]
    obs_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
    act_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(act_dim,), dtype=np.float32)
    return LSTMGaussianPolicy(
        observation_space=obs_space,
        state_space=obs_space,
        action_space=act_space,
        device=device,
        num_envs=num_envs,
        sequence_length=seq_len,
        hidden_size=int(rnn_cfg["hidden_size"]),
        num_layers=int(rnn_cfg["num_layers"]),
        skip_observations=bool(rnn_cfg.get("skip_observations", True)),
        cell_cap=float(rnn_cfg.get("cell_cap", 1.0)),
        layers=list(net_cfg["layers"]),
        activation=str(net_cfg["activations"]),
        clip_actions=bool(policy_cfg.get("clip_actions", False)),
        clip_log_std=bool(policy_cfg.get("clip_log_std", True)),
        min_log_std=float(policy_cfg.get("min_log_std", -3.0)),
        max_log_std=float(policy_cfg.get("max_log_std", 0.0)),
        initial_log_std=float(policy_cfg.get("initial_log_std", 0.0)),
    )


def _forward_sequence(
    pol: LSTMGaussianPolicy,
    obs_ntd: torch.Tensor,
    done_nt: torch.Tensor,
    h0: torch.Tensor,
    c0: torch.Tensor,
) -> torch.Tensor:
    """Differentiable truncated-BPTT forward matching `LSTMGaussianPolicy.compute` bit-for-bit."""
    B, T, _ = obs_ntd.shape
    keep = (~done_nt).float()
    h, c = h0, c0
    outs = []
    for t in range(T):
        out, (h, c) = pol.lstm(obs_ntd[:, t : t + 1], (h, c))
        if pol.cell_cap > 0.0:
            c = pol.cell_cap * torch.tanh(c / pol.cell_cap)
        outs.append(out)
        mask = keep[:, t].view(1, B, 1)
        h, c = h * mask, c * mask
    feat = torch.cat(outs, dim=1)  # (B, T, hidden)
    if pol.skip_observations:
        feat = torch.cat([feat, obs_ntd], dim=-1)
    return pol.net(feat)


def _save_checkpoint(
    path: Path,
    student_pol: dict[str, LSTMGaussianPolicy],
    student_pre: dict[str, RunningStandardScaler],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        uid: {
            "policy": student_pol[uid].state_dict(),
            "observation_preprocessor": student_pre[uid].state_dict(),
        }
        for uid in ("legs", "arms")
    }
    torch.save(ckpt, str(path))


def main() -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    agent_cfg = yaml.safe_load(AGENT_YAML.read_text())
    policy_cfg = agent_cfg["models"]["policy"]

    # Build DAgger environment (TrackerEnvCfg with canonical stand->walk lead foot + desync reset)
    env_cfg = TrackerEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env_cfg.seed = args.seed
    env_cfg.episode_length_s = float(args.episode_length_s)
    env_cfg.commands.motion_ref.motion_file = args.motion_file
    env_cfg.commands.motion_ref.canonical_start_foot = True
    env_cfg.commands.motion_ref.start_zero_prob = 0.20
    env_cfg.commands.motion_ref.discrete_hold_prob = 0.50
    env_cfg.terminations.ref_xy_dev.params["max_dev"] = float(args.xy_dev)
    env_cfg.terminations.ref_leg_desync = DoneTerm(
        func=mdp.ref_leg_phase_desync,
        params={"command_name": "motion_ref", "max_rms": float(args.desync_rad)},
    )
    env_cfg.sync_derived()

    # Create log directory matching train.py & export_marl.py conventions
    log_root = Path("logs/skrl/locomanip_marl").resolve()
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{args.name}"
    log_dir = log_root / run_name
    (log_dir / "params").mkdir(parents=True, exist_ok=True)
    (log_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Logging DAgger distillation to {log_dir}", flush=True)

    # Write MinimalEnvCfg to params/env.yaml so export_marl.py & MuJoCo evals see exact deployed Paper/Minimal settings
    deploy_env_cfg = MinimalEnvCfg()
    deploy_env_cfg.seed = args.seed
    deploy_env_cfg.sync_derived()
    dump_yaml(str(log_dir / "params" / "env.yaml"), deploy_env_cfg)
    dump_yaml(str(log_dir / "params" / "agent.yaml"), agent_cfg)
    (log_dir / "params" / "task.txt").write_text("LocoManip-Marl-Minimal-v0\n")
    (log_dir / "params" / "distill_args.yaml").write_text(yaml.safe_dump(vars(args), sort_keys=False))
    # Link arm_goal_pool.pt if supplied or found from an existing SysID run so export_marl.py writes arm_goal_pool.npz
    pool_src = Path(args.goal_pool) if args.goal_pool else None
    if pool_src is None or not pool_src.is_file():
        candidates = sorted((REPO / "logs/skrl/locomanip_marl").glob("*/arm_goal_pool.pt"), reverse=True)
        pool_src = candidates[0] if candidates else None
    if pool_src is not None and pool_src.is_file():
        import shutil
        shutil.copy2(pool_src, log_dir / "arm_goal_pool.pt")
        print(f"[INFO] Copied arm_goal_pool.pt from {pool_src}", flush=True)

    env = gym.make("LocoManip-Marl-Tracker-v0", cfg=env_cfg).unwrapped
    device = torch.device(env.device)
    clip_actions = float(env_cfg.clip_actions)
    N = env.num_envs
    T = int(args.rollout_len)

    # Load frozen Stage-1a teacher
    teacher_path = os.path.abspath(args.teacher)
    print(f"[INFO] Loading frozen Stage-1a teacher from {teacher_path}", flush=True)
    t_ckpt = torch.load(teacher_path, map_location=device, weights_only=False)
    teacher_pol: dict[str, LSTMGaussianPolicy] = {}
    teacher_pre: dict[str, RunningStandardScaler] = {}
    student_pol: dict[str, LSTMGaussianPolicy] = {}
    student_pre: dict[str, RunningStandardScaler] = {}
    optimizers: dict[str, torch.optim.Optimizer] = {}
    schedulers: dict[str, torch.optim.lr_scheduler.CosineAnnealingLR] = {}

    obs_dims_t = {u: int(env.observation_manager.group_obs_dim[u][0]) for u in ("legs", "arms")}
    obs_dims_s = {u: int(env.observation_manager.group_obs_dim[f"student_{u}"][0]) for u in ("legs", "arms")}
    act_dims = {u: int(env.action_spaces[u].shape[0]) for u in ("legs", "arms")}
    print(f"[INFO] Teacher obs dims: {obs_dims_t} | Student obs dims: {obs_dims_s} | Act dims: {act_dims}", flush=True)
    assert obs_dims_s == {"legs": 94, "arms": 119}, f"Expected deployed 94/119 student dims, got {obs_dims_s}"

    init_log_std = {"legs": -1.5, "arms": math.log(0.10)}
    for uid in ("legs", "arms"):
        t_dim = int(t_ckpt[uid]["observation_preprocessor"]["running_mean"].shape[0])
        if t_dim != obs_dims_t[uid]:
            raise ValueError(f"Teacher {uid} obs dim {t_dim} != env teacher dim {obs_dims_t[uid]}")
        tp = _make_policy(obs_dims_t[uid], act_dims[uid], N, T, policy_cfg, device)
        tp.load_state_dict(t_ckpt[uid]["policy"])
        tp.eval()
        for p in tp.parameters():
            p.requires_grad_(False)
        tpre = RunningStandardScaler(size=obs_dims_t[uid], device=device)
        tpre.load_state_dict(t_ckpt[uid]["observation_preprocessor"])
        tpre.eval()
        teacher_pol[uid] = tp
        teacher_pre[uid] = tpre

        sp = _make_policy(obs_dims_s[uid], act_dims[uid], N, T, policy_cfg, device)
        with torch.no_grad():
            sp.log_std_parameter.fill_(init_log_std[uid])
        spre = RunningStandardScaler(size=obs_dims_s[uid], device=device)
        student_pol[uid] = sp
        student_pre[uid] = spre
        opt = torch.optim.AdamW(sp.parameters(), lr=args.lr, weight_decay=1.0e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.updates), eta_min=args.min_lr)
        optimizers[uid] = opt
        schedulers[uid] = sched

    # Initialize env & RNN states
    t_obs, _ = env.reset()
    hidden = int(policy_cfg["rnn"]["hidden_size"])
    num_layers = int(policy_cfg["rnn"]["num_layers"])
    h_t = {u: torch.zeros((num_layers, N, hidden), device=device) for u in ("legs", "arms")}
    c_t = {u: torch.zeros((num_layers, N, hidden), device=device) for u in ("legs", "arms")}
    h_s = {u: torch.zeros((num_layers, N, hidden), device=device) for u in ("legs", "arms")}
    c_s = {u: torch.zeros((num_layers, N, hidden), device=device) for u in ("legs", "arms")}

    # Pre-allocate rollout buffers
    buf_s_obs = {u: torch.empty((T, N, obs_dims_s[u]), device=device) for u in ("legs", "arms")}
    buf_a_t = {u: torch.empty((T, N, act_dims[u]), device=device) for u in ("legs", "arms")}
    buf_done = torch.empty((T, N), dtype=torch.bool, device=device)

    writer = SummaryWriter(log_dir=str(log_dir))
    scaler_freeze_update = max(1, int(0.5 * args.updates))
    beta_decay_updates = max(1, int(args.beta_decay_frac * args.updates))
    t0 = time.time()

    for update in range(1, args.updates + 1):
        u_t0 = time.time()
        frac = min(1.0, float(update - 1) / float(beta_decay_updates))
        beta = args.beta_start + (args.beta_end - args.beta_start) * frac
        use_teacher = torch.rand(N, device=device) < beta
        update_scaler = update <= scaler_freeze_update

        # Snapshot initial student RNN states for BPTT
        h_s0 = {u: h_s[u].clone() for u in ("legs", "arms")}
        c_s0 = {u: c_s[u].clone() for u in ("legs", "arms")}

        falls_sum = 0.0
        desync_sum = 0.0
        timeout_sum = 0.0
        a_diff_sum = {"legs": 0.0, "arms": 0.0}

        for u in ("legs", "arms"):
            student_pol[u].eval()

        with torch.no_grad():
            for t in range(T):
                s_obs = {
                    "legs": env.observation_manager.compute_group("student_legs"),
                    "arms": env.observation_manager.compute_group("student_arms"),
                }
                actions_exec = {}
                for u in ("legs", "arms"):
                    buf_s_obs[u][t] = s_obs[u]
                    tz = teacher_pre[u](t_obs[u], train=False)
                    a_t, out_t = teacher_pol[u].compute({"observations": tz, "rnn": [h_t[u], c_t[u]]})
                    h_t[u], c_t[u] = out_t["rnn"]
                    a_t = torch.clamp(a_t, -clip_actions, clip_actions)
                    buf_a_t[u][t] = a_t

                    sz = student_pre[u](s_obs[u], train=update_scaler)
                    a_s, out_s = student_pol[u].compute({"observations": sz, "rnn": [h_s[u], c_s[u]]})
                    h_s[u], c_s[u] = out_s["rnn"]
                    a_s = torch.clamp(a_s, -clip_actions, clip_actions)
                    a_diff_sum[u] += float((a_s - a_t).abs().mean().item())

                    actions_exec[u] = torch.where(use_teacher[:, None], a_t, a_s)

                t_obs, _, terminated, truncated, _ = env.step(actions_exec)
                done = terminated["legs"] | truncated["legs"]
                buf_done[t] = done

                # Track termination breakdown
                tm = env.termination_manager
                if "fell" in tm._term_names:
                    falls_sum += float(tm.get_term("fell").float().mean().item())
                if "ref_leg_desync" in tm._term_names:
                    desync_sum += float(tm.get_term("ref_leg_desync").float().mean().item())
                timeout_sum += float(truncated["legs"].float().mean().item())

                if done.any():
                    ids = done.nonzero(as_tuple=False)[:, 0]
                    for u in ("legs", "arms"):
                        h_t[u][:, ids] = 0.0
                        c_t[u][:, ids] = 0.0
                        h_s[u][:, ids] = 0.0
                        c_s[u][:, ids] = 0.0

        # Truncated BPTT supervised regression onto frozen teacher actions
        done_nt = buf_done.transpose(0, 1).contiguous()  # (N, T)
        batch_size = max(1, N // args.mini_batches)
        losses = {"legs": 0.0, "arms": 0.0}
        maes = {"legs": 0.0, "arms": 0.0}

        for u in ("legs", "arms"):
            student_pol[u].train()
            with torch.no_grad():
                flat_z = student_pre[u](buf_s_obs[u].reshape(T * N, obs_dims_s[u]), train=False)
                obs_ntd = flat_z.view(T, N, obs_dims_s[u]).transpose(0, 1).contiguous()
                tgt_nta = buf_a_t[u].transpose(0, 1).contiguous()

            loss_acc = 0.0
            mae_acc = 0.0
            n_mb = 0
            for _ in range(args.epochs):
                perm = torch.randperm(N, device=device)
                for start in range(0, N, batch_size):
                    idx = perm[start : start + batch_size]
                    pred = _forward_sequence(
                        student_pol[u],
                        obs_ntd[idx],
                        done_nt[idx],
                        h_s0[u][:, idx],
                        c_s0[u][:, idx],
                    )
                    mse = F.mse_loss(pred, tgt_nta[idx])
                    loss = mse
                    if u == "legs" and args.clock_l2 > 0.0:
                        w_ih = student_pol[u].lstm.weight_ih_l0[:, GAIT_CLOCK_SLICE]
                        skip_off = hidden + GAIT_CLOCK_SLICE.start
                        w_skip = student_pol[u].net[0].weight[:, skip_off : skip_off + 4]
                        loss = loss + args.clock_l2 * (w_ih.square().mean() + w_skip.square().mean())
                    optimizers[u].zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student_pol[u].parameters(), 1.0)
                    optimizers[u].step()
                    loss_acc += float(mse.item())
                    mae_acc += float((pred.detach() - tgt_nta[idx]).abs().mean().item())
                    n_mb += 1
            schedulers[u].step()
            losses[u] = loss_acc / max(1, n_mb)
            maes[u] = mae_acc / max(1, n_mb)

        # Measure gait-clock input weight norm (confirms clock invariance)
        with torch.no_grad():
            w_ih = student_pol["legs"].lstm.weight_ih_l0[:, GAIT_CLOCK_SLICE]
            w_skip = student_pol["legs"].net[0].weight[:, hidden + 77 : hidden + 81]
            clock_w_rms = float(torch.sqrt(0.5 * (w_ih.square().mean() + w_skip.square().mean())).item())

        step_total = update * T
        dt_u = time.time() - u_t0
        fps = (N * T) / max(dt_u, 1e-6)
        writer.add_scalar("Distill/legs_mse", losses["legs"], step_total)
        writer.add_scalar("Distill/arms_mse", losses["arms"], step_total)
        writer.add_scalar("Distill/legs_mae", maes["legs"], step_total)
        writer.add_scalar("Distill/arms_mae", maes["arms"], step_total)
        writer.add_scalar("Distill/legs_online_mae", a_diff_sum["legs"] / T, step_total)
        writer.add_scalar("Distill/arms_online_mae", a_diff_sum["arms"] / T, step_total)
        writer.add_scalar("Distill/clock_w_rms", clock_w_rms, step_total)
        writer.add_scalar("Distill/beta", beta, step_total)
        writer.add_scalar("Distill/lr", schedulers["legs"].get_last_lr()[0], step_total)
        writer.add_scalar("Distill/falls_per_step", falls_sum / T, step_total)
        writer.add_scalar("Distill/desync_per_step", desync_sum / T, step_total)

        if update == 1 or update % 10 == 0 or update == args.updates:
            elapsed = time.time() - t0
            print(
                f"[DAgger {update:3d}/{args.updates} | step {step_total:5d} | {elapsed:6.1f}s | {fps/1e3:5.1f}k fps | beta={beta:.2f}] "
                f"legs_mse={losses['legs']:.4f} mae={maes['legs']:.3f} | "
                f"arms_mse={losses['arms']:.4f} mae={maes['arms']:.3f} | "
                f"clk_w={clock_w_rms:.4f} | fell={falls_sum*100/T:.2f}% desync={desync_sum*100/T:.2f}%",
                flush=True,
            )

        if args.save_interval > 0 and update % args.save_interval == 0:
            ckpt_p = log_dir / "checkpoints" / f"agent_{step_total}.pt"
            _save_checkpoint(ckpt_p, student_pol, student_pre)
            print(f"[INFO] Saved checkpoint: {ckpt_p}", flush=True)

    # Zero out the tiny residual clock weights on final export so clock invariance is exact
    with torch.no_grad():
        student_pol["legs"].lstm.weight_ih_l0[:, GAIT_CLOCK_SLICE].zero_()
        student_pol["legs"].net[0].weight[:, hidden + 77 : hidden + 81].zero_()

    final_step = args.updates * T
    final_ckpt = log_dir / "checkpoints" / f"agent_{final_step}.pt"
    _save_checkpoint(final_ckpt, student_pol, student_pre)
    _save_checkpoint(log_dir / "checkpoints" / "agent_final.pt", student_pol, student_pre)
    writer.close()
    print(f"[INFO] DAgger distillation complete in {time.time() - t0:.1f}s -> {final_ckpt}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
