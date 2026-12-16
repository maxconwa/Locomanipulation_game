"""Phase 2: train the two LSTM actors through a frozen world model (wm/train_policy.py). No Isaac needed.

    python scripts/wm/train_policy.py --wm logs/wm/v3_exact_long/model_best.pt --data /home/max/wm_data/phase1_policy_v2 \
        --init /home/max/wm_data/ckpts/paperv2d_57600/checkpoints/agent_57600.pt --out logs/wm/policy_smoke \
        --run_dir /home/max/wm_data/ckpts/paperv2d_57600 --state_file /home/max/wm_data/ckpts/paperv2d_57600/state_57600.pt \
        [--horizon 100 --rollouts 4096 --chunk 1024 --updates 100 --use_recorded_rnn --freeze arms]
"""

import argparse

import _nosim  # noqa: F401

from locomanipulation_game.wm.imagine import ImagineCfg
from locomanipulation_game.wm.train_policy import PolicyCfg, run

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--wm", required=True)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--init")
p.add_argument("--device", default="cuda")
p.add_argument("--horizon", type=int, default=100)
p.add_argument("--no_ckpt_steps", action="store_true")
p.add_argument("--no_obs_noise", action="store_true")
p.add_argument("--rollouts", type=int, default=4096)
p.add_argument("--chunk", type=int, default=1024)
p.add_argument("--burn_in", type=int, default=16)
p.add_argument("--use_recorded_rnn", action="store_true")
p.add_argument("--updates", type=int, default=100)
p.add_argument("--trust_weight", type=float, default=0.0)
p.add_argument("--critic_warmup", type=int, default=50)
p.add_argument("--freeze", nargs="*", default=[])
p.add_argument("--max_envs", type=int, default=0)
p.add_argument("--save_every", type=int, default=0, help="also save checkpoints/agent_<n>.pt every this many updates")
p.add_argument("--run_dir", help="the recipe's run dir (params/env.yaml): fall limits, ramps, gate, frozen agents, "
               "sensor noise rates")
p.add_argument("--state_file", help="its curriculum state_<step>.pt")
a = p.parse_args()
cfg = PolicyCfg(imagine=ImagineCfg(horizon=a.horizon, ckpt_steps=not a.no_ckpt_steps, obs_noise=not a.no_obs_noise),
                rollouts=a.rollouts, chunk=a.chunk, burn_in=a.burn_in, use_recorded_rnn=a.use_recorded_rnn,
                updates=a.updates, trust_weight=a.trust_weight, critic_warmup=a.critic_warmup,
                freeze=tuple(a.freeze), max_envs=a.max_envs, save_every=a.save_every)
run(a.wm, a.data, a.out, cfg, a.init, a.device, log=lambda s: print(s, flush=True), run_dir=a.run_dir,
    state_file=a.state_file)
