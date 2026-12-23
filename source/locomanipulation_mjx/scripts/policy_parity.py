"""Does a checkpoint trained here act the same everywhere? Replays recorded observations through (1) the port's own network, float32,
(2) the TorchScript actors export_marl.py makes, which the C MuJoCo evals and the robot run, and (3) main's skrl models as Isaac loads
them, where the checkpoint must also have the same keys and shapes as one Isaac wrote. From the repo root, CPU, no simulator but MuJoCo:

    policy_parity.py CHECKPOINT EXPORT_DIR [--like AN_ISAAC_CHECKPOINT] [--steps 1000] [--out obs.npz]

TOLERANCE, written before the first run (2026-12-22): every action of every step within 1e-3 (raw action units), the memory carried by
each side for itself over the whole recording. The deploy gate's own limit for the controller is 2e-3."""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import torch
ap = argparse.ArgumentParser(); ap.add_argument("checkpoint", type=Path); ap.add_argument("export", type=Path)
ap.add_argument("--like", type=Path); ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--out", type=Path); a = ap.parse_args()
TOL, bad, AGENTS = 1e-3, 0, ("legs", "arms")
torch.set_num_threads(1)
load = lambda p: torch.load(p, map_location="cpu", weights_only=False)  # noqa: E731
flat = lambda d, p="": {k2: v2 for k, v in d.items() for k2, v2 in (flat(v, f"{p}{k}.") if isinstance(v, dict) else {p + str(k): v}).items()}  # noqa: E731
ck = load(a.checkpoint)
if a.like:
    x, y = ({k: tuple(v.shape) if torch.is_tensor(v) else type(v).__name__ for k, v in flat(load(p)).items() if "optimizer" not in k} for p in (a.checkpoint, a.like))
    diff = {k: (x.get(k), y.get(k)) for k in x.keys() | y.keys() if x.get(k) != y.get(k)}; bad += bool(diff)
    print("PASS" if not diff else "FAIL", f"keys and shapes as Isaac's checkpoint: {len(y)} entries", dict(list(diff.items())[:10]))
# observations: the policy itself walking in C MuJoCo with noise, commands and wrist goals changing
from evals.mujoco import runner as R  # noqa: E402
from evals.mujoco.policy import combined_settings  # noqa: E402
st = combined_settings(a.export, a.export); sim = R.make_sim(st, a.export, a.export, "isaac"); rng = np.random.default_rng(3)
sim.reset(rng); R.reset_actors(sim); pool, obs, rec = R.GoalPool(st), sim.observations(), {k: [] for k in AGENTS}
for k in range(a.steps):
    if k % 200 == 0:
        sim.vel_cmd = rng.uniform([-.3, -.3, -.6], [.6, .3, .6]) if k % 600 else np.zeros(3); sim.set_arm_goal(*pool.draw(rng)); obs = sim.observations()
    for b in AGENTS: rec[b].append(np.asarray(obs[b], np.float32))
    obs = sim.step(obs)
rec = {b: np.array(v) for b, v in rec.items()}
import jax, jax.numpy as jp  # noqa: E402
from locomanipulation_mjx import config, ppo  # noqa: E402
cfg = config.load(100); sizes = {**{b: rec[b].shape[1] for b in AGENTS}, "critic": next(v.shape[1] for k, v in flat(ck).items() if k.startswith("legs.value") and v.ndim == 2)}
N = 4  # copies of the one robot: the learner wants a multiple of its minibatches
L = ppo.Learner(cfg, sizes, {"legs": 12, "arms": 15}, N); s = jax.tree.map(lambda x: x.astype(jp.float32), ppo.from_torch(L.init(jax.random.PRNGKey(0)), ck)); mem = L.memory()
f, port = jax.jit(lambda s, o, m: L.act(s, o, m, None)), []
for k in range(a.steps):
    o = {b: jp.asarray(np.repeat(rec[b][k:k + 1], N, 0)) for b in AGENTS}; o["critic"] = jp.zeros((N, sizes["critic"]), jp.float32)
    act, mem = f(s, o, mem); port.append(np.asarray(act["mean"][0]))
port = {"legs": np.array(port)[:, :12], "arms": np.array(port)[:, 12:]}
for b in AGENTS:
    net = torch.jit.load(str(a.export / f"{b}.pt")).eval(); h = c = torch.zeros(net.num_layers, 1, net.hidden_size); y = []
    for o in torch.from_numpy(rec[b]):
        with torch.no_grad(): u, h, c = net(o[None], h, c)
        y.append(u[0].numpy())
    y = np.array(y); e = np.abs(port[b] - y); ok = e.max() <= TOL and np.isfinite(e).all(); bad += not ok
    print("PASS" if ok else "FAIL", f"{b}: port against the export, {len(y)} steps: largest {e.max():.1e}, mean {e.mean():.1e}, the actions' own size {np.abs(y).mean():.2f}; limit {TOL:g}")
if a.out: np.savez_compressed(a.out, legs_obs=rec["legs"], arms_obs=rec["arms"], legs_action=port["legs"], arms_action=port["arms"], tolerance=TOL)
print("[PASS]" if not bad else "[FAIL]", a.checkpoint); sys.exit(bool(bad))
