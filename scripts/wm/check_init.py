"""Check a fine-tune start (fit --init) on new data before the GPU fit, on CPU: builds the new model on the data's
schema (fit.init_model: exact modules from the data's meta and --env_yaml), fits its normalisers on a few envs,
transfers the saved weights by name (wm/transfer.py) and compares the two models on the data's val windows: the
trunk's and the bool stage's outputs on the old dims (equal up to float32 summation order). Prints what is new,
re-enabled or reinitialised; exits 1 on a mismatch.

    python scripts/wm/check_init.py --init <model.pt> --data /home/max/wm_data/phase1_v2f_policy \
        --env_yaml /home/max/wm_data/ckpts/paperv2f_57600/params/env.yaml [--max_envs 32]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import _nosim  # noqa: F401,E402
import torch  # noqa: E402

from locomanipulation_game.wm.fit import batch_ramp, batch_sched, fit_normalisers, init_model  # noqa: E402
from locomanipulation_game.wm.replay import MultiReplay  # noqa: E402
from locomanipulation_game.wm.transfer import err_keys, transfer  # noqa: E402

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--init", required=True)
p.add_argument("--data", required=True)
p.add_argument("--env_yaml", required=True)
p.add_argument("--max_envs", type=int, default=32)
p.add_argument("--windows", type=int, default=512)
p.add_argument("--threads", type=int, default=8)
a = p.parse_args()
torch.set_num_threads(a.threads)
new, old = init_model(a.init, a.data, a.env_yaml)
rb = MultiReplay([(a.data, 1.0, a.max_envs)], "cpu", store_half=("o",), schema=new.schema)
fit_normalisers(new, rb, 20_000, torch.Generator().manual_seed(0))
summ = transfer(old, new)
new.eval(), old.eval()


def to_old(x, new_groups, old_groups, norm):
    """The data in the old layout; an old group the new data lacks gets the old normaliser's mean (a normalised 0:
    its weights then contribute nothing, as the transferred model, which has no such input)."""
    N = {g.name: g for g in new_groups}
    return torch.cat([x[..., N[g.name].start:N[g.name].start + g.size] if g.name in N
                      else norm.mean[g.start:g.start + g.size].expand(*x.shape[:-1], g.size) for g in old_groups], -1)


b = rb.sample(a.windows, 1, "val", torch.Generator().manual_seed(1))
kw = dict(ramp=batch_ramp(new, b), sched=batch_sched(new, b))
kw = {k: (v[:, 0] if isinstance(v, torch.Tensor) and v.dim() > 1 else v) for k, v in kw.items()}
am = b.get("a_mean", b["a"])[:, 0]
with torch.no_grad():
    pn = new(b["s"][:, 0], b["a"][:, 0], b["xi"][:, 0], b["exo"][:, 0], am, **kw)
    so = to_old(b["s"][:, 0], new.schema.state_groups, old.schema.state_groups, old.norm_s)
    po = old(so, b["a"][:, 0], to_old(b["xi"][:, 0], new.schema.xi_groups, old.schema.xi_groups, old.norm_xi),
             to_old(b["exo"][:, 0], new.schema.exo_groups, old.schema.exo_groups, old.norm_exo), am, **kw)
ek_n, ek_o = err_keys(new), err_keys(old)


def matched(lo, ln, key_slice_o, key_slice_n):
    pos = {k: i for i, k in enumerate(key_slice_n)}
    io = [i for i, k in enumerate(key_slice_o) if k in pos]
    return float((ln[:, [pos[key_slice_o[i]] for i in io]] - lo[:, io]).abs().max()) if io else 0.0


dy = matched(po["y"], pn["y"], ek_o[:old.layout.n_out], ek_n[:new.layout.n_out])
dl = matched(po["logit"], pn["logit"], ek_o[old.layout.n_out:], ek_n[new.layout.n_out:])
print(f"on the old dims, max |diff|: trunk (normalised delta) {dy:.3g}, bool logits {dl:.3g}")
print("(the next state's exact columns are not compared: the old model keeps its saved, pre-measured-limits exact "
      "settings, the new one has the data's and env_yaml's)")
ok = dy < 1e-4 and dl < 1e-3
print("LAYOUT CHECK", "PASS" if ok else "FAIL", summ)
sys.exit(0 if ok else 1)
