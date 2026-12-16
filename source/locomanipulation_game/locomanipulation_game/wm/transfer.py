"""Weight transfer by name between two world models of different schemas (fit --init on a new robot / task version
whose data adds fields, e.g. V2f's wrist-friction xi group): the new model starts as the old one's function on the
old inputs.

Every input and output dimension gets a key from its schema (state column: group name + offset, angle columns as
sin / cos features; xi / exo: group name + offset; actions: index; error-space outputs: group + offset, quaternion
components; reward / done terms, golem margins and obs groups by name). Then, with the new model's normalisers
already fitted on the new data (fit_normalisers):
  normalisers   matched dims take the old model's stats; new dims keep the data's. An input dim the old model fed as
                0 (drop_const: its std at the floor in the old data) that varies in the new data is RE-ENABLED: the
                data's stats, and it counts as a new input (zero weights), so drop_const is recomputed without
                changing the function
  first layers  (trunk, skip, bool_net, the heads, golem head) the matched input columns copied, new ones zero
  output layers (trunk / skip rows, bool_net rows, per-term heads, obs heads) the matched rows copied, new state
                outputs zero (a new group's normalised delta starts at 0); new reward / done / golem heads keep their
                initialisation; an obs group whose size changed keeps its initialisation (logged)
  hidden layers copied as they are (the saved hidden sizes are used)
On inputs whose old dims carry the old values the new model's outputs on the old dims equal the old model's (up to
float summation order; exact in float64)."""

from __future__ import annotations

import torch
from torch import nn

from .model import GroupedMLP, WorldModel


def _col_keys(groups) -> dict:
    out = {}
    for g in groups:
        for k in range(g.size):
            out[g.start + k] = (g.name, k)
    return out


def state_keys(m: WorldModel) -> list:
    """norm_s's dims."""
    ck = _col_keys(m.schema.state_groups)
    return [("s",) + ck[c] for c in range(m.schema.state_dim)]


def feat_keys(m: WorldModel) -> list:
    """features(s): the plain columns, then sin and cos of the angle columns."""
    L, ck = m.layout, _col_keys(m.schema.state_groups)
    return ([("s",) + ck[int(c)] for c in L.plain] + [("sin",) + ck[int(c)] for c in L.angle_cols]
            + [("cos",) + ck[int(c)] for c in L.angle_cols])


def input_keys(m: WorldModel) -> list:
    """The trunk's input x (WorldModel.forward): features, actions, mean actions, the state hint, xi, exo."""
    keys = feat_keys(m) + [("a", i) for i in range(m.schema.action_dim)]
    if m.cfg["a_mean"]:
        keys += [("am", i) for i in range(m.schema.action_dim)]
    if m.hint_mode == "state":
        keys += [("hint", i) for i in range(15)]
    keys += [("xi",) + v for _, v in sorted(_col_keys(m.schema.xi_groups).items())]
    keys += [("exo",) + v for _, v in sorted(_col_keys(m.schema.exo_groups).items())]
    assert len(keys) == m.n_in, (len(keys), m.n_in)
    return keys


def err_keys(m: WorldModel) -> list:
    """The continuous outputs (n_out: cont columns, then 3 per quaternion), then the bool columns."""
    L, ck = m.layout, _col_keys(m.schema.state_groups)
    keys = [("c",) + ck[int(c)] for c in L.cont]
    for q in L.quat.tolist():
        g, k = ck[q[0]]
        keys += [("q", g, k, j) for j in range(3)]
    return keys + [("b",) + ck[int(c)] for c in L.bool]


def _pairs(new_keys: list, old_keys: list, skip=frozenset()) -> tuple:
    pos = {k: i for i, k in enumerate(old_keys)}
    ni = [i for i, k in enumerate(new_keys) if k in pos and k not in skip]
    return torch.tensor(ni, dtype=torch.long), torch.tensor([pos[new_keys[i]] for i in ni], dtype=torch.long)


@torch.no_grad()
def _copy_norm(new, old, pairs):
    ni, oi = pairs
    for name in ("mean", "m2", "std"):
        getattr(new, name)[ni] = getattr(old, name)[oi].to(getattr(new, name))
    new.count.copy_(old.count)


@torch.no_grad()
def _linear(new: nn.Linear, old: nn.Linear, inp=None, out=None):
    """Copy old into new with the input columns inp = (new_idx, old_idx) and the output rows out mapped; unmapped
    new columns / rows zero."""
    W, b = old.weight.to(new.weight), old.bias.to(new.bias)
    rows_n, rows_o = out if out is not None else (torch.arange(W.shape[0]), torch.arange(W.shape[0]))
    cols_n, cols_o = inp if inp is not None else (torch.arange(W.shape[1]), torch.arange(W.shape[1]))
    new.weight.zero_()
    new.weight[rows_n.unsqueeze(1), cols_n.unsqueeze(0)] = W[rows_o.unsqueeze(1), cols_o.unsqueeze(0)]
    new.bias.zero_()
    new.bias[rows_n] = b[rows_o]


def _mlp(new: nn.Sequential, old: nn.Sequential, inp=None, out=None):
    lin = [i for i, m in enumerate(new) if isinstance(m, nn.Linear)]
    for i, (mn, mo) in enumerate(zip(new, old)):
        if isinstance(mn, nn.Linear):
            _linear(mn, mo, inp if i == lin[0] else None, out if i == lin[-1] else None)
        else:
            mn.load_state_dict(mo.state_dict())


@torch.no_grad()
def _grouped(new: GroupedMLP, old: GroupedMLP, inp, heads):
    """heads = (new_idx, old_idx): matched heads copied (w1's input columns mapped, the rest zero)."""
    ni, oi = inp
    for hn, ho in zip(*heads):
        new.w1[hn].zero_()
        new.w1[hn, ni] = old.w1[ho, oi].to(new.w1)
        for p in ("b1", "w2", "b2", "w3", "b3"):
            getattr(new, p)[hn] = getattr(old, p)[ho].to(getattr(new, p))


def _names_pairs(new: list, old: list):
    return _pairs([(n,) for n in new], [(n,) for n in old])


@torch.no_grad()
def transfer(old: WorldModel, new: WorldModel, log=print) -> dict:
    """Copy old's weights and normaliser stats into new (see the module docstring); new's normalisers must already
    be fitted on its data. Returns a summary (new / re-enabled / unmatched names)."""
    if old.schema.action_dims != new.schema.action_dims:
        raise ValueError(f"action dims differ: {old.schema.action_dims} vs {new.schema.action_dims}")
    for k in ("hidden", "bool_hidden", "reward_hidden", "done_hidden", "obs_hidden", "a_mean", "linear_skip"):
        if old.cfg[k] != new.cfg[k] and not (k == "hidden" and tuple(old.cfg[k]) == tuple(new.cfg[k])):
            raise ValueError(f"cfg {k} differs: {old.cfg[k]} vs {new.cfg[k]}")
    if new.hint_mode != old.hint_mode or new.hint_mode == "next":
        raise ValueError("dls_hint must match (and 'next' is not supported)")
    # input normalisers: matched dims take the old stats, except dims the old model dropped that now vary
    reenabled = set()

    def norm_in(nn_, no_, nkeys, okeys):
        ni, oi = _pairs(nkeys, okeys)
        if new.cfg["drop_const"]:
            was_off = (no_.std <= no_.floor).cpu()[oi]  # (ni / oi are cpu index tensors; the stats may be on cuda)
            now_on = (nn_.std > nn_.floor).cpu()[ni]
            re = was_off & now_on
            reenabled.update(nkeys[int(i)] for i in ni[re])
            ni, oi = ni[~re], oi[~re]
        _copy_norm(nn_, no_, (ni, oi))
    sk_n, sk_o = state_keys(new), state_keys(old)
    norm_in(new.norm_s, old.norm_s, sk_n, sk_o)
    norm_in(new.norm_a, old.norm_a, [("a", i) for i in range(new.schema.action_dim)],
            [("a", i) for i in range(old.schema.action_dim)])
    norm_in(new.norm_am, old.norm_am, [("am", i) for i in range(new.schema.action_dim)],
            [("am", i) for i in range(old.schema.action_dim)])
    norm_in(new.norm_hint, old.norm_hint, [("hint", i) for i in range(15)], [("hint", i) for i in range(15)])
    xk = lambda m: [("xi",) + v for _, v in sorted(_col_keys(m.schema.xi_groups).items())]  # noqa: E731
    ek = lambda m: [("exo",) + v for _, v in sorted(_col_keys(m.schema.exo_groups).items())]  # noqa: E731
    norm_in(new.norm_xi, old.norm_xi, xk(new), xk(old))
    norm_in(new.norm_exo, old.norm_exo, ek(new), ek(old))
    # a re-enabled state column re-enables its features (plain, or sin / cos)
    skip = set(reenabled) | {(t,) + k[1:] for k in reenabled if k[0] == "s" for t in ("sin", "cos")}
    # output normalisers
    errn, erro = err_keys(new), err_keys(old)
    no, oo = new.layout.n_out, old.layout.n_out
    _copy_norm(new.norm_delta, old.norm_delta, _pairs(errn[:no], erro[:oo]))
    if new.layout.n_bool and old.layout.n_bool:
        _copy_norm(new.norm_flip, old.norm_flip, _pairs(errn[no:], erro[oo:]))
    _copy_norm(new.norm_r, old.norm_r, _names_pairs(new.schema.reward_terms, old.schema.reward_terms))
    _copy_norm(new.norm_d, old.norm_d, _names_pairs(new.done_names, old.done_names))
    mg_n, mg_o = new.schema.meta.get("golem_margins", []), old.schema.meta.get("golem_margins", [])
    if new.n_golem and old.n_golem:
        _copy_norm(new.norm_g, old.norm_g, _names_pairs(mg_n, mg_o))
    ok_n = [(g, k) for g, (_, s) in new.obs_slices for k in range(s)]
    ok_o = [(g, k) for g, (_, s) in old.obs_slices for k in range(s)]
    osize_o = {g: s for g, (_, s) in old.obs_slices}
    same_obs = {g for g, (_, s) in new.obs_slices if osize_o.get(g) == s}
    _copy_norm(new.norm_o, old.norm_o, _pairs([k if k[0] in same_obs else ("~",) + k for k in ok_n], ok_o))
    # layers
    inp = _pairs(input_keys(new), input_keys(old), skip)
    fx = _pairs(feat_keys(new), feat_keys(old), skip)
    xm = (torch.cat([inp[0], new.n_in + fx[0]]), torch.cat([inp[1], old.n_in + fx[1]]))  # [x, features(s')]
    out_c = _pairs(errn[:no], erro[:oo])
    _mlp(_trunk_seq(new), _trunk_seq(old), inp, out_c)
    if new.cfg["linear_skip"]:
        _linear(new.trunk.skip, old.trunk.skip, inp, out_c)
    out_b = _pairs(errn[no:], erro[oo:]) if new.layout.n_bool and old.layout.n_bool else None
    if out_b is not None:
        _mlp(new.bool_net, old.bool_net, xm, out_b)
    _grouped(new.reward_head, old.reward_head, xm, _names_pairs(new.schema.reward_terms, old.schema.reward_terms))
    if new.n_done and old.n_done:
        _grouped(new.done_head, old.done_head, xm, _names_pairs(new.done_names, old.done_names))
    if new.n_golem and old.n_golem:
        _grouped(new.golem_head, old.golem_head, xm, _names_pairs(mg_n, mg_o))
    old_obs = {g: i for i, (g, _) in enumerate(old.obs_slices)}
    reinit = []
    for i, (g, _) in enumerate(new.obs_slices):
        if g in same_obs:
            _mlp(new.obs_head[i], old.obs_head[old_obs[g]], xm, None)
        else:
            reinit.append(g)
    new_keys = lambda nk, okeys: sorted({k[:2] for k in set(nk) - set(okeys)})  # noqa: E731
    summary = dict(new_inputs=new_keys(input_keys(new), input_keys(old)),
                   reenabled=sorted({k[:2] for k in reenabled}),
                   new_outputs=new_keys(errn, erro), dropped_outputs=new_keys(erro, errn),
                   new_reward_terms=sorted(set(new.schema.reward_terms) - set(old.schema.reward_terms)),
                   new_done_terms=sorted(set(new.done_names) - set(old.done_names)),
                   obs_heads_reinitialised=reinit)
    log(f"weight transfer: {summary}")
    return summary


def _trunk_seq(m: WorldModel) -> nn.Sequential:
    """The trunk's MLP layers (without the linear skip)."""
    return nn.Sequential(*[layer for name, layer in m.trunk.named_children() if name != "skip"])
