"""Remap data recorded under one schema into another schema's layout, by group / term name: e.g. apply a world model
fitted on v3 to phase1_policy_v2, whose groups sit at other columns. Every name and size must match; anything else
raises (never assume one dataset's layout for another's data)."""

from __future__ import annotations

import torch

from .schema import Schema


def _group_index(src_groups, dst_groups, what: str) -> torch.Tensor:
    """Columns of the src-layout vector in the dst data: x_src = x_dst[..., idx]."""
    dst = {g.name: g for g in dst_groups}
    idx = []
    for g in src_groups:
        if g.name not in dst:
            raise KeyError(f"{what} group {g.name!r} is missing from the target data")
        d = dst[g.name]
        if d.size != g.size or d.kind != g.kind:
            raise ValueError(f"{what} group {g.name!r}: {g.size} {g.kind} vs {d.size} {d.kind} in the target data")
        idx += range(d.start, d.start + d.size)
    extra = set(dst) - {g.name for g in src_groups}
    if extra:
        raise KeyError(f"{what} groups in the target data the source lacks: {sorted(extra)[:5]}")
    return torch.tensor(idx, dtype=torch.long)


def _name_index(src: list, dst: list, what: str) -> torch.Tensor:
    if sorted(src) != sorted(dst):
        raise KeyError(f"{what} names differ: missing {sorted(set(src) - set(dst))[:5]}, "
                       f"extra {sorted(set(dst) - set(src))[:5]}")
    pos = {n: i for i, n in enumerate(dst)}
    return torch.tensor([pos[n] for n in src], dtype=torch.long)


def remap_index(src: Schema, dst: Schema) -> dict:
    """{"s", "xi", "exo", "r", "d", "o", "a"}: index tensors taking dst-layout data to src's layout (x[..., idx])."""
    out = {"s": _group_index(src.state_groups, dst.state_groups, "state"),
           "xi": _group_index(src.xi_groups, dst.xi_groups, "xi"),
           "exo": _group_index(src.exo_groups, dst.exo_groups, "exo"),
           "r": _name_index(src.reward_terms, dst.reward_terms, "reward term"),
           "d": _name_index(src.done_terms, dst.done_terms, "done term")}
    gs, gd = src.meta.get("globals"), dst.meta.get("globals")
    if gs is not None and gd is not None and list(gs) != list(gd):
        raise ValueError(f"the per-step globals differ: {gs} vs {gd}")
    if src.action_dims != dst.action_dims:
        raise ValueError(f"action dims differ: {src.action_dims} vs {dst.action_dims}")
    o = []
    for name, (start, size) in src.obs_groups.items():
        if name not in dst.obs_groups or dst.obs_groups[name][1] != size:
            raise ValueError(f"obs group {name!r}: {size} vs {dst.obs_groups.get(name)}")
        o += range(dst.obs_groups[name][0], dst.obs_groups[name][0] + size)
    out["o"] = torch.tensor(o, dtype=torch.long)
    out["a"] = torch.arange(src.action_dim)
    return out


def remap_batch(batch: dict, index: dict) -> dict:
    """A replay batch in the dst layout, reordered into the src layout (keys without an index pass unchanged)."""
    return {k: (v[..., index[k].to(v.device)] if k in index and k != "a" else v) for k, v in batch.items()}
