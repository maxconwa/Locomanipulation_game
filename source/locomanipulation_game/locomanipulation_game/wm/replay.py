"""The replay buffer: env steps of wm/schema.py in a ring of `capacity` steps per env, and k-step windows sampled from it
that never cross a reset.

Every key is stored (capacity, N, ...) in logical time order modulo the ring: the schema's keys ("s", "a", "xi", "exo",
"r", "d", "o", "reset") and any extra key the collector writes (the actors' LSTM states "h_legs", "c_legs", "h_arms",
"c_arms", the applied action "a_applied", ...), carried through generically. One code path serves both uses:

  offline  Replay.load(dir): every chunk_<i>.pt of a dataset dir, concatenated in time (capacity = the data's length)
  online   Replay(shapes, n_envs, capacity) + append(step) / extend(block): FIFO, the oldest step is overwritten

A window starting at step t covers steps t..t+k-1 and the states s_t..s_{t+k}. It is valid when no reset happens in steps
t..t+k-2: a reset AT the last step t+k-1 is allowed (that is where the termination labels are positive), and its "live"
mask is 0 there (s_{t+k} and o_{t+k-1} belong to the next episode, so the state and obs targets of that step are masked).

Memory: the buffer holds 4 bytes x (Ds + Da + Dxi + De + K + Dd + Do + extras) per step and env (`nbytes`), e.g. 1000
steps x 4096 envs x 1300 floats = 21 GB: CPU RAM (31 GB on the 5070), not the GPU. `store_half` keys (e.g. the obs
and the LSTM states) are kept in bf16 to halve them. Storage is on the GPU when it fits `gpu_budget_gb`, else plain
CPU, and batches are gathered where the data lives and moved to `device`.
"""

from __future__ import annotations

import glob
import math
import os
import re

import torch

from .schema import Schema

WINDOW_KEYS = ("a", "xi", "exo", "r", "d", "o")  # per step of the window: (B, k, D); "s" is (B, k + 1, Ds)
FIT_KEYS = ("s", "reset") + WINDOW_KEYS + ("a_mean", "golem")  # what the world-model fit reads (the last two if present)


class Replay:
    """A ring buffer of env steps with reset-respecting k-step window sampling and a train/validation split by env."""

    def __init__(self, shapes: dict[str, tuple], n_envs: int, capacity: int, device="cuda", storage=None,
                 store_half=(), schema: Schema | None = None):
        self.n_envs, self.capacity, self.device, self.schema = n_envs, capacity, torch.device(device), schema
        storage = torch.device(storage or device)
        # CPU storage is plain (pageable) memory, NOT pinned: torch's pinned allocator rounds each block up to a power
        # of two (s at 2048 envs x 1000 steps: 9.0 GB -> 16 GB locked), and a batch is a new tensor gathered on the
        # CPU anyway, so pinning the store would not speed its copy (the prefetch thread hides the copy instead)
        self.data = {}
        for key, shape in shapes.items():
            dtype = torch.bool if key == "reset" else (torch.bfloat16 if key in store_half else torch.float32)
            self.data[key] = torch.zeros((capacity, n_envs, *shape), dtype=dtype, device=storage)
        self.storage, self.head, self.size = storage, 0, 0  # head: the physical index of the next write
        self.env_ids = torch.arange(n_envs)  # the dataset's env index of each stored env
        self.cols, self._src_cols = {}, {}  # key -> (stored columns, full-width row with the constants) (load)
        self.glob = None  # (capacity, G): the chunk's per-step globals (schema.meta["globals"]: ramps, stages), if any
        self.val_envs = torch.zeros(n_envs, dtype=torch.bool)
        self._starts = {}

    @property
    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in self.data.values())

    def split_envs(self, val_frac: float = 0.1, seed: int = 0, val_ids=None):
        """Hold out whole envs (no window of theirs is seen in training): the dataset env ids val_ids if given (so
        runs on different env subsets share one validation set), else a random val_frac of the stored envs."""
        if val_ids is None:
            g = torch.Generator().manual_seed(seed)
            n_val = max(1, round(val_frac * self.n_envs)) if val_frac > 0 else 0
            val_ids = self.env_ids[torch.randperm(self.n_envs, generator=g)[:n_val]]
        self.val_envs = torch.isin(self.env_ids, torch.as_tensor(val_ids))
        self._starts = {}

    @staticmethod
    def choose_envs(n_all: int, max_envs: int = 0, val_frac: float = 0.1, seed: int = 0, of_subset: bool = False):
        """(env_ids, val_ids): a fixed validation set (val_frac of ALL n_all envs, by seed) and, for max_envs > 0, the
        first training envs to fill max_envs, so every subset size is validated on the same envs. of_subset: val_frac
        of the subset instead (a small slice of a dataset keeps most of its envs for training; still a prefix of the
        same permutation, so a smaller subset's val envs are a subset of a larger one's)."""
        perm = torch.randperm(n_all, generator=torch.Generator().manual_seed(seed))
        base = min(max_envs, n_all) if (of_subset and max_envs > 0) else n_all
        n_val = max(1, round(val_frac * base)) if val_frac > 0 else 0
        val_ids, rest = perm[:n_val], perm[n_val:].sort().values
        n_train = max(max_envs - n_val, 1) if max_envs > 0 else len(rest)
        return torch.cat([val_ids, rest[:n_train]]).sort().values, val_ids

    def extend(self, block: dict[str, torch.Tensor]):
        """Append T consecutive steps, each value (T, N, ...); keys not in the buffer are ignored."""
        T = block["reset"].shape[0]
        for i in range(0, T, self.capacity):  # a block longer than the ring keeps its newest steps
            n = min(self.capacity, T - i)
            idx = (self.head + torch.arange(n)) % self.capacity
            if "glob" in block and block["glob"] is not None:  # per step, shared by the envs
                g = block["glob"][i:i + n]
                if self.glob is None:
                    self.glob = torch.zeros(self.capacity, g.shape[-1], device=self.storage)
                self.glob[idx.to(self.storage)] = g.to(self.storage, torch.float32)
            for key, buf in self.data.items():
                src = block[key][i:i + n]
                if key in self._src_cols:  # constant columns are not stored
                    src = src[..., self._src_cols[key][0]]
                buf[idx.to(buf.device)] = src.to(buf.device, buf.dtype)
            self.head = (self.head + n) % self.capacity
            self.size = min(self.capacity, self.size + n)
        self._starts = {}

    def append(self, step: dict[str, torch.Tensor]):
        """Append one step, each value (N, ...)."""
        self.extend({k: v.unsqueeze(0) for k, v in step.items() if k in self.data})

    def _phys(self, t: torch.Tensor) -> torch.Tensor:
        """Physical ring index of logical step t (0 = the oldest stored step)."""
        return (self.head - self.size + t) % self.capacity

    def starts(self, k: int, split: str = "train") -> torch.Tensor:
        """The valid window starts as (M, 2) [logical t, env] (cached until the next write)."""
        key = (k, split)
        if key not in self._starts:
            n_t = self.size - k  # needs s_{t+k}: t + k <= size - 1
            if n_t <= 0:
                return torch.zeros(0, 2, dtype=torch.long)
            reset = self.data["reset"][self._phys(torch.arange(self.size)).to(self.storage)].to(torch.int32)
            cum = torch.cat([torch.zeros_like(reset[:1]), reset.cumsum(0)])  # cum[t] = resets in steps < t
            ok = (cum[k - 1:k - 1 + n_t] - cum[:n_t]) == 0  # no reset in steps t..t+k-2
            envs = self.val_envs if split == "val" else ~self.val_envs
            if split != "all":
                ok &= envs.to(ok.device)
            self._starts[key] = ok.nonzero().cpu()
        return self._starts[key]

    def gather(self, starts: torch.Tensor, k: int) -> dict[str, torch.Tensor]:
        """The windows at `starts` (B, 2) as a batch on `device`: "s" (B, k+1, Ds), the WINDOW_KEYS and every extra key
        (B, k, ...), "live" (B, k) float (0 where the step reset: its state and obs targets are masked)."""
        t, n = starts[:, 0:1], starts[:, 1:2]
        tt = self._phys(t + torch.arange(k + 1)).to(self.storage)
        nn = n.to(self.storage)
        out = {}
        for key, buf in self.data.items():
            w = buf[tt, nn] if key == "s" else buf[tt[:, :k], nn]
            out[key] = w.to(self.device, non_blocking=True)
        for key in out:
            if out[key].dtype == torch.bfloat16:
                out[key] = out[key].float()
            if key in self.cols:  # put the constant columns back
                c, full = self.cols[key]
                w = full.expand(*out[key].shape[:-1], len(full)).clone()
                w[..., c] = out[key]
                out[key] = w
        out["live"] = (~out.pop("reset")).float()
        if self.glob is not None:  # (B, k, G): each window step's globals
            out["glob"] = self.glob[tt[:, :k]].to(self.device, non_blocking=True)
        return out

    def sample(self, batch: int, k: int, split: str = "train", generator: torch.Generator | None = None):
        """A batch of `batch` random valid windows of k steps (uniform over the valid starts of the split)."""
        st = self.starts(k, split)
        return self.gather(st[torch.randint(len(st), (batch,), generator=generator)], k)

    @staticmethod
    def chunk_files(path: str) -> list[str]:
        files = sorted(glob.glob(os.path.join(path, "chunk_*.pt")), key=lambda p: int(re.findall(r"(\d+)\.pt$", p)[0]))
        if not files:
            raise FileNotFoundError(f"no chunk_*.pt in {path}")
        return files

    @staticmethod
    def n_envs_of(path: str) -> int:
        """The number of envs of a dataset dir (from its first chunk, memory-mapped)."""
        return torch.load(Replay.chunk_files(path)[0], mmap=True, map_location="cpu")["reset"].shape[1]

    @staticmethod
    def load(path: str, device="cuda", gpu_budget_gb: float = 4.0, store_half=(), capacity: int | None = None,
             max_envs: int = 0, env_ids=None, keys=None, drop_const=("xi",)):
        """Every chunk_<i>.pt of a dataset dir (in index order, consecutive in time) into one buffer. Storage is the GPU
        if the data fits gpu_budget_gb, else CPU. Keys that are not per env (a chunk's "glob" (T, G) and
        "ramp" (T,)) are left out.
          env_ids     the dataset envs to load (default: all, or the first max_envs if max_envs > 0); rb.env_ids
          keys        the keys to load (default: every per-env key; the fit needs only FIT_KEYS: the actors' LSTM states
                      are 1 KB per step and env)
          drop_const  keys whose columns that are constant over the whole dataset are not stored (gather puts the
                      constant back, so batches keep the full width): xi's DR layout has hundreds of such columns
        Memory (2048 envs x 1000 steps, s 1040 / xi 705 (203 varying) / o 353): all keys fp32 20.8 GB; FIT_KEYS with
        xi compressed 12.9 GB; plus store_half=("o",) 11.5 GB."""
        with open(os.path.join(path, "schema.json")) as f:
            schema = Schema.from_json(f.read())
        heads = [torch.load(p, mmap=True, map_location="cpu") for p in Replay.chunk_files(path)]
        T = sum(h["reset"].shape[0] for h in heads)
        n_all = heads[0]["reset"].shape[1]
        if env_ids is None:
            env_ids = torch.arange(min(max_envs, n_all) if max_envs > 0 else n_all)
        env_ids = torch.as_tensor(env_ids, dtype=torch.long).sort().values
        n_envs = len(env_ids)
        whole = n_envs == n_all
        keep = [k for k, v in heads[0].items() if v.dim() >= 2 and v.shape[1] == n_all and (keys is None or k in keys)]
        cols = {}
        for key in drop_const:
            if key in keep:
                lo = torch.stack([h[key].amin((0, 1)) for h in heads]).amin(0)
                hi = torch.stack([h[key].amax((0, 1)) for h in heads]).amax(0)
                cols[key] = ((hi > lo).nonzero().squeeze(1), lo.float().clone())
        shapes = {k: tuple(heads[0][k].shape[2:]) for k in keep}
        for key, (c, _) in cols.items():
            shapes[key] = (len(c),)
        floats = sum((2 if k in store_half else 4) * math.prod(shapes[k]) for k in keep if k != "reset")
        need = (capacity or T) * n_envs * (floats + 1) / 2**30
        storage = device if torch.device(device).type == "cuda" and need <= gpu_budget_gb else "cpu"
        rb = Replay(shapes, n_envs, capacity or T, device, storage, store_half, schema)
        rb.env_ids, rb.cols = env_ids, {k: (c.to(rb.device), v.to(rb.device)) for k, (c, v) in cols.items()}
        rb._src_cols = cols
        for h in heads:
            block = {k: (h[k] if whole else h[k][:, env_ids]) for k in keep}
            if "glob" in h and h["glob"].dim() == 2:
                block["glob"] = h["glob"]
            rb.extend(block)
        del heads
        return rb


class MultiReplay:
    """Several datasets as one replay in the first one's layout (the model's): each loaded by its own schema
    (Replay.load) and remapped by group name (wm/remap.py, which raises on any mismatch), each with its own held-out
    val envs (Replay.choose_envs), batches drawn per dataset in proportion to its share and concatenated. starts()
    returns (M, 3) [dataset, t, env] rows for gather(). The Replay interface the fit and evaluation use."""

    def __init__(self, specs: list, device="cuda", gpu_budget_gb: float = 0.0, store_half=(), keys=FIT_KEYS,
                 val_frac: float = 0.1, seed: int = 0, val_only: bool = False, schema=None):
        """specs: [(path, share, max_envs)]; max_envs 0: all. val_only: load only each dataset's val envs (evaluation
        of a saved model: a fraction of the memory). schema: the layout batches come in (a model's; default the first
        dataset's)."""
        from .remap import remap_index
        self.parts, self.shares, self.index, self.paths = [], [], [], []
        for i, (path, share, max_envs) in enumerate(specs):
            env_ids, val_ids = Replay.choose_envs(Replay.n_envs_of(path), int(max_envs), val_frac, seed, of_subset=True)
            rb = Replay.load(path, device, gpu_budget_gb, store_half, env_ids=val_ids if val_only else env_ids,
                             keys=keys)
            rb.split_envs(val_ids=val_ids)
            self.parts.append(rb)
            self.shares.append(float(share))
            self.paths.append(path)
        self.schema = schema if schema is not None else self.parts[0].schema
        self.index = [remap_index(self.schema, rb.schema) for rb in self.parts]
        total = sum(self.shares)
        self.shares = [s / total for s in self.shares]
        self.device = self.parts[0].device
        self.storage = self.parts[0].storage
        self.size = max(rb.size for rb in self.parts)
        self.n_envs = sum(rb.n_envs for rb in self.parts)

    @property
    def nbytes(self) -> int:
        return sum(rb.nbytes for rb in self.parts)

    def split_envs(self, *args, **kwargs):
        """(each dataset's val envs were chosen at load)"""

    def describe(self) -> str:
        return ", ".join(f"{os.path.basename(p.rstrip('/'))} {rb.n_envs} envs x {rb.size} steps, share {s:.2f}"
                         for p, rb, s in zip(self.paths, self.parts, self.shares))

    def views(self) -> list:
        """[(name, share, view)]: each dataset as a one-dataset MultiReplay in this one's layout (its own val envs)."""
        out = []
        for i, (path, rb, share) in enumerate(zip(self.paths, self.parts, self.shares)):
            v = MultiReplay.__new__(MultiReplay)
            v.parts, v.shares, v.paths, v.index = [rb], [1.0], [path], [self.index[i]]
            v.schema, v.device, v.storage, v.size, v.n_envs = self.schema, rb.device, rb.storage, rb.size, rb.n_envs
            out.append((os.path.basename(path.rstrip("/")), share, v))
        return out

    def starts(self, k: int, split: str = "train") -> torch.Tensor:
        rows = [torch.cat([torch.full((len(st), 1), i, dtype=torch.long), st], 1)
                for i, st in enumerate(rb.starts(k, split) for rb in self.parts)]
        return torch.cat(rows)

    def gather(self, starts: torch.Tensor, k: int) -> dict:
        from .remap import remap_batch
        out = []
        for i, rb in enumerate(self.parts):
            sel = starts[:, 0] == i
            if sel.any():
                out.append(remap_batch(rb.gather(starts[sel, 1:], k), self.index[i]))
        keys = set.intersection(*(set(b) for b in out))
        return {key: torch.cat([b[key] for b in out]) for key in keys}

    def sample(self, batch: int, k: int, split: str = "train", generator: torch.Generator | None = None):
        counts = _fixed_counts(batch, self.shares)  # fixed per dataset: torch.compile sees the same sub-batch shapes
        rows = []
        for i, (rb, n) in enumerate(zip(self.parts, counts)):
            if n == 0:
                continue
            st = rb.starts(k, split)
            pick = st[torch.randint(len(st), (n,), generator=generator)]
            rows.append(torch.cat([torch.full((n, 1), i, dtype=torch.long), pick], 1))
        return self.gather(torch.cat(rows), k)


def _fixed_counts(batch: int, shares: list) -> list:
    """batch split by shares, the same every call (floors, the remainder to the largest fractional parts): with
    random counts the fit's ramp-constant sub-batches changed shape every step and torch.compile recompiled until its
    limit (then ran eagerly, 5x slower, with 13 GB of cached graphs)."""
    raw = [s * batch for s in shares]
    counts = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)[:batch - sum(counts)]:
        counts[i] += 1
    return counts


def _split_counts(batch: int, shares: list, generator: torch.Generator) -> list:
    """batch split by shares (multinomial with the generator)."""
    pick = torch.multinomial(torch.tensor(shares), batch, replacement=True, generator=generator)
    return [int((pick == i).sum()) for i in range(len(shares))]
