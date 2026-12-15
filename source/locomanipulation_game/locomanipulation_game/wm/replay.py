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
steps x 4096 envs x 1300 floats = 21 GB: pinned CPU RAM (31 GB on the 5070), not the GPU. `store_half` keys (e.g. the obs
and the LSTM states) are kept in bf16 to halve them. Storage is on the GPU when it fits `gpu_budget_gb`, else pinned
CPU, and batches are gathered where the data lives and moved to `device`.
"""

from __future__ import annotations

import glob
import os
import re

import torch

from .schema import Schema

WINDOW_KEYS = ("a", "xi", "exo", "r", "d", "o")  # per step of the window: (B, k, D); "s" is (B, k + 1, Ds)


class Replay:
    """A ring buffer of env steps with reset-respecting k-step window sampling and a train/validation split by env."""

    def __init__(self, shapes: dict[str, tuple], n_envs: int, capacity: int, device="cuda", storage=None,
                 store_half=(), schema: Schema | None = None):
        self.n_envs, self.capacity, self.device, self.schema = n_envs, capacity, torch.device(device), schema
        storage = torch.device(storage or device)
        pin = storage.type == "cpu" and torch.cuda.is_available() and self.device.type == "cuda"
        self.data = {}
        for key, shape in shapes.items():
            dtype = torch.bool if key == "reset" else (torch.bfloat16 if key in store_half else torch.float32)
            size = (capacity, n_envs, *shape)
            try:
                buf = torch.zeros(size, dtype=dtype, device=storage, pin_memory=pin)
            except RuntimeError:  # page-locking that much RAM failed: plain (slower to copy) CPU memory
                pin, buf = False, torch.zeros(size, dtype=dtype, device=storage)
            self.data[key] = buf
        self.storage, self.head, self.size = storage, 0, 0  # head: the physical index of the next write
        self.val_envs = torch.zeros(n_envs, dtype=torch.bool)
        self._starts = {}

    @property
    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in self.data.values())

    def split_envs(self, val_frac: float = 0.1, seed: int = 0):
        """Hold out a fraction of the envs (whole envs, so no window of theirs is seen in training)."""
        g = torch.Generator().manual_seed(seed)
        n_val = max(1, round(val_frac * self.n_envs)) if val_frac > 0 else 0
        self.val_envs = torch.zeros(self.n_envs, dtype=torch.bool)
        self.val_envs[torch.randperm(self.n_envs, generator=g)[:n_val]] = True
        self._starts = {}

    def extend(self, block: dict[str, torch.Tensor]):
        """Append T consecutive steps, each value (T, N, ...); keys not in the buffer are ignored."""
        T = block["reset"].shape[0]
        for i in range(0, T, self.capacity):  # a block longer than the ring keeps its newest steps
            n = min(self.capacity, T - i)
            idx = (self.head + torch.arange(n)) % self.capacity
            for key, buf in self.data.items():
                buf[idx.to(buf.device)] = block[key][i:i + n].to(buf.device, buf.dtype)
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
        out["live"] = (~out.pop("reset")).float()
        return out

    def sample(self, batch: int, k: int, split: str = "train", generator: torch.Generator | None = None):
        """A batch of `batch` random valid windows of k steps (uniform over the valid starts of the split)."""
        st = self.starts(k, split)
        return self.gather(st[torch.randint(len(st), (batch,), generator=generator)], k)

    @staticmethod
    def load(path: str, device="cuda", gpu_budget_gb: float = 4.0, store_half=(), capacity: int | None = None,
             max_envs: int = 0):
        """Every chunk_<i>.pt of a dataset dir (in index order, consecutive in time) into one buffer. Storage is the GPU
        if the data fits gpu_budget_gb, else (pinned) CPU. Keys that are not per env (a chunk's "glob" (T, G) and
        "ramp" (T,)) are left out. max_envs > 0: only the first max_envs envs (to fit RAM)."""
        with open(os.path.join(path, "schema.json")) as f:
            schema = Schema.from_json(f.read())
        files = sorted(glob.glob(os.path.join(path, "chunk_*.pt")), key=lambda p: int(re.findall(r"(\d+)\.pt$", p)[0]))
        if not files:
            raise FileNotFoundError(f"no chunk_*.pt in {path}")
        heads = [torch.load(p, mmap=True, map_location="cpu") for p in files]
        T = sum(h["reset"].shape[0] for h in heads)
        n_all = heads[0]["reset"].shape[1]
        n_envs = min(max_envs, n_all) if max_envs > 0 else n_all
        heads = [{k: v[:, :n_envs] for k, v in h.items() if v.dim() >= 2 and v.shape[1] == n_all} for h in heads]
        first = heads[0]
        shapes = {k: tuple(v.shape[2:]) for k, v in first.items()}
        floats = sum((2 if k in store_half else 4) * v[0, 0].numel() for k, v in first.items() if k != "reset")
        need = (capacity or T) * n_envs * (floats + 1) / 2**30
        storage = device if torch.device(device).type == "cuda" and need <= gpu_budget_gb else "cpu"
        rb = Replay(shapes, n_envs, capacity or T, device, storage, store_half, schema)
        for h in heads:
            rb.extend(h)
        del heads
        return rb
