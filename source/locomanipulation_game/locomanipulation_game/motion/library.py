"""GPU-resident motion library and SuperMimic return-based reset sampler (pure PyTorch, no Isaac).

Used both inside `LocoManip-Marl-Pretrain-v0` (Isaac Lab) and inside `wm/` imagined rollouts
so real collection and imagined training share the exact same clip indexing and target tensors.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch


class ReturnSampler:
    """SuperMimic Appendix D.1 return-based reset sampler over fixed-duration timeline bins.

    Mixes:
      - 50% uniform across all valid bins
      - 40% softmax(-beta * G_b / G_max) favoring low-return bins
      - 10% proportional to historical softmax weight (keeps hard bins practiced after mastery)
    """

    def __init__(
        self,
        clip_starts: torch.Tensor,
        clip_lengths: torch.Tensor,
        fps: float = 100.0,
        bin_s: float = 1.0,
        min_tail_s: float = 1.0,
        beta: float = 25.0,
        ema: float = 0.05,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self.fps = float(fps)
        self.bin_frames = max(1, int(round(bin_s * fps)))
        self.min_tail = max(1, int(round(min_tail_s * fps)))
        self.beta = float(beta)
        self.ema = float(ema)

        # Build list of valid bin start frames (each bin belongs to a single clip).
        bin_clips: list[int] = []
        bin_starts: list[int] = []
        bin_ends: list[int] = []
        cs = clip_starts.cpu().tolist()
        cl = clip_lengths.cpu().tolist()
        for cid, (s, L) in enumerate(zip(cs, cl)):
            usable = max(1, L - self.min_tail)
            for off in range(0, usable, self.bin_frames):
                bin_clips.append(cid)
                bin_starts.append(s + off)
                bin_ends.append(s + min(off + self.bin_frames, usable))

        self.num_bins = len(bin_starts)
        self.bin_clip = torch.tensor(bin_clips, dtype=torch.long, device=self.device)
        self.bin_start = torch.tensor(bin_starts, dtype=torch.long, device=self.device)
        self.bin_end = torch.tensor(bin_ends, dtype=torch.long, device=self.device)

        # Running return estimate per bin (initialized at 0 -> uniform softmax initially)
        self.bin_return = torch.zeros(self.num_bins, dtype=torch.float32, device=self.device)
        self.bin_hist_weight = torch.full((self.num_bins,), 1.0 / self.num_bins, dtype=torch.float32, device=self.device)
        self.g_max = 1.0

    def probabilities(self) -> torch.Tensor:
        u = torch.full((self.num_bins,), 1.0 / self.num_bins, device=self.device)
        norm_g = (self.bin_return / max(self.g_max, 1e-6)).clamp(0.0, 2.0)
        logits = -self.beta * norm_g
        logits = logits - logits.max()
        soft = torch.softmax(logits, dim=0)
        hist = self.bin_hist_weight / self.bin_hist_weight.sum().clamp(min=1e-12)
        p = 0.50 * u + 0.40 * soft + 0.10 * hist
        return p / p.sum()

    def sample(self, n: int, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(clip_ids (n,), frame_ids (n,), bin_ids (n,))`."""
        probs = self.probabilities()
        bin_ids = torch.multinomial(probs, n, replacement=True, generator=generator)
        lo = self.bin_start[bin_ids]
        hi = self.bin_end[bin_ids]
        span = (hi - lo).clamp(min=1)
        u = torch.rand(n, device=self.device, generator=generator)
        frame_ids = lo + (u * span.float()).long().clamp(max=(span - 1).clamp(min=0))
        return self.bin_clip[bin_ids], frame_ids, bin_ids

    def update(self, bin_ids: torch.Tensor, returns: torch.Tensor) -> None:
        """Update EMA return statistics and historical softmax weight for completed episodes."""
        if len(bin_ids) == 0:
            return
        bin_ids = bin_ids.to(self.device)
        returns = returns.to(self.device, dtype=torch.float32)
        # Update g_max from observed returns
        rmax = float(returns.max().item())
        if rmax > self.g_max:
            self.g_max = rmax
        # Scatter-mean per bin
        counts = torch.zeros(self.num_bins, device=self.device)
        sums = torch.zeros(self.num_bins, device=self.device)
        counts.scatter_add_(0, bin_ids, torch.ones_like(returns))
        sums.scatter_add_(0, bin_ids, returns)
        hit = counts > 0
        mean_r = sums[hit] / counts[hit]
        self.bin_return[hit] = (1.0 - self.ema) * self.bin_return[hit] + self.ema * mean_r
        # Update historical softmax weight
        norm_g = (self.bin_return / max(self.g_max, 1e-6)).clamp(0.0, 2.0)
        logits = -self.beta * norm_g
        soft = torch.softmax(logits - logits.max(), dim=0)
        self.bin_hist_weight = 0.99 * self.bin_hist_weight + 0.01 * soft


class MotionLibrary:
    """Contiguous GPU tensor store of preprocessed 100 Hz motion clips."""

    def __init__(self, cache_path: str | Path, device: str | torch.device = "cpu"):
        self.cache_path = Path(cache_path)
        self.device = torch.device(device)
        d = torch.load(str(self.cache_path), map_location="cpu", weights_only=False)

        self.fps: float = float(d["fps"])
        self.dt: float = 1.0 / self.fps
        self.joint_names: list[str] = list(d["joint_names"])
        self.tracked_bodies: list[str] = list(d["tracked_bodies"])
        self.clip_names: list[str] = list(d["clip_names"])
        self.clip_sources: list[str] = list(d["clip_sources"])
        self.meta: dict = dict(d.get("meta", {}))

        self.clip_starts: torch.Tensor = d["clip_starts"].to(self.device, dtype=torch.long)
        self.clip_lengths: torch.Tensor = d["clip_lengths"].to(self.device, dtype=torch.long)
        self.clip_ends: torch.Tensor = self.clip_starts + self.clip_lengths
        self.num_clips: int = len(self.clip_starts)
        self.total_frames: int = int(d["joint_pos"].shape[0])

        self.root_pos_w: torch.Tensor = d["root_pos_w"].to(self.device)
        self.root_quat_wxyz: torch.Tensor = d["root_quat_wxyz"].to(self.device)
        self.root_lin_vel_w: torch.Tensor = d["root_lin_vel_w"].to(self.device)
        self.root_ang_vel_w: torch.Tensor = d["root_ang_vel_w"].to(self.device)
        self.joint_pos: torch.Tensor = d["joint_pos"].to(self.device)
        self.joint_vel: torch.Tensor = d["joint_vel"].to(self.device)
        self.cmd_vel: torch.Tensor = d["cmd_vel"].to(self.device)
        self.gait_phase: torch.Tensor = d["gait_phase"].to(self.device)
        self.foot_contact: torch.Tensor = d["foot_contact"].to(self.device)
        self.ee_pos_b: torch.Tensor = d["ee_pos_b"].to(self.device)
        self.ee_quat_b_xyzw: torch.Tensor = d["ee_quat_b_xyzw"].to(self.device)
        self.body_pos_b: torch.Tensor = d["body_pos_b"].to(self.device)
        self.body_rot_b: torch.Tensor = d["body_rot_b"].to(self.device)
        self.body_lin_vel_w: torch.Tensor = d["body_lin_vel_w"].to(self.device)

        # Fast frame -> clip lookup for safety & boundary clamping
        self.frame_to_clip = torch.empty(self.total_frames, dtype=torch.long, device=self.device)
        for cid in range(self.num_clips):
            self.frame_to_clip[self.clip_starts[cid] : self.clip_ends[cid]] = cid

        # Precompute indices of synthetic pre-pose clips for explicit engage sampling if desired
        self.synthetic_clip_ids = torch.tensor(
            [i for i, s in enumerate(self.clip_sources) if s == "synthetic"],
            dtype=torch.long,
            device=self.device,
        )

    def clamp_future_frame(self, clip_ids: torch.Tensor, frame_ids: torch.Tensor, offset: int) -> torch.Tensor:
        """Return `frame_ids + offset` clamped to each clip's valid `[start, end - 1]` range."""
        lo = self.clip_starts[clip_ids]
        hi = self.clip_ends[clip_ids] - 1
        return torch.clamp(frame_ids + int(offset), min=lo, max=hi)

    def ee_targets_xyzw(self, clip_ids: torch.Tensor, frame_ids: torch.Tensor, lookahead: int = 0) -> torch.Tensor:
        """Return `(N, 14)` pelvis-frame `[L_xyz, L_xyzw, R_xyz, R_xyzw]` at `frame_ids + lookahead`."""
        idx = self.clamp_future_frame(clip_ids, frame_ids, lookahead) if lookahead != 0 else frame_ids
        pos = self.ee_pos_b[idx]        # (N, 2, 3)
        quat = self.ee_quat_b_xyzw[idx] # (N, 2, 4)
        return torch.cat([pos, quat], dim=-1).reshape(-1, 14)

    def gait_phase_sin_cos(self, frame_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(sin(2pi*phi), cos(2pi*phi))`, each `(N, 2)`."""
        ang = 2.0 * math.pi * self.gait_phase[frame_ids]
        return torch.sin(ang), torch.cos(ang)

    def make_return_sampler(self, bin_s: float = 1.0, min_tail_s: float = 1.0) -> ReturnSampler:
        return ReturnSampler(
            self.clip_starts, self.clip_lengths, fps=self.fps, bin_s=bin_s, min_tail_s=min_tail_s, device=self.device
        )
