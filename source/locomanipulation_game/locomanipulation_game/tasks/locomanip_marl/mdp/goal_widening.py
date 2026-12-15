"""Performance-gated widening of the warm start's goal set (ArmTargetsCommandCfg.goal_widen, GoalWidenCfg).

The warm start draws arm goals only from the pool rows reached with the torso held, inside P14's orientation cones and
position box (warm_start_goal_torso_tol, warm_start_goal_cone_deg, warm_start_goal_box). On a fixed clock after the
gate (torso_range_scale) that set widened to the whole pool over 20k steps and the legs collapsed under it (PaperV2d:
falls .42 -> .86, cos .82 -> .67), while the same run with the set frozen held at the gate's level (the discriminator
branch PaperV2d_b_frozen57600). With goal_widen on, the set's scale moves in steps instead, on the legs' own record:

- every window_steps env steps (while eligible: the warm start over, the arms' residual and action_accel at full
  weight), the window's falls (the fell term's terminations) and new leg e-stop trips per env step, and the mean of
  the velocity command's tracking cos, are compared with a baseline;
- the baseline is the mean of the first baseline_windows judged windows at the starting scale, kept for the rest of
  the run (saved with the curriculum state, never refreshed: a moving baseline would let the legs degrade by steps);
- up by step while trips <= trip_ratio x and falls <= fall_ratio x the baseline's (and cos >= its - cos_margin);
  down by back_step once trips > back_trip_ratio x, falls > back_fall_ratio x (or cos < its - back_cos_margin);
  else hold. After a move (and at the start, or after a resume) the next skip_windows windows are not judged: the
  goals drawn before the move have to turn over first.

The rates count events per env step, not Episode_Termination/fell (the share of envs whose last episode ended in a
fall), which a resume biases for a whole episode length: every env restarts and none can time out for 300 s.

Plain torch, no Isaac Lab, so it can be tested on the CPU (evals/common/test_goal_widening.py).
"""

from __future__ import annotations

import math

import torch


class GoalWidening:
    """The scale (0: the warm start's goal set, 1: the whole pool) and the windows that move it. cfg: GoalWidenCfg
    (or any object with its fields)."""

    def __init__(self, cfg, scale: float = 0.0):
        self.cfg = cfg
        self.scale = float(scale)
        self.baseline: dict[str, float] | None = None
        self._base_windows: list[dict[str, float]] = []
        self._skip = int(cfg.skip_windows)
        self.last: dict[str, float] = {}  # the last judged window's rates and the decision (+1, 0, -1)
        self._zero_window()

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled)

    def _zero_window(self):
        self._steps = 0
        self._env_steps = 0
        self._falls = 0.0
        self._trips = 0.0
        self._cos_sum = 0.0
        self._cos_n = 0
        self._falls_t: torch.Tensor | None = None  # accumulated on the env's device: one sync per window
        self._trips_t: torch.Tensor | None = None

    def observe(self, falls, trips, num_envs: int, cos: float | None = None, eligible: bool = True) -> bool:
        """One env step: falls and new leg trips this step (counts, ints or 0-d tensors), the velocity command's
        latest tracking cos (None or nan: not judged on it). An ineligible step drops the window. True when a window
        was judged."""
        if not eligible:
            self._zero_window()
            return False
        self._falls_t = falls if self._falls_t is None else self._falls_t + falls
        self._trips_t = trips if self._trips_t is None else self._trips_t + trips
        self._steps += 1
        self._env_steps += int(num_envs)
        if cos is not None and not math.isnan(float(cos)):
            self._cos_sum += float(cos)
            self._cos_n += 1
        if self._steps < self.cfg.window_steps:
            return False
        self._judge()
        return True

    def _rates(self) -> dict[str, float]:
        n = max(self._env_steps, 1)
        return {"fall_rate": float(self._falls_t) / n, "trip_rate": float(self._trips_t) / n,
                "cos": self._cos_sum / self._cos_n if self._cos_n else float("nan")}

    def _judge(self):
        cfg = self.cfg
        rates = self._rates()
        self._zero_window()
        self.last = dict(rates, decision=0.0, judged=0.0)
        if self._skip > 0:
            self._skip -= 1
            return
        if self.baseline is None:
            self._base_windows.append(rates)
            if len(self._base_windows) >= cfg.baseline_windows:
                self.baseline = {k: _nanmean([w[k] for w in self._base_windows]) for k in rates}
                self._base_windows = []
            return
        self.last["judged"] = 1.0
        decision = self.decide(rates)
        if decision:
            step = cfg.step if decision > 0 else cfg.back_step
            new = min(max(self.scale + decision * step, 0.0), cfg.max_scale)
            if new != self.scale:
                self.scale = new
                self._skip = int(cfg.skip_windows)
            else:
                decision = 0
        self.last["decision"] = float(decision)

    def decide(self, rates: dict[str, float]) -> int:
        """+1 (widen), -1 (narrow) or 0 (hold) for a window's rates against the baseline."""
        cfg, base = self.cfg, self.baseline
        fall_ref = max(base["fall_rate"], cfg.rate_floor)
        trip_ref = max(base["trip_rate"], cfg.rate_floor)
        cos_ok = cos_bad = False
        if cfg.cos_margin >= 0 and not math.isnan(rates["cos"]) and not math.isnan(base["cos"]):
            cos_ok = rates["cos"] >= base["cos"] - cfg.cos_margin
            cos_bad = rates["cos"] < base["cos"] - cfg.back_cos_margin
        else:
            cos_ok = True
        if (rates["trip_rate"] > cfg.back_trip_ratio * trip_ref or rates["fall_rate"] > cfg.back_fall_ratio * fall_ref
                or cos_bad):
            return -1
        if (rates["trip_rate"] <= cfg.trip_ratio * trip_ref and rates["fall_rate"] <= cfg.fall_ratio * fall_ref
                and cos_ok):
            return 1
        return 0

    def state_dict(self) -> dict:
        return {"scale": self.scale, "baseline": dict(self.baseline) if self.baseline else None}

    def load_state_dict(self, state: dict | None):
        """A saved scale and baseline; without one (a run saved before this, or with goal_widen off: PaperV2d_b's)
        the scale stays where it is (0 while training) and the baseline is measured afresh. The windows restart,
        after skip_windows, either way."""
        if state:
            self.scale = float(state.get("scale", self.scale))
            self.baseline = dict(state["baseline"]) if state.get("baseline") else None
        self._base_windows = []
        self._skip = int(self.cfg.skip_windows)
        self._zero_window()

    def log(self, step_dt: float) -> dict[str, float]:
        """The scale, and the last window's rates (per env second) and decision, with the baseline's."""
        out = {"Curriculum/goal_widen_scale": self.scale}
        if self.last:
            out["Curriculum/goal_widen_fall_rate"] = self.last["fall_rate"] / step_dt
            out["Curriculum/goal_widen_trip_rate"] = self.last["trip_rate"] / step_dt
            out["Curriculum/goal_widen_cos"] = self.last["cos"]
            out["Curriculum/goal_widen_decision"] = self.last["decision"]
        if self.baseline:
            out["Curriculum/goal_widen_base_fall_rate"] = self.baseline["fall_rate"] / step_dt
            out["Curriculum/goal_widen_base_trip_rate"] = self.baseline["trip_rate"] / step_dt
            out["Curriculum/goal_widen_base_cos"] = self.baseline["cos"]
        return out


def _nanmean(values: list[float]) -> float:
    kept = [v for v in values if not math.isnan(v)]
    return sum(kept) / len(kept) if kept else float("nan")
