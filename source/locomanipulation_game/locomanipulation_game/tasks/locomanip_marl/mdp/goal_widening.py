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
  goals drawn before the move have to turn over first;
- after the start and after a resume, no window counts until the envs' episode-age mix has filled in
  (warmup_age_tol): a resume restarts every env at once, and a baseline or window measured on young episodes alone
  is not the legs' steady record;
- <log_dir>/goal_widen.yaml, read at each window's end, overrides any GoalWidenCfg field it names while training,
  and set_scale: <s> / rebaseline: <n> set the scale or drop the baseline once per new value.

The rates count events per env step, not Episode_Termination/fell (the share of envs whose last episode ended in a
fall), which a resume biases for a whole episode length: every env restarts and none can time out for 300 s.

Plain torch, no Isaac Lab, so it can be tested on the CPU (evals/common/test_goal_widening.py).
"""

from __future__ import annotations

import math
import os

import torch


class GoalWidening:
    """The scale (0: the warm start's goal set, 1: the whole pool) and the windows that move it. cfg: GoalWidenCfg
    (or any object with its fields)."""

    SPECIAL = ("set_scale", "rebaseline")  # override-file keys applied once per new value

    def __init__(self, cfg, scale: float = 0.0):
        self.cfg = cfg
        self.scale = float(scale)
        self.baseline: dict[str, float] | None = None
        self.overrides_path: str | None = None  # <log_dir>/goal_widen.yaml (the env sets it while training)
        self._applied: dict[str, float] = {}  # the special override values already applied (saved with the state)
        self.last: dict[str, float] = {}  # the last window's rates, the decision (+1, 0, -1), judged / warm flags
        self._restart_windows()

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled)

    def _restart_windows(self):
        """The start, or a resume: the age warm-up (if on), then skip_windows, then (no baseline) the baseline."""
        self._base_windows: list[dict[str, float]] = []
        self._skip = int(self.cfg.skip_windows)
        self._warm = self.cfg.warmup_age_tol >= 0
        self._warm_steps = 0
        self._prev_age: float | None = None
        self._stable = 0
        self._zero_window()

    def _zero_window(self):
        self._steps = 0
        self._env_steps = 0
        self._cos_sum = 0.0
        self._cos_n = 0
        # accumulated on the env's device: one sync per window
        self._sums: dict[str, torch.Tensor | float] = {}

    def _add(self, key: str, value):
        if value is not None:
            self._sums[key] = value if key not in self._sums else self._sums[key] + value

    def observe(self, falls, trips, num_envs: int, cos: float | None = None, eligible: bool = True, age=None,
                falls_young=None, envs_young=None) -> bool:
        """One env step: falls and new leg trips this step (counts, ints or 0-d tensors), the velocity command's
        latest tracking cos (None or nan: not judged on it), the envs' mean episode age (s; the warm-up's), and the
        falls among and the number of the young envs (episode age < the env's split; logged only). An ineligible
        step drops the window. True at a window's end."""
        if not eligible:
            self._zero_window()
            return False
        self._add("falls", falls)
        self._add("trips", trips)
        self._add("age", age)
        self._add("falls_young", falls_young)
        self._add("envs_young", envs_young)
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
        n, steps = max(self._env_steps, 1), max(self._steps, 1)
        get = lambda k: float(self._sums[k]) if k in self._sums else float("nan")  # noqa: E731
        young, falls_young = get("envs_young"), get("falls_young")
        old = n - young if not math.isnan(young) else float("nan")
        return {"fall_rate": get("falls") / n, "trip_rate": get("trips") / n,
                "cos": self._cos_sum / self._cos_n if self._cos_n else float("nan"),
                "age": get("age") / steps,
                "fall_rate_young": falls_young / young if young and young > 0 else float("nan"),
                "fall_rate_old": (get("falls") - falls_young) / old if old and old > 0 else float("nan")}

    def _judge(self):
        cfg = self.cfg
        self._apply_overrides()
        rates = self._rates()
        steps = self._steps
        self._zero_window()
        self.last = dict(rates, decision=0.0, judged=0.0, warm=0.0)
        if self._warm:
            self.last["warm"] = 1.0
            self._warm_steps += steps
            age, prev = rates["age"], self._prev_age
            stable = (prev is not None and not math.isnan(age) and not math.isnan(prev)
                      and abs(age - prev) <= cfg.warmup_age_tol * max(prev, 1e-6))
            self._stable = self._stable + 1 if stable else 0
            self._prev_age = age
            if self._stable >= cfg.warmup_stable_windows or self._warm_steps >= cfg.warmup_max_steps:
                self._warm = False
            return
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

    def _apply_overrides(self):
        """<log_dir>/goal_widen.yaml: any GoalWidenCfg field it names, and set_scale / rebaseline once per new
        value (a resumed run that finds the same values does not apply them again: they are saved with the state)."""
        path = self.overrides_path
        if not path or not os.path.isfile(path):
            return
        import yaml

        try:
            with open(path) as f:
                values = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError) as error:
            print(f"[WARN] {path}: {error}")
            return
        for key, value in values.items():
            if key in self.SPECIAL:
                if self._applied.get(key) == value:
                    continue
                self._applied[key] = value
                if key == "set_scale":
                    self.scale = min(max(float(value), 0.0), self.cfg.max_scale)
                    self._skip = int(self.cfg.skip_windows)
                    print(f"[INFO] goal widening: scale set to {self.scale:.2f} ({path})")
                else:
                    self.baseline, self._base_windows = None, []
                    self._skip = int(self.cfg.skip_windows)
                    print(f"[INFO] goal widening: baseline dropped, measured again ({path})")
            elif hasattr(self.cfg, key):
                if getattr(self.cfg, key) != value:
                    print(f"[INFO] goal widening: {key} {getattr(self.cfg, key)} -> {value} ({path})")
                    setattr(self.cfg, key, value)
            else:
                print(f"[WARN] {path}: no GoalWidenCfg field {key}")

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
        return {"scale": self.scale, "baseline": dict(self.baseline) if self.baseline else None,
                "applied": dict(self._applied)}

    def load_state_dict(self, state: dict | None):
        """A saved scale and baseline; without one (a run saved before this, or with goal_widen off: PaperV2d_b's)
        the scale stays where it is (0 while training) and the baseline is measured afresh. The windows restart
        either way: the age warm-up (every env restarts at a resume), then skip_windows."""
        if state:
            self.scale = float(state.get("scale", self.scale))
            self.baseline = dict(state["baseline"]) if state.get("baseline") else None
            self._applied = dict(state.get("applied") or {})
        self._restart_windows()

    def log(self, step_dt: float) -> dict[str, float]:
        """The scale, and the last window's rates (per env second) and decision, with the baseline's."""
        out = {"Curriculum/goal_widen_scale": self.scale}
        if self.last:
            out["Curriculum/goal_widen_fall_rate"] = self.last["fall_rate"] / step_dt
            out["Curriculum/goal_widen_trip_rate"] = self.last["trip_rate"] / step_dt
            out["Curriculum/goal_widen_cos"] = self.last["cos"]
            out["Curriculum/goal_widen_decision"] = self.last["decision"]
            out["Curriculum/goal_widen_warm"] = self.last["warm"]
            out["Curriculum/goal_widen_age"] = self.last["age"]
            out["Curriculum/goal_widen_fall_rate_young"] = self.last["fall_rate_young"] / step_dt
            out["Curriculum/goal_widen_fall_rate_old"] = self.last["fall_rate_old"] / step_dt
        if self.baseline:
            out["Curriculum/goal_widen_base_fall_rate"] = self.baseline["fall_rate"] / step_dt
            out["Curriculum/goal_widen_base_trip_rate"] = self.baseline["trip_rate"] / step_dt
            out["Curriculum/goal_widen_base_cos"] = self.baseline["cos"]
        return out


def _nanmean(values: list[float]) -> float:
    kept = [v for v in values if not math.isnan(v)]
    return sum(kept) / len(kept) if kept else float("nan")
