"""The ALMI baseline in the MuJoCo scorecards: ALMI's released lower-body policy on the legs of our MuJoCo robot.

ALMI (Shi et al., "Adversarial Locomotion and Motion Imitation for Humanoid Policy Learning", TeleHuman/ALMI-Open)
released one RL policy: Data_Collection/mujoco/policy_lstm_12800.pt, its third-iteration lower-body policy (TorchScript,
LSTM state inside), with the MuJoCo script that runs it (Data_Collection/mujoco/save_trajectory_data.py). No upper-body
policy and no deployment code were released: in that script the upper body follows reference joint angles by PD.

AlmiMujoco is MarlMujoco (the scorecards' sim: our H1-2 model, the same robot as ALMI's 21-joint model but for the
wrists it fixes and 0.6 kg of hands) with the legs and the torso driven as that script drives them:

  observation (65)   pelvis angular velocity x 0.25, gravity in the pelvis frame, the velocity command x (2, 2, 0.25),
                     21 joint angles less ALMI's default pose (legs, torso, 4 joints per arm: shoulder pitch, roll,
                     yaw, elbow), their speeds x 0.05, the last action, sin of each leg's phase (0.8 s stride, both
                     0 under a command of norm < 0.1); no noise, as in ALMI's script
  action (12)        leg joint targets = ALMI's default pose + 0.25 x action, at 50 Hz (every second 100 Hz step of
                     the sim), held between; ALMI's PD gains on the legs and the torso, every 2 ms physics step
  torso              held at ALMI's default (0 rad) with ALMI's gain, as its script holds it

The upper body is not ALMI's (none was released):
  an arms scorecard  the arms' base controller alone (the IK Upper baseline's arms, our gains): wrist-pose goals
                     through IK and PD, the nearest thing to ALMI's script, which tracks reference joint angles by PD
  a legs scorecard   (no arms policy) the arms held at ALMI's own default arm pose with ALMI's arm gains, the wrists
                     at 0 rad

An ALMI "export" is one of our exports (the goal pool, the arms' base controller and the command sampler the other
rows are scored on) with ALMI's policy beside it and the stride the scorer windows over set to ALMI's 0.8 s:

    python -m evals.mujoco.almi export --base <an export folder of ours> --policy <policy_lstm_12800.pt> --out <dir>

The scorecards run unchanged on it; `legs` and `arms` are evals.mujoco.legs.get_scorecard and
evals.mujoco.arms.get_scorecard with the sim swapped for AlmiMujoco when the legs' export holds ALMI's policy:

    python -m evals.mujoco.almi legs --export <dir> --training_commands --reward_share 0 --out <base>
    python -m evals.mujoco.almi arms --checkpoint <run>/checkpoints/<policy>_<N>.pt --legs_checkpoint same --ik_only \
        --reward_share 0 --out <base>          # <run>'s export_<N> under logs/evals/<run>/mujoco/exports is <dir>
    python -m evals.mujoco.almi check --export <dir>      # constant commands: speeds reached, falls
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # the repo root
from evals.mujoco import runner as R  # noqa: E402
from evals.mujoco.sim import ALL_NAMES, TORSO, MarlMujoco  # noqa: E402

POLICY_FILE = "almi_lower.pt"
# ALMI's Data_Collection/mujoco/configs/h1_2_21dof.yaml: its 21 joints in our joint order (ours names ALMI's
# elbow_pitch "elbow"; ALMI fixes our wrist_roll, wrist_pitch and wrist_yaw)
JOINTS = [ALL_NAMES.index(n) for n in ALL_NAMES[:13] + [f"{s}_{j}_joint" for s in ("left", "right") for j in
                                                         ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]]
KP = np.array([200, 200, 200, 300, 40, 40] * 2 + [300] + [120, 120, 120, 80] * 2, float)
KD = np.array([2.5, 2.5, 2.5, 4, 2, 2] * 2 + [3] + [2, 2, 2, 1] * 2, float)
DEFAULT = np.array([0, -0.4, 0, 0.8, -0.4, 0] * 2 + [0] + [0.4, 0.2, 0, 0.3, 0.4, -0.2, 0, 0.3], float)
ANG_VEL_SCALE, DOF_VEL_SCALE, ACTION_SCALE = 0.25, 0.05, 0.25
CMD_SCALE = np.array([2.0, 2.0, 0.25])
CONTROL_DT = 0.02    # s: ALMI's policy rate (simulation_dt 0.002 x control_decimation 10)
STRIDE_S = 0.8       # s: its gait clock's period
STAND_NORM = 0.1     # its clock stands under a command of this norm


class AlmiPolicy:
    """ALMI's exported lower-body policy: obs (65,) -> action (12,), its LSTM state kept inside the TorchScript."""

    def __init__(self, path: str | Path):
        self.net = torch.jit.load(str(path), map_location="cpu").eval()

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.net(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy().astype(float)

    def reset_state(self):
        self.net.hidden_state.zero_()
        self.net.cell_state.zero_()


class AlmiMujoco(MarlMujoco):
    """MarlMujoco with the legs and the torso under ALMI's lower-body policy (module docstring). settings: one of
    our exports' (the arms' base controller, the goal pool, the command's low-pass)."""

    def __init__(self, policy: AlmiPolicy, settings: dict, physics: str = "isaac", arms_hold_zero: bool = False):
        super().__init__({}, settings, physics=physics, arms_hold_zero=arms_hold_zero)
        self.actors = {"almi": policy}
        self.every = int(round(CONTROL_DT / self.policy_dt))
        if abs(self.every * self.policy_dt - CONTROL_DT) > 1e-9 or abs(self.m.opt.timestep - 0.002) > 1e-9:
            raise ValueError("ALMI's policy runs at 50 Hz over 2 ms physics steps: the sim's rates do not divide into it")
        if float(self.default[TORSO]) != DEFAULT[12]:
            raise ValueError("the export's torso angle is not ALMI's (0 rad): the arms' kinematics assume the export's")
        self.default = self.default.copy()
        self.default[:13] = DEFAULT[:13]          # the pose a reset starts from: ALMI's legs
        self.kp, self.kd = self.kp.copy(), self.kd.copy()
        held = JOINTS if arms_hold_zero else JOINTS[:13]   # no arms controller: ALMI's arm gains hold its arm pose
        self.kp[held], self.kd[held] = KP[:len(held)], KD[:len(held)]
        self.arm_rest = np.zeros(len(ALL_NAMES))
        self.arm_rest[JOINTS[13:]] = DEFAULT[13:]
        self.action = np.zeros(12)

    def reset(self, rng: np.random.Generator):
        super().reset(rng)
        if self.arms_hold_zero:  # the arms start where they are held: ALMI's default arm pose, the wrists at 0
            import mujoco
            idx = self.arm_idx
            self.d.qpos[self.qadr[idx]] = self.arm_rest[idx] + rng.uniform(-0.05, 0.05, len(idx))
            mujoco.mj_forward(self.m, self.d)
            self.start_episode()

    def start_episode(self):
        super().start_episode()
        self.action = np.zeros(12)

    def observations(self) -> dict[str, np.ndarray]:
        d = self.d
        qw, qx, qy, qz = d.qpos[3:7]
        gravity = np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])
        cmd = self.observed_cmd()
        if np.linalg.norm(cmd) < STAND_NORM:
            phase = np.zeros(2)
        else:
            p = (self.steps * self.policy_dt % STRIDE_S) / STRIDE_S
            phase = np.array([p, (p + 0.5) % 1.0])
        return {"almi": np.concatenate([
            d.qvel[3:6] * ANG_VEL_SCALE, gravity, cmd * CMD_SCALE, d.qpos[self.qadr[JOINTS]] - DEFAULT,
            d.qvel[self.vadr[JOINTS]] * DOF_VEL_SCALE, self.action, np.sin(2 * np.pi * phase)])}

    def step(self, obs: dict):
        """One 100 Hz step of the sim: ALMI's policy acts on every second one, its targets held between."""
        if self.steps % self.every == 0:
            self.action = self.actors["almi"](obs["almi"])
        self.process_actions(np.zeros(12), np.zeros(self.n_up))  # the arms: their base controller, or held
        self.applied[self.leg_idx] = DEFAULT[:12] + ACTION_SCALE * self.action
        self.applied[TORSO] = DEFAULT[12]
        if self.arms_hold_zero:
            self.applied[self.arm_idx] = self.arm_rest[self.arm_idx]
        self.physics_step()
        self.steps += 1
        self._filter_command()
        self._update_arm_command()
        return self.observations()


_make_sim = R.make_sim


def make_sim(settings, legs_export, arms_export, plant, pinned=False, hold_zero=False, share=None):
    """runner.make_sim, with AlmiMujoco when the legs' export holds ALMI's policy."""
    if legs_export is None or not (Path(legs_export) / POLICY_FILE).is_file():
        return _make_sim(settings, legs_export, arms_export, plant, pinned=pinned, hold_zero=hold_zero, share=share)
    if arms_export is not None or pinned:
        raise SystemExit("[almi] ALMI's legs run with the arms' base controller alone (--ik_only) or the arms held")
    return AlmiMujoco(AlmiPolicy(Path(legs_export) / POLICY_FILE), settings, physics=plant, arms_hold_zero=hold_zero)


def export(base: str, policy: str, out: str):
    """An ALMI export: base's settings, goal pool and deploy yaml, ALMI's policy, the scorer's stride ALMI's."""
    import yaml
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(base):
        if name.endswith(".yaml") or name.endswith(".npz"):
            shutil.copy(os.path.join(base, name), os.path.join(out, name))
    shutil.copy(policy, os.path.join(out, POLICY_FILE))
    path = os.path.join(out, "export.yaml")
    cfg = yaml.safe_load(open(path))
    cfg["gait_period"] = STRIDE_S
    cfg["almi"] = {"policy": os.path.abspath(policy), "settings_from": os.path.abspath(base)}
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"[almi] wrote {out}: {POLICY_FILE}, {os.path.basename(base)}'s settings and goal pool, gait_period {STRIDE_S}")


def check(export_dir: str, seconds: float, plant: str):
    """Constant commands on our robot: the mean velocity reached after 5 s, the pelvis height, falls."""
    from evals.mujoco import common as C
    settings = C.load_deploy_cfg(export_dir)
    for cmd in ([0, 0, 0], [0.5, 0, 0], [0.7, 0, 0], [-0.5, 0, 0], [0, 0.3, 0], [0, 0.5, 0], [0, 0, 0.5], [0, 0, 1.0],
                [0.3, 0.2, 0.4]):
        sim = make_sim(settings, export_dir, None, plant, hold_zero=True)
        sim.reset(np.random.default_rng(0))
        R.reset_actors(sim)
        obs, vel, fell_at = sim.observations(), [], None
        for k in range(int(seconds / sim.policy_dt)):
            sim.vel_cmd = np.array(cmd, float)
            obs = sim.step(obs)
            vel.append(R.yaw_frame_velocity(sim))
            if R.fell(sim):
                fell_at = k * sim.policy_dt
                break
        v = np.array(vel)[int(5 / sim.policy_dt):]
        mean = v.mean(0) if len(v) else np.full(3, np.nan)
        print(f"cmd {cmd}: mean vx {mean[0]:+.3f} vy {mean[1]:+.3f} wz {mean[2]:+.3f} | pelvis z {sim.root()[0][2]:.3f}"
              f" | fell at {fell_at}")


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("legs", "arms", "export", "check"):
        print(__doc__)
        return 2
    mode, sys.argv = sys.argv[1], [sys.argv[0]] + sys.argv[2:]
    if mode == "export":
        p = argparse.ArgumentParser()
        p.add_argument("--base", required=True)
        p.add_argument("--policy", required=True)
        p.add_argument("--out", required=True)
        a = p.parse_args()
        export(a.base, a.policy, a.out)
        return 0
    if mode == "check":
        p = argparse.ArgumentParser()
        p.add_argument("--export", required=True)
        p.add_argument("--seconds", type=float, default=20.0)
        p.add_argument("--plant", default="isaac")
        a = p.parse_args()
        check(a.export, a.seconds, a.plant)
        return 0
    R.make_sim = make_sim  # the scorecards' jobs build their sim through runner.make_sim (forked workers inherit it)
    if mode == "legs":
        from evals.mujoco.legs import get_scorecard
    else:
        from evals.mujoco.arms import get_scorecard
    return get_scorecard.main()


if __name__ == "__main__":
    sys.exit(main())
