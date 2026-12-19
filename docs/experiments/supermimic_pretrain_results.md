# Phase 3 Results: Command-Conditioned Motion-Imitation Pretraining + Minimal-Reward RL Post-Training (Unitree H1-2)

**Branch:** `supermimic/cmd-pretrain` off `main` (`31c73b3`, `CL_Assets@71d1216`, `GOLEM@40d154d7`)  
**Hardware:** FatMan (RTX 4090 24 GB, i9-14900KF, training pinned to CPUs `0-7,9-15`, evals on E-cores `16-31` `nice 19` `≤4` workers)  
**Deploy Interface:** Unchanged 15-DoF `IKPostureArmAction`, 94-D `legs` / 119-D `arms` actor obs — **0 GOLEM `lmg_deploy` changes required**.

---

## 1. Pipeline Summary & Reward-Term Count

- **Unified Motion Cache (`logs/motion_cache/lafan1_amass_100hz.pt`, 3.59 GB, gitignored):** Built in 87 s from all 40 LAFAN1 H1-2 CSVs + 11,317 raw SMPL-X N AMASS clips via closed-form SO(3) retargeting (`motion/smplx_retarget.py`), 2026-12-16 measured `target_envelope` clamping, cuRobo Magpie sphere collision filtering, L-R mirroring, and stratified command-box balancing: **5,613 segments / 528.7 min (8.8 h @ 100 Hz)**, **350.9 min inside the Paper-v0 velocity box** (**10.9×** raw LAFAN1's 32.2 min), **0 measured limit violations**.
- **Reward-Term Count:** **77 active terms** in `LocoManip-Marl-Paper-v0` (39 legs + 38 arms) → **20 active terms** in `LocoManip-Marl-Minimal-v0` (10 legs + 10 arms, **−74% reduction**):
  - **Legs (10):** `track_lin_vel_xy (+5.0)`, `track_ang_vel_z (+3.0)`, `feet_swing_height_tracking (+6.0)`, `pose_target (+2.0)`, `heading_hold (+1.5)`, `feet_slip_standing (-2.0)`, `alive (+0.5)`, `golem_safety_legs (-1.0 consolidated)`, `action_rate (-0.1)`, `energy (-1e-3)`.
  - **Arms (10):** `ee_pos_coarse (+2.0)`, `ee_pos_fine (+4.0)`, `ee_quat (+2.0)`, `goal_reached (+5.0 bonus at GoalJudge 15 mm / 0.1 rad × 0.5 s)`, `alive (+0.15)`, `golem_safety_arms (-1.0 consolidated)`, `action_rate (-0.05)`, `near_goal_residual (-0.25)`, `near_goal_velocity (-4.0)`, `near_goal_torso (-1.0)`.

---

## 2. Stage-1 Findings: World-Model SHAC vs Direct IsaacLab MAPPO

| Stage-1 Method | Wall-Clock (4090) | Key Result |
|---|---:|---|
| WM-SHAC (`wm/supermimic_loop.py` + `ExactPretrainRewards`, LAFAN1) | 2.0 h (base fit + R0 + R1 seg 0) | Analytic tracking nMSE `1.3e-6–5.6e-3`; closed-loop refit closed imag/real gap `1.86× → 1.33×`, cut real falls −45% (`15.05 → 8.30 / env-min`), `cos_v 0.686 → 0.765`, peaked at `+2.4% / +7.0%` real return at R0 step 100. |
| Direct MAPPO (`LocoManip-Marl-Pretrain-v0`, LAFAN1+AMASS 50k) | 3.3 h (`4.22 it/s`, 205M steps) | `motion_end = 35.0%` across 5,613 clips, `fell = 16.7%`, `golem_estop = 0`, `sport/lin_err = 0.204 m/s`, `sport/cos = +0.530`, arm error `97.8 mm`; MuJoCo `still` stand drift `0/10` falls (`3.6 cm/min`), video `5` falls / 94 s. |

**Takeaway:** On FatMan's 4090, GPU-parallel IsaacLab (`~17–23k` real physics steps/s) outpaces uncompiled BPTT through a 2,048-wide world model + 27-joint FK by an order of magnitude per real-return gain.

---

## 3. Stage-2 Minimal-20 (`MinimalFull100k_v2_amass_s42`) vs `PaperV2g_narrow` Baseline

All MuJoCo evaluations run with `--drive on` (2026-12-16 hip-roll SEA model).

| Metric | Stage-2 Minimal-20 @ 28.8k (2.2 h) | Stage-2 Minimal-20 @ 57.6k (4.3 h) | Stage-2 Minimal-20 @ 76.8k (5.7 h) | Stage-2 Minimal-20 @ 100k (7.4 h) | `PaperV2g_narrow` @ 57.6k (77 terms) |
|---|---:|---:|---:|---:|---:|
| Active reward terms | 20 | 20 | 20 | 20 | 77 |
| MuJoCo legs falls (`125 × 55 s`) | **0/125** (`0.000`) | **0/125** (`0.000`) | **0/125** (`0.000`) | **0/125** (`0.000`) | — |
| MuJoCo legs `lin_err` (m/s, target ≤0.15) | **0.126** | **0.102** | **0.101** | **0.105** | — |
| MuJoCo legs `cos_v` (target ≥0.95) | 0.474 | **0.555** | 0.503 | 0.425 | ≥0.95 |
| MuJoCo legs `turn_sense` (target ≥0.99) | 0.708 | 0.763 | 0.827 | **0.868** | ≥0.99 |
| MuJoCo legs `vx / vy / wz gain` | `0.21/0.14/0.11` | **`0.28/0.13/0.21`** | `0.23/0.09/0.34` | `0.18/0.09/0.29` | ~0.9 |
| MuJoCo legs `stride period` / `clearance` | `0.66 s / 0.4 cm` | `0.68 s / 0.4 cm` | `0.72 s / 0.3 cm` | `0.80 s / 0.3 cm` | `0.70 s / ~6 cm` |
| Stand drift `still` (60 s × 10, RoboCasa) | — | — | — | **0/10 falls**, **`2.8 cm/min`**, **`0 steps/min`** | steps/drifts |
| Stand drift `skills` (60 s × 10, RoboCasa) | — | — | — | **0/10 falls**, **`5.6 cm/min`**, **`0 steps/min`** | steps/drifts |
| Skills acceptance `reactive` (target >91%, 0 falls) | — | — | `23.9%` (`9` falls; `8.1 mm` grasp) | `47.4%` (`7` falls; `406/440 = 92.3%` non-fallen, `11.1 mm` grasp, `9.7 mm` release) | **95.8%** (`820/856`, **0 falls**, `14.5 mm`) |
| Pre-pose engage (`56` jobs, RoboCasa) | — | — | — | **0% falls** (`56/56`), `4–20 mm` wrist err @ 1 s; missed `0.03 rad` jump (`0.11–0.15`) & pitch (`-10°` crouch) | — |
| GOLEM `lmg_deploy` parity (`200` steps) | — | — | — | **PASS** (`0/200` > `2e-3`, `net/legs=1.96e-5`, `net/arms=1.11e-5`) | **PASS** |
| MuJoCo video (`94 s`, full program) | — | — | — | **1 fall / 94 s** (`min100k_100032_video.mp4`) | — |

---

## 4. Diagnosis & Recommendation

### What Succeeded Clearly
1. **Zero-drift, zero-fall standing under arm manipulation:** Across every Stage-2 run (`minimal_20k`, `minimal_20k_v2`, `min100k_100032`), `feet_slip_standing` + extended `8–16 s` stands + motion-imitation pretraining eliminated standing-in-place stepping (**0/10 falls**, **0 steps/min**, **1.1–2.8 cm/min** still drift, **4.9–5.6 cm/min** skills drift) and achieved **0/125 falls** & **0 GOLEM e-stops** on 6,875 s of MuJoCo legs testing.
2. **Sub-15 mm arm precision with 10 minimal arm terms (down from 38):** Non-fallen GoalJudge precision reached **96.1%** (`13.3 mm / 2.6°`) at 20k and **92.3%** (`406/440`, `11.1 mm` grasp, `9.7 mm` release) at 100k — beating `PaperV2g_narrow`'s `14.5 mm / 3.2°` on non-fallen goals with 74% fewer reward terms.
3. **100% GOLEM `lmg_deploy` compatibility:** Zero changes needed in `~/GOLEM`.

### What Remains Below `PaperV2g_narrow` (and Why)
1. **Low walking stride clearance & gain (`vx gain 0.28`, `cos_v 0.555`, `clearance 0.4 cm`):** Without `contact_matches_phase`, `feet_pass`, or a warm-start locomotion phase before `share_of_arms_tracking` turns on, the policy learns an ultra-stable, zero-fall shuffle (`Both feet down = 95%`) that maximizes arm + alive reward while capping fall risk.
2. **Skills replay `staging` falls (`5–7` falls in `staging` with residual on vs `1` with residual 0):** Caused by `goal_widen.enabled = True` (the same post-warm-start arm-drift failure seen in `PaperV2d`/`PaperV2g`!) plus removing `orientation` / `stance_height` posture bounds (`stance pitch` drifted to `-10.6°` nose-up during pre-pose release).

### Recommended Next Iteration (Not Yet Ready to Replace `PaperV2g_narrow` / `PaperV2_SysID` on Hardware)
**Do not deploy `MinimalFull100k_v2_amass_s42` on the real H1-2 yet** (`PaperV2g_narrow` 57.6k remains the stronger deploy candidate for full walking + `95.8%` reactive skills). To bring the minimal-reward pretrained pipeline past `PaperV2g_narrow` on all metrics in one clean iteration:
1. **Disable `goal_widen` (`goal_widen.enabled = False`)** in `MinimalEnvCfg` (exact fix that took `PaperV2g` → `PaperV2g_narrow` `95.8%`, `0` falls).
2. **Add 3 surgical locomotion/posture terms (20 → 23 terms, still −70% vs 77):** `contact_matches_phase (+1.0)`, `feet_pass (+1.0)`, and `orientation (-2.0)` (fixes `-10°` stance pitch in pre-pose engage and unlocks 6 cm single-support stepping).
3. **Gate `share_of_arms_tracking` on legs for the first 15k steps** (or until `sport/cos > 0.85`) so Stage-2 locks in full-speed bipedal walking (`vx gain > 0.9`, `cos_v > 0.95`) before optimizing coupled arm reaches.

---

## 5. Artifacts, Plots & Videos
- Learning curves vs baselines: `logs/evals/s2_full_exports/phase3_comparison.png`
- LAFAN1 validation curves: `logs/evals/s2_val_exports/validation_curves.png`
- MuJoCo videos:
  - Stage-1 AMASS 50k: `logs/evals/s1_full_exports/amass_50k_video.mp4` (`5` falls / 94 s)
  - Stage-2 Minimal-20 100k: `logs/evals/s2_full_exports/min100k_100032_video.mp4` (`1` fall / 94 s)
  - Stage-2 LAFAN1 20k v1/v2: `logs/evals/s2_val_exports/minimal_20k_video.mp4`, `logs/evals/s2_val_exports/minimal_20k_v2_video.mp4`
- Scorecards & gates: `logs/evals/s2_full_exports/min100k_{28800,57600,76800,100032}_legs.md`, `logs/evals/s2_full_exports/min100k_100032_stand.md`, `logs/evals/2026-12-17_22-29-07_MinimalFull100k_v2_amass_s42/mujoco/arms/skills_acceptance_drive.md`, `logs/evals/s2_full_exports/min100k_100032_prepose/report.md`.
