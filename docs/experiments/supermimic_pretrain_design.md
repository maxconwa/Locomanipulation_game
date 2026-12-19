# Command-Conditioned Motion-Imitation Pretraining + Minimal-Reward RL Post-Training for Unitree H1-2

**Branch:** `supermimic/cmd-pretrain` (branched off `LMG main` @ `31c73b3`, `third_party/CL_Assets` @ `71d1216`, `GOLEM main` @ `40d154d7`)  
**Target hardware:** FatMan (RTX 4090 24 GB, Intel Core i9-14900KF)  
**Status:** Phase 1 Approved — **finalized decisions locked in (2026-12-16); proceeding to Phase 2 implementation**

---

## Executive Summary

`LocoManip-Marl-Paper-v0` currently relies on **78 configured reward terms** (77 active + 2 env-level penalties) to sculpt locomotion gait, stance posture, arm settling, and safety from scratch. Recent 2026-12-14 to 12-16 runs highlighted four structural pain points: (1) post-gate goal widening destabilizing the arms (`PaperV2d`, `PaperV2g`; frozen-narrow peaked at 57.6k), (2) standing drift / in-place stepping under arm motion (4–8 s training stands, no foot-slip term), (3) 0.5–0.8 rad first-step leg-target jumps at pre-pose engage (`0216_paper15dof_engage{2,3}`), and (4) ~50 mm / 0.2 rad arm precision versus GOLEM's 15 mm / 0.1 rad target.

This document specifies a two-stage training pipeline that runs natively on the **2026-12-16 SysID physics** (`CL_Assets@71d1216`) and preserves **100% deploy parity** with GOLEM's `lmg_deploy` (15-DoF unlocked torso + `IKPostureArmAction` base controller):

1. **Stage 1 — Command-Conditioned Motion-Imitation Pretraining (`LocoManip-Marl-Pretrain-v0` + SuperMimic WM-SHAC via `wm/`):** Trained on unified retargeted human motion (**LAFAN1** + **internal AMASS `h12_amass`** from the 5070, with L-R mirroring, 0.6× walk time-stretching, natural upright knees ~0.30 rad, and pre-pose transition clips). The **actors** observe *only* the exact deployed interface (`legs`: 94-D, `arms`: 119-D) with commands extracted from the reference motion—heading-frame `(vx, vy, ω)`, contact-aligned `gait_phase`, and pelvis-frame wrist poses (50/50 short-lookahead + discrete stance-frame holds). Training runs via **SuperMimic world-model SHAC (`wm/`)** with XSoma-style analytic FK/tracking rewards, `H=50` (0.5 s) + `trunc=32` critic bootstrap, 50/50 deterministic/noisy collection, and guarded real-Isaac checks in `wm/loop.py` (with the registered Isaac env also runnable directly under MAPPO for cross-checks).
2. **Stage 2 — Minimal-Reward RL Post-Training (`LocoManip-Marl-Minimal-v0`):** Loads the pretrained actors and observation scalers onto `PaperV2_SysID`'s exact command distribution (25/30/15/15/15 velocity mix, 15-DoF stance-frame SysID arm goal pool, `goal_widen.enabled=true`, friction floor `0.1`, $\lambda \sim U[0,1]$ reward sharing, extended stand holds), cuts the active reward from **77 terms down to 19 active terms** (9 legs + 10 arms, a **75% reduction**), skips the warm-start actor freeze (using a brief 2k-step critic warmup), and anchors the policy to the frozen Stage-1 actor with a decaying KL regulariser (`0.05 -> 0.002` legs gated `0.2×` during crouch; `0.02 -> 0.0` arms).

```mermaid
flowchart LR
    M["Motion Data<br/>(LAFAN1 + internal AMASS<br/>100Hz, SysID limits, L/R mirror,<br/>natural knees + prepose transitions)"] --> E["Command & Phase Extractor<br/>(vx, vy, wz; contact phase;<br/>pelvis-frame EE hybrid holds)"]
    E --> S1["Stage 1: Pretraining<br/>LocoManip-Marl-Pretrain-v0<br/>SuperMimic WM-SHAC (wm/)<br/>Analytic FK/Rewards + H=50 + Guarded Loop<br/>Deployed Actor Obs (94D / 119D)"]
    S1 -->|"Load actors + obs scalers<br/>(fresh 140D 2-head critics)"| S2["Stage 2: Post-Training<br/>LocoManip-Marl-Minimal-v0<br/>PaperV2_SysID Cmd Mix & Arm Pool<br/>19-term Minimal Reward<br/>+ Decaying KL Anchor (0.002 L / 0 A)"]
    S2 --> EV["Deploy Gate & Evals<br/>Scorecards, Skills >91%,<br/>Stand Drift, Engage Cells,<br/>lmg_deploy Parity"]
```

---

## 1. Survey of Prior Art and Existing Codebase

### 1.1 SuperMimic (arXiv:2610.28480)
- **Imitation objective:** Uses BeyondMimic's dense whole-body tracking reward (6 exponential kernels: tracked body position `σ=0.3 m`, orientation `σ=0.4 rad`, linear velocity `σ=1.0 m/s`, angular velocity `σ=3.14 rad/s`, root position `σ=0.3 m`, root orientation `σ=0.4 rad`, plus action smoothness `-0.1` and soft joint limits `-2.0`). Self-collision penalty is removed because deterministic imagined rollouts eliminate stochastic noise-hacking.
- **World model & BPTT:** A single deterministic residual MLP (`3×2048`) predicts normalized state deltas $\hat{s}_{t+1} = f_\omega(\hat{s}_t, a_t, \xi)$ conditioned on episode-constant domain-randomization context $\xi$, fit on $k=8$ autoregressive replay windows (FIFO buffer, 1000 steps/env, 4096 envs, action noise $\mathcal{N}(0, 0.1^2)$). Policy improvement rolls out $H=32$ imagined steps (0.64 s at 50 Hz), re-adding observation noise outside the world model, using soft survival weights $c_{t+1} = c_t(1 - \hat{d}_{t+1})$ and SHAC-style critic bootstrapping ($\gamma=0.99$, GAE $\lambda=0.95$, no target network). Return-based reset sampling over 1 s clip bins concentrates resets on hard frames.
- **Command conditioning & downstream task RL (Appendix B & G — key empirical finding):** SuperMimic structures its policy as per-interface encoders $z = \text{enc}_{\theta,i}(g_i, o) \in [-1,1]^{32}$ feeding a shared decoder $a = \text{dec}_\theta(z, o)$. In §4.5 / Appendix G, it directly compares:
  1. **Reference-command distillation:** velocity encoder trained on the motion-tracking reward using reference-extracted commands (centered 25-frame mean of root velocity in the heading frame).
  2. **RL downstream encoder:** velocity encoder trained on a **minimal 6-term velocity-tracking reward** (linear vel, yaw rate, action smoothness, joint limit, torso sideways lean, torso roll/pitch rate + fall termination) over 50% reference commands + 50% uniform box commands, with a `0.1` MSE latent-alignment loss toward the motion encoder on reference-command rollouts.
  - **Result:** The RL encoder beat pure distillation on **650 of 672** step responses (median relative steady-state error **0.16 vs 0.49**) and avoided all 7 fast-turn falls where reference data was sparse. **This directly validates our two-stage design: imitation pretraining provides the natural motor prior, while simple-reward RL post-training on the full command box (with a regulariser toward the prior) is essential for uniform command accuracy and out-of-distribution robustness.**

### 1.2 XMimic & XSoma (arXiv:2611.20452)
- Accelerates SuperMimic motion tracking (XMimic: all 40 LAFAN1 clips on G1 in 0.86 min on 4×H100) and rough-terrain velocity locomotion (XSoma: 0.77 min) by compiling the entire loop + MuJoCo Warp in JAX/XLA and pipelining actors/learners across GPUs.
- **Algorithmic lessons that transfer directly to PyTorch / Isaac Lab:**
  1. **Analytic everything except dynamics (XSoma §II.C):** Leave *only* rigid-body dynamics to the neural world model; compute FK (feet/wrists), observations, rewards, and terminations analytically on imagined states.
  2. **50/50 deterministic/noisy collection:** All-noise collection caused the deterministic policy to sink into a crouch and fall in up to 61% of eval episodes; making half the envs collect deterministically eliminated this failure mode.
  3. **Straight-through hard termination:** Hard $d \in \{0,1\}$ in the forward return with a sigmoid-clearance gradient in backward, plus resampling commands at 50% of imagined rollout starts.

### 1.3 Existing `wm/` Package on `LMG main` (`31c73b3`)
- Located at `source/locomanipulation_game/locomanipulation_game/wm/` and `scripts/wm/`.
- Implements SuperMimic + SHAC-style world-model RL directly on `LocoManip-Marl-Paper-v0`:
  - `env_hooks.py` / `state_spec.py`: `WMRecorder` wraps `LocoManipMarlEnv` without editing task files, logging full Markov state `s`, compact DR `xi`, exogenous command draws `exo`, clean obs `o`, per-term rewards `r`, and 6-D GOLEM e-stop margins.
  - `model.py`: `3×2048` LayerNorm+SiLU residual dynamics trunk with kind-aware state updates (angle wrapping, quaternion `exp(delta)`, straight-through bools), unshared `GroupedMLP` heads (`detach_heads=True` during fit), plus **exact differentiable analytic overrides** (`dls_hint.py` for 15-DoF IK, `ExactArmTarget`, `exact_buffers.py`, `ExactRewards`).
  - `imagine.py` / `train_policy.py` / `actors.py`: Loads skrl's exact `LSTMGaussianPolicy` + `MultiHeadValue` + `RunningStandardScaler` (checkpoints export directly to `lmg_deploy`), rolls out $H=100$ (1.0 s at 100 Hz) with truncated BPTT (`trunc=32`), re-adds `ObsNoise` + stateful torso IMU / encoder `SensorNoise`, uses straight-through `floor0` reward sharing, trust-region MSE on burn-in data, and a survival-weighted KL/MSE anchor to a frozen reference policy.
  - `loop.py` / `scripts/wm/supermimic_loop.py`: Closed-loop collect → refit → improve with periodic real Isaac checks (revert on fall/return trip, early refit on imagined/real gap, on-policy recollection).
- **Status & gap:** Open-loop BPTT exploited model error and fell everywhere; the guarded closed loop reached +2–3% real return over its PPO start by round 2 and is paused. Crucially, `wm/` has **zero motion-clip imitation code** (no clip loader, no tracking rewards, no return-based reset sampling), and modeling the full 100 Hz `Paper-v0` plant (explicit PD + hip-roll SEA + 0–20 ms delay + 15-DoF IK + 77 reward terms) from scratch in a neural surrogate remains fragile.

### 1.4 What `amass_s1` Was (and Prior LAFAN1 AMP Runs)
- **Origin of `amass_s1`:** Produced by `h12_train` (`h12_train.scripts.train_imitation`) on **`remotes/origin/archive/supermimic`** (`7abb9e6`, Nov 18 2026; `b175f1c`, Nov 23 2026) and cross-checked in Isaac Lab on **`remotes/origin/pretraining`** (`9550675..3a320bd`).
- **Setup & results:**
  - **Simulator:** 50 Hz `mjlab` / MuJoCo-Warp (`dt=0.005`, `decimation=4`), 5,120 envs, 320k iters (26.4 h on RTX 5070 Ti), 13,578 GMR-retargeted AMASS clips (`tools/amass/`).
  - **Two agents:** Legs (12 DoF) + upper body (torso + 14 arms = 15 DoF), **direct joint-position targets** (`default + scale * a`, **no IK base controller**), `MultiEncoderAE` (`2048-1024-512-256` -> 32-D tanh latent -> decoder), single-frame 87-D proprio + multi-frame reference window goals, SuperMimic BPTT ($H=32$) through one shared world model.
  - **Learned:** Strong Stage-1 motion tracking (`0.057 m` pelvis-relative body error, 498.5/500 ep length, 0/40 falls in nominal Isaac cross-check). `h12_train` also prototyped a Stage-2 `train_commands.py` freezing Stage-1 decoders and training new command encoders (`[vx, vy, wz]` + 18-D pelvis-frame tool poses) via 25% clip segments (`0.1` latent BC) + 75% sampled box commands.
  - **Why `amass_s1` cannot drop into `Paper-v0` / `lmg_deploy`:** Runs at 50 Hz (not 100 Hz), uses `h12_train` gains/scales/stance rather than sport-mode PD + 2026-12-16 SysID dynamics/limits/hip-roll SEA/20 Hz `dq` low-pass/0–20 ms delay, lacks the GOLEM position e-stop penalty (added only in the 20k-iter `amass_s1_golem_aware` fine-tune), has no skrl LSTM actors or reward-share $\lambda$, and its export format is refused by `lmg_deploy`.
- **Prior LAFAN1 AMP attempts (`8e2c8b6`, `b952ba5`):** Resampled LAFAN1 to 100 Hz with left-right mirroring (to cancel LAFAN1's curved capture room). Every AMP variant (`AmpWalk`, `AmpStyleOnly`, `AmpRsi`, `AmpAirTime`) suffered discriminator saturation, foot skating (16–25 cm/s slide, 80% load), or lopsided standing (~17° pelvis roll, 64–66% left-foot load), leading to AMP being dropped.

### 1.5 Summary: What Transfers to Our New Two-Agent Pipeline
| Source | Transfers Directly | Does Not Transfer (Avoid) |
|---|---|---|
| **SuperMimic** | BeyondMimic tracking kernels; return-based reset sampling; Stage-1 imitation → Stage-2 simple-reward RL + anchor (§4.5/App. G) | 50 Hz MuJoCo-Warp `MultiEncoderAE` incompatible with `lmg_deploy` LSTM format |
| **XMimic / XSoma** | Analytic FK/rewards/terminations; 50/50 deterministic/noisy collection (if WM used); command resampling | Dropping critic (unsafe for 15-DoF crouch/push recovery) |
| **`wm/` on main** | Skrl-native checkpoint/scaler handling (`wm/actors.py`); KL anchor loss (`wm/train_policy.py`); optional Phase-2b WM acceleration | Open-loop BPTT on full 77-term `Paper-v0` reward/IK state |
| **`amass_s1` & `tools/amass/`** | Two-agent tracking reward split (legs=pelvis+6 leg bodies; arms=torso+upper bodies+grasp frames); kinematic filter thresholds; L-R mirroring; GOLEM e-stop penalties from step 0 | 50 Hz `mjlab` plant, pre-SysID limits/dynamics, no IK parity |
| **Prior LAFAN1 AMP** | 30→100 Hz spline resampling + L-R mirroring to fix curved walks | Discriminator/AMP rewards (skating & lopsided stance) |

---

## 2. Motion Data Analysis & Preprocessing

### 2.1 Quantitative Inventory of LAFAN1 H1-2 (`data/lafan1_retargeting_h1_2/`)
Verified directly across all **40 CSV clips** (`30 fps`, **264,705 frames = 147.06 min = 2.45 h**). Each row has **34 floats**: `root_xyz (3)`, `root_quat_xyzw (4)`, and **27 joints in exact Unitree motor order** (slots 0–26, matching `CL_Assets/robots/h1_2/joint_limits.yaml`).

> **Metadata gotcha:** `meta_data/info.json` describes G1's 29-joint layout and `dataset_infos.json` parsed a G1 numeric row as headers. Ignore both JSON files; parse headerless 34-column CSVs per `SOURCE.md` and `README.md`.

| Category | Clips | Total (min) | In Vel Box (`\|vx\|,\|vy\|≤0.5, \|wz\|≤1.0`) | Upright (`z≥0.70, tilt≤25°`) & In Vel Box |
|---|---:|---:|---:|---:|
| `walk` | 12 | 48.26 | 16.13 min (33.4%) | 9.85 min (20.4%) |
| `dance` | 8 | 25.38 | 9.62 min (37.9%) | 8.96 min (35.3%) |
| `run` | 4 | 16.09 | 1.35 min (8.4%) | 1.21 min (7.5%) |
| `fallAndGetUp` | 6 | 15.58 | 6.75 min (43.3%) | 2.34 min (15.0%) |
| `fight` | 3 | 12.25 | 2.42 min (19.7%) | 1.94 min (15.9%) |
| `jumps` | 3 | 12.22 | 3.44 min (28.1%) | 2.69 min (22.0%) |
| `sprint` | 2 | 9.10 | 4.74 min (52.1%) | 3.25 min (35.7%) |
| `fightAndSports` | 2 | 8.17 | 2.52 min (30.9%) | 1.92 min (23.4%) |
| **Total** | **40** | **147.06** | **46.97 min (31.9%)** | **32.16 min (21.9%)** |

### 2.2 Command-Space Coverage & Style Audit
1. **Velocity command box gaps (upright frames):**
   - **Standing** (`|v| ≤ 0.05 m/s, |wz| ≤ 0.05 rad/s`): **3.14 min** (2.1%)
   - **Pure forward** (`0.1 ≤ vx ≤ 0.5`): **2.85 min** (1.9%) — most LAFAN1 walking is faster (`vx > 0.5 m/s`: **48.36 min = 32.9%**)
   - **Pure backward** (`-0.5 ≤ vx ≤ -0.1`): **0.82 min** (0.6%) — severe shortage
   - **Pure lateral** (`|vy| ∈ [0.1, 0.5]`): **2.17 min** (1.5%)
   - **Turn in place** (`|wz| ∈ [0.2, 1.0]`): **4.56 min** (3.1%)
   - **Short contiguous segments:** Strictly filtering to upright + Paper-v0 velocity box fragments clips into **3,928 segments** with **median length 0.20 s** (mean 0.49 s); only **185 segments ≥ 2 s** (11.9 min) and **55 segments ≥ 4 s** (5.8 min, max 11.0 s), because humans accelerate rapidly through `[0.1, 0.5]` m/s toward ~1.1 m/s cruising speed.
2. **Upper-body workspace coverage (Pinocchio FK on `CL_Assets/ros_assets/h1_2_magpie.urdf`, `grasp_frame` at `[0.232, 0.0, 0.0006]` in `wrist_yaw_link`):**
   - Upright frames inside Paper-v0 pinch box (`x:[0.05,0.65], y:[-0.20,0.65], z:[-0.28,0.85]`): **71.7% L / 73.3% R** (both: **55.2%**).
   - Satisfying both position box AND orientation cone (`pitch ∈ [-45°, 89°]`, `|heading| ≤ 90°`): **65.6% L / 68.2% R** (both: **48.5%**).
   - Forward reaches (`x > 0.35 m`): 33.5% L / 27.8% R; tabletop height (`z ∈ [-0.15, 0.15]`): 31.9% L / 30.5% R.
   - Missing in LAFAN1: deliberate slow, held two-handed tabletop reaches and deep crouch-to-reach (handled by Stage-2 RL on Paper-v0's arm pool).
3. **Style & posture defects:**
   - **Hunched/crouched walk clips:** `walk3_subject5` (median pelvis pitch `-45.1°`, `z_med=0.79 m`), `walk4_subject1` (`-42.8°`, 45.6% e-stop violations), `walk3_subject3` (`-25.5°`, `|p|95=77.7°`, 40.5% e-stop).
   - **Floor/fall/kneel clips:** All 6 `fallAndGetUp*` clips (`z_min=0.06–0.19 m`, `|p|95=83–96°`, 24–52% e-stop), plus floor/kneel parts of `jumps1_subject2`, `walk3_subject1`, `walk3_subject4`.
   - **Straight-legged standing:** Upright standing frames have median knee angle **0.257 rad** (mean 0.301 rad, **47.5% < 0.25 rad**, **12.4% < 0.15 rad**) vs Paper-v0's bent-knee `default_joint_pos` (`0.697 rad`, `STANCE_PELVIS_HEIGHT = 0.9798 m`). This is both a visual win (human-like upright stand) and an engineering trade-off for pre-pose engage parity (see Open Question #3).
   - **Curved walking paths:** LAFAN1's capture room biases walking trajectories into left curves; left-right mirroring is mandatory.
4. **Measured joint-limit violations (`CL_Assets@71d1216`, 2026-12-15 stops):**
   Because Unitree retargeted LAFAN1 on `h1_2_wo_hand.urdf` (wider nominal stops), raw frames violate our robot's measured limits:
   - Beyond **hard stops:** `left_knee` 4.45%, `right_knee` 3.95%, `left_shoulder_roll` 1.42%, `right_shoulder_roll` 0.80%, `left_hip_roll` 0.73%.
   - Beyond **GOLEM e-stops:** `left_hip_roll` **6.44%**, `left_knee` 4.61%, `right_knee` 4.09%, `left_shoulder_roll` 1.60%, `right/left_wrist_pitch` 1.11%/1.03%, `right/left_ankle_pitch` 0.63%/0.38%.
   - Beyond **target clip:** `left_hip_roll` 7.41%, `right_hip_roll` 4.67%, `right/left_ankle_roll` 4.18%/3.31%.
5. **Magpie gripper feasibility & ground contact:**
   - Foot sole height (`ankle_roll_link + [0,0,-0.045]`): virtually zero floor penetration (`< -0.05 m` is 0.0% across all walk/dance/run/sprint/jump clips), with a consistent `+0.4–1.5 cm` float that per-clip vertical grounding removes cleanly.
   - Gripper self-collision risk: because `h1_2_wo_hand.urdf` lacks the 23.2 cm Magpie grippers, **1.70%** of upright frames bring left/right `grasp_frame` within `< 0.12 m` (**0.53% < 0.08 m**) and **0.24%** bring a gripper inside torso radius `< 0.16 m`.

### 2.3 Preprocessing Pipeline (Stored Under `logs/motion_cache/`, Never Committed)
> **License compliance:** LAFAN1 is **CC BY-NC-ND 4.0**; raw AMASS is non-commercial / no redistribution. All resampled, clamped, mirrored, and FK-annotated `.npz`/`.pt` files live strictly under `logs/motion_cache/` (gitignored) or `/tmp`. Nothing derived is ever committed to LMG. SOMA retarget outputs (`~/SOMA/output/unitree_h12`) are **strictly excluded** (NVIDIA eval-only license).

1. **Resample 30 Hz → 100 Hz:** Cubic spline on root `xyz` and 27 joints; hemisphere-consistent SLERP/cubic-spline on root quaternion `wxyz`; Savitzky-Golay / analytic spline derivatives for `qdot` and `root_vel`.
2. **Ground alignment:** Shift `root_z` per clip so the 5th-percentile lowest foot sole height equals `0.0 m`.
3. **Measured limit clamping & velocity filter (`CL_Assets@71d1216`):** Clamp all 27 joints to `position_envelope(golem_estop)` (2° inside measured stops; ankles 2°+0.02; arms ≥0.101 rad inset) *before* computing FK and velocities; mask frames with `|qdot_j| > 0.9 * dq_estop_j`.
4. **Magpie gripper self-collision check:** Evaluate cuRobo spheres (`h1_2_magpie_curobo.yml`) per frame; mask colliding frames (dilated by ±0.15 s).
5. **Style & uprightness segment filter (solved fragmentation!):**
   - Drop hunched/floor clips/frames: require `pelvis_z ∈ [0.72, 1.15] m`, `pelvis_tilt ≤ 20°`, `|pelvis_pitch| ≤ 18°`, minimum contiguous segment length `≥ 2.0 s`.
   - **Do NOT hard-chop at `|vx| ≤ 0.5 m/s`**, which destroys continuity (0.20 s median). Instead:
     - Keep upright locomotion segments up to `|vx| ≤ 1.2 m/s, |vy| ≤ 0.7 m/s, |wz| ≤ 1.5 rad/s` (~55 min clean raw before mirroring) so the policy learns full natural gait cycles without chopping strides, AND
     - Add **0.6× time-stretched copies** of clean `walk1/2/3` segments (`0.7–1.0 m/s → 0.42–0.60 m/s`) to densify the `[0.2, 0.5] m/s` Paper-v0 band with kinematically smooth, lower-acceleration strides, AND
     - Add **synthetic standing + calm pre-pose transition clips** (~10% sampling weight: static upright stands and slow-base arm-reaching motions generated from Paper-v0's IK pool & pre-pose offsets) so Stage 1 explicitly covers 10–15 s still stands and pre-pose engage poses!
6. **Left-right mirroring:** Exact H1-2 bilateral mirror (swap L/R legs and arms; negate `hip_yaw`, `hip_roll`, `ankle_roll`, `torso_joint`, `shoulder_roll`, `shoulder_yaw`, `wrist_roll`, `wrist_yaw`; negate root `y`, `roll`, `yaw`). Doubles usable clean data (~110+ min before time-stretch) and removes LAFAN1's left-turn bias.

### 2.4 Should We Add AMASS?
- **Value:** AMASS (`~/Downloads/amass` on 5070, 35 GB raw SMPL; internal use only) gave `amass_s1` 13,578 diverse clips covering slow walking, backward walking, sidestepping, prolonged standing manipulation, and crouching—precisely LAFAN1's thinnest cells (0.82 min backward, 2.85 min slow forward, 3.14 min standing). Moreover, `origin/archive/supermimic:tools/amass/` already contains a tested GMR→H1-2 pipeline.
- **Cost:** Needs copying/retargeting (unless `data/motions/h12_amass` already exists on the 5070), re-clamping to 2026-12-16 measured limits, resampling 50→100 Hz, and non-commercial provenance tracking (policies trained on AMASS inherit non-commercial restrictions).
- **Recommendation:** **Validate end-to-end on LAFAN1 + L-R mirroring + time-stretch + synthetic stand/reach first** (already on FatMan, zero retargeting delay, ~1–2 days to full Stage-1 + Stage-2 results). Add internal AMASS in Phase 2b if Stage-1 backward/lateral/crouch coverage visibly bottlenecks Stage-2 quality. (See Open Question #2.)

---

## 3. Command Extraction from Reference Motions

### 3.1 Lower-Body Velocity Commands `(vx, vy, ω)` & Contact-Aligned Gait Phase
Given a 100 Hz preprocessed clip $(p_w(t), q_w(t), q(t))$:
1. **Heading-frame root velocity:**
   - Extract heading yaw $\psi(t) = \text{atan2}(R_{10}(t), R_{00}(t))$ (matching `yaw_quat` in `mdp/commands.py`).
   - Rotate world linear velocity into heading frame: $v_{xy}^{\text{raw}}(t) = R_z(-\psi(t))\, \dot{p}_{xy}(t)$, and $\omega_z^{\text{raw}}(t) = \dot{\psi}_{\text{unwrapped}}(t)$.
2. **Zero-phase stride-band filtering:**
   - Deployed commands are step functions passed through a 1st-order low-pass filter (`command_filter_tau = 0.5 s`, cutoff $f_c \approx 0.32\text{ Hz}$). Raw human root velocity has ~1.5–2 Hz intra-stride oscillation.
   - Apply a **centered (zero-phase) 51-frame (`0.51 s`) Savitzky-Golay / boxcar-Gaussian smoothing window** (clamped at clip edges, matching SuperMimic Appendix G's 0.5 s centered mean) to obtain $c^{\text{ref}}(t) = (\bar{v}_x(t), \bar{v}_y(t), \bar{\omega}_z(t))$. Zero-phase filtering prevents command-lag bias during accelerations/turns while matching the exact bandwidth of `tau = 0.5 s` low-passed commands.
   - Zero out tiny drift below `zero_cmd_eps = 0.03` when both feet are stationary so standing frames present exact `[0, 0, 0]`.
3. **Contact-aligned `gait_phase` (critical for phase ambiguity!):**
   - `legs` observes `gait_phase` (`sin(2π φ_L), sin(2π φ_R)`) and `gait_phase_cos` (4 dims).
   - If we fed a fixed arbitrary `0.7 s` clock during Stage-1 imitation, it would be out of phase with the reference clip's actual footsteps, making leg pose tracking ambiguous!
   - Instead, during Stage-1 preprocessing, detect left/right foot-contact intervals from reference sole height (`z_sole < 0.025 m`) and sole speed (`v_sole < 0.15 m/s`), and fit a continuous piecewise-linear phase $\phi_L(t), \phi_R(t) \in [0, 1)$ per stride (`[0, 0.55)` stance, `[0.55, 1.0)` swing; `0.0` during double-stance stands). Feeding `sin/cos(2π φ)` into the existing 4 `gait_phase` dims resolves foot-step phasing **without changing a single observation dimension**. In Stage 2 and deployment, `ModalVelocityCommand`'s standard 0.7 s gait clock takes over seamlessly.

### 3.2 Upper-Body End-Effector Commands in the Pelvis Frame
- **Exact deploy convention:** Run Pinocchio FK on `third_party/CL_Assets/ros_assets/h1_2_magpie.urdf` after limit clamping to extract left and right **`wrist_yaw_link`** poses `(x, y, z, qx, qy, qz, qw)` (`qw ≥ 0`) in the **pelvis frame** (`ee_targets`, 14-D). Because `left/right_grasp_frame` sits rigidly at `GRASP_OFFSET = (0.231991, 0.0, 0.000625)` m (`rpy = 0`) in `wrist_yaw_link`, pelvis-frame `wrist_yaw_link` pose is bijective with pelvis-frame `grasp_frame` pose and matches `mdp.arm_targets_in_root_xyzw` and `lmg_deploy` bit-for-bit.
- **Continuous tracking vs. discrete goal-like holds (design decision):**
  - *Pure continuous frame-by-frame EE targets* (`ee_targets[t] = FK(q_ref[t])`) keep `wrist_errors` artificially tiny (~1–3 cm) at every step; the arm policy never experiences discrete 20–40 cm goal switches, never learns deceleration/settling, and fights `IKPostureArmAction`'s 2 rad/s trajectory planner.
  - *Pure long 4–8 s static holds* contradict dynamic reference-motion arm tracking on walking/dance clips.
  - **Chosen design — Hybrid Lookahead + Discrete Stance-Frame Holds:**
    - **50% of Stage-1 envs (Continuous / Short-Lookahead Mode):** `ee_targets[t] = FK(q_ref[t + Δ])` with small lookahead `Δ = 0.05 s` (5 steps). Teaches continuous whole-body coordination, natural walking arm swing, and pelvis-arm inertial coupling.
    - **50% of Stage-1 envs (Discrete Goal-Hold Mode):** Every `τ_hold ~ U(1.0, 3.0) s` (aligned to arm-velocity minima where available, else sampled at `t + τ_hold`), snapshot the reference wrist pose into the **stance frame** and hold it fixed in the stance frame (re-expressed into the live pelvis frame every 100 Hz step, identical to `ArmTargetsCommand`!). During these holds, the **legs** keep full reference tracking while the **arms** receive pose-tracking reward toward the held target (plus gentle reference null-space regularization on elbow/torso). This exposes the arms LSTM and `IKPostureArmAction` to real step jumps, synchronized trajectories, and settling holds right inside Stage 1.
    - In **Stage 2**, 100% of arm goals switch to Paper-v0's exact discrete stance-frame goal pool (4–8 s holds + 25% short segments + 10% rest).

---

## 4. Pretraining Formulation (Stage 1)

### 4.1 Method Comparison & Choice (Finalized: SuperMimic WM-SHAC First)
| Formulation | Pros for H1-2 `Paper-v0` | Cons / Risks | Decision |
|---|---|---|---|
| **A. SuperMimic World-Model SHAC (`wm/`) with XSoma-Style Analytic Tracking** | 10–15× faster imagined rollouts & low-variance analytic gradients (proven on `amass_s1`); reuses `wm/` skrl LSTM actor/scaler compatibility, `dls_hint="exact"`, `ExactArmTarget`, and guarded closed-loop `wm/loop.py`; scales smoothly when internal AMASS (`h12_amass`) is added. | Higher exploitation risk on 100 Hz SEA + IK dynamics — mitigated by: (1) XSoma-style **analytic** FK/tracking rewards/terminations on predicted physics states (zero reward-head hacking), (2) shorter horizon `H = 50` (0.5 s) + SHAC `trunc = 32` critic bootstrap, (3) 50/50 deterministic/noisy collection, (4) real-Isaac trip checks + revert + on-policy recollection in `wm/loop.py`. | **Primary Stage-1 Trainer (Approved)** |
| **B. Direct Command-Conditioned Tracking MAPPO in Isaac Lab** | Zero model exploitation; exact 100 Hz SysID physics; identical `LocoManip-Marl-Pretrain-v0` env. | Slower wall-clock on large motion libraries (~4 h for 60k LAFAN1 steps). | **Built-in Sanity Cross-Check & Fallback** (same env!) |
| **C. Teacher-Student (Privileged Reference Teacher → Deployed Student via DAgger)** | Teacher sees $K=10$ future reference frames so it tracks acrobatic motions cleanly. | Extra distillation stage; causal student cannot anticipate uncommanded future turns. | **Optional Upgrade** if contact-aligned `gait_phase` hits a tracking ceiling |
| **D. AMP / Adversarial Style Rewards** | No paired command extraction needed. | Empirically failed in this repo (`8e2c8b6`, `b952ba5`): discriminator saturation, 16–25 cm/s foot skating, 17° lopsided standing roll. | **Rejected** |

### 4.2 Observation Restriction & Privileged Critic Split
- **Actors (`legs`: 94-D, `arms`: 119-D) — 100% identical to `Paper-v0` / `lmg_deploy`:**
  - `legs` (94-D): `base_ang_vel(3)`, `projected_gravity(3)`, `velocity_commands(3)` (extracted $\bar{v}_x,\bar{v}_y,\bar{\omega}_z$), `ee_targets(14)` (extracted pelvis-frame wrists), `joint_pos(27)`, `joint_vel(27)`, `gait_phase(2)`, `gait_phase_cos(2)` (contact-derived), `actions(12)`, `reward_share(1)` (drawn $\lambda_{\text{legs}} \sim U[0,1]$).
  - `arms` (119-D): `ProprioCfg(77)`, `actions(15)` (integrated residual), `wrist_poses(14)`, `wrist_errors(12)`, `reward_share(1)` ($\lambda_{\text{arms}} \sim U[0,1]$).
  - Zero reference-frame leaks into actor observations; exact same sensor noise, IMU 8 Hz low-pass, 20 Hz `dq` Butterworth low-pass, and encoder offsets as `Paper-v0`.
- **Privileged Critic (`critic`: 140-D + ~95-D reference state = ~235-D):**
  - Appends noise-free reference features: current + 2 future reference frames (`+0.1 s, +0.3 s`) of reference root height/pitch/roll/vel, reference joint positions (`27`), and current body/EE tracking errors.
  - **Automatic handoff to Stage 2:** `RecurrentMAPPO.load()` (`recurrent.py:265-285`) already detects a `state_preprocessor` dimension mismatch (`235 != 140`), automatically drops `(value, state_preprocessor, optimizer)`, and cleanly loads the pretrained `policy` + `observation_preprocessor` for both agents!

### 4.3 Two-Agent Split, IK Base Controller, and Stage-1 Tracking Objective
- **Keep `IKPostureArmAction` (15-DoF with torso) for MVP (vs. Direct 15-DoF Ablation):**
  - **Why Keep-IK is recommended for MVP:** (1) Zero `lmg_deploy` changes (`controller.py` refuses exports without `arm_ik` and `use_torso: true`), so `parity.py`, `gate.py`, and `skills_acceptance.py` work out of the box; (2) preserves the analytical DLS IK + gravity-offset + pose-integral precision floor needed to hit 15 mm / 0.1 rad under 1 kg payloads and 15 N wrist pushes; (3) Stage-1 arms residual learns natural human null-space posture (elbow-out) and dynamic pelvis-coupling compensation on top of IK, while the legs learn natural locomotion and stance under real moving-arm inertia.
  - **Fallback/Ablation (IK-Replace):** Replacing `IKPostureArmAction` with direct 15-DoF `BoundedJointPositionAction` simplifies dynamics (especially for a future `wm/` accelerator) and removes the 2 rad/s trajectory cap, but requires a new GOLEM `lmg_deploy` PR and risks losing the 15 mm precision floor. Surfaced as **Open Question #4**.
- **Stage-1 Imitation Reward (BeyondMimic / `amass_s1`-style, two-agent split):**
  - **Legs own terms (7 terms):**
    1. `ref_root_vel` (`exp(-‖v_xy - v_ref‖²/0.25²) + exp(-(wz - wz_ref)²/0.4²)`, w=2.0) — *shared task term*
    2. `ref_pelvis_pose` (pelvis height `σ=0.10 m` + orientation `σ=0.25 rad`, w=1.5)
    3. `ref_leg_joints` (`exp(-mean(q_leg - q_ref_leg)²/0.25²)`, w=2.0) + `ref_leg_bodies` (6 leg bodies pos `σ=0.15 m`, vel `σ=0.8 m/s`, w=2.0)
    4. `ref_foot_contact` (matches reference foot contact mask + penalizes stance-foot slip velocity `‖v_foot_xy‖² * I[contact]`, w=1.0 / -2.0)
    5. `golem_position` (-40), `golem_velocity` (-10), `golem_torque` (-10), `self_collision` (-1) — GOLEM safety from step 0!
    6. `action_rate` (-0.1) + `energy` (-1e-3).
  - **Arms own terms (6 terms):**
    1. `ref_ee_pose` (both `grasp_frame` pos `σ=0.10 m` & fine `σ=0.02 m` + ori `σ=0.25 rad` in pelvis frame — toward continuous ref in Mode A or held goal in Mode B, w=3.0) — *shared task term*
    2. `ref_upper_joints` (`exp(-mean(q_upper - q_ref_upper)²/0.35²)`, w=1.0, active in Mode A / light 0.2 null-space weight in Mode B)
    3. `golem_position` (-20), `golem_velocity` (-10), `golem_torque` (-10), `self_collision` (-1)
    4. `action_rate` (-0.05).
  - **Resets & Terminations:** Reference-State Initialization (RSI) with SuperMimic's **return-based reset sampling** over 1 s clip bins (50% uniform, 40% softmax on low return, 10% historical hard-bin replay), plus 15% pre-pose/engage resets on stationary stand clips. Early termination on fall (`|roll|>0.8`, `|pitch|>1.0`, pelvis contact, or `|z - z_ref| > 0.25 m`).
  - **SysID physics & DR:** Full 2026-12-16 SysID plant (`CL_Assets@71d1216`, measured armatures, 27-joint mode-1 friction DR, hip-roll SEA `J~U(0.07,0.14)`, `k~U(1200,2600)`, `JOINT_VEL_LOWPASS_HZ=20.0`, 0–20 ms delay, `gravcomp=0` grippers). Ramp SEA compliance & DR gently over the first 10k steps so early motion tracking locks in quickly.
  - **No warm-start freeze in Stage 1:** Both actors train jointly from step 0 (`goal_ramp = 1.0`, `residual_gain = 1.0`) because dense reference tracking stabilizes both bodies immediately.

### 4.4 Teacher-Student Split (If Needed as Fallback)
If Stage-1 direct command-conditioned MAPPO plateaus above `0.10 m` mean body position error on LAFAN1 (or when scaling to full AMASS):
1. Train a **Privileged Teacher** with the same Stage-1 task, appending $K=5$ future reference frames (`0.05..0.5 s`) to the actor observations (optionally accelerated via `wm/` BPTT on pure rigid-body dynamics).
2. Distill into the exact deployed 94-D / 119-D `LSTMGaussianPolicy` students via online **DAgger** (10k–20k steps in Isaac Lab, MSE on deterministic action means + 10% Stage-1 RL reward), then proceed identically into Stage 2.

---

## 5. Post-Training Formulation (Stage 2)

### 5.1 Task Setup (`LocoManip-Marl-Minimal-v0`)
Subclasses `LocoManipMarlEnvCfg` (`LocoManip-Marl-Paper-v0`) with the **exact same**:
- Velocity command distribution (`25%` stand, `30%` uniform box `[-0.5,0.5]×[-0.5,0.5]×[-1,1]`, `15%` pure x, `15%` pure y, `15%` pure turn; `tau=0.5 s` low-pass), with **extended stand duration** (`resampling_time_range` kept 4–8 s for moving, `stand_time_range = (8.0, 16.0)` s for stands to directly kill long-stand drift!).
- 15-DoF stance-frame rejection-sampled arm goal pool (`arm_goal_pool_h12_sysid.pt`, `10%` rest, `25%` short segments, 10-level crouch curriculum, **`goal_widen.enabled = True`** by default).
- Reward sharing $\lambda_{\text{legs}}, \lambda_{\text{arms}} \sim U[0, 1]$, payload `U(0, 1) kg` (50%), wrist contact pushes (3/min, 2–15 N), 1/3 pre-pose resets, and full 2026-12-16 SysID dynamics/DR.
- **Warm-start change:** Because the loaded Stage-1 policy already walks and follows EE goals from step 0, **skip `warm_start_frozen_policies` and the sport gate** (`goals_enabled = True`, `goal_ramp = 1.0`, `action_accel_scale = 1.0` at step 0), and instead run a **2,000-step critic-only warmup** (actor LR = 0 while fresh 140-D two-head critics fit the minimal reward scale) so early value noise does not corrupt the pretrained actors!

### 5.2 Minimal Reward Specification (**19 Active Terms** vs. **77 Active** in `Paper-v0` — Finalized)
*All weights per second (multiplied by `dt = 0.01 s`); env-level `termination_penalty = -20.0` and `golem_estop_penalty = -1.0` kept unchanged.*

| Agent | Category | Term Name | Weight (/s) | Definition & Purpose |
|---|---|---|---:|---|
| **Legs (9)** | Task *(shared)* | `track_lin_vel_xy` | `2.0` | Cycle-mean planar vel kernel (`LIN_VEL_STDS` curriculum) |
| | Task *(shared)* | `track_ang_vel_z` | `1.5` | Cycle-mean yaw-rate kernel (`ANG_VEL_STDS` curriculum) |
| | Stand / Heading | `pose_target` | `2.0` | Stand integrated pose hold (`4 cm / 5°`) — anchors zero-drift stand |
| | Stand / Heading | `heading_hold` | `1.5` | Straight-walk yaw hold (`0.1 rad`) |
| | Stand / Drift | `feet_slip_standing` *(new)* | `-2.0` | While standing: `∑_feet (‖v_foot_xy‖² + 0.5 * I[uncommanded_lift])` — kills in-place stepping & sole creep |
| | Alive | `alive` | `0.5` | Balances `-20` fall penalty without artificial posture bonuses |
| | Safety & Limits | `golem_safety_legs` *(consolidated)* | `-1.0` | Sum of `40*golem_pos + 10*golem_vel + 10*golem_torque + 1*self_collision` (logged individually in `Metrics/Safety/*`) |
| | Smoothness | `action_rate` | `-0.1` | Mean-action first difference `‖a_t - a_{t-1}‖²` |
| | Smoothness | `energy` | `-1.0e-3` | Mechanical power `∑|τ dq|` (natural low-effort gait) |
| **Arms (10)** | Task *(shared)* | `ee_pos_coarse` | `2.0` | Mean(L, R) `exp(-d²/0.15²)` — long-range gradient |
| | Task *(shared)* | `ee_pos_fine` | `4.0` | Mean(L, R) `exp(-d²/0.015²)` — sharpens to GoalJudge 15 mm |
| | Task *(shared)* | `ee_quat` | `2.0` | Mean(L, R) `exp(-θ²/0.15²)` — sharpens to GoalJudge 0.1 rad |
| | Task *(shared)* | `goal_reached` | `500.0` | `+5.0` once when both wrists hold `< 15 mm / 0.1 rad` for `0.5 s` (aligned directly to `GoalJudge`!) |
| | Alive | `alive` | `0.15` | Balances `-20` fall penalty |
| | Safety & Limits | `golem_safety_arms` *(consolidated)* | `-1.0` | Sum of `20*golem_pos + 10*golem_vel + 10*golem_torque + 1*self_collision` |
| | Smoothness | `action_rate` | `-0.05` | `‖a_t - a_{t-1}‖²` on 15-DoF residual |
| | Hold Stability | `near_goal_residual` | `-1.0` | Within `3 cm / 0.3 rad`: `∑ _residual²` — prevents integrated residual drift on 6–45 s holds |
| | Hold Stability | `near_goal_velocity` | `-20.0` | Within `3 cm / 0.3 rad`: `‖v_rel‖² + 0.1‖ω_rel‖²` — suppresses wrist wobble under payloads & pushes |
| | Hold Stability | `near_goal_torso` | `-1.0` | Within `3 cm / 0.3 rad`: `dq_torso²` — prevents torso swing on held goals |

*(Total: **19 active terms vs. 77 active** in `Paper-v0` — a **75.3% reduction**!)*

### 5.3 Decaying Pretrained-Policy Regulariser (KL Anchor)
Add a lightweight anchor loss inside `RewardShareMAPPO._update()` (`recurrent.py`), reusing the proven pattern from `wm/train_policy.py`:
$$\mathcal{L}_{\text{actor},i}(\theta) = \mathcal{L}_{\text{PPO},i}(\theta) + \beta_i(t)\;\mathbb{E}_{o,h}\Big[\text{KL}\big(\pi_{\theta,i}(\cdot\mid o, h)\;\|\;\pi_{\text{pre},i}(\cdot\mid o, h^{\text{pre}})\big)\Big]$$
- Frozen copy of Stage-1 actor + its `observation_preprocessor` evaluated on the same rollout sequences (inputs & hidden states detached from $\pi_{\text{pre}}$).
- **Schedule:** Cosine decay over the first **50,000 steps** from $\beta_{\text{legs},0} = 0.05 \to 0.002$ and $\beta_{\text{arms},0} = 0.02 \to 0.0$ (allowing the arms full freedom to optimize 15 mm precision while keeping a gentle human-style prior on the legs so PPO never regresses into stomping, valgus knees, or lopsided stands).
- **Crouch exemption:** Gate the leg KL weight down by `0.2×` when `arm.needs_legs` is true (crouch-to-reach goals), so LAFAN1's upright prior never fights deep 0.3 m crouches!

### 5.4 Complete Audit of Every Current `Paper-v0` Reward Term (78 Terms)

#### Legs (`LegsRewardsCfg`: 40 terms — 39 active + 1 disabled)
| # | Current Term (Weight) | Stage-2 Status | Rationale |
|---:|---|---|---|
| 1 | `track_lin_vel_xy` (2.0) | **Keep** | Core lower-body velocity task |
| 2 | `track_ang_vel_z` (1.5) | **Keep** | Core yaw-rate task |
| 3 | `pose_target` (2.0) | **Keep** | Prevents standing xy/yaw drift |
| 4 | `pose_target_linear` (-2.0) | **Drop** | Redundant with `pose_target` + `feet_slip_standing` + natural pretrained stand |
| 5 | `heading_hold` (1.5) | **Keep** | Prevents straight-walk yaw drift needed by block stacking |
| 6 | `feet_swing_height_tracking` (8.0) | **Drop** | Hand-engineered 6 cm sine gait template; replaced by human gait prior + KL anchor |
| 7 | `contact` (0.5) | **Drop** | Clock-contact shaping; pretrained gait already alternates contacts cleanly |
| 8 | `sport_gait` (0.0) | **Drop** | Already disabled in `Paper-v0` |
| 9 | `feet_pass` (1.0) | **Drop** | Anti-shuffle hack; human walking clips naturally step through |
| 10 | `feet_distance` (0.5) | **Drop** | Stance-width shaping; human gait + KL anchor maintain natural foot width |
| 11 | `knee_distance` (0.5) | **Drop** | Knee-width shaping; covered by human prior |
| 12 | `knee_standing` (1.0) | **Drop** | Hard-coded standing knee band; pretrained stand is naturally upright and free to crouch |
| 13 | `feet_stagger_standing` (1.0) | **Drop** | Standing foot-stagger band; replaced by human stand prior + `feet_slip_standing` |
| 14 | `feet_load_balance_standing` (3.0) | **Drop** | Anti-lopsided hack (originally added to fix AMP); L-R mirrored imitation is symmetric by construction |
| 15 | `orientation` (-10.0) | **Drop** | Strong upright shaping; upright human prior + KL anchor + fall termination suffice (watch pelvis tilt in 10k validation!) |
| 16 | `lin_vel_z` (-2.0) | **Drop** | Anti-bouncing shaping; human gait is naturally low-bounce |
| 17 | `ang_vel_xy` (-0.2) | **Drop** | Redundant with natural gait prior |
| 18 | `ang_vel_xy_standing` (-5.0) | **Drop** | Standing wobble patch; replaced by calm pretrained stand + `pose_target` |
| 19 | `torques` (-1e-5) | **Drop** | Redundant with `energy` (`∑|τ dq|`) + `golem_torque` |
| 20 | `ankle_torque` (-5e-5) | **Drop** | Redundant with `energy` + `golem_torque` |
| 21 | `dof_vel` (-1e-3) | **Drop** | Redundant with `energy` + `golem_velocity` |
| 22 | `dof_acc` (-2.5e-7) | **Drop** | Redundant with `action_rate` |
| 23 | `energy` (-1e-3) | **Keep** | Single clean physical efficiency regulariser |
| 24 | `action_rate` (-0.1) | **Keep** | Single clean smoothness term (on mean action) |
| 25 | `action_accel` (-0.1) | **Drop** | 2nd-order action-diff hack (needed warm-start ramp); `action_rate` + smooth prior suffice |
| 26 | `ankle_action_rate` (-0.05) | **Drop** | Redundant with `action_rate` |
| 27 | `dof_pos_limits` (-5.0) | **Drop** | Redundant with measured `golem_position` margin |
| 28 | `target_near_bounds` (-1.0) | **Drop** | Redundant with `golem_position` + hard target clip |
| 29 | `action_beyond_clip` (-0.02) | **Drop** | Rarely active once pretrained inside action bounds |
| 30 | `feet_contact_forces` (-0.01) | **Drop** | Anti-stomping hack; human walk prior doesn't stomp >1400 N |
| 31 | `self_collision` (-1.0) | **Keep** *(in `golem_safety`)* | Hard physical safety constraint |
| 32 | `knee_valgus` (-10.0) | **Drop** | Valgus patch for scratch PPO; human imitation has natural knee alignment |
| 33 | `golem_position` (-40.0) | **Keep** *(in `golem_safety`)* | Hardware position e-stop margin (critical for deploy gate) |
| 34 | `golem_position_standing` (-1.0) | **Drop** | Standing-only e-stop patch; covered by `golem_position` + upright prior |
| 35 | `golem_velocity` (-10.0) | **Keep** *(in `golem_safety`)* | Hardware velocity e-stop margin |
| 36 | `golem_torque` (-10.0) | **Keep** *(in `golem_safety`)* | Hardware torque e-stop margin |
| 37 | `ankle_roll_margin` (-5.0) | **Drop** | Redundant with `golem_position`'s `0.04 rad` ankle-roll margin |
| 38 | `stance_height` (2.0) | **Drop** | Forces 0.98 m height when not crouching; replaced by natural stand prior (verify reach to `prep` in eval!) |
| 39 | `stance_symmetry` (-5.0) | **Drop** | Symmetry hack for scratch PPO; L-R mirrored imitation is symmetric |
| 40 | `stance_pitch` (2.0) | **Drop** | Pitch patch for pre-pose lean; replaced by upright prior + pre-pose transitions in Stage 1 |

#### Arms (`ArmsRewardsCfg`: 38 terms — all 38 active)
| # | Current Term (Weight) | Stage-2 Status | Rationale |
|---:|---|---|---|
| 1–12 | `{L,R}_ee_pos{,_k100,_k50,_k20,_k5,_k2}` (12 terms) | **Simplify → 2 terms** | Collapse 6-scale kernel stack per arm into `ee_pos_coarse` (0.15 m) + `ee_pos_fine` (0.015 m = GoalJudge) |
| 13–16 | `{L,R}_ee_quat_{k200,k50}` (4 terms) | **Simplify → 1 term** | Collapse into single `ee_quat` (0.15 rad) |
| 17–18 | `{L,R}_ee_pos_linear` (-20.0 × 2) | **Drop** | Redundant with `ee_pos_fine` (0.015 m) |
| 19 | `goal_reached` (500.0) | **Keep (aligned)** | Align tolerance from 2 mm/5°×1 s directly to GoalJudge 15 mm/0.1 rad×0.5 s |
| 20 | `hold_still` (2.0) | **Drop** | Redundant with `ee_pos_fine` + `goal_reached` + IK `freeze` latch |
| 21 | `effort` (-1.0) | **Drop** | Redundant with `golem_torque` |
| 22 | `speed` (-2.0) | **Drop** | Redundant with `golem_velocity` + smooth IK trajectory |
| 23 | `dof_acc` (-2.5e-7) | **Drop** | Redundant with `action_rate` |
| 24 | `action_rate` (-0.05) | **Keep** | Single clean residual smoothness term |
| 25 | `target_rate` (-80.0) | **Drop** | Heavy target-diff patch; IK trajectory limiter + `action_rate` suffice |
| 26 | `alive` (0.15) | **Keep** | Balances `-20` fall penalty |
| 27 | `dof_pos_limits` (-5.0) | **Drop** | Redundant with measured `golem_position` |
| 28 | `self_collision` (-1.0) | **Keep** *(in `golem_safety`)* | Critical for Magpie gripper clearance |
| 29 | `golem_position` (-20.0) | **Keep** *(in `golem_safety`)* | Hardware position e-stop margin |
| 30 | `golem_velocity` (-10.0) | **Keep** *(in `golem_safety`)* | Hardware velocity e-stop margin |
| 31 | `golem_torque` (-10.0) | **Keep** *(in `golem_safety`)* | Hardware torque e-stop margin |
| 32 | `settle` (2.0) | **Drop** | Redundant with `ee_pos_fine` + `ee_quat` |
| 33 | `settle_early` (8.0) | **Drop** | Time-decay hack; `ee_pos_fine` + `goal_reached` naturally reward fast settling |
| 34 | `near_goal_velocity` (-20.0) | **Keep** | Confirmed: suppresses wrist wobble near goal under 1 kg payloads & 15 N pushes |
| 35 | `near_goal_action_rate` (-0.5) | **Drop** | Redundant with `action_rate` |
| 36 | `near_goal_residual` (-1.0) | **Keep** | Confirmed: prevents integrated residual drift over 6–45 s skill holds |
| 37 | `near_goal_torso` (-1.0) | **Keep** | Confirmed: prevents torso swing on held goals |
| 38 | `near_goal_residual_aged` (-1.0) | **Drop** | Redundant with `near_goal_residual` |

*(Safety valve: if 10–20k validation reveals a specific regression—e.g., pelvis pitch lean without `orientation`, or residual drift without `near_goal_residual`—we add back at most 1 targeted term with quantitative ablation evidence rather than restoring the 77-term stack.)*

---

## 6. Evaluation Plan

All evaluations reuse the existing `evals/` suite unchanged (zero custom metric drift), pinned to FatMan E-cores `16-31` (`taskset -c 16-31 nice -n 19`, ≤4 workers):

1. **Isaac & MuJoCo Scorecards (legs & arms, `--drive on` and `off`):**
   - `evals.isaac.legs.get_scorecard --training_commands --arms_checkpoint same`
   - `evals.isaac.arms.get_scorecard --legs_checkpoint same --level 10`
   - `evals.mujoco.legs.get_scorecard --training_commands --drive on`
   - `evals.mujoco.arms.get_scorecard --legs_checkpoint same --drive on`
   - Targets: `cos ≥ 0.90`, `turn_sense ≥ 0.95`, `lin_err ≤ 0.12 m/s`, `ang_err ≤ 0.15 rad/s`, `fall_rate = 0%`, coupled wrist end error approaching `15 mm / 0.1 rad`, crouch gain `≥ 0.5`.
2. **Skills Acceptance (`evals.mujoco.arms.skills_acceptance --drive on` and `off`):**
   - **Bar:** free-standing, residual ON, reactive `> 91%` at `15 mm / 0.1 rad × 0.5 s` and **0 falls** in both reactive and recorded-holds replays.
3. **Stand Drift (`evals.mujoco.legs.get_stand_drift --arms skills,still --drive on`):**
   - Target: `< 30 mm/min` xy drift, `< 0.05 rad/min` yaw drift, near-zero `steps_per_min` and `foot_moves` under active arm skill trajectories (vs 100–170 mm/min on prior runs).
4. **Deploy Gate & Pre-Pose Engage Cells (`evals.deploy.gate --drive on`):**
   - `metric_code`, `parity` (`≤ 2e-3` worst diff against `GOLEM/lmg_deploy`), `stress` (0 falls & `stress.no_estop` across `nominal, hw, hang_contact*, long 180s, small60`, and **all 14 `pp_*` pre-pose engage cells** — explicitly checking **no 0.5–0.8 rad first-step leg-target jump**), and `golem` RoboCasa Docker check.
5. **Visual & Paper Deliverables (at every milestone):**
   - MuJoCo videos (`evals.mujoco.get_video`), learning curves vs sim steps AND wall-clock hours, crouch height plots, and `evals.paper.run` λ-grid tables for the final candidate.
6. **Baselines (matched sim steps AND matched total wall-clock including Stage 1):**
   - **PPO Paper-v0 narrow 57.6k** (`PaperV2g_narrow` / `V2f`, `/tmp/claude-1000/align/paperv2g_narrow_ckpts/`).
   - **`PaperV2_SysID`** (running overnight on 5070 on identical `LMG main@31c73b3` + `CL_Assets@71d1216` dynamics — our exact apples-to-apples SysID baseline once finished!).
   - **Ablation baseline:** Stage-1 checkpoint evaluated zero-shot on Paper-v0 evals (quantifies pure pretraining vs Stage-2 post-training gain) and Minimal-Reward RL trained *from scratch* for 20k steps (proves pretraining is what makes the 16-term reward work!).

---

## 7. Compute, Schedule, and Risk-First Validation

### 7.1 Measured FatMan Throughput & GPU-Hour Budget
- Measured on FatMan RTX 4090 (`paperv2g_narrow_run.log`, 4096 envs, 100 Hz over 500 Hz physics, SEA + self-contact + IK): **4.08 env steps/s** (~14,700 env steps/h; 200k steps = **13.6 h**).
- CPU pinning rules: training on **`taskset -c 0-7,9-15`** (P-cores, **explicitly excluding CPU 8** due to past kernel crashes); evals on **`taskset -c 16-31 nice -n 19`** with `≤ 4` workers.

| Stage / Milestone | Env Steps | Est. 4090 Wall-Clock | Checkpoint Cadence | Gate Before Proceeding |
|---|---:|---:|---|---|
| **0. Data pipeline + unit tests** | CPU only | ~10 min | Cached in `logs/motion_cache/` | FK vs Pinocchio `<1e-6`, synthetic vel recovery `<1e-3`, 0 limit violations |
| **1a. Stage-1 Smoke Test** | 96 (2 iters) | ~2 min | End | Env registers (`list_envs.py`), no NaNs, `parity.py` obs/action layout matches |
| **1b. Stage-1 Short Validation** | 15,000 | ~1.0 h | Every 4,800 steps | Tracking curves climbing, upright gait video in MuJoCo, 0% e-stops |
| **1c. Stage-1 Full Pretrain (LAFAN1)** | 60,000 | ~4.0 h | Every 9,600 steps | Body pos err `<0.08 m`, zero-shot walk/stand video looks human, `parity.py` PASS |
| **2a. Stage-2 Smoke Test** | 96 (2 iters) | ~2 min | End | Clean weight load (actors+scalers kept, critic reset), KL anchor logs finite |
| **2b. Stage-2 Short Validation** | 20,000 | ~1.4 h | Every 4,800 steps | Beats `PaperV2_SysID` at matched 20k steps; check stand drift, engage jump, arm err |
| **2c. Stage-2 Full Post-Train** | 100,000–140,000 | ~6.8–9.5 h | Every 9,600 steps | Beats `PaperV2_SysID` & narrow 57.6k at matched **total** (S1+S2) wall-clock (~11–13.5 h vs 13.6 h) and passes full deploy gate |
| **Total (S1 + S2 Full)** | **160k–200k** | **~11–13.5 h** | — | *User approval required before 1c and 2c* |

### 7.2 Risk-First Validation Order
Test the highest-leverage failure modes *before* spending >2 GPU-hours:
1. **Deploy interface parity (tested at Step 1a, minute 2):** Run `evals/deploy/parity.py` on the Stage-1 smoke checkpoint immediately to prove 94-D/119-D obs, action scaling, and `export_marl.py` match `lmg_deploy` within `2e-3`.
2. **Command extraction & coverage (tested at Step 0 & 1b, hour 1):** Inspect coverage heatmaps of preprocessed LAFAN1 (+ time-stretch + L-R mirror + synthetic stand/reach) across `(vx, vy, wz)` and pelvis-frame EE space; verify Stage-1 zero-shot legs scorecard at 15k steps to confirm backward/lateral/stand aren't dead zones.
3. **Pelvis-frame EE hybrid holds + IK interaction (tested at Step 1b, hour 1):** Verify in MuJoCo video whether `IKPostureArmAction` + 50% discrete stance-frame holds yields smooth arm tracking without fighting the 2 rad/s trajectory cap or inducing pelvis wobble.
4. **Minimal-reward regression check (tested at Step 2b, hour 2.5):** Check whether dropping `orientation`, `stance_height`, and `near_goal_residual` causes any crouch/lean drift, arm wobble, or engage jump over 20k steps—before committing to a full 100k+ post-training run.
5. **World-model exploitation (deferred to optional Phase 2b):** By keeping MVP Stage 1 on exact Isaac Lab MAPPO, we carry **zero** world-model exploitation risk on the critical path. If we later plug in `wm/` BPTT for faster Stage-1 iteration (especially for AMASS), we will enforce XSoma's analytic FK/rewards + 50/50 deterministic collection + `wm/loop.py`'s real-Isaac trip guard.

---

## 8. Finalized Design Decisions (User Review 2026-12-16)

1. **Upper-body DoF:** **15-DoF** (torso unlocked, exact match to `Paper-v0` & `GOLEM main` `lmg_deploy`).
2. **IK base controller:** **Keep `IKPostureArmAction` + residual** for MVP (zero `lmg_deploy` changes, preserves precision floor).
3. **Motion data:** **Unified LAFAN1 + internal AMASS (`h12_amass`)** loader; validate immediately on LAFAN1 while `h12_amass` is pushed from 5070 to `logs/motion_cache/h12_amass/`.
4. **Standing posture style:** **Keep LAFAN1 natural upright knees (~0.30 rad)** + add synthetic pre-pose transition clips bridging smoothly from `0.697 rad` without a first-step engage jump.
5. **Stage-1 trainer:** **SuperMimic world-model SHAC (`wm/`) first**, using XSoma-style analytic FK/tracking rewards, `H = 50` + `trunc = 32` critic bootstrap, 50/50 deterministic/noisy collection, and guarded real-Isaac checks in `wm/loop.py` (with FatMan `/home/max/anaconda3` & `cores="0-7,9-15"` fixes).
6. **Stage-2 SysID, KL anchor & reward:** Match `PaperV2_SysID` (`goal_widen.enabled=true`, friction floor `0.1`, SysID `arm_goal_pool`); KL anchor decaying to `0.002` floor on legs (`0.2×` during crouch) and `0.0` on arms; **19 active terms** (9 legs + 10 arms, keeping `near_goal_residual`, `near_goal_velocity`, `near_goal_torso`, dropping `ankle_roll_margin`, `orientation`, `pose_target_linear`, `stance_height`, and all 44 scratch-RL scaffolding terms).
