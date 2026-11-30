# Why the paper recipe learns to step later than RewardShare200k

Analysis only, from the TensorBoard events and resolved configs on this branch and from `git diff 52e9ae0 6d6b932 -- source/` on `paper-recipe`. Nothing was trained. Steps are env steps per env (45k = 45 000).

## Update 2026-11-30 12:50: combined ablation, seed 42 fails; seed 43 stopped at 6.5k at the user's request

`PaperCombo_s42` was v3 + `base_height` (`LocoManip-Marl-PaperHeight-v0`) + `env.observations.legs.ee_targets=null` + `env.commands.arm_targets.world_frame_prob=0.0`, at 94279a5, seed 42, run to 45k. Its resolved config was checked: `world_frame_prob: 0.0`, `ee_targets: null` under legs, and the `base_height` reward is present.

**At 45k it had cos 0.27, lin_stage 2, `lin_window_share` 0.39, foot swing 0.48 and falls 71%.** That is a fail, within the 0.17–0.47 spread of the three plain v3 runs.

- Episode length matched RS early (12k: 1104 vs 1128; 20k: 4250 vs 3841), as in E3.
- After 30k it stalled at the same `lin_stage` 2 gate as every other paper run.

`PaperCombo_s43` was stopped at 6.5k at the user's request. So this is one seed only, and it can't reject the combination on its own given the run-to-run spread. But it shows no sign of the effect needed (cos > 0.6, lin_stage ≥ 3).

**Untested:** `wait_for_release` and the arms' IMU.

## Update 2026-11-30 10:05: the 150k v3 rerun never learns to step, so v3's earlier 0.43–0.47 was not reliable

`Paper150k_v3_s42` used the v3 recipe at 94279a5 with seed 42, the same as the original v3 run. It ran to 150k on the 5070 Ti and finished cleanly. Checkpoints are every 10k in `logs/skrl/locomanip_marl/2026-11-30_02-50-18_Paper150k_v3_s42` in the ablation worktree.

**The resolved config matches the original v3 run.** The only differences in `env.yaml` and `agent.yaml` are paths and `timesteps` (150000 vs 120000). The LR scheduler is KL-adaptive, so `timesteps` doesn't change training. I could not compare the `sport_gait_reference.npz` file, because the original run's worktree is gone.

| | 45k | 90k | 120k | 144k |
|---|---|---|---|---|
| cos, RS | 0.82 | 0.92 | 0.93 | 0.94 |
| cos, 150k v3 s42 | 0.17 | 0.17 | 0.18 | 0.18 |
| foot swing, RS / 150k | 1.00 / 0.13 | 1.13 / 0.20 | 1.21 / 0.18 | 1.15 / 0.19 |
| lin_stage, RS / 150k | 4 / 2 | 5 / 2 | 6 / 2 | 6 / 2 |
| legs std, RS / 150k | 0.56 / 0.59 | 0.50 / 0.59 | 0.50 / 0.59 | 0.50 / 0.59 |

At 144k its episode length was 13.8k (RS 15.5k), and falls dropped to 46% by the end. The policy survives by standing, and the legs' std never narrows.

**Consequences:**
- The same config and seed gave cos 0.47 at 45k in the original run and 0.17 here. The simulation is not bit-for-bit reproducible across machines and GPUs. Run-to-run spread is therefore at least as big as the differences between ablations: E1 0.21, E3 0.39, E4 0.43, E5 0.34 are all within it.
- **"Dropping the `arm_goal` flag helps" (v2 → v3) is withdrawn.** It rested on two lucky v3 runs.
- Single-seed rejections are also weak. E1/E3/E5 failed, and so did v3. None of them is shown to be *worse* than v3.
- **Robust result:** in 9 of 9 paper-recipe runs (v1 ×2, v2, v3, E1, E3, E4, E5, 150k), lin_stage never leaves 2. 3 of those 9 (v3 s42, E4, E3) reached about 0.4–0.6 cos without leaving stage 2. The rest stayed upright mostly by standing still.
- `ee_targets` causing the 9–12k survival stall still stands, because E3's episode length was far ahead of every other paper run at 12–20k. That rests on one seed.

**Next:**
- Screen with at least 2 seeds per arm.
- The combined test (no `ee_targets` + `base_height` + `world_frame_prob=0`) is still the cheapest way to cover the untested factors. A pass with 2 of 2 seeds would be informative; a fail would leave `wait_for_release` and the arms' IMU.
- Not started; waiting for the go-ahead.

## Update 2026-11-30 02:50: E5 (`base_height` back) fails too; the 150k v3 run has started

E5 (`PaperHeight_s42`) was v3 plus `base_height` (`LocoManip-Marl-PaperHeight-v0`), seed 42, run to 45k.

**At 45k it had cos 0.34, lin_stage 2, foot swing 0.41 and falls 69%.** That is a fail, and no better than v3.

- Episode length was close to RS's at 20–30k (3837 / 8607 vs 3841 / 8677).
- The legs' per-episode speed tracking was the best of the paper runs at 0.51, against RS's 0.71.
- `lin_window_share` still fell to 0.46 after 30k, and lin_stage never left 2.
- `base_height` paid 0.17 per episode, against RS's 0.24.

So `base_height` slightly helps survival and tracking but doesn't explain the stepping gap.

**Rejected so far, each one ablated alone on v3:**
- the curriculum (E1);
- the legs' `ee_targets` (E3, which only fixes the 9–12k survival stall);
- `base_height` (E5).

Seed noise is also rejected (E4): v3 reproduces at about cos 0.45, still fails, and beats v1/v2.

**Not yet tested:**
- the hidden world flag (`world_frame_prob=0.5`; RS has no world-fixed goals);
- `wait_for_release`;
- the arms' IMU.

The single-factor ablations each recover only part of the gap. The likely next test combines what helped: E3 + E5 + `world_frame_prob=0`. A pass there would narrow the fix to those three; a fail would leave `wait_for_release` and the arms' IMU.

**150k run:** `pick_best.py` ranked v3 s42 first (cos 0.470, then v3 s43 0.428, NoEE 0.394, Height 0.341, NoCurr 0.212). `Paper150k_v3_s42` (v3, seed 42, 3125 iterations) started at 02:50, ETA about 10:40.

## Update 2026-11-30 00:35: E4 reproduces v3, so v3's gain over v1/v2 is real but still fails

E4 (`Paperv3_s43`) was the v3 recipe at 94279a5, seed 43, run to 45k.

**At 45k it had cos 0.427, lin_stage 2, foot swing 0.48 and falls 75%.** v3 s42 had cos 0.47, swing 0.61 and falls 68%. v1/v2 had cos ≤ 0.28 and swing ≤ 0.19.

- **Dropping the `arm_goal` flag (v2 → v3) helps on both seeds.** It still doesn't reach the pass mark: lin_stage stayed at 2 and `lin_window_share` was 0.41 at 45k, against RS's 0.63.
- **Like v3 s42, E4 sat at curriculum level 9 at 12–15k and reached 10 by 20k.** v1/v2 went from 9 to 10 in about 0.5k steps. The slower climb also holds on this seed, so v3's gain still can't be split between the flag and the slower climb. Since E1 (no curriculum at all) failed, the flag is the more likely reason.
- The `lin_stage` gate stays the common failure across six paper runs.

E5 (`PaperHeight_s42`) is running, ETA about 02:50. A 150k run of the best paper variant follows automatically. "Best" is the highest cos at 45k (`candidates/PaperAbl5070/pick_best.py` in the ablation worktree), and is currently v3.

## Update 2026-11-29 22:30: E3 fixes the early stall but still fails the pass mark

E3 (`PaperNoEE_s42`) was v3 at 94279a5 with `env.observations.legs.ee_targets=null`, seed 42, run to 45k.

**At 45k it had cos 0.394, lin_stage 2, foot swing 0.545 and falls 72%.** That is a fail, about the same as v3 (cos 0.47, swing 0.61, falls 68%). The baseline had cos 0.82, lin_stage 4, swing 1.00 and falls 50%.

Episode length (mean steps):

| Step | RS | v3 | E1 (no curriculum) | **E3 (no ee_targets)** |
|---|---|---|---|---|
| 12k | 1128 | 631 | 380 | **1052** |
| 15k | 2114 | 1220 | 935 | **2629** |
| 20k | 3841 | 2891 | 2778 | **5805** |
| 30k | 8677 | 5851 | 9672 | 7967 |
| 45k | 13628 | 9021 | 9321 | 8342 |

- **The legs' `ee_targets` input causes the 9–12k survival stall.** Without it, E3 tracks the baseline at 12k and runs ahead of it at 15–20k. This is the stall the original ranking blamed on the curriculum.
- **The survival stall is not why the robot steps slowly.** E3 got past it and still finished at lin_stage 2 with cos 0.39.

**What actually fails in every paper run is the linear-velocity curriculum gate.**

| `lin_window_share` | 30k | 36k | 42k | 45k |
|---|---|---|---|---|
| RS | 0.63 | 0.54 | 0.59 | 0.63 |
| v2 | 0.66 | 0.41 | 0.41 | 0.41 |
| v3 | 0.59 | 0.35 | 0.44 | 0.44 |
| E1 | 0.68 | 0.49 | 0.43 | 0.42 |
| E3 | 0.46 | 0.48 | 0.48 | 0.50 |

- The baseline goes from lin_stage 2 to 3 at about 36k and reaches 4 at 45k (lin_std 0.30 → 0.20). No paper run ever leaves stage 2.
- At 30–45k the legs' per-episode `track_lin_vel_xy` is 0.65–0.73 for RS and 0.36–0.52 for every paper run.
- Their `share_of_arms_tracking` is about half the baseline's (0.52–0.73 vs 1.06–1.21).
- The legs are not keeping to the commanded velocity well enough to pass the gate. Neither the curriculum nor `ee_targets` explains that.

**Still in every failing run:** the hidden world flag (world-fixed goals while still), `wait_for_release`, the arms' IMU, and no `base_height`.

- With curriculum on, about 16% of goals need the legs, and their reach share is about 0.5.
- In E1 (curriculum off) only about 8% need the legs, at 0.89 reach, and E1 still failed.
- So unreachable goals are not the main driver either.

**Next:**
- E4 (`Paperv3_s43`) is running now, ETA about 00:35.
- E5 (`PaperHeight_s42`, v3 + `base_height`) follows, ETA about 02:50.
- If E5 also fails, the remaining candidates are the hidden world flag and `wait_for_release`. The next cheap test is to switch off the world flag on the E3 config (`world_frame_prob=0`). Keep `ee_targets` off, because that clearly helps survival.

## Update 2026-11-29 20:05: E1 failed, so the curriculum is rejected as the main cause

E1 (`PaperNoCurr_s42`) was v3 at 94279a5 with `env.commands.arm_targets.curriculum=false`, seed 42, run to 45k on the 5070 Ti. **At 45k it had cos 0.216, lin_stage 2, foot swing 0.125 and falls 68%**, the same as v1/v2 and worse than v3 (cos 0.46, foot swing 0.57), which kept the curriculum. Its episode length didn't take off at 9–12k either (351 at 12k vs RS 1099). Its arm goal error was 0.11–0.16 m from the start (full draws plus world-fixed goals), against RS's 0.075 m.

So the ranking below is wrong on its top item. The curriculum ramp is not what stalls the legs. The tables of verified numbers still stand. Now running on the 5070 Ti: E3 (legs without `ee_targets`; config checked: `ee_targets: null` under legs), then E4 (`Paperv3_s43`), then E5 (`PaperHeight_s42`: v3 + `base_height`). E2 is dropped because it depended on E1 passing.

## Short answer (superseded on the curriculum; see the update above)

**Most likely cause: the goal curriculum (change 6), acting on the legs through the reward share.** Confidence: **moderate**. Three things support it:

1. **The split starts at 9–12k, not 25–30k, and it coincides with the curriculum's climb in all four paper runs.** The baseline's episode length takes off between 9k and 12k (385 → 1099 steps). Every paper run stalls in that window (12k: v1 726, v1s43 486, v2 856, v3 596), exactly while its level goes from about 3 to 9. Everything downstream comes later: the legs' policy std starts falling about 3–5k after the baseline's, and cos and foot swing visibly split at 25–30k.
2. **The curriculum directly drives the legs' largest positive reward term.** In Marl-Direct the legs get λ_legs × the arms' tracking reward (`share_of_arms_tracking`), the biggest positive term in their episode reward at every step checked. At level 1 the goals sit near the rest pose, so the arms track them easily and the legs collect about 1.75× the baseline's share per step (0.91 vs 0.52 ×1e-4). As the level climbs from about 9k to 14k, that per-step share falls about 35% (to 0.6), in all four runs, while the baseline's rises (to 0.70–0.74). The level is hidden from both critics, so the legs' value targets drift right when they should be learning to survive. After level 10, out-of-reach goals keep the share below the baseline's (30k: 0.63–0.71 vs 0.76; 45k: 0.61–0.69 vs 0.90).
3. **v3 is the only run whose curriculum slowed down, and it is the only one that partly recovered.** v1, v1s43 and v2 went from level 9 to 10 in about 0.5k steps (12.1k, 14.0k, 11.6k). v3 sat at level 9 from 12.9k to 20.7k. Dropping the `arm_goal` flag (v2 → v3) is therefore confounded with a gentler curriculum during the critical window, and there is only one v3 seed.

**What the existing runs cannot separate:** every paper run has the curriculum, the legs' `ee_targets` input, the hidden world flag, `wait_for_release`, the arms' IMU and no `base_height`. The only things varied so far are `knee_standing` and the `arm_goal` flag, so experiments are needed (below). The cheapest decisive one is **curriculum off on v3** (E1).

## Each change against the evidence

| Change (verified in the code) | Evidence for | Evidence against | Confidence it causes the slow stepping |
|---|---|---|---|
| **6. Goal curriculum** (`curriculum=True`, levels 1–10, up at ≥ 0.8 reach) | The stall begins at 9–12k in 4/4 runs, during the level climb (table A). The legs' per-step reward share falls about 35% over 9–14k in 4/4 runs while the baseline's rises (table B). It climbs 9 levels in about 5k steps (0.5–0.9k per level) because IK reaches near goals regardless of the legs. v3, the best paper run, is the one whose climb stalled at level 9 for 8k steps. | Not ablated yet. The mechanism (non-stationary shared reward vs. out-of-reach heights vs. input-normalizer shift) is inferred. | **High–moderate**: the top candidate |
| **2. Legs see `ee_targets`** | Present in all four failing runs. Plausible amplifier: the legs' `RunningStandardScaler` (clip ±5) first sees `ee_targets` near-constant (level 1: 10% from rest) and then widening, so the standardized input drifts while the level climbs (inference). | No run without it. v3 keeps it and does best. | **Moderate–low**, untested (E3) |
| **2b. `arm_goal` flag** (v1, v2; removed in v3) | v3 (no flag) got to cos 0.48 and foot swing 0.57 at 45k, vs ≤ 0.28 and ≤ 0.19 for v1/v2. | With `independent_of_legs=True`, arm_mode is True whenever the gantry is off, so the flag was only a "gantry released" bit (inferred from the code). v3's gain coincides with its stalled curriculum (8k steps at level 9). Single seed. | **Low–moderate**; needs v3 s43 (E4) |
| **1a. `base_height` off** (all paper runs) | Removed in all four. | At 12k it was 0.017 of the baseline's 0.26 positive legs reward (about 6%), so it was not acting as a survival bonus. The crouch it was blamed for is mostly fixed by `knee_standing`: stand_knee is 0.76 for v2 (at 40k) and 0.79 for v3 (at 45k) vs 0.81 for the baseline and 1.09 for v1. | **Low** (E5) |
| **1b. `knee_standing`** off in v1, back in v2/v3 | v1's stance drifts into a crouch (stand_knee 0.82 → 1.09 and walk_knee 0.71 → 0.54 between 25k and 45k). | v2 (knee back) failed just like v1 (cos 0.22, foot swing 0.14 at 40k). The crouch comes after the stepping split, not before. | **Low** for stepping; it does fix the crouch |
| **4. Hidden world flag** (world-fixed while still) | It makes the legs' share depend on something no critic sees. | The README hypothesis that it "makes the arms swing more" is contradicted: arm speed, action rate, effort and acceleration are all at or below the baseline's at every step (table C). It is only active while still, and its out-of-reach heights come in through the curriculum. | **Low** on its own; part of the curriculum's effect |
| **3. Arms get the IMU** | None found. | Arm std, action rate and speed are no larger than the baseline's. | **Low** |
| **5. `wait_for_release`** | None found. | `Prepose/supported_share` is about 0.20 in every run. | **Low** |
| **7. Other diffs** (`_arrived` world tolerance, curriculum logging, `state_dict`) | None. | λ_legs and λ_arms are unchanged (mean about 0.50, U[0, 1] in every run). Learning rate, entropy and the PPO config are identical (`agent.yaml` differs only in run name and `timesteps`). | **None** |

## Ranked experiments

All run on `paper-recipe` at v3 (6d6b932 or later), seed 42, 45k (`--max_iterations 938`, about 2–2.5 h alone on the GPU). **The early read comes at about 15k (about 45 min).** The baseline's episode length is 1099 at 12k and 2031 at 15k; every paper run is ≤ 856 and ≤ 1693. A run that already tracks the baseline at 12–15k (`Episode / Total timesteps (mean)`, `Policy / Standard deviation (legs)` falling by about 13k) can be left to 45k for the pass mark. A run that doesn't can be stopped early.

| # | Run | Exact change | Confirms / rejects |
|---|---|---|---|
| **E1** | `PaperNoCurr_s42` | `--task LocoManip-Marl-Paper-v0 env.commands.arm_targets.curriculum=false`. With `curriculum=False` and `curriculum_fixed_level=0`, the level is 10 but neither the rest scaling nor the height widening runs (both are gated on `curriculum or curriculum_fixed_level`, commands.py `_draw_arm_goals`). So: full draws from the start, no out-of-reach heights, everything else v3. | **Pass (cos > 0.6, lin_stage ≥ 3)** → the curriculum is the cause. Run E2 to split the mechanism, and the recipe can ship without it or with a slower one. **Fail, with the 12k stall still there** → reject the curriculum and move to E3. |
| **E2** | `PaperRest1_s42` (only if E1 passes) | `env.commands.arm_targets.curriculum_rest_scale=1.0`: the curriculum still widens the flagged-still heights to 0.6–1.8 m, but goal size is full from the start. | **Pass** → the out-of-reach heights are harmless and the damage came from the size ramp (the non-stationary shared reward). Fix: a slower ramp or rest scale 1. **Fail** → the out-of-reach heights hurt. Fix: introduce them later, with a reach-rate gate that needs the legs (`arm_reach_share_needs_legs`, about 0.5 at level 10, never ≥ 0.8). |
| **E3** | `PaperNoEE_s42` | `env.observations.legs.ee_targets=null` (check that the run's `params/env.yaml` shows `ee_targets: null` under the legs group; the hydra null override is untested here). | **Pass** → the legs' goal input is the problem (normalizer drift or noise). Fix: a curriculum-independent scale for `ee_targets`, or feed only the height. **Fail** → reject the `ee_targets` hypothesis. |
| **E4** | `Paperv3_s43` | `SEEDS=43 bash candidates/Paperv3/run.sh` (stop it at 45k). | Settles whether v3's improvement over v1/v2 is real. If s43 sits at level 10 by about 14k and fails like v1/v2, the improvement was the slow curriculum, not the flag. |
| **E5** | `PaperHeight_s42` | `--task LocoManip-Marl-PaperHeight-v0` (on v3 that is v3 + `base_height` back, weight 0.5, band 0.94–1.00 m). | Lowest prior (6% of positive reward). Pass → `base_height` matters after all; fail → as expected. |

Suggested order with the Dec 4 deadline: E1 and E3 first (about 5 h back to back; side by side on one GPU each runs at about half speed, per the notes), then E2 or E4 depending on E1.

**`candidates/PaperAbl/run.sh` before it runs on v3:**
- `cd /home/max/Locomanipulation_game_paper`: that worktree must be checked out at 6d6b932 or later. The launcher was written at d2c3f43, where `LocoManip-Marl-Paper-v0` was the **v1** recipe (no `knee_standing`, with the `arm_goal` flag). Check `git -C ~/Locomanipulation_game_paper rev-parse HEAD` first; the script records it to `code_commit.txt`.
- Its comments are out of date. On v3, `PaperHeight` adds only `base_height` (`knee_standing` is already on), and `PaperNoCurr` keeps the v3 obs.
- E2 and E3 aren't in the launcher. Add them to `TASK`/`EXTRA`: `[PaperRest1_s42]=LocoManip-Marl-Paper-v0` with `env.commands.arm_targets.curriculum_rest_scale=1.0`, and `[PaperNoEE_s42]=LocoManip-Marl-Paper-v0` with `env.observations.legs.ee_targets=null`.
- It runs no evals. Read the pass mark from TensorBoard (`Metrics/sport/cos`, `Curriculum/velocity_kernels/lin_stage` at 45k), e.g. by copying the run into `runs/` here and running `tools/cmp.py`.
- `CL_ASSETS_DIR` points to `/home/max/Locomanipulation_game/third_party/CL_Assets`, which is tracked on `main`. It exists only while that checkout is on a branch that has it.

## Verified vs inferred

**Verified (code):**
- `paper-recipe:…/marl_direct_env_cfg.py` sets `arm.independent_of_legs = True`. The legs' velocity command runs on its own timer, and arm goals run from the first step.
- `commands.py` `_resample`: with `wait_for_release`, `arm_mode` is False only while the gantry holds the robot. So the v1/v2 `arm_goal` obs (`observations.py:arm_goal_active` = `arm_mode`) was a "released" bit.
- `marl_direct_env_cfg.py` docstring: R_legs = O_legs + λ_legs · T_arms, where T_arms is the arms' wrist-tracking terms plus `goal_reached`.
- `commands.py` `_draw_arm_goals`: the rest scaling and height widening are gated on `cfg.curriculum or cfg.curriculum_fixed_level`. `_step_curriculum`: up at share ≥ 0.8 per 2000 finished goals.
- Resolved configs (`runs/*/params/env.yaml`): v3 differs from the baseline only by legs `ee_targets`, arms `base_ang_vel` and `projected_gravity`, `base_height: null`, and the arm command's `world_frame_prob` / `wait_for_release` / `curriculum*` / `*arrived*` keys. v1 also has `knee_standing: null` and `arm_goal` for the legs and critic. v2 has `arm_goal` for the legs and critic. `agent.yaml` is identical apart from name and `timesteps`. Each actor's obs go through skrl `RunningStandardScaler`.

**Verified (TensorBoard; 1k-step bins; `tools/diverge.py`):**

A. `Episode / Total timesteps (mean)` and `Curriculum/arm_goal_level`

| step | RS | v1 | v1s43 | v2 | v3 | level reached (v1 / v1s43 / v2 / v3) |
|---|---|---|---|---|---|---|
| 8k | 297 | 463 | 314 | 570 | 313 | 2 @ 7.2k / 8.2k / 6.9k / 8.1k |
| 10k | 580 | 588 | 484 | 721 | 403 | 6 @ 9.7k / 11.3k / 9.3k / 11.2k |
| 12k | 1099 | 726 | 486 | 856 | 596 | 9 @ 11.6k / 13.4k / 11.0k / 12.9k |
| 15k | 2031 | 1320 | 830 | 1693 | 1229 | 10 @ 12.1k / 14.0k / 11.6k / **20.7k** |

B. The legs' per-step `share_of_arms_tracking` (×1e-4; the episode sum ÷ episode length). The legs' own tracking per step (`track_lin` + `track_ang`) stays at 0.85–1.0 in every run, so it doesn't explain the gap.

| step | 4k | 8k | 10k | 12k | 14k | 30k | 45k |
|---|---|---|---|---|---|---|---|
| RS | 0.52 | 0.60 | 0.60 | 0.70 | 0.74 | 0.76 | 0.90 |
| v1 | 0.91 | 0.89 | 0.77 | 0.68 | 0.62 | 0.65 | 0.68 |
| v1s43 | 0.92 | 0.96 | 0.86 | 0.74 | 0.70 | 0.71 | 0.61 |
| v2 | 0.91 | 0.86 | 0.75 | 0.69 | 0.62 | 0.71 | – |
| v3 | 0.91 | 0.95 | 0.86 | 0.76 | 0.63 | 0.63 | 0.69 |

C. Arm activity, 45k (40k for v2): `Episode_Reward/arms/speed`: RS −0.017; paper −0.009 to −0.012. `action_rate`: RS −0.019; paper −0.009 to −0.011. `Policy / Standard deviation (arms)`: RS 0.199; paper 0.164–0.179. `Metrics/arm_targets/goal_position_error`: paper 0.034–0.04 m up to 9k, peaking at 0.15–0.18 m at 14–16k, vs RS 0.075–0.08 m.

D. Other: the legs' `Policy / Standard deviation` starts falling at about 12–13k for RS and 15–18k for the paper runs. `Loss / Value loss own head (legs)` at 12k: RS 0.58, paper 1.01–1.23. At 45k: paper 0.41–0.49 vs RS 0.24. At 45k: `stand_knee` RS 0.81, v1 1.09, v1s43 0.98, v3 0.79; `pelvis_drop` RS 2.1 cm, paper 3.2 (v2 at 40k) to 5.3 cm. λ means 0.48–0.53 throughout every run.

**Inferred (not verified):**
- That the falling shared reward *causes* the 9–12k stall, rather than both coming from something else the curriculum changes (bigger arm motions for the legs to balance, or the `ee_targets` normalizer drifting).
- That v3's slow 9→10 step is what helped it. Its `arm_reach_share` dipped to about 0.68 at 13k, which held the level. Why it dipped there is not known.
- That the hydra `ee_targets=null` override works.
- There is one baseline seed. The 4/4 agreement on timing guards against seed noise, but no between-seed spread for the baseline is available.

## Tools

- `tools/diverge.py`: the earliest persistent divergence of every scalar from the baseline (z > 4 against the baseline's bin-to-bin noise for 3 consecutive 1k bins), plus value tables (`--table 10000,20000,…`). Many arm and loss tags "diverge" at 0k simply because the arm task differs. The legs tags are the informative ones.
- `tools/diverge_out.csv`: its output over all tags.
