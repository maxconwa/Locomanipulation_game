# A walking policy trained from scratch on MuJoCo Warp + JAX

Run PPO-2026-12-22_2023_MJX_100Hz_corrected, step 79,152, seed 42, one run. Trained from scratch by `source/locomanipulation_mjx/scripts/train.py` with `--inner 4 --soles points --speed_cap
--grippers isaac --friction stickslip`; the recipe is the paper task's at 100 Hz. The commit in params/backend.txt, 50ce580, is d85e4c7 on this branch.

- MARK 1, 24-25k: swing 2.826 pass 0.234 -> DELAY GONE
- MARK 2, last 1,000 steps: swing 2.386 pass 0.270 ratio 0.744 -> WALKS (good)

**Not tested in PhysX, not tuned, not for a robot.** Unfinished: the recipe trains 200,016 steps. Marks, curves and limits: `source/locomanipulation_mjx/handover/PASS_MARKS.md`.
`optimizer/adam_79152.pt` is Adam's state and `curriculum/` holds the warm start's clock, so the run can go on from this folder: see "Continue a stopped run" in `source/locomanipulation_mjx/README.md`. Sums: SHA256SUMS.
