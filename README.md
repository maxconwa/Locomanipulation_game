# Why does the paper recipe learn to walk so much slower than RewardShare200k?

You are on a different computer from the one that trains these runs. Everything you need is in two branches of `git@github.com:maxconwa/Locomanipulation_game.git`:

- **`paper-investigation`** (this branch, an orphan with data only): each run's TensorBoard events and resolved configs, the launchers, background notes, and a comparison script.
- **`paper-recipe`**: the code. Fetch it with `git fetch origin paper-recipe` and read it from there, e.g. with `git show` or `git diff`. No checkout is needed.

## The problem

These runs are all MAPPO (skrl), from scratch, with the same seed and the same number of envs.

- **The baseline, RewardShare200k_s42**, uses task `LocoManip-Marl-Direct-v0`. It walks: at 45k env steps, direction cos is 0.82 and the speed stage (`Curriculum/velocity_kernels/lin_stage`) is 4.
- **The paper recipe**, task `LocoManip-Marl-Paper-v0`, is the later commits on `paper-recipe`. It either never learns to step or learns much later.

| Run | Code | What changed | At 45k |
|---|---|---|---|
| RewardShare200k_s42 (baseline) | 52e9ae0 | – | cos 0.82, lin_stage 4, foot swing 1.00, falls 50% |
| Paperv1_s42, Paperv1_s43 | 347b50d | the recipe; legs have no `base_height` and no `knee_standing` | Both failed: cos 0.22 and 0.28, lin_stage 2, foot swing flat at 0.12 and 0.19. s42 was still at cos 0.10 at 120k. |
| Paperv2_s42 | bbeaa3b | `knee_standing` back | Failed the same way: cos 0.22, foot swing 0.15. |
| Paperv3_s42 (still training) | 6d6b932 (run from 686c804; the later commits change only evals/) | Also removes the `arm_goal` flag from the legs and the critic | Learning, but late: cos 0.25 → 0.33 → 0.47 at 34k, 40k and 45k; foot swing 0.61; falls 68%; lin_stage 2. |

- All curves look the same until about 20k. The split appears at 25–30k.
- The pass mark we use is cos > 0.6 and lin_stage ≥ 3 at 45k.

**The question:** which of the recipe's changes cause the slower or failed stepping, and by what mechanism? Rank the candidates by evidence and propose the cheapest experiments that would settle it.

## The baseline's code

- RewardShare200k_s42 was launched from commit 369de8b plus an uncommitted diff. Both are in `candidates/RewardShare200k_s42/`: `code_base_commit.txt`, `code_20261128_1014.diff`, and `code_untracked_*.tgz`.
- That diff was committed as 8c044c8. It was then rebased onto main a2a52df as **52e9ae0**, the parent of the paper commits on `paper-recipe`. The rebase changed only a docstring under `source/`; the rest of the changes are in evals/ and deploy code.
- **So the code diff to study is `git diff 52e9ae0 6d6b932 -- source/`.**
- Also diff the runs' resolved configs, `runs/*/params/{env,agent}.yaml` and `hydra_overrides.txt`. They're the ground truth for what each run trained with.

## What's here

- **`runs/<run>/`:** TensorBoard events and `params/`. The step axis is env steps per env (45000 = "45k"). Paperv3 is a snapshot from about 48k.
- **`tools/cmp.py`:** prints the tags that match a substring, at chosen steps, for all five runs. Run it with `python tools/cmp.py 25000,30000,45000 [tag substrings...]`; it needs `pip install tensorboard`.
- **`candidates/Paperv*/`:** the launchers (`run.sh`) and `status.txt`. `candidates/PaperAbl/run.sh` is an ablation launcher built on the v1 recipe, with variants for curriculum off and `base_height` back.
- **`notes/`:** background notes from the main computer. They're dated and may be out of date: `paper-recipe-paperv1.md` (the recipe decisions and the history of each run), `reward-share-lambdas.md` and `arms-world-frame.md`.

## The recipe's changes from the baseline (verify each against the code; don't trust this list)

The task config is in `source/locomanipulation_game/locomanipulation_game/tasks/locomanip_marl/`; look for the Paper cfg class and `ArmTargetsCommand`. Read `CLAUDE.md` at the root of the repo for the layout.

1. **Legs reward:** `base_height` off in every Paper version. `knee_standing` is off in v1 and back in v2 and v3.
2. **Legs actor obs:** adds `ee_targets` (the arm goals in the root frame). v1 and v2 also had an `arm_goal` flag; v3 removed it.
3. **Arms actor:** gets the IMU (gyro and gravity).
4. **Hidden world flag** (p = 0.5 per goal; no policy or critic sees it). A flagged goal is fixed in the world while the velocity command is still, rides the pelvis while walking, and re-anchors on each switch.
5. **`wait_for_release`:** no arm goals until the gantry releases the robot.
6. **Goal curriculum:** levels 1–10, set by the reach rate; it hit level 10 by about 13k in Paperv1. Flagged goals drawn while standing still can be out of standing reach (0.6–1.8 m) and need the legs. Goals are drawn relative to the current pelvis.
7. Anything else the diff shows, such as the critic's inputs, reward-share λ handling, termination, or obs noise.

## Hypotheses so far (not yet tested; try to falsify them)

- **The legs' `ee_targets` input is mostly noise** for walking, a low signal-to-noise input that slows the legs' learning. Dropping the `arm_goal` flag in v3 helped a lot, which fits.
- **Without `base_height`,** nothing holds the stance height. Paperv1's pelvis drop climbed to 17 cm by 120k (a deep, wide crouch).
- **The curriculum's early full-range, out-of-reach goals** reward crouching and leaning, and that competes with stepping. The arms' reach succeeds through IK regardless of the legs, so the curriculum climbs fast.
- **World-fixed goals while standing still** make the arms swing more, which disturbs the legs.

Compare every logged reward term and metric across the five runs, not just cos. Find the earliest step where each one diverges from the baseline, and check which divergences come before the stepping split (cos and foot swing at 25–30k). Look in particular at:
- the legs' reward terms;
- `Metrics/arm_targets/*` (pelvis drop, goal levels, reach);
- the λ values;
- the value losses and policy std per agent;
- arm action magnitudes and accelerations.

## Rules

- **Analysis only.** Don't train anything or run Isaac Sim. The proposed experiments run on the main computer, and only if the user decides to run them.
- **Don't push to `paper-recipe`, `main` or any other code branch.** The only thing you push is your report, as described below.
- **Experiments are proposals only.** For each one, give:
  - the exact cfg change;
  - its run length (45k is about 2–2.5 h; the user caps runs at 120k);
  - what result would confirm or reject which hypothesis.

  Note what `PaperAbl/run.sh` needs before it runs on the v3 recipe.

## Report

- **Where:** write `report.md` at the root of this branch, commit it, and push it to `origin paper-investigation`. Scripts you wrote go in `tools/`.
- **Format:**
  - Start with a short answer: the most likely cause or causes, how confident you are, and the evidence.
  - Then a table: change → evidence for or against → confidence.
  - Then the ranked experiments.
  - Separate what you verified (with commit:file:line or a TensorBoard tag and numbers) from what you're inferring.
- **Deadline:** the paper is due Fri 2026-12-04, so favour experiments that finish quickly.
