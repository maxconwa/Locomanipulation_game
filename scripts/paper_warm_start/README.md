# Warm-starting the paper task's legs from LocoManip-Marl-PaperLegsOnly-v0

Each script writes `<out>/checkpoints/agent_0.pt` (the legs agent only; skrl keeps the arms' fresh init) and
`<out>/curriculum/state_0.pt` (the legs-only run's velocity kernel stages; the arm goals and their curriculum fresh).
Train from it with `python scripts/skrl/train.py --checkpoint <out>/checkpoints/agent_0.pt --task <task> ...`.

- `legs_patched.py`: for `LocoManip-Marl-Paper-v0` (run PaperWarmLegs_s42, stopped early). The legs keep their 94
  inputs; the arm inputs' scaler stats come from a Paperv3 checkpoint and their first-layer weights are zeroed.
- `legs_blind.py`: for `LocoManip-Marl-PaperBlindLegs-v0` (run PaperBlindLegs_s42, 2026-11-30). The legs-only actor
  with the arm inputs' columns removed (94 -> 52); the critic patched as above.

Why the patch: with the arms at rest, the legs-only run's scaler variance on the arm inputs is ~1e-9, so any arm
offset hits the +-5 clip. Unpatched, PaperLegsOnly_s42 @ 120k fell 48/84 in the legs scorecard; patched, 2/84.
