"""SuperMimic-style world-model trainer for the two-agent LocoManip task (design: wm_design.md, Max 2026-12-14).

Isaac Lab collects; a learned, differentiable world model (PyTorch) predicts everything the env steps; the two LSTM actors
are trained by backpropagating imagined returns through it. Modules:

  schema      the data contract between the env hooks (collection) and the model (fit, imagination)
  env_hooks   WMRecorder: records s, xi, exo, per-term r, d, noise-free o from a built env (instance-level wraps)
  state_spec  the audited per-env tensor list (s / xi / deny / static, one decision per path; scripts/wm/write_spec.py)
  compose     the env's per-agent reward from the recorded terms (and the straight-through floor)
  collect     the collection env's cfg, random and checkpoint policies, chunk writer
  synthetic   a deterministic dataset in the schema's format, for tests
  replay      k-step windows that never cross a reset (offline and FIFO)
  model       WorldModel: residual MLP, kind-aware state outputs, per-term reward / done / obs heads
  fit         the offline k-step fit and its per-group / per-term error report

Import without Isaac: scripts/wm/_nosim.py (locomanipulation_game/__init__ imports the Isaac tasks).
"""
