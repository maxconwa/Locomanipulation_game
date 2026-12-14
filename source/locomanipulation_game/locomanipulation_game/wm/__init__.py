"""SuperMimic-style world-model trainer for the two-agent LocoManip task (design: wm_design.md, Max 2026-12-14).

Isaac Lab collects; a learned, differentiable world model (PyTorch) predicts everything the env steps; the two LSTM actors
are trained by backpropagating imagined returns through it. Modules:

  schema   the data contract between the env hooks (collection) and the model (fit, imagination)
"""
