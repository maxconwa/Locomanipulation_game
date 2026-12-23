"""LocoManip-Marl-Paper-v0 on MuJoCo Warp and JAX. The Isaac Lab task (locomanipulation_game) is the reference: its
values come from its resolved config (config.py) and its Isaac-free modules are loaded, not copied (shared.py)."""
try:
    import jax
except ImportError:  # Isaac Lab's own env, where scripts/dump_config.py writes the config snapshot
    jax = None

# JAX's default lets the GPU take float32 matrix products in fewer bits: the arm solver is then 0.02 rad off a step, against
# 0.0003 (tests/gpu_solver.py)
if jax is not None:
    jax.config.update("jax_default_matmul_precision", "highest")
