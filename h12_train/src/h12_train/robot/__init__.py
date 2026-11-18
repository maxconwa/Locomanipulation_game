"""The Unitree H1-2 as an mjlab entity."""

# mjlab loads its ``mjlab.tasks`` entry points (h12_train.tasks, which imports
# h12_constants) when first imported; importing it here, before any module of this
# package, keeps that import from meeting a half-imported h12_constants.
import mjlab  # noqa: F401
