"""SuperMimic training for the Unitree H1-2: robot entity, tasks, clips and motions.

The package imports nothing itself, so numpy-only users (``clips``, ``motion``,
``assets``) and ``clip_to_motion``'s pool workers do not load mjlab or torch. mjlab
imports ``h12_train.tasks`` through its ``mjlab.tasks`` entry point (``pyproject.toml``);
``robot/__init__.py`` imports mjlab before the entity module, so that entry point never
meets a half-imported ``h12_train.robot.h12_constants``.
"""
