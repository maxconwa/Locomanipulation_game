"""Two-agent loco-manipulation on the H1-2, MAPPO via skrl: the lower body walks on a velocity command, the upper body
tracks a wrist pose per arm (with torso_joint unlocked), and each gets a share of the other's task reward.
LocoManip-Marl-Paper-v0 is the main task (locomanip_marl_env_cfg.py); LocoManip-LegsOnly-v0 and LocoManip-ArmsOnly-v0
are that task with one agent's side switched off. LocoManip-WholeBody-v0 is the monolithic baseline: one agent for all
27 joints on the same task (whole_body_env_cfg.py). LocoManip-Marl-Skills-v0 is the paper task with the arm goals and
settling rewards of GOLEM's grasp and place skills (skills_env_cfg.py); LocoManip-Marl-Skills2-v0 adds the series-elastic
hip rolls, a level standing pelvis and the arms held still through a goal (skills2_env_cfg.py)."""

import gymnasium as gym

from . import agents

for _id, _cfg, _agent_cfg in (
        ("LocoManip-Marl-Paper-v0", "locomanip_marl_env_cfg:LocoManipMarlEnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-LegsOnly-v0", "legs_only_env_cfg:LegsOnlyEnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-ArmsOnly-v0", "arms_only_env_cfg:ArmsOnlyEnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-Marl-Skills-v0", "skills_env_cfg:SkillsEnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-Marl-Skills2-v0", "skills2_env_cfg:Skills2EnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-WholeBody-v0", "whole_body_env_cfg:WholeBodyEnvCfg", "skrl_mappo_wholebody_cfg.yaml"),
        ("LocoManip-Marl-Pretrain-v0", "pretrain_env_cfg:PretrainEnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-Marl-Tracker-v0", "pretrain_env_cfg:TrackerEnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-Marl-Minimal-v0", "minimal_env_cfg:MinimalEnvCfg", "skrl_mappo_cfg.yaml")):
    gym.register(
        id=_id,
        entry_point=f"{__name__}.locomanip_marl_env:LocoManipMarlEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{_cfg}",
            "skrl_mappo_cfg_entry_point": f"{agents.__name__}:{_agent_cfg}",
        },
    )
