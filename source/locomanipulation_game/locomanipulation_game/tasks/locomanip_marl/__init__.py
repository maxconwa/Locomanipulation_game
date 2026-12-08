"""Two-agent loco-manipulation on the H1-2, MAPPO via skrl: the lower body walks on a velocity command, the upper body
tracks a wrist pose per arm, and each gets a share of the other's task reward. LocoManip-Marl-Paper-v0 is the paper's
task (locomanip_marl_env_cfg.py); LocoManip-LegsOnly-v0 and LocoManip-ArmsOnly-v0 are that task with one agent's side
switched off. LocoManip-WholeBody-v0 is the paper's monolithic baseline: one agent for all 26 joints on the same
task (whole_body_env_cfg.py). LocoManip-Marl-Tabletop-v0 is the paper task with the commands, rewards and
disturbances of pick and place at a table (tabletop_env_cfg.py); LocoManip-Marl-TabletopPose-v0 adds the legs' pose
target to their observations (tabletop_pose_env_cfg.py)."""

import gymnasium as gym

from . import agents

for _id, _cfg, _agent_cfg in (
        ("LocoManip-Marl-Paper-v0", "locomanip_marl_env_cfg:LocoManipMarlEnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-LegsOnly-v0", "legs_only_env_cfg:LegsOnlyEnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-ArmsOnly-v0", "arms_only_env_cfg:ArmsOnlyEnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-Marl-Tabletop-v0", "tabletop_env_cfg:TabletopEnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-Marl-TabletopPose-v0", "tabletop_pose_env_cfg:TabletopPoseEnvCfg", "skrl_mappo_cfg.yaml"),
        ("LocoManip-WholeBody-v0", "whole_body_env_cfg:WholeBodyEnvCfg", "skrl_mappo_wholebody_cfg.yaml")):
    gym.register(
        id=_id,
        entry_point=f"{__name__}.locomanip_marl_env:LocoManipMarlEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{_cfg}",
            "skrl_mappo_cfg_entry_point": f"{agents.__name__}:{_agent_cfg}",
        },
    )
