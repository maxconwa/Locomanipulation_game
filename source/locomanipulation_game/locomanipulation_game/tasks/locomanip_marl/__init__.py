"""Two-agent loco-manipulation on the H1-2, MAPPO via skrl: the lower body walks on a velocity command, the upper body
tracks a wrist pose per arm, and each gets a share of the other's task reward. LocoManip-Marl-Paper-v0 is the paper's
task (locomanip_marl_env_cfg.py); LocoManip-LegsOnly-v0 and LocoManip-ArmsOnly-v0 are that task with one agent's side
switched off."""

import gymnasium as gym

from . import agents

for _id, _cfg in (("LocoManip-Marl-Paper-v0", "locomanip_marl_env_cfg:LocoManipMarlEnvCfg"),
                  ("LocoManip-LegsOnly-v0", "legs_only_env_cfg:LegsOnlyEnvCfg"),
                  ("LocoManip-ArmsOnly-v0", "arms_only_env_cfg:ArmsOnlyEnvCfg")):
    gym.register(
        id=_id,
        entry_point=f"{__name__}.locomanip_marl_env:LocoManipMarlEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{_cfg}",
            "skrl_mappo_cfg_entry_point": f"{agents.__name__}:skrl_mappo_cfg.yaml",
        },
    )
