# The 100 Hz baseline: one checkpoint and what is needed to load it

From our own training run `PPO-2026-12-21_0347_PaperV3_100Hz` (Isaac Lab, `LocoManip-Marl-Paper-v0`, seed 42), step 124,800.
The reference for the MuJoCo port's comparisons. In `params/*.yaml` the machine's paths are replaced by `<repo>`; nothing else is changed.

| file | what it is |
|---|---|
| `checkpoints/agent_124800.pt` | the trained networks (legs and arms: actors, critics, input scalers, optimizer state) |
| `curriculum/state_124800.pt` | the curriculum's state at that step (velocity-kernel stages, arm-goal level) |
| `arm_goal_pool.pt` | the pool of wrist goals the run drew from, computed from the robot's kinematics |
| `params/` | the run's settings: environment, learner, task name, overrides |

sha256: see `SHA256SUMS`.
