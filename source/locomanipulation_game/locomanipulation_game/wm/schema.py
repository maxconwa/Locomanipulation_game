"""The data contract between the env hooks (wm/env_hooks.py: what the simulator records) and the world model (wm/model.py,
wm/replay.py: what it learns). Pure python + torch, no Isaac imports: the model side and its tests run without the sim.

One step t of one env records (all float32 unless noted; N envs):

  s        (N, Ds)  the full Markov state AFTER step t-1, i.e. the state step t starts from: physics (root pose/velocity,
                    joint positions/velocities, hip-roll rotor state, ...), the base controller's internals (IK trajectory,
                    integral, gravity offset, residual, freeze/settle latches), filters (command low-pass, gyro and dq
                    low-pass, IMU history), the action-delay buffer, the last actions, command/goal state that evolves
                    (goal age, gait clock, hold timers), reward-term state (stride-average buffers, previous values).
                    Booleans and integers are stored as float. Laid out in GROUPS (Schema.state_groups).
  a        (N, Da)  step t's joint action as the env received it (legs then arms, possible_agents order), pre-clip.
  xi       (N, Dxi) per-episode context, constant within an episode: the DR draws (friction, masses, actuator scales,
                    action delay, hip-roll drive params, payload, IMU calibration, encoder offsets, prepose/gantry), the
                    lambdas, the episode length limit. Changes only at a reset. By default the compact form
                    (wm/xi.py: the draws as physical parameters, meta["xi_mode"] == "compact"); "raw" is the spec's
                    xi buffers, for the round-trip test.
  exo      (N, De)  step t's exogenous random inputs: the values a random draw INSIDE step t wrote (command and goal
                    resamples, and their "resampled" flags). Zero with the flag 0 when nothing was drawn. The model never
                    predicts these; imagination supplies them (held, or resampled as XSoma does).
  r        (N, K)   step t's reward terms, one column per (body, term) as RewardManager._step_reward holds them (value x
                    weight, per second; the env multiplies by step_dt), Schema.reward_terms order.
  d        (N, Dd)  step t's termination terms (float 0/1), Schema.done_terms order, plus "golem_trip_new_<body>" (the
                    e-stop trip's first step, per body) and "time_out" (not learned: a time limit, from xi).
  o        (N, Do)  step t's noise-free observations after the step, the actor groups then the critic group, as the
                    observation manager computes them with corruption off. (Noise is re-added outside the model.)
  reset    (N,)     bool: the env was reset at the end of step t (s of step t+1 is a new episode's first state). A
                    window never crosses a reset.

  a_sent   = a (the key "a").
  a_applied (N, Da) the joint targets the plant received at step t's LAST physics substep, per action term in
                    meta["applied_action_terms"] order (rad: after the env's clip, the action terms' bounds, the action
                    delay and the encoder offsets; term._processed_actions as the env left it before any reset).
  h_<agent>, c_<agent> (N, H) the agent's LSTM state (first layer) its actor acted from at step t (before act); zeros
                    for a random policy. Keys h_legs, c_legs, h_arms, c_arms.
  golem    (N, 6)   step t's margins to GOLEM's e-stops, maxed over the step's physics substeps, per body (legs, arms)
                    x [position excess (rad; > 0 trips), |dq| / threshold, |motor torque| / threshold (> 1 trips)]:
                    the continuous quantities the golem trip flags threshold (meta["golem_margins"]).
  glob     (G,)     step t's non-per-env state, meta["globals"] order (the velocity-kernel stages, the arm-goal level,
                    the warm start, action_accel_scale, the step counter): curricula the env moves for all envs at once.
  ramp     ()       step t's arm-goal ramp (ArmTargetsCommand.goal_ramp) as the env's reward used it; compose() input.

Termination columns: the termination manager's terms keep their own names (this task's include "time_out", the drawn
episode length, and "terrain_out_of_bounds", both time-outs); meta["terminated_terms"] lists the ones that are falls
(the termination penalty), meta["time_out_terms"] the time limits. No separate "time_out" column is added.
State groups: Group.name == Group.source == the attribute path the hook reads (wm/env_hooks.py; the decisions in
wm/state_spec.py), or "physics/..." / "physx/..." for the explicit PhysX groups. Ring buffers are stored oldest first.

The env reward is a FIXED function of (r, d, xi, ramp) -- wm/compose.py, the same code the imagination uses -- and the
exactness test is: compose(recorded r, d, ...) == the env's returned rewards, bit for bit up to float error.
"""

from __future__ import annotations

import dataclasses
import json


@dataclasses.dataclass
class Group:
    name: str          # e.g. "physics/joint_pos", "ctrl/arm_ik/integral", "cmd/base_velocity/filtered"
    start: int         # column slice [start, start + size) of s (or xi / exo)
    size: int
    kind: str = "float"  # "float", "bool" (0/1), "int" (counts, stored as float), "quat" (4, unit norm), "angle"
    source: str = ""     # where the hook reads it, for the report (e.g. "action_manager.arm_ik._integral")


@dataclasses.dataclass
class Schema:
    state_groups: list[Group]
    xi_groups: list[Group]
    exo_groups: list[Group]
    action_dims: dict[str, int]          # agent -> action dim, possible_agents order
    reward_terms: list[str]              # "<body>/<term>", the columns of r
    reward_weights: dict[str, float]     # "<body>/<term>" -> cfg weight (already inside r; kept for re-weighting)
    share_terms: dict[str, list[str]]    # body -> its task terms (the partner's lambda share), "<body>/<term>"
    done_terms: list[str]                # the columns of d
    obs_groups: dict[str, list[int]]     # "legs" / "arms" / "critic" -> [start, size] in o
    step_dt: float
    termination_penalty: float
    golem_estop_penalty: float
    meta: dict = dataclasses.field(default_factory=dict)

    @property
    def state_dim(self) -> int:
        return sum(g.size for g in self.state_groups)

    @property
    def xi_dim(self) -> int:
        return sum(g.size for g in self.xi_groups)

    @property
    def exo_dim(self) -> int:
        return sum(g.size for g in self.exo_groups)

    @property
    def action_dim(self) -> int:
        return sum(self.action_dims.values())

    @property
    def obs_dim(self) -> int:
        return sum(size for _, size in self.obs_groups.values())

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1)

    @staticmethod
    def from_json(text: str) -> "Schema":
        raw = json.loads(text)
        for key in ("state_groups", "xi_groups", "exo_groups"):
            raw[key] = [Group(**g) for g in raw[key]]
        return Schema(**raw)


# On disk (wm/collect.py writes, wm/replay.py reads): <dir>/schema.json and <dir>/chunk_<i>.pt, each chunk a dict
# {"s","a","xi","exo","r","d","o","a_applied","h_legs","c_legs","h_arms","c_arms": (T, N, D) float32 tensors,
#  "golem": (T, N, 6), "reset": (T, N) bool, "glob": (T, G), "ramp": (T,)} of T consecutive steps.
